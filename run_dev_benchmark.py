"""
run_dev_benchmark.py — Phase D8 end-to-end smoke test.

Runs scenario_D_configs(dev_mode=True) across 4 SMIP models
(Univariate-EN, SparseGroup, MRCE, SuSiE) with 2 replicates each.

Usage:
    python run_dev_benchmark.py
    python run_dev_benchmark.py --no-susie   # skip R/rpy2 models
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import textwrap
import time
import warnings

import numpy as np
import pandas as pd

from smip.simulation import (
    BenchmarkRunner,
    DataBundle,
    SimConfig,
    generate_data,
    scenario_D_configs,
)
from smip.models.univariate import SummaryUnivariateElasticNet
from smip.models.smip_sg import SMIPSparseGroup, SMIPMVEnet
from smip.models.smip_mrce import SMIPMRCE
from smip.models.smip_msusie import SMIPMSuSiE
from smip.models.susie_inf import SMIPSuSiEInf

DEV_REPS = 2
SEP = "─" * 72


# ── helpers ───────────────────────────────────────────────────────────────────

def _hr(title: str = "") -> None:
    if title:
        pad = (72 - len(title) - 2) // 2
        print(f"{'─'*pad} {title} {'─'*(72-pad-len(title)-2)}")
    else:
        print(SEP)


def _check_n_threading(results: list, models: dict) -> bool:
    """
    Verify n was received by each model.

    Primary signal: mean_r2_adj is populated (requires n to be passed to
    score_summary). Secondary signal: self.n_ attribute (set by models that
    explicitly store it — SparseGroup, MRCE; not required by Univariate-EN).
    """
    # Check via results — if mean_r2_adj is None, n wasn't threaded to score_summary
    last_batch = results[-len(models):]
    ok = True
    for res in last_batch:
        if res.mean_r2_adj is None:
            print(f"  [FAIL] {res.model_name}: mean_r2_adj=None → "
                  f"n not threaded to score_summary")
            ok = False
        else:
            print(f"  [OK]   {res.model_name}: mean_r2_adj={res.mean_r2_adj:.4f} "
                  f"(n threaded correctly)")

    # Also show self.n_ where available
    for name, model in models.items():
        fitted = getattr(model, "best_estimator_", model)
        n_stored = getattr(fitted, "n_", None)
        if n_stored is not None:
            print(f"  [OK]   {name}.n_ = {n_stored}")
    return ok


def _oas_confirmation(models: dict) -> None:
    """Print whether OAS was used (no fallback warning triggered)."""
    # We catch warnings during fit; absence of 'diagonal shrinkage' warnings
    # confirms OAS was used.  We just inspect n_ here as a proxy.
    for name, model in models.items():
        fitted = getattr(model, "best_estimator_", model)
        diags = getattr(fitted, "diagnostics_", {})
        if diags:
            print(f"  [{name}] diagnostics: {diags}")


def _pretty_df(df: pd.DataFrame) -> str:
    """Format DataFrame for terminal display with aligned columns."""
    return df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}" if x is not None else "N/A",
    )


# ── main ──────────────────────────────────────────────────────────────────────

def main(include_susie: bool = True) -> None:
    total_t0 = time.perf_counter()

    _hr("Phase D8 Dev-Mode Smoke Test")
    print(f"NumPy {np.__version__}  |  pandas {pd.__version__}")
    print()

    # ── 1. Load scenario D dev configs ────────────────────────────────────────
    configs = scenario_D_configs(dev_mode=True)
    print(f"Scenario D dev_mode configs: {len(configs)}")
    for i, cfg in enumerate(configs):
        print(f"  [{i}] n={cfg.n}, p_s={cfg.p_s}, p_c={cfg.p_c}, "
              f"h2={cfg.h2}, sigma_h={cfg.sigma_h}, rho={cfg.rho}")
    print()

    # ── 2. Verify DataBundle generation ──────────────────────────────────────
    _hr("DataBundle Sanity Checks")
    test_cfg = dataclasses.replace(configs[0], seed=999)
    bundle0 = generate_data(test_cfg)

    diag_R = np.diag(bundle0.R)
    diag_err = np.abs(diag_R - 1.0).max()
    print(f"  R diagonal max deviation from 1.0 : {diag_err:.2e}  "
          f"{'[PASS]' if diag_err < 1e-12 else '[FAIL]'}")

    R_sym = np.abs(bundle0.R - bundle0.R.T).max()
    print(f"  R symmetry max deviation           : {R_sym:.2e}  "
          f"{'[PASS]' if R_sym < 1e-14 else '[FAIL]'}")

    S_sym = np.abs(bundle0.S - bundle0.S.T).max()
    print(f"  S symmetry max deviation           : {S_sym:.2e}  "
          f"{'[PASS]' if S_sym < 1e-14 else '[FAIL]'}")

    Y_mean = np.abs(bundle0.Y.mean(axis=0)).max()
    Y_std  = np.abs(bundle0.Y.std(axis=0, ddof=1) - 1.0).max()
    print(f"  Y column mean  max dev from 0      : {Y_mean:.2e}  "
          f"{'[PASS]' if Y_mean < 1e-12 else '[FAIL]'}")
    print(f"  Y column std   max dev from 1      : {Y_std:.2e}  "
          f"{'[PASS]' if Y_std < 1e-12 else '[FAIL]'}")

    sparsity = np.mean(bundle0.B_sparse == 0)
    print(f"  B_sparse zero-fraction             : {sparsity:.3f}  "
          f"{'[PASS]' if sparsity > 0.85 else '[WARN: unexpectedly dense]'}")
    print(f"  bundle.n                           : {bundle0.n}")
    print()

    # ── 3. Instantiate models ─────────────────────────────────────────────────
    _hr("Model Registry")

    models: dict = {
        "Univariate-EN": SummaryUnivariateElasticNet(lambda_l1=0.01, lambda_l2=0.001),
        "SparseGroup":   SMIPSparseGroup(lambda_g=0.01, lambda_s=0.001, lambda_r=0.001),
        "MVEnet":        SMIPMVEnet(lambda_g=0.01, lambda_r=0.001),
        "MRCE":          SMIPMRCE(
                             lambda_g=0.01, lambda_s=0.001, lambda_r=0.001,
                             lambda_omega=0.01, max_iter_mrce=5,
                         ),
    }

    if include_susie:
        try:
            from smip.models.smip_susie import SMIPSuSiE
            models["SuSiE"] = SMIPSuSiE(n=500, L=5, verbose=False)
            print("  SuSiE (rpy2/susieR) : INCLUDED")
        except Exception as exc:
            print(f"  SuSiE               : SKIPPED ({exc})")

        try:
            models["MVSuSiE"] = SMIPMSuSiE(L=5, n_sample=500, verbose=False)
            print("  MVSuSiE (mvsusieR)  : INCLUDED")
        except Exception as exc:
            print(f"  MVSuSiE             : SKIPPED ({exc})")

        try:
            models["SuSiE-Inf"] = SMIPSuSiEInf(L=5)
            print("  SuSiE-Inf (susieinf): INCLUDED")
        except Exception as exc:
            print(f"  SuSiE-Inf           : SKIPPED ({exc})")

    for name in models:
        print(f"  {name:<20} : {type(models[name]).__name__}")
    print()

    # ── 4. Full benchmark loop ────────────────────────────────────────────────
    _hr("Benchmark Run  (dev_mode, 2 reps per config)")

    runner = BenchmarkRunner(models=models, verbose=True)
    all_results = []
    n_fits_expected = len(configs) * DEV_REPS * len(models)

    for cfg_idx, cfg in enumerate(configs):
        print(f"\nConfig {cfg_idx+1}/{len(configs)}  "
              f"[n={cfg.n}, p_s={cfg.p_s}, p_c={cfg.p_c}, "
              f"h2={cfg.h2}, sigma_h={cfg.sigma_h}]")

        # Capture warnings to detect OAS fallbacks
        with warnings.catch_warnings(record=True) as caught_warns:
            warnings.simplefilter("always")

            for rep in range(DEV_REPS):
                bundle = generate_data(dataclasses.replace(cfg, seed=rep * 100 + cfg_idx))
                results = runner.run(bundle)
                for r in results:
                    r.__dict__["config_idx"] = cfg_idx
                    r.__dict__["rep"]        = rep
                    r.__dict__["p_s"]        = cfg.p_s   # sharing rate
                all_results.extend(results)

        oas_fallbacks = [
            w for w in caught_warns
            if "diagonal shrinkage" in str(w.message)
        ]
        if oas_fallbacks:
            print(f"  [WARN] OAS fallback triggered {len(oas_fallbacks)} times "
                  f"— n not properly threaded!")
        else:
            print(f"  [OK]   No OAS fallback warnings — n properly threaded.")

    print()
    total_fits = len(all_results)
    print(f"Total model fits completed: {total_fits} / {n_fits_expected} expected")

    # ── 5. n-threading verification ───────────────────────────────────────────
    _hr("n-Threading & OAS Verification")
    n_ok = _check_n_threading(all_results[-len(models):], models)
    _oas_confirmation(models)
    print()

    # ── 6. Results table ──────────────────────────────────────────────────────
    _hr("Results Summary Table")

    df = runner.summarise(all_results)

    # Attach per-result metadata
    df["config_idx"] = [r.__dict__.get("config_idx", -1) for r in all_results]
    df["rep"]        = [r.__dict__.get("rep", -1)        for r in all_results]
    df["p_s"]        = [r.__dict__.get("p_s", float("nan")) for r in all_results]
    df["n_nonzero"]  = [
        int(np.sum(np.any(np.abs(r.B_est) > 1e-8, axis=1)))
        for r in all_results
    ]

    # ── 6a. Per-fit table ─────────────────────────────────────────────────────
    display_cols = [
        "model", "p_s", "rep",
        "mean_r2", "mean_r2_adj", "f1", "frobenius",
        "n_nonzero", "runtime_s",
    ]
    print("\nPer-fit breakdown:")
    print(_pretty_df(df[display_cols]))
    print()

    # ── 6b. Aggregate by sharing rate × model ────────────────────────────────
    _hr("Aggregate Metrics stratified by sharing rate (p_s)")

    def _md_table(sub: pd.DataFrame, title: str) -> None:
        """Print a single markdown-style table for one p_s slice."""
        agg = (
            sub.groupby("model")[["mean_r2", "mean_r2_adj", "f1", "frobenius"]]
            .mean()
            .round(4)
            .reset_index()
        )
        agg.columns = ["Model", "Mean R²", "Mean R²_adj", "F1", "Frobenius ‖err‖/‖truth‖"]
        print(f"\n{title}")
        cols = list(agg.columns)
        rows = [agg.iloc[i].tolist() for i in range(len(agg))]
        fmt  = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
        srows = [[fmt(v) for v in r] for r in rows]
        widths = [max(len(c), *(len(r[i]) for r in srows)) + 1
                  for i, c in enumerate(cols)]
        hdr = "| " + " | ".join(c.ljust(w) for c, w in zip(cols, widths)) + " |"
        sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
        print(hdr); print(sep)
        for row in srows:
            print("| " + " | ".join(v.ljust(w) for v, w in zip(row, widths)) + " |")

    ps_vals = sorted(df["p_s"].unique())
    for ps in ps_vals:
        label = (
            "p_s = 0.0  — isoform-specific causal SNPs (no sharing)"
            if ps == 0.0 else
            "p_s = 1.0  — fully shared causal SNPs (all isoforms)"
        )
        _md_table(df[df["p_s"] == ps], label)

    print()

    # ── 6c. mean_r2_adj populated check ──────────────────────────────────────
    _hr("Adjusted R² Population Check")
    n_none = sum(1 for r in all_results if r.mean_r2_adj is None)
    n_total = len(all_results)
    print(f"  mean_r2_adj populated : {n_total - n_none}/{n_total} fits  "
          f"{'[PASS]' if n_none == 0 else f'[WARN: {n_none} None values]'}")
    print()

    # ── 7. Markdown summary ───────────────────────────────────────────────────
    _hr("Markdown Summary by Sharing Rate (copy into report)")
    for ps in ps_vals:
        label = (
            "### p_s = 0.0 — isoform-specific (no shared causal SNPs)"
            if ps == 0.0 else
            "### p_s = 1.0 — fully shared causal SNPs"
        )
        _md_table(df[df["p_s"] == ps], label)
    print()

    # ── 8. Pass/fail summary ─────────────────────────────────────────────────
    _hr("Smoke Test Verdict")

    checks = {
        "diag(R)==1 exactly"      : diag_err < 1e-12,
        "R symmetric"             : R_sym < 1e-14,
        "S symmetric"             : S_sym < 1e-14,
        "Y standardised"          : Y_mean < 1e-12 and Y_std < 1e-12,
        "B_sparse is sparse"      : sparsity > 0.85,
        "all fits completed"      : total_fits == n_fits_expected,
        "n properly threaded"     : n_ok,
        "mean_r2_adj populated"   : n_none == 0,
    }

    all_pass = True
    for chk, passed in checks.items():
        status = "[PASS]" if passed else "[FAIL]"
        if not passed:
            all_pass = False
        print(f"  {status}  {chk}")

    total_elapsed = time.perf_counter() - total_t0
    print()
    if all_pass:
        print(f"ALL CHECKS PASSED  ({total_elapsed:.1f}s total)")
    else:
        print(f"SOME CHECKS FAILED — review output above  ({total_elapsed:.1f}s total)")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase D8 dev-mode benchmark")
    parser.add_argument(
        "--no-susie", action="store_true",
        help="Skip SuSiE (rpy2/susieR) model — faster if R is unavailable",
    )
    args = parser.parse_args()
    main(include_susie=not args.no_susie)
