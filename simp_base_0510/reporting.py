"""
smip.reporting — Benchmark orchestration and results aggregation.

Primary entry points
--------------------
select_univariate_ebic()   EBIC grid search for SummaryUnivariateElasticNet
run_one_seed()             EBIC-tuned comparison for one (seed, architecture)
run_benchmark()            Multi-seed, multi-architecture rigorous comparison
aggregate_benchmark()      Mean ± SD summary across seeds
save_comparison_table()    Write DataFrame to TSV
print_benchmark_summary()  Formatted console table
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from smip.simulation import simulate_gene_data
from smip.selection import (
    compute_ebic,
    compute_r2,
    compute_adjusted_r2,
    select_lambda_ebic,
    select_mrce_ebic,
)

# CLI-friendly architecture keys → simulation module strings
ARCH_MAP: dict[str, str] = {
    "shared_sparse":            "shared sparse",
    "isoform_specific_sparse":  "isoform-specific sparse",
    "switching":                "switching",
    "dense_infinitesimal":      "dense infinitesimal",
    "mixed":                    "mixed",
    "null":                     "null",
}


# ── EBIC tuning for univariate baseline ───────────────────────────────────────

def select_univariate_ebic(
    R: np.ndarray,
    C: np.ndarray,
    S: np.ndarray,
    n: int,
    lambda_l1_grid: list[float],
    lambda_l2_grid: list[float] | None = None,
    gamma: float = 0.5,
    verbose: bool = False,
) -> tuple[object, dict, pd.DataFrame]:
    """
    EBIC grid search over (λ_l1, λ_l2) for SummaryUnivariateElasticNet.

    Returns
    -------
    best_model   : fitted SummaryUnivariateElasticNet
    best_params  : dict with keys 'lambda_l1', 'lambda_l2'
    results_df   : pd.DataFrame sorted by EBIC (ascending)
    """
    from smip.models.univariate import SummaryUnivariateElasticNet

    if lambda_l2_grid is None:
        lambda_l2_grid = [0.0]

    K = C.shape[1]
    Omega = np.eye(K)

    best_ebic: float = np.inf
    best_params: dict = {}
    best_model = None
    rows: list[dict] = []

    for ll1 in sorted(lambda_l1_grid, reverse=True):
        for ll2 in sorted(lambda_l2_grid, reverse=True):
            model = SummaryUnivariateElasticNet(lambda_l1=ll1, lambda_l2=ll2)
            model.fit(R, C)
            B = model.B_

            ebic = compute_ebic(B, Omega, R, C, S, n, gamma=gamma)
            _, mean_r2 = compute_r2(B, R, S)
            _, mean_adj_r2 = compute_adjusted_r2(B, R, S, n)
            k = int(np.sum(np.abs(B) > 1e-10))

            rows.append({
                "lambda_l1":    ll1,
                "lambda_l2":    ll2,
                "ebic":         round(ebic, 3),
                "mean_r2":      round(float(mean_r2), 4),
                "mean_adj_r2":  round(float(mean_adj_r2), 4),
                "n_nonzero":    k,
            })

            if ebic < best_ebic:
                best_ebic   = ebic
                best_params = {"lambda_l1": ll1, "lambda_l2": ll2}
                best_model  = model

            if verbose:
                print(f"  λ_l1={ll1:.4f}  λ_l2={ll2:.4f}  "
                      f"EBIC={ebic:>10.2f}  R²={mean_r2:.4f}  k={k}")

    results_df = (
        pd.DataFrame(rows)
        .sort_values("ebic")
        .reset_index(drop=True)
    )
    results_df.index.name = "rank"
    return best_model, best_params, results_df


# ── Per-run support and effect-recovery metrics ───────────────────────────────

def _support_metrics(
    B_hat: np.ndarray,
    B_true: np.ndarray,
    row_threshold: float = 1e-6,
) -> dict:
    """TP / FP / FN / precision / recall / F1 at the SNP-row level."""
    pred = np.linalg.norm(B_hat,  axis=1) > row_threshold
    true = np.linalg.norm(B_true, axis=1) > 1e-10

    tp = int((pred & true).sum())
    fp = int((pred & ~true).sum())
    fn = int((~pred & true).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    return {
        "n_selected":    int(pred.sum()),
        "n_true_causal": int(true.sum()),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1":        round(f1,   4),
    }


def _r2_recovery(
    B_hat: np.ndarray,
    B_ref: np.ndarray,
    epsilon: float = 1e-10,
) -> float:
    """
    Mean column-wise R² between B_hat and B_ref (Pearson correlation squared).

        r2_recovery_k = corr(B_hat[:,k], B_ref[:,k])²

    Columns where B_ref[:,k] has near-zero variance are skipped.
    Returns mean over valid isoform columns.
    """
    K = B_hat.shape[1]
    r2_vals: list[float] = []
    for k in range(K):
        ref_col = B_ref[:, k]
        hat_col = B_hat[:, k]
        if ref_col.std() < epsilon:
            continue
        # Pearson r²
        corr_mat = np.corrcoef(hat_col, ref_col)
        r = corr_mat[0, 1]
        r2_vals.append(0.0 if np.isnan(r) else float(r ** 2))
    return float(np.mean(r2_vals)) if r2_vals else 0.0


# ── Single-seed runner ────────────────────────────────────────────────────────

def run_one_seed(
    seed: int,
    architecture: str,
    n: int,
    p: int,
    K: int,
    h2: float,
    p_causal: float,
    p_shared: float = 1.0,
    residual_corr: float = 0.0,
    sigma_h: float | None = None,
    ld_rho: float | None = None,
    ld_block_size: int = 5,
    h2_polygenic: float = 0.0,
    lambda_g_grid: list[float] | None = None,
    lambda_s_grid: list[float] | None = None,
    lambda_r: float = 0.01,
    lambda_l1_grid: list[float] | None = None,
    lambda_l2_grid: list[float] | None = None,
    lambda_omega_grid: list[float] | None = None,
    include_mrce: bool = False,
    gamma: float = 0.5,
    verbose: bool = False,
) -> list[dict]:
    """
    EBIC-tuned benchmark for one (seed, architecture) combination.

    Both models are independently tuned by EBIC on the same simulated dataset.

    Parameters
    ----------
    sigma_h           : variance of correlated non-genetic noise (Matrix Normal U)
    ld_rho            : AR(1) within-block correlation; None = no LD
    ld_block_size     : SNPs per AR(1) block
    h2_polygenic      : Scenario E polygenic background variance; B_sparse used
                        for support metrics when > 0
    lambda_omega_grid : MRCE precision-matrix regularisation grid
    include_mrce      : if True, also fit MRCE and add its record

    Returns a list of record dicts (one per model).
    """
    if lambda_g_grid  is None: lambda_g_grid  = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2]
    if lambda_s_grid  is None: lambda_s_grid  = [0.0, 0.001, 0.005]
    if lambda_l1_grid is None: lambda_l1_grid = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1]
    if lambda_l2_grid is None: lambda_l2_grid = [0.0, 0.001, 0.01]
    if lambda_omega_grid is None: lambda_omega_grid = [0.001, 0.01, 0.1]

    arch_str = ARCH_MAP.get(architecture, architecture)

    sim_sigma_h = sigma_h if sigma_h is not None else residual_corr
    data = simulate_gene_data(
        n=n, p=p, K=K, architecture=arch_str,
        h2=h2, p_causal=p_causal, p_shared=p_shared,
        sigma_h=sim_sigma_h,
        ld_rho=ld_rho,
        ld_block_size=ld_block_size,
        h2_polygenic=h2_polygenic,
        seed=seed,
    )
    R, C, S = data["R"], data["C"], data["S"]
    B_true   = data["B_true"]    # full B (sparse + poly if Scenario E)
    B_sparse = data["B_sparse"]  # sparse-only component for support metrics

    # Use B_sparse for support/recovery when a polygenic background was added
    B_support_ref = B_sparse if h2_polygenic > 0.0 else B_true

    records: list[dict] = []

    # ── EBIC-tuned SparseGroup ────────────────────────────────────────────────
    t0 = time.perf_counter()
    sg_best, sg_params, sg_grid = select_lambda_ebic(
        R, C, S, n,
        lambda_g_grid=lambda_g_grid,
        lambda_s_grid=lambda_s_grid,
        lambda_r=lambda_r,
        gamma=gamma,
    )
    sg_time = time.perf_counter() - t0

    B_sg = sg_best.B_
    _, sg_mean_r2 = compute_r2(B_sg, R, S)

    records.append({
        "seed":            seed,
        "architecture":    architecture,
        "model":           "SparseGroup_EBIC",
        "frobenius_error": round(float(np.linalg.norm(B_sg - B_true, "fro")), 4),
        "mean_r2":         round(float(sg_mean_r2), 4),
        "r2_recovery":     round(_r2_recovery(B_sg, B_support_ref), 4),
        "best_ebic":       round(float(sg_grid["ebic"].min()), 2),
        "fit_time_s":      round(sg_time, 2),
        "selected_lambda_g": sg_params["lambda_g"],
        "selected_lambda_s": sg_params["lambda_s"],
        "selected_lambda_r": lambda_r,
        **_support_metrics(B_sg, B_support_ref),
    })

    # ── EBIC-tuned Univariate ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    uni_best, uni_params, uni_grid = select_univariate_ebic(
        R, C, S, n,
        lambda_l1_grid=lambda_l1_grid,
        lambda_l2_grid=lambda_l2_grid,
        gamma=gamma,
    )
    uni_time = time.perf_counter() - t0

    B_uni = uni_best.B_
    _, uni_mean_r2 = compute_r2(B_uni, R, S)

    records.append({
        "seed":            seed,
        "architecture":    architecture,
        "model":           "Univariate_EBIC",
        "frobenius_error": round(float(np.linalg.norm(B_uni - B_true, "fro")), 4),
        "mean_r2":         round(float(uni_mean_r2), 4),
        "r2_recovery":     round(_r2_recovery(B_uni, B_support_ref), 4),
        "best_ebic":       round(float(uni_grid["ebic"].min()), 2),
        "fit_time_s":      round(uni_time, 2),
        "selected_lambda_g": uni_params["lambda_l1"],
        "selected_lambda_s": uni_params["lambda_l2"],
        "selected_lambda_r": 0.0,
        **_support_metrics(B_uni, B_support_ref),
    })

    # ── Optional: EBIC-tuned MRCE ─────────────────────────────────────────────
    if include_mrce:
        t0 = time.perf_counter()
        try:
            mrce_best, mrce_params, mrce_grid = select_mrce_ebic(
                R, C, S, n,
                lambda_g_grid=lambda_g_grid,
                lambda_s_grid=lambda_s_grid,
                lambda_omega_grid=lambda_omega_grid,
                lambda_r=lambda_r,
                gamma=gamma,
            )
            B_mrce = mrce_best.B_
            _, mrce_mean_r2 = compute_r2(B_mrce, R, S)
            mrce_frob    = float(np.linalg.norm(B_mrce - B_true, "fro"))
            mrce_rec     = _r2_recovery(B_mrce, B_support_ref)
            mrce_best_ebic = float(mrce_grid["ebic"].min())
            mrce_support = _support_metrics(B_mrce, B_support_ref)
            mrce_sel_lg  = mrce_params["lambda_g"]
            mrce_sel_ls  = mrce_params["lambda_s"]
            mrce_sel_lo  = mrce_params["lambda_omega"]
        except Exception as exc:
            if verbose:
                print(f"  [MRCE] failed seed={seed}: {exc}")
            B_mrce        = np.zeros_like(B_true)
            mrce_mean_r2  = 0.0
            mrce_frob     = float(np.linalg.norm(B_true, "fro"))
            mrce_rec      = 0.0
            mrce_best_ebic = np.inf
            mrce_support  = _support_metrics(B_mrce, B_support_ref)
            mrce_sel_lg   = np.nan
            mrce_sel_ls   = np.nan
            mrce_sel_lo   = np.nan
        mrce_time = time.perf_counter() - t0

        records.append({
            "seed":            seed,
            "architecture":    architecture,
            "model":           "MRCE_EBIC",
            "frobenius_error": round(mrce_frob, 4),
            "mean_r2":         round(float(mrce_mean_r2), 4),
            "r2_recovery":     round(mrce_rec, 4),
            "best_ebic":       round(mrce_best_ebic, 2),
            "fit_time_s":      round(mrce_time, 2),
            "selected_lambda_g": mrce_sel_lg,
            "selected_lambda_s": mrce_sel_ls,
            "selected_lambda_r": lambda_r,
            **mrce_support,
        })

    if verbose:
        for r in records:
            print(f"  [{r['architecture']}] seed={seed:2d}  "
                  f"{r['model']:<22}  "
                  f"frob={r['frobenius_error']:.3f}  "
                  f"R²={r['mean_r2']:.3f}  "
                  f"R²rec={r['r2_recovery']:.3f}  "
                  f"F1={r['f1']:.3f}  "
                  f"TP={r['tp']} FP={r['fp']} FN={r['fn']}")

    return records


# ── Full benchmark ─────────────────────────────────────────────────────────────

def run_benchmark(
    seeds: list[int],
    architectures: list[str],
    n: int = 500,
    p: int = 50,
    K: int = 3,
    h2: float = 0.1,
    p_causal: float = 0.1,
    p_shared: float = 1.0,
    residual_corr: float = 0.0,
    sigma_h: float | None = None,
    ld_rho: float | None = None,
    ld_block_size: int = 5,
    h2_polygenic: float = 0.0,
    lambda_g_grid: list[float] | None = None,
    lambda_s_grid: list[float] | None = None,
    lambda_r: float = 0.01,
    lambda_l1_grid: list[float] | None = None,
    lambda_l2_grid: list[float] | None = None,
    lambda_omega_grid: list[float] | None = None,
    include_mrce: bool = False,
    gamma: float = 0.5,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Rigorous multi-seed, multi-architecture, EBIC-tuned benchmark.

    For each (seed, architecture) pair, all models independently select
    their own hyperparameters via EBIC — no peeking, no shared tuning.

    Parameters
    ----------
    seeds             : RNG seeds (recommend ≥ 20)
    architectures     : keys from ARCH_MAP
    n, p, K           : simulation dimensions
    h2                : per-isoform heritability from sparse causal SNPs
    p_causal          : fraction of SNPs that are causal
    p_shared          : fraction of causal SNPs shared across isoforms
    sigma_h           : variance of correlated non-genetic noise (Matrix Normal U)
    ld_rho            : AR(1) within-block correlation; None = no LD
    ld_block_size     : block size for AR(1) LD
    h2_polygenic      : Scenario E polygenic background variance
    lambda_omega_grid : MRCE precision-matrix regularisation grid
    include_mrce      : if True, fit MRCE alongside SparseGroup and Univariate
    gamma             : EBIC complexity weight [0.5]
    verbose           : print per-seed progress

    Returns
    -------
    pd.DataFrame  one row per (seed × architecture × model)
    """
    if lambda_g_grid  is None: lambda_g_grid  = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2]
    if lambda_s_grid  is None: lambda_s_grid  = [0.0, 0.001, 0.005]
    if lambda_l1_grid is None: lambda_l1_grid = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1]
    if lambda_l2_grid is None: lambda_l2_grid = [0.0, 0.001, 0.01]
    if lambda_omega_grid is None: lambda_omega_grid = [0.001, 0.01, 0.1]

    total = len(seeds) * len(architectures)
    done  = 0
    all_records: list[dict] = []

    for arch in architectures:
        for seed in seeds:
            done += 1
            if verbose:
                print(f"[{done:3d}/{total}]  arch={arch:<28}  seed={seed}", flush=True)
            records = run_one_seed(
                seed=seed, architecture=arch,
                n=n, p=p, K=K, h2=h2, p_causal=p_causal,
                p_shared=p_shared,
                sigma_h=sigma_h if sigma_h is not None else residual_corr,
                ld_rho=ld_rho,
                ld_block_size=ld_block_size,
                h2_polygenic=h2_polygenic,
                lambda_g_grid=lambda_g_grid,
                lambda_s_grid=lambda_s_grid,
                lambda_r=lambda_r,
                lambda_l1_grid=lambda_l1_grid,
                lambda_l2_grid=lambda_l2_grid,
                lambda_omega_grid=lambda_omega_grid,
                include_mrce=include_mrce,
                gamma=gamma,
                verbose=False,
            )
            all_records.extend(records)
            if verbose:
                for r in records:
                    print(f"         {r['model']:<22}  "
                          f"frob={r['frobenius_error']:.3f}  "
                          f"R²={r['mean_r2']:.3f}  "
                          f"R²rec={r['r2_recovery']:.3f}  "
                          f"F1={r['f1']:.3f}  "
                          f"λ*={r.get('selected_lambda_g', 'n/a')}")

    return pd.DataFrame(all_records)


# ── Aggregation and display ───────────────────────────────────────────────────

def aggregate_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse per-seed records into mean ± SD per (architecture, model).

    Returns a flat DataFrame with columns like `frobenius_error_mean`,
    `frobenius_error_std`, etc.
    """
    numeric_cols = [
        "frobenius_error", "mean_r2", "r2_recovery",
        "f1", "precision", "recall",
        "n_selected", "tp", "fp", "fn",
    ]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    agg = df.groupby(["architecture", "model"])[numeric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
    return agg.round(4).reset_index()


def save_comparison_table(df: pd.DataFrame, path: str | Path) -> None:
    """Write a benchmark DataFrame (raw or aggregated) to a TSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)
    print(f"Saved: {path}")


def print_benchmark_summary(df: pd.DataFrame) -> None:
    """Print mean ± SD summary table to stdout."""
    agg = aggregate_benchmark(df)

    print("\n" + "=" * 90)
    print("SMIP Rigorous Benchmark  —  mean ± SD across seeds")
    print("All models tuned independently by EBIC on each dataset")
    print("=" * 90)

    for arch in sorted(agg["architecture"].unique()):
        print(f"\n  Architecture: {arch}")
        hdr = (
            f"  {'Model':<24} {'Frob. Error':>13} {'Mean R²':>11} "
            f"{'R²-rec':>9} {'F1':>9} {'Prec.':>9} {'Recall':>9}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

        sub = agg[agg["architecture"] == arch].sort_values("model")
        for _, row in sub.iterrows():
            def fmt(m, s):
                s_val = row.get(s, 0.0)
                if s_val is None or (isinstance(s_val, float) and np.isnan(s_val)):
                    s_val = 0.0
                return f"{row[m]:.3f}±{s_val:.3f}"

            r2rec_mean = row.get("r2_recovery_mean", np.nan)
            r2rec_std  = row.get("r2_recovery_std",  0.0)
            if np.isnan(r2rec_mean):
                r2rec_str = "   n/a   "
            else:
                r2rec_std = 0.0 if (r2rec_std is None or np.isnan(r2rec_std)) else r2rec_std
                r2rec_str = f"{r2rec_mean:.3f}±{r2rec_std:.3f}"

            print(
                f"  {row['model']:<24} "
                f"{fmt('frobenius_error_mean','frobenius_error_std'):>13} "
                f"{fmt('mean_r2_mean','mean_r2_std'):>11} "
                f"{r2rec_str:>9} "
                f"{fmt('f1_mean','f1_std'):>9} "
                f"{fmt('precision_mean','precision_std'):>9} "
                f"{fmt('recall_mean','recall_std'):>9}"
            )

    print("=" * 90)
