"""
examples/run_scenarios_dce.py — Scenario D / C / E benchmark suite.

Three structured experiments that probe distinct properties of the SMIP framework:

Scenario D — Sufficiency proof
    Central claim: summary statistics (R, C, S) carry all the information needed
    to recover the individual-level solution.  As n grows, the gap between the
    SMIP-predicted R² and the true heritability h² vanishes.

    Design:
      • Fix p=50, K=3, h2=0.10, p_causal=0.10, ld_rho=0.5, sigma_h=0.0
      • Sweep n ∈ {100, 200, 500, 1_000, 2_000}
      • Report Δ_pred = |R²_SMIP_mean − h2_true| per model per n
      • Expected behaviour: Δ_pred → 0 monotonically with n

Scenario C — Structured sparse (hardest realistic regime)
    Tests all models under strong LD + isoform-specific effects + correlated noise.
    This matches real sQTL architecture where SG's structural advantage is neutral
    (p_shared=0 removes the shared-group benefit).

    Design:
      • n=500, p=50, K=3, h2=0.10, p_causal=0.10
      • ld_rho=0.85, ld_block_size=15 (strong block LD)
      • p_shared=0.0  (fully isoform-specific effects → SG has no group advantage)
      • sigma_h=0.20  (Matrix Normal correlated noise)
      • h2_polygenic=0.0
      • Models: SparseGroup, Univariate, MRCE
      • 20 seeds

Scenario E — Sparse + infinitesimal (MRCE / MSuSiE territory)
    Same as Scenario C but with a polygenic background added.  MRCE (which
    models residual covariance) and MSuSiE-Inf should outperform pure-sparse
    methods here.  B_sparse is used as the support-recovery reference.

    Design:
      • Same as C but h2_polygenic=0.05 (5% polygenic variance, 10% total h2_poly+h2)
      • MRCE included; MSuSiE commented out (requires mvsusieR in R)

Usage
-----
    cd /path/to/SMIP
    python examples/run_scenarios_dce.py [--out-dir results_dce] [--n-seeds 20]

Output
------
    <out_dir>/
        scenario_D_raw.tsv           per-seed results (n sweep)
        scenario_D_convergence.tsv   Δ_pred per (n, model)
        scenario_C_raw.tsv
        scenario_C_summary.tsv
        scenario_E_raw.tsv
        scenario_E_summary.tsv
        scenario_summary.txt         human-readable console table
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path so the script works without `pip install`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smip.reporting import (
    run_one_seed,
    run_benchmark,
    aggregate_benchmark,
    save_comparison_table,
    print_benchmark_summary,
)


# ── Shared hyperparameter grids ────────────────────────────────────────────────
# Kept identical across all scenarios so results are comparable.

LAMBDA_G_GRID     = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2]
LAMBDA_S_GRID     = [0.0, 0.001, 0.005]
LAMBDA_R          = 0.01
LAMBDA_L1_GRID    = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1]
LAMBDA_L2_GRID    = [0.0, 0.001, 0.01]
LAMBDA_OMEGA_GRID = [0.001, 0.01, 0.1]
GAMMA             = 0.5


# ── Scenario D: sufficiency proof ─────────────────────────────────────────────

def run_scenario_d(
    out_dir: Path,
    n_seeds: int,
    n_sweep: list[int],
) -> None:
    """
    Sweep n and measure Δ_pred = |mean_R² − h2_true| per model.

    The convergence of Δ_pred → 0 as n → ∞ is the core claim that summary
    statistics are sufficient — the data-reduction to (R, C, S) loses nothing
    asymptotically.
    """
    H2_TRUE   = 0.10
    P         = 50
    K         = 3
    P_CAUSAL  = 0.10
    P_SHARED  = 0.5     # mixed sharing — non-trivial for both models
    LD_RHO    = 0.5     # moderate block LD
    SIGMA_H   = 0.0     # no correlated noise (isolates genetic signal)

    seeds = list(range(n_seeds))

    print("\n" + "=" * 65)
    print("Scenario D — Sufficiency proof (R² convergence as n → ∞)")
    print("=" * 65)

    all_rows: list[dict] = []

    for n in n_sweep:
        print(f"\n  n = {n:5d}  ({n_seeds} seeds × 2 models) …", flush=True)
        df = run_benchmark(
            seeds=seeds,
            architectures=["mixed"],
            n=n, p=P, K=K,
            h2=H2_TRUE, p_causal=P_CAUSAL, p_shared=P_SHARED,
            sigma_h=SIGMA_H,
            ld_rho=LD_RHO, ld_block_size=5,
            h2_polygenic=0.0,
            lambda_g_grid=LAMBDA_G_GRID,
            lambda_s_grid=LAMBDA_S_GRID,
            lambda_r=LAMBDA_R,
            lambda_l1_grid=LAMBDA_L1_GRID,
            lambda_l2_grid=LAMBDA_L2_GRID,
            include_mrce=False,
            gamma=GAMMA,
            verbose=False,
        )
        df["n"] = n
        df["h2_true"] = H2_TRUE
        df["delta_pred"] = (df["mean_r2"] - H2_TRUE).abs()
        all_rows.append(df)

    raw_df = pd.concat(all_rows, ignore_index=True)
    save_comparison_table(raw_df, out_dir / "scenario_D_raw.tsv")

    # Convergence summary: mean Δ_pred per (n, model)
    conv_df = (
        raw_df.groupby(["n", "model"])
        .agg(
            mean_r2_mean=("mean_r2", "mean"),
            mean_r2_std=("mean_r2", "std"),
            delta_pred_mean=("delta_pred", "mean"),
            delta_pred_std=("delta_pred", "std"),
        )
        .reset_index()
        .round(4)
    )
    conv_df["h2_true"] = H2_TRUE
    save_comparison_table(conv_df, out_dir / "scenario_D_convergence.tsv")

    print("\n  Convergence table (Δ_pred = |mean_R² − h2_true|):")
    print(f"  {'n':>6}  {'Model':<22}  "
          f"{'mean_R² ± SD':>16}  {'Δ_pred ± SD':>16}")
    print("  " + "-" * 65)
    for _, row in conv_df.sort_values(["n", "model"]).iterrows():
        print(f"  {row['n']:6d}  {row['model']:<22}  "
              f"{row['mean_r2_mean']:.4f} ± {row['mean_r2_std']:.4f}  "
              f"{row['delta_pred_mean']:.4f} ± {row['delta_pred_std']:.4f}")


# ── Scenario C: structured sparse (no group advantage) ───────────────────────

def run_scenario_c(
    out_dir: Path,
    n_seeds: int,
) -> None:
    """
    Strong LD + isoform-specific effects + correlated noise.
    All three models (SG, Uni, MRCE) are on equal footing since p_shared=0
    removes the SG group-lasso advantage.
    """
    print("\n" + "=" * 65)
    print("Scenario C — Structured sparse (no shared-group advantage)")
    print("=" * 65)

    seeds = list(range(n_seeds))

    df = run_benchmark(
        seeds=seeds,
        architectures=["isoform_specific_sparse"],
        n=500, p=50, K=3,
        h2=0.10, p_causal=0.10, p_shared=0.0,
        sigma_h=0.20,
        ld_rho=0.85, ld_block_size=15,
        h2_polygenic=0.0,
        lambda_g_grid=LAMBDA_G_GRID,
        lambda_s_grid=LAMBDA_S_GRID,
        lambda_r=LAMBDA_R,
        lambda_l1_grid=LAMBDA_L1_GRID,
        lambda_l2_grid=LAMBDA_L2_GRID,
        lambda_omega_grid=LAMBDA_OMEGA_GRID,
        include_mrce=True,
        gamma=GAMMA,
        verbose=True,
    )

    save_comparison_table(df, out_dir / "scenario_C_raw.tsv")

    summary_df = aggregate_benchmark(df)
    save_comparison_table(summary_df, out_dir / "scenario_C_summary.tsv")

    print("\n  Scenario C summary:")
    print_benchmark_summary(df)


# ── Scenario E: sparse + polygenic background ─────────────────────────────────

def run_scenario_e(
    out_dir: Path,
    n_seeds: int,
) -> None:
    """
    Same as Scenario C but with h2_polygenic=0.05.

    B_sparse is used as the support-recovery reference (correct behaviour:
    models should still find the sparse signal even in the presence of dense
    polygenic background effects).  MRCE models Ω jointly so it should
    handle the extra residual covariance from the polygenic term.
    """
    print("\n" + "=" * 65)
    print("Scenario E — Sparse + polygenic background (MRCE territory)")
    print("=" * 65)

    seeds = list(range(n_seeds))

    df = run_benchmark(
        seeds=seeds,
        architectures=["isoform_specific_sparse"],
        n=500, p=50, K=3,
        h2=0.10, p_causal=0.10, p_shared=0.0,
        sigma_h=0.20,
        ld_rho=0.85, ld_block_size=15,
        h2_polygenic=0.05,   # polygenic background ON
        lambda_g_grid=LAMBDA_G_GRID,
        lambda_s_grid=LAMBDA_S_GRID,
        lambda_r=LAMBDA_R,
        lambda_l1_grid=LAMBDA_L1_GRID,
        lambda_l2_grid=LAMBDA_L2_GRID,
        lambda_omega_grid=LAMBDA_OMEGA_GRID,
        include_mrce=True,
        gamma=GAMMA,
        verbose=True,
    )

    save_comparison_table(df, out_dir / "scenario_E_raw.tsv")

    summary_df = aggregate_benchmark(df)
    save_comparison_table(summary_df, out_dir / "scenario_E_summary.tsv")

    print("\n  Scenario E summary:")
    print_benchmark_summary(df)


# ── Cross-scenario comparison ──────────────────────────────────────────────────

def _write_scenario_summary(
    out_dir: Path,
    scenario_c_summary: pd.DataFrame,
    scenario_e_summary: pd.DataFrame,
) -> None:
    """Write a side-by-side C vs E comparison to scenario_summary.txt."""
    path = out_dir / "scenario_summary.txt"
    lines: list[str] = []

    header = (
        "SMIP Scenario Benchmark Summary\n"
        "================================\n"
        "Scenario C: strong LD, isoform-specific, correlated noise, NO polygenic\n"
        "Scenario E: same as C + polygenic background (h2_poly=0.05)\n"
        "Support metrics use B_sparse as reference in Scenario E\n"
        "\n"
    )
    lines.append(header)

    for label, df in [("Scenario C", scenario_c_summary),
                      ("Scenario E", scenario_e_summary)]:
        lines.append(f"\n{label}\n" + "-" * 60)
        lines.append(
            df.to_string(index=False, float_format="{:.4f}".format)
        )
        lines.append("")

    path.write_text("\n".join(lines))
    print(f"Saved: {path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Scenario D / C / E benchmarks for the SMIP paper.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--out-dir",  default="results_dce",
                        help="Output directory for TSV/TXT files.")
    parser.add_argument("--n-seeds",  type=int, default=20,
                        help="Number of RNG seeds per scenario.")
    parser.add_argument("--scenarios", nargs="+", choices=["D", "C", "E"],
                        default=["D", "C", "E"],
                        help="Which scenarios to run (default: all three).")
    parser.add_argument("--n-sweep",  nargs="+", type=int,
                        default=[100, 200, 500, 1000, 2000],
                        help="Sample sizes for Scenario D sweep.")
    return parser.parse_args()


def main() -> None:
    args    = _parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nSMIP Scenario D/C/E benchmark")
    print(f"  Output dir : {out_dir.resolve()}")
    print(f"  Seeds      : {args.n_seeds}")
    print(f"  Scenarios  : {args.scenarios}")

    # Order: D → C → E (as directed; D proves sufficiency, C/E probe architecture)
    if "D" in args.scenarios:
        run_scenario_d(out_dir, n_seeds=args.n_seeds, n_sweep=args.n_sweep)

    c_summary = e_summary = None

    if "C" in args.scenarios:
        run_scenario_c(out_dir, n_seeds=args.n_seeds)
        raw = pd.read_csv(out_dir / "scenario_C_raw.tsv", sep="\t")
        c_summary = aggregate_benchmark(raw)

    if "E" in args.scenarios:
        run_scenario_e(out_dir, n_seeds=args.n_seeds)
        raw = pd.read_csv(out_dir / "scenario_E_raw.tsv", sep="\t")
        e_summary = aggregate_benchmark(raw)

    if c_summary is not None and e_summary is not None:
        _write_scenario_summary(out_dir, c_summary, e_summary)

    print("\nDone.")
    print(f"Results written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
