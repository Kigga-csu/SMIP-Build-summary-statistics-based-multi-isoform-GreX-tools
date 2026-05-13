"""
smip.cli — Command-line interface for the SMIP pipeline.

Entry point (pyproject.toml):  smip = "smip.cli:main"

Subcommands
-----------
  smip demo        Quick single-seed end-to-end demo
  smip simulate    Generate synthetic data to disk
  smip prepare     Align and build sufficient statistics from real QTL files
  smip fit         Fit SMIP models on prepared data
  smip benchmark   Rigorous multi-seed, EBIC-tuned model comparison
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ── helpers ────────────────────────────────────────────────────────────────────

def _float_list(s: str) -> list[float]:
    """Parse a comma-separated or space-separated float list from a single arg."""
    return [float(x) for x in s.replace(",", " ").split()]


def _make_output_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ── demo ───────────────────────────────────────────────────────────────────────

def cmd_demo(args: argparse.Namespace) -> None:
    """
    Run a self-contained end-to-end demonstration:
      1. Simulate a small gene (shared sparse architecture).
      2. Verify summary-likelihood mathematical equivalence.
      3. EBIC-tune both SparseGroup and Univariate.
      4. (Optionally) fit MRCE with default parameters.
      5. Print a model comparison table and save outputs.
    """
    from smip.simulation import simulate_gene_data
    from smip.selection import compare_models, select_lambda_ebic
    from smip.reporting import select_univariate_ebic
    from smip.models.smip_mrce import SMIPMRCE
    from smip.objectives import loss_fixed_omega
    import smip.plotting as plt_mod

    out = _make_output_dir(args.out_dir)
    n, p, K = args.n, args.p, args.K
    seed     = args.seed
    arch     = args.architecture

    print(f"\n{'='*60}")
    print(" SMIP Demo")
    print(f"{'='*60}")
    print(f"  n={n}  p={p}  K={K}  arch={arch}  seed={seed}")
    print(f"  output → {out}")

    # 1. Simulate ----------------------------------------------------------------
    data = simulate_gene_data(
        n=n, p=p, K=K, architecture=arch,
        h2=args.h2, p_causal=args.p_causal,
        p_shared=1.0, residual_corr=0.0, seed=seed,
    )
    R, C, S, B_true = data["R"], data["C"], data["S"], data["B_true"]
    true_causal_rows = int((np.linalg.norm(B_true, axis=1) > 1e-10).sum())
    print(f"\n  True causal SNP rows: {true_causal_rows} / {p}")

    # 2. Summary-likelihood equivalence test -------------------------------------
    X, Y = data["X"], data["Y"]
    rng  = np.random.default_rng(seed + 999)
    B_rnd = rng.standard_normal((p, K))
    indiv_loss = np.linalg.norm(Y - X @ B_rnd, "fro") ** 2 / (2 * n)
    summ_loss  = 0.5 * np.trace(B_rnd.T @ R @ B_rnd) - np.trace(B_rnd.T @ C)
    diff       = abs(indiv_loss - summ_loss - 0.5 * np.trace(S))
    equiv_pass = diff < 1e-10
    print(f"\n  Summary-likelihood equivalence: "
          f"{'PASS' if equiv_pass else 'FAIL'}  (residual={diff:.2e})")

    # 3. EBIC-tune SparseGroup ---------------------------------------------------
    print("\n  Fitting SparseGroup (EBIC grid search)...")
    sg_best, sg_params, sg_grid = select_lambda_ebic(
        R, C, S, n,
        lambda_g_grid=args.lambda_g_grid,
        lambda_s_grid=args.lambda_s_grid,
        lambda_r=args.lambda_r,
        gamma=0.5, verbose=args.verbose,
    )
    print(f"    Best params: {sg_params}  (EBIC={sg_grid['ebic'].min():.1f})")

    # 4. EBIC-tune Univariate ----------------------------------------------------
    print("\n  Fitting Univariate (EBIC grid search)...")
    uni_best, uni_params, uni_grid = select_univariate_ebic(
        R, C, S, n,
        lambda_l1_grid=args.lambda_l1_grid,
        lambda_l2_grid=args.lambda_l2_grid,
        gamma=0.5, verbose=args.verbose,
    )
    print(f"    Best params: {uni_params}  (EBIC={uni_grid['ebic'].min():.1f})")

    # 5. Optionally fit MRCE -----------------------------------------------------
    fitted_models: dict[str, object] = {
        "SparseGroup_EBIC": sg_best,
        "Univariate_EBIC":  uni_best,
    }
    if not args.skip_mrce:
        print("\n  Fitting MRCE (default params)...")
        try:
            mrce = SMIPMRCE(lambda_g=sg_params["lambda_g"],
                             lambda_s=sg_params["lambda_s"],
                             lambda_r=args.lambda_r,
                             lambda_omega=0.05)
            mrce.fit(R, C, S)
            fitted_models["MRCE"] = mrce
            print("    MRCE: done")
        except Exception as exc:
            print(f"    MRCE: skipped ({exc})")

    # 6. Model comparison table --------------------------------------------------
    from smip.selection import compare_models as _cmp
    cmp_df = _cmp(R, C, S, n, fitted_models)
    print("\n  Model comparison (sorted by EBIC):")
    print(cmp_df[["model", "ebic", "mean_r2", "mean_adj_r2", "n_nonzero"]].to_string(index=False))

    # 7. Per-model Frobenius error against ground truth --------------------------
    print("\n  Frobenius error ‖B̂ − B_true‖_F:")
    for name, model in fitted_models.items():
        err = np.linalg.norm(model.B_ - B_true, "fro")
        nz  = int((np.linalg.norm(model.B_, axis=1) > 1e-6).sum())
        print(f"    {name:<24}  {err:.4f}  ({nz} non-zero rows)")

    # 8. Save outputs ------------------------------------------------------------
    cmp_df.to_csv(out / "model_comparison.tsv", sep="\t", index=False)
    np.save(out / "B_true.npy", B_true)
    np.save(out / "R.npy", R)
    np.save(out / "C.npy", C)
    np.save(out / "S.npy", S)
    for name, model in fitted_models.items():
        np.save(out / f"B_{name}.npy", model.B_)

    # 9. Convergence plot --------------------------------------------------------
    diag = getattr(sg_best, "diagnostics_", {})
    trace = diag.get("objective_trace", None)
    if trace is None:
        # Re-extract from the raw FISTA trace stored in the optim module
        pass   # diagnostics_ doesn't store the full trace by default
    # Plot model comparison bar if we have enough models
    from smip.reporting import run_one_seed
    # Build a tiny 1-seed dataframe for a quick plot
    quick_records = []
    for name, model in fitted_models.items():
        from smip.selection import compute_r2
        from smip.reporting import _support_metrics
        _, mr2 = compute_r2(model.B_, R, S)
        sm = _support_metrics(model.B_, B_true)
        quick_records.append({
            "seed": seed, "architecture": arch, "model": name,
            "frobenius_error": float(np.linalg.norm(model.B_ - B_true, "fro")),
            "mean_r2": float(mr2), **sm,
        })
    quick_df = pd.DataFrame(quick_records)
    plt_mod.plot_frobenius_comparison(quick_df, out / "demo_frobenius.png")
    plt_mod.plot_support_recovery(quick_df, out / "demo_support.png")

    # 10. Equivalence report -----------------------------------------------------
    report = {
        "equivalence_residual": float(diff),
        "equivalence_pass": bool(equiv_pass),
        "n": n, "p": p, "K": K, "seed": seed, "architecture": arch,
        "sg_best_params": sg_params,
        "uni_best_params": uni_params,
    }
    with open(out / "equivalence_report.json", "w") as fh:
        json.dump(report, fh, indent=2)

    print(f"\n  All outputs saved to: {out}")
    print(f"{'='*60}\n")


# ── simulate ───────────────────────────────────────────────────────────────────

def cmd_simulate(args: argparse.Namespace) -> None:
    """Generate synthetic gene data and save sufficient statistics to disk."""
    from smip.simulation import simulate_gene_data

    out = _make_output_dir(args.out_dir)
    archs = args.architectures

    for arch in archs:
        for seed in range(args.n_seeds):
            tag = f"{arch}_seed{seed:03d}"
            gene_dir = out / tag
            gene_dir.mkdir(parents=True, exist_ok=True)

            data = simulate_gene_data(
                n=args.n, p=args.p, K=args.K,
                architecture=arch.replace("_", " "),
                h2=args.h2, p_causal=args.p_causal,
                p_shared=args.p_shared,
                residual_corr=args.residual_corr,
                seed=seed,
            )
            np.save(gene_dir / "R.npy",           data["R"])
            np.save(gene_dir / "C.npy",           data["C"])
            np.save(gene_dir / "S.npy",           data["S"])
            np.save(gene_dir / "B_true.npy",      data["B_true"])
            np.save(gene_dir / "X.npy",           data["X"])
            np.save(gene_dir / "Y.npy",           data["Y"])
            meta = {
                "n": args.n, "p": args.p, "K": args.K,
                "architecture": arch, "h2": args.h2,
                "p_causal": args.p_causal, "p_shared": args.p_shared,
                "residual_corr": args.residual_corr, "seed": seed,
            }
            with open(gene_dir / "metadata.json", "w") as fh:
                json.dump(meta, fh, indent=2)

            if args.verbose:
                print(f"  Saved: {gene_dir}")

    print(f"Simulated {len(archs) * args.n_seeds} datasets → {out}")


# ── prepare ────────────────────────────────────────────────────────────────────

def cmd_prepare(args: argparse.Namespace) -> None:
    """
    Align LD matrices and build C / S sufficient statistics from real QTL files.

    Writes one subdirectory per gene under --out-dir.
    """
    from smip.io import load_qtl_summary
    from smip.stats import build_C_from_summary
    from smip.ld import load_ld, align_ld_to_summary, shrink_ld, nearest_psd

    out = _make_output_dir(args.out_dir)

    # Load QTL summary
    print(f"Loading QTL summary: {args.qtl_summary}")
    summ = load_qtl_summary(args.qtl_summary, n=args.n)

    genes = summ["feature_id"].unique() if args.gene_list is None else \
            [g.strip() for g in open(args.gene_list)]

    qc_rows: list[dict] = []

    for gene in genes:
        gene_summ = summ[summ["feature_id"].str.startswith(gene)].copy()
        if gene_summ.empty:
            print(f"  [{gene}] no summary rows — skipping")
            continue

        # Build C
        C, snps, features, n_mat = build_C_from_summary(gene_summ, method=args.c_method)

        # Load LD
        ld_file = Path(args.ld_dir) / f"{gene}.npz"
        if not ld_file.exists():
            ld_file = Path(args.ld_dir) / f"{gene}.tsv"
        if not ld_file.exists():
            print(f"  [{gene}] LD not found — skipping")
            continue
        R_raw, ld_snps = load_ld(str(ld_file))

        try:
            R = align_ld_to_summary(R_raw, ld_snps, snps)
        except ValueError as exc:
            print(f"  [{gene}] LD align failed: {exc} — skipping")
            continue

        if args.ld_rho > 0:
            R = shrink_ld(R, args.ld_rho)
        R = nearest_psd(R)

        # Load covariance (optional)
        S = None
        if args.covariance_dir:
            cov_file = Path(args.covariance_dir) / f"{gene}_S.npy"
            if cov_file.exists():
                S = np.load(str(cov_file))

        # Save
        gene_dir = out / gene
        gene_dir.mkdir(parents=True, exist_ok=True)
        np.save(gene_dir / "C.npy", C)
        np.save(gene_dir / "R.npy", R)
        if S is not None:
            np.save(gene_dir / "S.npy", S)
        meta = {
            "gene": gene, "n_snps": len(snps),
            "n_features": len(features),
            "snps": snps, "features": features,
        }
        with open(gene_dir / "metadata.json", "w") as fh:
            json.dump(meta, fh, indent=2)

        qc_rows.append({
            "gene": gene, "n_snps": len(snps),
            "n_features": len(features), "ld_ok": True,
        })
        if args.verbose:
            print(f"  [{gene}]  p={len(snps)}  K={len(features)}")

    pd.DataFrame(qc_rows).to_csv(out / "qc_summary.tsv", sep="\t", index=False)
    print(f"\nPrepared {len(qc_rows)} genes → {out}")


# ── fit ────────────────────────────────────────────────────────────────────────

def cmd_fit(args: argparse.Namespace) -> None:
    """
    Fit SMIP models on pre-prepared data (output of `smip prepare`).
    """
    from smip.selection import select_lambda_ebic, compare_models
    from smip.reporting import select_univariate_ebic

    prepared = Path(args.prepared_dir)
    out      = _make_output_dir(args.out_dir)
    gene_dirs = sorted([d for d in prepared.iterdir() if d.is_dir()])

    all_rows: list[dict] = []

    for gene_dir in gene_dirs:
        gene = gene_dir.name
        R_path = gene_dir / "R.npy"
        C_path = gene_dir / "C.npy"
        if not R_path.exists() or not C_path.exists():
            continue

        R = np.load(str(R_path))
        C = np.load(str(C_path))
        S_path = gene_dir / "S.npy"
        S = np.load(str(S_path)) if S_path.exists() else np.eye(C.shape[1])

        meta_path = gene_dir / "metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        n = args.n or meta.get("n_samples", 500)

        if args.verbose:
            print(f"  Fitting {gene}  (p={R.shape[0]}, K={C.shape[1]})")

        models: dict[str, object] = {}

        if args.run_sg:
            sg_best, sg_params, _ = select_lambda_ebic(
                R, C, S, n,
                lambda_g_grid=args.lambda_g_grid,
                lambda_s_grid=args.lambda_s_grid,
                lambda_r=args.lambda_r,
            )
            models["SparseGroup_EBIC"] = sg_best

        if args.run_uni:
            uni_best, _, _ = select_univariate_ebic(
                R, C, S, n,
                lambda_l1_grid=args.lambda_l1_grid,
                lambda_l2_grid=args.lambda_l2_grid,
            )
            models["Univariate_EBIC"] = uni_best

        gene_out = out / gene
        gene_out.mkdir(parents=True, exist_ok=True)

        cmp_df = compare_models(R, C, S, n, models)
        cmp_df.to_csv(gene_out / "model_selection.tsv", sep="\t", index=False)

        # Save best-model weights
        best_name = cmp_df.iloc[0]["model"]
        best_model = models[best_name]
        np.save(gene_out / "B.npy", best_model.B_)

        # Save long-format weights TSV
        p, K = best_model.B_.shape
        snps     = meta.get("snps",     [f"snp_{i}" for i in range(p)])
        features = meta.get("features", [f"feat_{k}" for k in range(K)])
        rows = [
            {"snp_id": snps[i], "feature_id": features[k], "weight": best_model.B_[i, k]}
            for i in range(p) for k in range(K)
            if best_model.B_[i, k] != 0
        ]
        pd.DataFrame(rows).to_csv(gene_out / "weights.tsv", sep="\t", index=False)

        row_summary = cmp_df.iloc[0].to_dict()
        row_summary["gene"] = gene
        all_rows.append(row_summary)

    pd.DataFrame(all_rows).to_csv(out / "all_models.tsv", sep="\t", index=False)
    print(f"\nFitted {len(gene_dirs)} genes → {out}")


# ── benchmark ──────────────────────────────────────────────────────────────────

def cmd_benchmark(args: argparse.Namespace) -> None:
    """
    Rigorous multi-seed, multi-architecture, EBIC-tuned model comparison.

    Both SparseGroup and Univariate independently select their own
    hyperparameters via EBIC on each simulated dataset — no shared tuning.
    """
    from smip.reporting import run_benchmark, save_comparison_table, print_benchmark_summary
    import smip.plotting as plt_mod

    out    = _make_output_dir(args.out_dir)
    seeds  = list(range(args.n_seeds))
    archs  = args.architectures

    print(f"\n{'='*60}")
    print(" SMIP Rigorous Benchmark")
    print(f"{'='*60}")
    print(f"  Seeds:          {args.n_seeds} (0 … {args.n_seeds - 1})")
    print(f"  Architectures:  {archs}")
    print(f"  Simulation:     n={args.n}  p={args.p}  K={args.K}  h2={args.h2}")
    print(f"  λ_g grid:       {args.lambda_g_grid}")
    print(f"  λ_l1 grid:      {args.lambda_l1_grid}")
    print(f"  EBIC γ:         {args.gamma}")
    print(f"  Output:         {out}")
    print(f"{'='*60}\n")

    df = run_benchmark(
        seeds=seeds,
        architectures=archs,
        n=args.n, p=args.p, K=args.K,
        h2=args.h2, p_causal=args.p_causal,
        p_shared=args.p_shared,
        residual_corr=args.residual_corr,
        lambda_g_grid=args.lambda_g_grid,
        lambda_s_grid=args.lambda_s_grid,
        lambda_r=args.lambda_r,
        lambda_l1_grid=args.lambda_l1_grid,
        lambda_l2_grid=args.lambda_l2_grid,
        gamma=args.gamma,
        verbose=True,
    )

    # Save raw per-seed results
    save_comparison_table(df, out / "benchmark_results.tsv")

    # Save aggregated summary
    from smip.reporting import aggregate_benchmark
    agg = aggregate_benchmark(df)
    save_comparison_table(agg, out / "benchmark_summary.tsv")

    # Print to console
    print_benchmark_summary(df)

    # Plots
    plots_dir = out / "plots"
    plt_mod.plot_benchmark_suite(df, plots_dir)

    # Write plain-text summary for bash script consumption
    with open(out / "summary.txt", "w") as fh:
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            print_benchmark_summary(df)
        fh.write(buf.getvalue())

    print(f"\nAll results saved to: {out}")


# ── argument parser ────────────────────────────────────────────────────────────

def _add_sim_args(p: argparse.ArgumentParser) -> None:
    """Add shared simulation dimension arguments."""
    g = p.add_argument_group("simulation")
    g.add_argument("--n",           type=int,   default=500)
    g.add_argument("--p",           type=int,   default=50)
    g.add_argument("--K",           type=int,   default=3)
    g.add_argument("--h2",          type=float, default=0.1)
    g.add_argument("--p-causal",    type=float, default=0.1, dest="p_causal")
    g.add_argument("--p-shared",    type=float, default=1.0, dest="p_shared")
    g.add_argument("--residual-corr", type=float, default=0.0, dest="residual_corr")


def _add_grid_args(p: argparse.ArgumentParser) -> None:
    """Add shared hyperparameter grid arguments."""
    g = p.add_argument_group("hyperparameter grids")
    g.add_argument("--lambda-g-grid",  type=float, nargs="+",
                   default=[0.001, 0.005, 0.01, 0.05, 0.1, 0.2],
                   dest="lambda_g_grid")
    g.add_argument("--lambda-s-grid",  type=float, nargs="+",
                   default=[0.0, 0.001, 0.005],
                   dest="lambda_s_grid")
    g.add_argument("--lambda-r",       type=float, default=0.01,
                   dest="lambda_r")
    g.add_argument("--lambda-l1-grid", type=float, nargs="+",
                   default=[0.0, 0.001, 0.005, 0.01, 0.05, 0.1],
                   dest="lambda_l1_grid")
    g.add_argument("--lambda-l2-grid", type=float, nargs="+",
                   default=[0.0, 0.001, 0.01],
                   dest="lambda_l2_grid")
    g.add_argument("--gamma",          type=float, default=0.5,
                   help="EBIC complexity weight γ ∈ [0,1]")


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="smip",
        description="SMIP — Summary-level Multivariate Isoform Prediction",
    )
    root.add_argument("--version", action="version", version="smip 0.1.0")
    sub = root.add_subparsers(dest="command", metavar="<command>")

    # ── demo ──────────────────────────────────────────────────────────────────
    p_demo = sub.add_parser("demo", help="Quick single-seed end-to-end demo")
    p_demo.add_argument("--out-dir",     default="demo_results", dest="out_dir")
    p_demo.add_argument("--seed",        type=int, default=42)
    p_demo.add_argument("--architecture",default="shared sparse")
    p_demo.add_argument("--skip-mrce",   action="store_true", dest="skip_mrce")
    p_demo.add_argument("--verbose",     action="store_true")
    _add_sim_args(p_demo)
    _add_grid_args(p_demo)
    p_demo.set_defaults(func=cmd_demo)

    # ── simulate ───────────────────────────────────────────────────────────────
    p_sim = sub.add_parser("simulate", help="Generate synthetic data to disk")
    p_sim.add_argument("--out-dir",       default="sim_data", dest="out_dir")
    p_sim.add_argument("--architectures", nargs="+",
                       default=["shared sparse", "isoform-specific sparse"])
    p_sim.add_argument("--n-seeds",  type=int, default=5, dest="n_seeds")
    p_sim.add_argument("--verbose",  action="store_true")
    _add_sim_args(p_sim)
    p_sim.set_defaults(func=cmd_simulate)

    # ── prepare ────────────────────────────────────────────────────────────────
    p_prep = sub.add_parser("prepare", help="Build sufficient statistics from real QTL files")
    p_prep.add_argument("--qtl-summary",    required=True, dest="qtl_summary")
    p_prep.add_argument("--ld-dir",         required=True, dest="ld_dir")
    p_prep.add_argument("--covariance-dir", default=None,  dest="covariance_dir")
    p_prep.add_argument("--gene-list",      default=None,  dest="gene_list")
    p_prep.add_argument("--out-dir",        default="prepared", dest="out_dir")
    p_prep.add_argument("--c-method",       default="z_exact",  dest="c_method",
                        choices=["z_exact", "z_sqrt_n", "beta_standardized",
                                 "beta_unstandardized"])
    p_prep.add_argument("--ld-rho",         type=float, default=0.0, dest="ld_rho")
    p_prep.add_argument("--n",              type=int,   default=None)
    p_prep.add_argument("--verbose",        action="store_true")
    p_prep.set_defaults(func=cmd_prepare)

    # ── fit ────────────────────────────────────────────────────────────────────
    p_fit = sub.add_parser("fit", help="Fit SMIP models on prepared data")
    p_fit.add_argument("--prepared-dir", required=True, dest="prepared_dir")
    p_fit.add_argument("--out-dir",      default="results", dest="out_dir")
    p_fit.add_argument("--n",            type=int,   default=None,
                       help="Sample size (required for EBIC)")
    p_fit.add_argument("--run-sg",       action="store_true", default=True,  dest="run_sg")
    p_fit.add_argument("--run-uni",      action="store_true", default=True,  dest="run_uni")
    p_fit.add_argument("--verbose",      action="store_true")
    _add_grid_args(p_fit)
    p_fit.set_defaults(func=cmd_fit)

    # ── benchmark ─────────────────────────────────────────────────────────────
    p_bm = sub.add_parser(
        "benchmark",
        help="Rigorous multi-seed EBIC-tuned model comparison",
    )
    p_bm.add_argument("--out-dir",        default="benchmark_results", dest="out_dir")
    p_bm.add_argument("--n-seeds",        type=int, default=20, dest="n_seeds")
    p_bm.add_argument("--architectures",  nargs="+",
                      default=["shared_sparse", "isoform_specific_sparse"])
    p_bm.add_argument("--verbose",        action="store_true")
    _add_sim_args(p_bm)
    _add_grid_args(p_bm)
    p_bm.set_defaults(func=cmd_benchmark)

    return root


def main() -> None:
    parser  = build_parser()
    args    = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
