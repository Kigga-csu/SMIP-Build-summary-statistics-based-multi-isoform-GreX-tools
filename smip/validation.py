"""
smip.validation — Cross-model comparison and diagnostic utilities.

Primary entry point: compare_sg_vs_susie()
  Runs SMIPSparseGroup and SMIPSuSiE on the same (R, C, S) data and
  returns a tidy comparison DataFrame with per-SNP statistics.
"""

import warnings
import numpy as np
import pandas as pd


def compare_sg_vs_susie(
    R,
    C,
    S,
    n,
    snp_ids=None,
    feature_ids=None,
    # SMIPSparseGroup hyperparameters
    lambda_g=0.02,
    lambda_s=0.002,
    lambda_r=0.01,
    # SMIPSuSiE hyperparameters
    L=10,
    prior_variance=0.2,
    coverage=0.95,
    pip_threshold=0.1,
    sg_zero_threshold=1e-6,
    verbose=False,
):
    """
    Run SMIPSparseGroup (frequentist) and SMIPSuSiE (Bayesian) on the same
    summary-statistics inputs and compare their SNP-level selections.

    Parameters
    ----------
    R : np.ndarray (p, p)   — LD matrix
    C : np.ndarray (p, K)   — cross-product matrix
    S : np.ndarray (K, K)   — response covariance
    n : int                 — sample size
    snp_ids : list[str] or None
    feature_ids : list[str] or None
    lambda_g, lambda_s, lambda_r : SMIPSparseGroup penalties
    L : int                 — SuSiE max causal signals per isoform
    prior_variance : float  — SuSiE prior variance
    coverage : float        — SuSiE credible set coverage
    pip_threshold : float   — PIP cut-off for SuSiE SNP selection
    sg_zero_threshold : float — ‖B_j·‖ cut-off for SG SNP selection
    verbose : bool

    Returns
    -------
    results : dict with keys
      'comparison_df'  : pd.DataFrame — per-SNP comparison table
      'sg_model'       : fitted SMIPSparseGroup
      'susie_model'    : fitted SMIPSuSiE
      'sg_scores'      : dict from score_summary()
      'susie_scores'   : dict from score_summary()
      'summary'        : dict — overlap / agreement statistics
    """
    from smip.models.smip_sg import SMIPSparseGroup
    from smip.models.smip_susie import SMIPSuSiE

    p, K = C.shape

    if snp_ids is None:
        snp_ids = [f"snp_{i}" for i in range(p)]
    if feature_ids is None:
        feature_ids = [f"feat_{k}" for k in range(K)]

    # ── Fit SMIPSparseGroup ──────────────────────────────────────────────────
    if verbose:
        print(f"Fitting SMIPSparseGroup (p={p}, K={K})...")
    sg = SMIPSparseGroup(
        lambda_g=lambda_g, lambda_s=lambda_s, lambda_r=lambda_r, max_iter=5000
    )
    sg.fit(R, C, S=S)
    sg_scores = sg.score_summary(R, C, S)
    B_sg = sg.B_

    # Row norms of SG solution → selection criterion
    sg_row_norms = np.linalg.norm(B_sg, axis=1)
    sg_selected = sg_row_norms > sg_zero_threshold

    if verbose:
        print(f"  SG selected {sg_selected.sum()} / {p} SNPs  "
              f"(mean R²={sg_scores['mean_r2']:.4f})")

    # ── Fit SMIPSuSiE ────────────────────────────────────────────────────────
    if verbose:
        print(f"Fitting SMIPSuSiE (L={L}, n={n})...")
    susie = SMIPSuSiE(n=n, L=L, prior_variance=prior_variance,
                      coverage=coverage, verbose=verbose)
    susie.fit(R, C, S=S)
    susie_scores = susie.score_summary(R, C, S)
    pip_combined = susie.get_pip(combined=True)     # (p,)
    pip_per_iso = susie.get_pip(combined=False)      # (p, K)

    susie_selected = pip_combined >= pip_threshold

    if verbose:
        print(f"  SuSiE selected {susie_selected.sum()} / {p} SNPs "
              f"(PIP ≥ {pip_threshold})")
        cs_list = [cs for per_iso in susie.get_credible_sets()
                   for cs in per_iso.get("cs", [])]
        print(f"  Total credible sets across isoforms: {len(cs_list)}")

    # ── Build comparison DataFrame ───────────────────────────────────────────
    records = []
    for j, snp in enumerate(snp_ids):
        row = {
            "snp_id": snp,
            "sg_row_norm": float(sg_row_norms[j]),
            "sg_selected": bool(sg_selected[j]),
            "pip_combined": float(pip_combined[j]),
            "susie_selected": bool(susie_selected[j]),
            "agreement": bool(sg_selected[j] == susie_selected[j]),
            "both_selected": bool(sg_selected[j] and susie_selected[j]),
            "sg_only": bool(sg_selected[j] and not susie_selected[j]),
            "susie_only": bool(not sg_selected[j] and susie_selected[j]),
        }
        for k, feat in enumerate(feature_ids):
            row[f"sg_beta_{feat}"] = float(B_sg[j, k])
            row[f"pip_{feat}"] = float(pip_per_iso[j, k])
        records.append(row)

    comp_df = pd.DataFrame(records)

    # ── Summary statistics ───────────────────────────────────────────────────
    n_sg = int(sg_selected.sum())
    n_su = int(susie_selected.sum())
    n_both = int((sg_selected & susie_selected).sum())
    n_either = int((sg_selected | susie_selected).sum())
    jaccard = n_both / n_either if n_either > 0 else 0.0

    # PIP distribution within SG-selected vs non-selected
    pip_in_sg = pip_combined[sg_selected].mean() if n_sg > 0 else 0.0
    pip_out_sg = pip_combined[~sg_selected].mean() if (~sg_selected).sum() > 0 else 0.0

    summary = {
        "p": p,
        "K": K,
        "n_sg_selected": n_sg,
        "n_susie_selected": n_su,
        "n_both_selected": n_both,
        "n_either_selected": n_either,
        "jaccard_index": round(jaccard, 4),
        "mean_pip_in_sg_selected": round(float(pip_in_sg), 4),
        "mean_pip_outside_sg_selected": round(float(pip_out_sg), 4),
        "sg_mean_r2": round(sg_scores["mean_r2"], 4),
        "susie_mean_r2": round(susie_scores["mean_r2"], 4),
        "pip_threshold": pip_threshold,
        "sg_zero_threshold": sg_zero_threshold,
    }

    if verbose:
        _print_summary(summary, susie)

    return {
        "comparison_df": comp_df,
        "sg_model": sg,
        "susie_model": susie,
        "sg_scores": sg_scores,
        "susie_scores": susie_scores,
        "summary": summary,
    }


def _print_summary(summary, susie_model):
    """Pretty-print the comparison summary."""
    print("\n" + "=" * 60)
    print("SMIP Model Comparison: SparseGroup vs SuSiE")
    print("=" * 60)
    print(f"  Region:        {summary['p']} SNPs × {summary['K']} isoforms")
    print(f"  SG selected:   {summary['n_sg_selected']} SNPs")
    print(f"  SuSiE selected:{summary['n_susie_selected']} SNPs  "
          f"(PIP ≥ {summary['pip_threshold']})")
    print(f"  Both selected: {summary['n_both_selected']} SNPs")
    print(f"  Jaccard index: {summary['jaccard_index']:.4f}")
    print(f"  Mean PIP (SG-selected):     {summary['mean_pip_in_sg_selected']:.4f}")
    print(f"  Mean PIP (SG-not-selected): {summary['mean_pip_outside_sg_selected']:.4f}")
    print(f"  SG mean R²:    {summary['sg_mean_r2']:.4f}")
    print(f"  SuSiE mean R²: {summary['susie_mean_r2']:.4f}")

    # Credible sets summary
    all_cs = []
    for k, cs_info in enumerate(susie_model.get_credible_sets()):
        for cs in cs_info.get("cs", []):
            all_cs.append({
                "isoform_k": k,
                "size": len(cs["snp_indices"]),
                "min_abs_corr": cs.get("min_abs_corr", np.nan),
            })
    if all_cs:
        cs_df = pd.DataFrame(all_cs)
        print(f"\n  SuSiE credible sets ({len(cs_df)} total):")
        for _, row in cs_df.iterrows():
            print(f"    isoform {int(row['isoform_k'])}: "
                  f"{int(row['size'])} SNPs, "
                  f"min |r|={row['min_abs_corr']:.3f}")
    else:
        print("\n  SuSiE: no credible sets found.")
    print("=" * 60)


def credible_set_snp_ids(susie_model, snp_ids):
    """
    Return a dict mapping (isoform_k, cs_index) → list of SNP IDs
    for all credible sets in the fitted SMIPSuSiE model.
    """
    result = {}
    for k, cs_info in enumerate(susie_model.get_credible_sets()):
        for cs_idx, cs in enumerate(cs_info.get("cs", [])):
            key = (k, cs_idx)
            result[key] = [snp_ids[i] for i in cs["snp_indices"]]
    return result
