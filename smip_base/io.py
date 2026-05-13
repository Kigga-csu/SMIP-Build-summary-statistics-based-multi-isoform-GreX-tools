"""
smip.io — I/O utilities for loading Mayo-format QTL summary statistics
and aligning them with LD matrices.

Mayo QTL file columns (TSV):  SNP, gene, beta, t-stat, p-value, FDR
Task 1 = gene-level (ENSG IDs), Tasks 2/3 = transcript-level (ENST IDs).
"""

import os
import numpy as np
import pandas as pd

# ── Column name maps ─────────────────────────────────────────────────────────

# Canonical internal names → accepted column variants in raw files
_COLUMN_ALIASES = {
    "snp_id":     ("SNP", "snp", "snp_id", "variant_id", "rsid"),
    "feature_id": ("gene", "Gene", "feature_id", "transcript", "phenotype_id"),
    "beta":       ("beta", "Beta", "BETA", "effect"),
    "t_stat":     ("t-stat", "t_stat", "tstat", "t.stat", "T-STAT"),
    "pvalue":     ("p-value", "pvalue", "p_value", "P", "pval"),
    "fdr":        ("FDR", "fdr", "qvalue", "q_value"),
    "z":          ("z", "Z", "zscore", "z_score"),
    "n":          ("n", "N", "sample_size"),
    "maf":        ("maf", "MAF", "eaf"),
}


def _normalize_columns(df):
    """Rename raw column names to canonical internal names."""
    rename = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        for col in df.columns:
            if col in aliases and canonical not in df.columns:
                rename[col] = canonical
                break
    return df.rename(columns=rename)


def load_qtl_summary(file_path, n=None, sep="\t", chunksize=None):
    """
    Load a Mayo-format QTL summary statistics file.

    Parameters
    ----------
    file_path : str  — path to TSV/CSV file
    n : int or None  — global sample size (added as a column if not present)
    sep : str        — field separator (default: tab)
    chunksize : int or None — if set, read in chunks (for very large files)

    Returns
    -------
    pd.DataFrame with canonical columns: snp_id, feature_id, beta, t_stat,
    pvalue, fdr, and optionally n.
    """
    read_kwargs = dict(sep=sep, low_memory=False)
    if chunksize is not None:
        chunks = pd.read_csv(file_path, chunksize=chunksize, **read_kwargs)
        df = pd.concat(
            (_normalize_columns(chunk) for chunk in chunks),
            ignore_index=True
        )
    else:
        df = _normalize_columns(pd.read_csv(file_path, **read_kwargs))

    if "snp_id" not in df.columns:
        raise ValueError(
            f"Cannot find SNP column in {file_path}. "
            f"Expected one of {_COLUMN_ALIASES['snp_id']}. Got: {list(df.columns)}"
        )
    if "feature_id" not in df.columns:
        raise ValueError(
            f"Cannot find feature column in {file_path}. "
            f"Expected one of {_COLUMN_ALIASES['feature_id']}. Got: {list(df.columns)}"
        )

    if n is not None and "n" not in df.columns:
        df["n"] = n

    return df


def load_qtl_multi_task(file_paths, n=None, sep="\t"):
    """
    Load and concatenate QTL summary files from multiple tasks/conditions.
    Adds a 'task' column equal to the basename of each file.

    Parameters
    ----------
    file_paths : list[str]  — list of QTL file paths
    n : int or None         — global sample size
    sep : str

    Returns
    -------
    pd.DataFrame — long-format concatenation with an added 'task' column
    """
    frames = []
    for fp in file_paths:
        df = load_qtl_summary(fp, n=n, sep=sep)
        df["task"] = os.path.basename(fp)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def filter_by_gene(df, gene_id):
    """Return rows for a single gene/transcript set."""
    return df[df["feature_id"].str.startswith(gene_id)].copy()


def filter_by_fdr(df, fdr_threshold=0.05):
    """Return rows passing an FDR threshold."""
    if "fdr" not in df.columns:
        raise ValueError("DataFrame has no 'fdr' column.")
    return df[df["fdr"] <= fdr_threshold].copy()


def filter_by_pvalue(df, p_threshold=1e-5):
    """Return rows passing a p-value threshold."""
    if "pvalue" not in df.columns:
        raise ValueError("DataFrame has no 'pvalue' column.")
    return df[df["pvalue"] <= p_threshold].copy()


def get_unique_snps(df):
    """Sorted list of unique SNP IDs in the summary frame."""
    return sorted(df["snp_id"].unique().tolist())


def get_unique_features(df):
    """Sorted list of unique feature IDs (genes/transcripts)."""
    return sorted(df["feature_id"].unique().tolist())


def align_snps(df, reference_snps, fill_value=np.nan):
    """
    Restrict and reorder a summary DataFrame to match a reference SNP list.
    Missing SNPs are filled with fill_value in numeric columns.

    Parameters
    ----------
    df : pd.DataFrame  — long-format summary
    reference_snps : list[str]  — ordered SNP list (e.g. from LD matrix)
    fill_value : float  — value to use for SNPs with no summary entry

    Returns
    -------
    pd.DataFrame — one row per (snp_id, feature_id) pair, aligned to reference_snps
    """
    present = set(df["snp_id"])
    missing = [s for s in reference_snps if s not in present]

    aligned = df[df["snp_id"].isin(reference_snps)].copy()

    if missing:
        # Create placeholder rows for missing SNPs
        features = df["feature_id"].unique()
        rows = []
        for snp in missing:
            for feat in features:
                rows.append({"snp_id": snp, "feature_id": feat})
        placeholder = pd.DataFrame(rows)
        for col in aligned.columns:
            if col not in ("snp_id", "feature_id"):
                placeholder[col] = fill_value
        aligned = pd.concat([aligned, placeholder], ignore_index=True)

    # Enforce reference order
    snp_order = {s: i for i, s in enumerate(reference_snps)}
    aligned["_order"] = aligned["snp_id"].map(snp_order)
    aligned = aligned.sort_values(["_order", "feature_id"]).drop(columns="_order")
    return aligned.reset_index(drop=True)


def save_weights(B, snp_ids, feature_ids, file_path, fmt="npz"):
    """
    Save estimated weight matrix B (p × K) with metadata.

    fmt='npz'  — compressed numpy archive (recommended)
    fmt='tsv'  — long-format TSV (snp_id, feature_id, weight)
    """
    if fmt == "npz":
        np.savez_compressed(
            file_path,
            B=B,
            snp_ids=np.array(snp_ids, dtype=str),
            feature_ids=np.array(feature_ids, dtype=str),
        )
    elif fmt == "tsv":
        rows = []
        for i, snp in enumerate(snp_ids):
            for k, feat in enumerate(feature_ids):
                rows.append({"snp_id": snp, "feature_id": feat, "weight": B[i, k]})
        pd.DataFrame(rows).to_csv(file_path, sep="\t", index=False)
    else:
        raise ValueError(f"Unknown format '{fmt}'. Use 'npz' or 'tsv'.")


def load_weights(file_path):
    """
    Load weight matrix saved by save_weights.
    Returns (B, snp_ids, feature_ids).
    """
    if file_path.endswith(".npz"):
        data = np.load(file_path, allow_pickle=False)
        return (
            data["B"],
            list(data["snp_ids"]),
            list(data["feature_ids"]),
        )
    elif file_path.endswith(".tsv") or file_path.endswith(".txt"):
        df = pd.read_csv(file_path, sep="\t")
        pivot = df.pivot(index="snp_id", columns="feature_id", values="weight")
        return pivot.values, list(pivot.index), list(pivot.columns)
    else:
        raise ValueError("Expected .npz or .tsv file.")
