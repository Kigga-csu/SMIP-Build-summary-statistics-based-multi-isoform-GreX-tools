#!/usr/bin/env python3
"""
check_ld_boundaries.py

Validates the cross_block_zero=True architecture decision by empirically
measuring within-block vs between-block r² for 4–5 adjacent LDetect blocks
on Chromosome 1 of the Mayo dataset.

Pipeline
--------
1. Select 4–5 adjacent moderate-sized blocks on chr1 (avoid centromere).
2. Extract SNP dosages from the genotype file; cache as .npz.
   Subsequent runs load the cache instead of re-parsing the text file.
3. Impute NAs → standardize rows → compute pairwise r² matrix.
4. Plot r² heatmap with per-block boundary overlays (PNG + PDF).
5. Print within-block and between-block r² statistics; emit verdict.

Usage
-----
    python check_ld_boundaries.py          # first run: parses & caches (~10 s)
    python check_ld_boundaries.py          # second run: loads cache  (< 1 s)

Outputs
-------
    cache/chr1_ld_window.npz   high-performance cache of the sub-matrix
    ld_block_heatmap.png       r² heatmap, 180 dpi
    ld_block_heatmap.pdf       same, vector format
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                    # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("/Users/wangshixian/Documents/project/SMIP/data/mayo")
GENO_FILE  = DATA_DIR / "07_final_snp_matrixeqtl_data.txt"
POS_FILE   = DATA_DIR / "11_snp_positions_final_data.txt"
BED_FILE   = DATA_DIR / "lddetect_1KG_EUR_hg38.bed"

CACHE_DIR  = Path(__file__).parent / "cache"
CACHE_FILE = CACHE_DIR / "chr1_ld_window.npz"
OUT_PNG    = Path(__file__).parent / "ld_block_heatmap.png"
OUT_PDF    = Path(__file__).parent / "ld_block_heatmap.pdf"

# ──────────────────────────────────────────────────────────────────────────────
# Tunable parameters
# ──────────────────────────────────────────────────────────────────────────────
TARGET_CHROM        = "1"         # string  — matches positions file (no 'chr' prefix)
TARGET_CHROM_INT    = 1           # integer — matches BED file
N_BLOCKS            = 5           # number of adjacent blocks to select
MIN_SNPS_PER_BLOCK  = 200         # blocks with fewer SNPs are skipped
MAX_SNPS_PER_BLOCK  = 700         # blocks with more SNPs are skipped (keep manageable)
CENTROMERE_START    = 120_000_000 # chr1 hg38 centromere approx. start (bp)
CENTROMERE_END      = 145_000_000 # chr1 hg38 centromere approx. end   (bp)
GENO_CHUNK          = 50_000      # rows per chunk when scanning genotype file
MAX_DISPLAY_SNPS    = 900         # heatmap pixel cap (subsample if total > this)
                                  # statistics always use ALL SNPs

# Block outline colours (one per block)
BLOCK_COLOURS = ["#e63946", "#2a9d8f", "#e9c46a", "#6a4c93", "#f4a261"]


# ──────────────────────────────────────────────────────────────────────────────
# Step 1 — Block selection
# ──────────────────────────────────────────────────────────────────────────────
def select_ld_blocks() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Find N_BLOCKS consecutive LDetect blocks on TARGET_CHROM that
    (a) each contain MIN_SNPS_PER_BLOCK..MAX_SNPS_PER_BLOCK SNPs,
    (b) do not overlap the centromere.

    Returns
    -------
    selected   : DataFrame  columns [start, end, n_snps], 0-indexed
    snp_ids    : (p,)  str array of SNP IDs, sorted by position
    snp_pos    : (p,)  int array of bp positions
    """
    print("=" * 60)
    print("Step 1 — Selecting LD blocks")
    print("=" * 60)

    # ── Load BED file ─────────────────────────────────────────────────────────
    bed = pd.read_csv(
        BED_FILE, sep="\t", header=0, names=["chrom", "start", "end"],
    )
    bed["chrom"] = bed["chrom"].astype(int)
    chr_bed = (
        bed[bed["chrom"] == TARGET_CHROM_INT]
        .sort_values("start")
        .reset_index(drop=True)
    )
    print(f"  Chr{TARGET_CHROM} blocks in BED : {len(chr_bed)}")

    # ── Load SNP positions for this chromosome only ───────────────────────────
    print("  Loading SNP positions (chr1 only) …")
    pos = pd.read_csv(
        POS_FILE, sep="\t", dtype={"snpid": str, "chr": str, "pos": int}
    )
    chr_pos = (
        pos[pos["chr"] == TARGET_CHROM]
        .sort_values("pos")
        .reset_index(drop=True)
    )
    print(f"  SNPs on chr{TARGET_CHROM}        : {len(chr_pos):,}")

    # ── Count SNPs per block via binary search (O(B log N)) ──────────────────
    pos_arr = chr_pos["pos"].values
    n_snps  = np.array([
        int(np.searchsorted(pos_arr, row.end,   side="right") -
            np.searchsorted(pos_arr, row.start, side="left"))
        for row in chr_bed.itertuples()
    ])
    chr_bed = chr_bed.copy()
    chr_bed["n_snps"] = n_snps

    # ── Validity mask: right size, not centromere ─────────────────────────────
    centromere_overlap = (
        (chr_bed["start"] < CENTROMERE_END) &
        (chr_bed["end"]   > CENTROMERE_START)
    )
    valid = (
        (chr_bed["n_snps"] >= MIN_SNPS_PER_BLOCK) &
        (chr_bed["n_snps"] <= MAX_SNPS_PER_BLOCK) &
        ~centromere_overlap
    ).values

    # ── Sliding window of N_BLOCKS consecutive valid blocks ──────────────────
    chosen_start = None
    for i in range(len(chr_bed) - N_BLOCKS + 1):
        if valid[i : i + N_BLOCKS].all():
            chosen_start = i
            break

    if chosen_start is None:
        raise RuntimeError(
            f"Cannot find {N_BLOCKS} consecutive valid blocks on chr{TARGET_CHROM}. "
            f"Adjust MIN_SNPS_PER_BLOCK ({MIN_SNPS_PER_BLOCK}) / "
            f"MAX_SNPS_PER_BLOCK ({MAX_SNPS_PER_BLOCK})."
        )

    selected = (
        chr_bed.iloc[chosen_start : chosen_start + N_BLOCKS]
        .copy()
        .reset_index(drop=True)           # 0-based index → block_id
    )

    # ── Collect window SNPs ───────────────────────────────────────────────────
    win_start = int(selected["start"].iloc[0])
    win_end   = int(selected["end"].iloc[-1])
    in_win    = (chr_pos["pos"] >= win_start) & (chr_pos["pos"] < win_end)
    win_snps  = chr_pos[in_win].copy().reset_index(drop=True)

    print(f"\n  Selected window: {win_start/1e6:.3f} – {win_end/1e6:.3f} Mb  "
          f"({len(win_snps)} SNPs)")
    print(f"\n  {'Blk':>4}  {'Start (Mb)':>12}  {'End (Mb)':>10}  {'SNPs':>6}")
    print(f"  {'─'*4}  {'─'*12}  {'─'*10}  {'─'*6}")
    for i, row in selected.iterrows():
        print(f"  {i+1:>4}  {row['start']/1e6:>12.3f}  {row['end']/1e6:>10.3f}  "
              f"{int(row['n_snps']):>6}")

    return selected, win_snps["snpid"].values, win_snps["pos"].values


# ──────────────────────────────────────────────────────────────────────────────
# Step 2a — Extract & cache
# ──────────────────────────────────────────────────────────────────────────────
def extract_and_cache(
    selected_blocks : pd.DataFrame,
    snp_ids_window  : np.ndarray,    # (p,) str
    snp_pos_window  : np.ndarray,    # (p,) int
) -> dict:
    """
    Scan the genotype file for target SNPs in chunks (memory-efficient),
    build the dosage sub-matrix, assign block IDs, and save to .npz.

    The .npz contains:
        X                : float32 (p_snps, n_samples) — raw dosage
        snp_ids          : str     (p_snps,)
        snp_pos          : int64   (p_snps,)
        block_ids        : int32   (p_snps,)  — 0-based block index
        block_boundaries : int64   (n_blocks, 2) — [start_bp, end_bp)
    """
    print("\n" + "=" * 60)
    print("Step 2 — Extracting & caching dosage sub-matrix")
    print("=" * 60)
    CACHE_DIR.mkdir(exist_ok=True)

    target_set = set(snp_ids_window.tolist())
    total_need = len(target_set)
    print(f"  Target SNPs        : {total_need:,}")
    print(f"  Scanning {GENO_FILE.name} …")

    # ── Chunked scan ──────────────────────────────────────────────────────────
    t0        = time.time()
    row_list: list[pd.DataFrame] = []
    found     = 0
    n_chunks  = 0

    for chunk in pd.read_csv(
        GENO_FILE, sep="\t", index_col=0, chunksize=GENO_CHUNK
    ):
        hits = chunk.index.intersection(target_set)
        if len(hits):
            row_list.append(chunk.loc[hits])
            found += len(hits)
        n_chunks += 1
        if n_chunks % 4 == 0:
            sys.stdout.write(
                f"\r    chunks={n_chunks:4d}  found={found}/{total_need}"
                f"  ({100*found/total_need:.0f}%)"
            )
            sys.stdout.flush()

    sys.stdout.write("\n")
    print(f"  Done  {time.time()-t0:.1f}s  |  "
          f"{n_chunks} chunks  |  {found}/{total_need} SNPs matched")

    if not row_list:
        raise RuntimeError("No target SNPs found in genotype file.")

    geno_df = pd.concat(row_list)

    # ── Align to position-sorted order ───────────────────────────────────────
    found_set   = set(geno_df.index)
    keep        = np.array([s in found_set for s in snp_ids_window])
    snp_ids_aln = snp_ids_window[keep]
    snp_pos_aln = snp_pos_window[keep]
    X           = geno_df.loc[snp_ids_aln].values.astype(np.float32)
    # shape: (p_snps, n_samples)

    # ── Assign 0-based block IDs ──────────────────────────────────────────────
    block_ids = np.full(len(snp_ids_aln), -1, dtype=np.int32)
    for bid, row in selected_blocks.iterrows():     # bid is already 0-based
        in_b = (
            (snp_pos_aln >= int(row["start"])) &
            (snp_pos_aln <  int(row["end"]))
        )
        block_ids[in_b] = int(bid)

    # Drop any SNPs that fell between block boundaries (shouldn't happen)
    valid       = block_ids >= 0
    X           = X[valid]
    snp_ids_aln = snp_ids_aln[valid]
    snp_pos_aln = snp_pos_aln[valid]
    block_ids   = block_ids[valid]

    block_boundaries = selected_blocks[["start", "end"]].values.astype(np.int64)

    per_block = {int(b): int((block_ids == b).sum()) for b in range(len(selected_blocks))}
    print(f"  Final matrix       : {X.shape[0]} SNPs × {X.shape[1]} samples")
    print(f"  SNPs per block     : {per_block}")
    print(f"  Unmatched SNPs     : {int((~keep).sum())}")

    # ── Save compressed .npz ─────────────────────────────────────────────────
    np.savez_compressed(
        CACHE_FILE,
        X                = X,
        snp_ids          = snp_ids_aln,
        snp_pos          = snp_pos_aln,
        block_ids        = block_ids,
        block_boundaries = block_boundaries,
    )
    print(f"  Cache saved → {CACHE_FILE}  "
          f"({CACHE_FILE.stat().st_size / 1024:.0f} KB)")

    return dict(
        X                = X,
        snp_ids          = snp_ids_aln,
        snp_pos          = snp_pos_aln,
        block_ids        = block_ids,
        block_boundaries = block_boundaries,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Step 2b — Load from cache
# ──────────────────────────────────────────────────────────────────────────────
def load_cache() -> dict:
    print("\n" + "=" * 60)
    print(f"Step 2 (cached) — Loading {CACHE_FILE.name}")
    print("=" * 60)
    raw = np.load(CACHE_FILE, allow_pickle=True)
    d   = {k: raw[k] for k in raw.files}
    print(f"  Matrix  : {d['X'].shape[0]} SNPs × {d['X'].shape[1]} samples")
    print(f"  Blocks  : {d['block_boundaries'].shape[0]}")
    print(f"  Window  : {d['snp_pos'].min()/1e6:.3f} – "
          f"{d['snp_pos'].max()/1e6:.3f} Mb  (chr1)")
    per_block = {
        int(b): int((d['block_ids'] == b).sum())
        for b in range(d['block_boundaries'].shape[0])
    }
    print(f"  SNPs/blk: {per_block}")
    return d


# ──────────────────────────────────────────────────────────────────────────────
# Step 3 — Compute r² matrix
# ──────────────────────────────────────────────────────────────────────────────
def compute_r2(X: np.ndarray) -> np.ndarray:
    """
    X : float32/64, shape (p_snps, n_samples).  Rows = SNPs, cols = samples.

    1. Impute NA with per-SNP mean (row-wise).
    2. Standardise rows: subtract mean, divide by std.
       Monomorphic rows (std=0) → zero vector.
    3. Return r² = (X_std @ X_std.T / n)²  shape (p, p), float64.
    """
    print("\n" + "=" * 60)
    print("Step 3 — Impute → standardise → compute r²")
    print("=" * 60)

    X = X.astype(np.float64)
    p, n = X.shape

    # Impute NAs
    nan_r, nan_c = np.where(np.isnan(X))
    if len(nan_r):
        row_means = np.nanmean(X, axis=1)
        X[nan_r, nan_c] = row_means[nan_r]
        print(f"  Imputed {len(nan_r)} NA entries (per-SNP mean)")

    # Standardise rows
    row_mean = X.mean(axis=1, keepdims=True)
    row_std  = X.std( axis=1, keepdims=True)
    mono     = row_std.ravel() == 0
    if mono.sum():
        print(f"  Monomorphic SNPs zeroed: {mono.sum()}")
    row_std[mono] = 1.0
    X = (X - row_mean) / row_std
    X[mono] = 0.0

    # Correlation matrix → r²
    R  = (X @ X.T) / n
    R2 = R ** 2
    np.fill_diagonal(R2, 1.0)   # r² of a SNP with itself = 1

    # Quick summary
    triu_idx   = np.triu_indices(p, k=1)
    r2_offdiag = R2[triu_idx]
    print(f"  r² matrix          : {p} × {p}")
    print(f"  Off-diagonal r²    : "
          f"mean={r2_offdiag.mean():.4f}  "
          f"median={np.median(r2_offdiag):.4f}  "
          f"max={r2_offdiag.max():.4f}")
    return R2


# ──────────────────────────────────────────────────────────────────────────────
# Step 3b — Display subsampling (heatmap only, statistics unaffected)
# ──────────────────────────────────────────────────────────────────────────────
def subsample_for_display(
    R2        : np.ndarray,
    block_ids : np.ndarray,
    snp_pos   : np.ndarray,
    max_snps  : int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    If the matrix has more than max_snps rows/cols, subsample evenly
    within each block so each block keeps its proportional share of pixels.

    Returns (R2_sub, block_ids_sub, snp_pos_sub).
    Statistics callers should always use the ORIGINAL full arrays.
    """
    p = R2.shape[0]
    if p <= max_snps:
        return R2, block_ids, snp_pos

    n_blocks   = int(block_ids.max()) + 1
    keep_idx: list[np.ndarray] = []

    for bid in range(n_blocks):
        blk_idx = np.where(block_ids == bid)[0]
        # Allocate pixels proportionally to block size
        alloc   = max(1, round(len(blk_idx) * max_snps / p))
        step    = max(1, len(blk_idx) // alloc)
        keep_idx.append(blk_idx[::step][:alloc])

    idx       = np.concatenate(keep_idx)
    idx       = np.sort(idx)
    print(f"  Heatmap downsampled {p} → {len(idx)} SNPs "
          f"(statistics use all {p})")
    return R2[np.ix_(idx, idx)], block_ids[idx], snp_pos[idx]


# ──────────────────────────────────────────────────────────────────────────────
# Step 4 — Heatmap
# ──────────────────────────────────────────────────────────────────────────────
def plot_heatmap(
    R2               : np.ndarray,   # (p_disp, p_disp) float64  — may be subsampled
    block_ids        : np.ndarray,   # (p_disp,)   int32
    snp_pos          : np.ndarray,   # (p_disp,)   int64
    block_boundaries : np.ndarray,   # (n_blocks, 2) int64
    n_samples        : int,
    n_snps_full      : int = 0,      # original (pre-subsample) SNP count for title
) -> None:
    print("\n" + "=" * 60)
    print("Step 4 — Plotting r² heatmap")
    print("=" * 60)

    p        = R2.shape[0]
    n_blocks = block_boundaries.shape[0]

    # ── Compute [start_idx, end_idx) for each block in the SNP array ─────────
    block_ranges: list[tuple[int, int]] = []
    for bid in range(n_blocks):
        idx = np.where(block_ids == bid)[0]
        if len(idx):
            block_ranges.append((int(idx[0]), int(idx[-1]) + 1))
        else:
            block_ranges.append((0, 0))

    # ── Colour scale: clip at 99th percentile of off-diagonal so within-block
    #    structure is visible even when a few high-LD pairs dominate ──────────
    triu_vals = R2[np.triu_indices(p, k=1)]
    vmax      = float(np.clip(np.percentile(triu_vals, 99), 0.20, 0.85))

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 9))

    im = ax.imshow(
        R2,
        aspect="auto",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=vmax,
        interpolation="none",
        origin="upper",
    )
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$r^2$", fontsize=13)
    cbar.ax.tick_params(labelsize=9)

    # ── Block boundary rectangles (diagonal boxes) ───────────────────────────
    legend_handles: list = []
    for bid, (s, e) in enumerate(block_ranges):
        if e <= s:
            continue
        size  = e - s
        color = BLOCK_COLOURS[bid % len(BLOCK_COLOURS)]
        mb_s  = block_boundaries[bid, 0] / 1e6
        mb_e  = block_boundaries[bid, 1] / 1e6

        # Draw rectangle around diagonal block
        rect = mpatches.Rectangle(
            (s - 0.5, s - 0.5), size, size,
            linewidth=2.5,
            edgecolor=color,
            facecolor="none",
            zorder=6,
        )
        ax.add_patch(rect)

        legend_handles.append(
            Line2D(
                [0], [0],
                color=color, linewidth=2.5,
                label=f"Block {bid+1}:  {mb_s:.3f}–{mb_e:.3f} Mb  ({size} SNPs)",
            )
        )

    # ── Subtle white grid-lines at every block boundary ──────────────────────
    boundary_set = sorted({idx for s, e in block_ranges for idx in (s, e) if e > s})
    for b in boundary_set:
        ax.axhline(b - 0.5, color="white", linewidth=0.9, alpha=0.55, zorder=5)
        ax.axvline(b - 0.5, color="white", linewidth=0.9, alpha=0.55, zorder=5)

    # ── Ticks at block boundaries only ───────────────────────────────────────
    tick_pos = boundary_set
    tick_lbl = [f"{snp_pos[min(t, p - 1)] / 1e6:.2f}" for t in tick_pos]

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_lbl, fontsize=8.5)

    ax.set_xlabel("Genomic position — Chr 1 (Mb)", fontsize=11)
    ax.set_ylabel("Genomic position — Chr 1 (Mb)", fontsize=11)
    full_label = (
        f"({n_snps_full} total, {p} displayed)"
        if n_snps_full > p else f"({p} SNPs)"
    )
    ax.set_title(
        rf"Pairwise $r^2$ · Chr1 "
        rf"{snp_pos[0]/1e6:.3f}–{snp_pos[-1]/1e6:.3f} Mb · "
        rf"{full_label} · $n$={n_samples} samples · "
        rf"colourscale 0–{vmax:.2f}",
        fontsize=11.5,
        pad=10,
    )
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=8.5,
        framealpha=0.93,
        edgecolor="#bbbbbb",
    )

    plt.tight_layout()
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    fig.savefig(OUT_PDF,           bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved PNG → {OUT_PNG}")
    print(f"  Saved PDF → {OUT_PDF}")


# ──────────────────────────────────────────────────────────────────────────────
# Step 5 — Quantitative validation
# ──────────────────────────────────────────────────────────────────────────────
def quantitative_validation(R2: np.ndarray, block_ids: np.ndarray) -> None:
    print("\n" + "=" * 60)
    print("Step 5 — Quantitative validation")
    print("=" * 60)

    p = R2.shape[0]

    # Vectorised upper-triangle extraction — avoids O(p²) Python loops
    ii, jj   = np.triu_indices(p, k=1)
    r2_upper = R2[ii, jj]
    b_i      = block_ids[ii].astype(np.int32)
    b_j      = block_ids[jj].astype(np.int32)
    diff     = np.abs(b_i - b_j)

    masks = {
        "Within same block         ": diff == 0,
        "Between ADJACENT blocks   ": diff == 1,
        "Between non-adjacent blocks": diff >  1,
    }

    results: dict[str, dict] = {}
    for label, mask in masks.items():
        vals = r2_upper[mask]
        if len(vals) == 0:
            print(f"\n  {label}: no pairs found")
            continue
        stats = {
            "n_pairs": len(vals),
            "mean"   : float(vals.mean()),
            "median" : float(np.median(vals)),
            "p95"    : float(np.percentile(vals, 95)),
            "p99"    : float(np.percentile(vals, 99)),
            "max"    : float(vals.max()),
        }
        results[label.strip()] = stats
        print(f"\n  {label}  (n={stats['n_pairs']:,} pairs)")
        print(f"    Mean r²    = {stats['mean']:.5f}")
        print(f"    Median r²  = {stats['median']:.5f}")
        print(f"    95th pct   = {stats['p95']:.5f}")
        print(f"    99th pct   = {stats['p99']:.5f}")
        print(f"    Max  r²    = {stats['max']:.5f}")

    # ── Ratio & verdict ───────────────────────────────────────────────────────
    key_within = "Within same block"
    key_adj    = "Between ADJACENT blocks"
    if key_within in results and key_adj in results:
        ratio = results[key_within]["mean"] / max(results[key_adj]["mean"], 1e-9)
        adj95 = results[key_adj]["p95"]

        print("\n" + "─" * 60)
        print(f"  Within / Adjacent mean r² ratio  : {ratio:.1f}×")

        if results[key_adj]["mean"] < 0.05 and adj95 < 0.15:
            verdict = (
                "✓  CONFIRMED — cross-block r² is negligible.\n"
                "   Setting off-block LD to zero (cross_block_zero=True)\n"
                "   is statistically justified for this dataset."
            )
        elif results[key_adj]["mean"] < 0.10 and adj95 < 0.25:
            verdict = (
                "~  MARGINAL — cross-block r² is small but non-negligible.\n"
                "   cross_block_zero=True is a conservative approximation;\n"
                "   LD shrinkage (rho > 0) is recommended as a safeguard."
            )
        else:
            verdict = (
                "⚠  WARNING — cross-block r² is non-negligible.\n"
                "   Review block boundaries or use full cis-window LD\n"
                "   with aggressive shrinkage instead."
            )
        print(f"\n  Verdict:\n  {verdict}")
        print("─" * 60)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    t_total = time.time()

    # ── Step 2: load from cache or extract ───────────────────────────────────
    if CACHE_FILE.exists():
        data = load_cache()
    else:
        selected_blocks, snp_ids_window, snp_pos_window = select_ld_blocks()
        data = extract_and_cache(selected_blocks, snp_ids_window, snp_pos_window)

    # ── Step 3 ────────────────────────────────────────────────────────────────
    R2 = compute_r2(data["X"].copy())

    # ── Step 4 ────────────────────────────────────────────────────────────────
    n_samples = int(data["X"].shape[1])
    R2_disp, blk_disp, pos_disp = subsample_for_display(
        R2, data["block_ids"], data["snp_pos"], MAX_DISPLAY_SNPS
    )
    plot_heatmap(
        R2_disp,
        blk_disp,
        pos_disp,
        data["block_boundaries"],
        n_samples,
        n_snps_full=R2.shape[0],
    )

    # ── Step 5 — always use the FULL (unsubsampled) r² and block_ids ─────────
    quantitative_validation(R2, data["block_ids"])

    print(f"\n{'═'*60}")
    print(f"Total runtime: {time.time() - t_total:.1f}s")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
