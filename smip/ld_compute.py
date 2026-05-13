"""
smip.ld_compute — Block-diagonal LD computation from raw genotype data.

Architecture (validated by check_ld_boundaries.py):
  cross_block_zero=True is the default.
  Chr1 empirical result: within-block mean r²=0.074 vs between-block 0.006
  (12.1× ratio), justifying exact zeros for off-diagonal blocks.

Classes
-------
  LDBlockIndex     — assigns SNPs to LDetect blocks; O(p log B) init
  GenotypeMatrix   — lazy streaming loader; reads only the rows needed
  LDCache          — simple .npz cache manager keyed by gene_id

Functions
---------
  compute_ld_block()  — LD for a single block's SNPs
  compute_ld_gene()   — block-diagonal LD matrix for a gene window
  compute_ld_batch()  — genome-wide batch with caching
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from smip.ld import nearest_psd, normalize_ld


# ── LDBlockIndex ─────────────────────────────────────────────────────────────

class LDBlockIndex:
    """
    Assigns SNPs to LDetect LD blocks.

    Parameters
    ----------
    bed_file : str — LDetect BED file (3 columns: chr, start, end; 0-based half-open)
    pos_file : str — SNP position file with columns: snpid, chr, pos
    """

    def __init__(self, bed_file: str, pos_file: str):
        self.blocks = _load_bed(bed_file)
        self.pos    = _load_pos(pos_file)
        self._snp_to_block: dict[str, int] = self._assign_snps()
        self._block_to_snps: dict[int, list[str]] = _invert(self._snp_to_block)

    # ── public API ───────────────────────────────────────────────────────────

    def get_block_for_snp(self, snp_id: str) -> int | None:
        """Return the block_id that contains snp_id, or None if unmapped."""
        return self._snp_to_block.get(snp_id)

    def get_snps_in_block(self, block_id: int) -> list[str]:
        """Return all SNPs assigned to block_id."""
        return self._block_to_snps.get(int(block_id), [])

    def get_blocks_for_window(
        self,
        chrom: str,
        window_start: int,
        window_end: int,
    ) -> list[int]:
        """
        Return block IDs whose intervals overlap [window_start, window_end).
        Intervals are half-open: block covers [start, end).
        """
        chrom = _norm_chrom(chrom)
        chr_blocks = self.blocks[self.blocks["chr"] == chrom]
        overlap = chr_blocks[
            (chr_blocks["end"]   > window_start) &
            (chr_blocks["start"] < window_end)
        ]
        return sorted(overlap["block_id"].tolist())

    def get_blocks_for_gene(
        self,
        chrom: str,
        gene_start: int,
        gene_stop: int,
        flank_bp: int = 1_000_000,
    ) -> list[int]:
        """
        Return block IDs overlapping [gene_start - flank_bp, gene_stop + flank_bp).
        """
        window_start = max(0, gene_start - flank_bp)
        window_end   = gene_stop + flank_bp
        return self.get_blocks_for_window(chrom, window_start, window_end)

    def n_blocks(self) -> int:
        return len(self.blocks)

    def n_snps_mapped(self) -> int:
        return len(self._snp_to_block)

    # ── internal ─────────────────────────────────────────────────────────────

    def _assign_snps(self) -> dict[str, int]:
        """Vectorized O(p log B) assignment via searchsorted per chromosome."""
        snp_to_block: dict[str, int] = {}

        for chrom, snp_group in self.pos.groupby("chr"):
            chr_blocks = (
                self.blocks[self.blocks["chr"] == str(chrom)]
                .sort_values("start")
                .reset_index(drop=True)
            )
            if chr_blocks.empty:
                continue

            starts  = chr_blocks["start"].values
            ends    = chr_blocks["end"].values
            bids    = chr_blocks["block_id"].values
            pos_arr = snp_group["pos"].values
            id_arr  = snp_group["snpid"].values

            # idx[i] = index of the last block whose start ≤ pos_arr[i]
            idx = np.searchsorted(starts, pos_arr, side="right") - 1

            # Validity mask: idx in range AND pos < end
            valid = (idx >= 0) & (idx < len(starts))
            valid[valid] = pos_arr[valid] < ends[idx[valid]]

            for snp_id, i, ok in zip(id_arr, idx, valid):
                if ok:
                    snp_to_block[str(snp_id)] = int(bids[i])

        return snp_to_block


# ── GenotypeMatrix ────────────────────────────────────────────────────────────

class GenotypeMatrix:
    """
    Lazy streaming reader for a MatrixEQTL-format genotype file.

    Format: rows = SNPs, columns = samples, tab-separated, first column = SNP ID.
    The file is NOT fully loaded; only the requested SNP rows are read.

    Parameters
    ----------
    geno_file : str — path to genotype dosage file
    chunksize : int — rows per chunk for streaming (default 50_000)
    """

    def __init__(self, geno_file: str, chunksize: int = 50_000):
        self.geno_file = Path(geno_file)
        self.chunksize = chunksize
        if not self.geno_file.exists():
            raise FileNotFoundError(f"Genotype file not found: {self.geno_file}")

    def load_snps(
        self,
        snp_ids: list[str],
        standardize: bool = True,
        impute_missing: bool = True,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Load dosage rows for the requested SNP IDs.

        Parameters
        ----------
        snp_ids : list[str]
        standardize : bool — mean-centre and scale each SNP row to std=1
        impute_missing : bool — replace NaN with column mean (≡ 0 after standardize)

        Returns
        -------
        X : np.ndarray (n_found, n_samples)  float32
        found_ids : list[str]  — SNPs in the order found in the file
        """
        snp_set = set(snp_ids)
        chunks: list[pd.DataFrame] = []
        n_found = 0

        for chunk in pd.read_csv(
            self.geno_file, sep="\t", index_col=0,
            chunksize=self.chunksize, low_memory=False,
        ):
            hit = chunk[chunk.index.isin(snp_set)]
            if not hit.empty:
                chunks.append(hit)
                n_found += len(hit)
            if n_found >= len(snp_set):
                break   # all SNPs found — stop scanning

        if not chunks:
            return np.zeros((0, 0), dtype=np.float32), []

        geno        = pd.concat(chunks)
        X           = geno.to_numpy(dtype=np.float32)
        found_ids   = list(geno.index.astype(str))

        if impute_missing:
            col_means = np.nanmean(X, axis=1, keepdims=True)
            nan_mask  = np.isnan(X)
            X[nan_mask] = np.broadcast_to(col_means, X.shape)[nan_mask]

        if standardize:
            mean = X.mean(axis=1, keepdims=True)
            std  = X.std(axis=1, keepdims=True)
            std  = np.where(std < 1e-8, 1.0, std)
            X    = (X - mean) / std

        return X, found_ids


# ── LDCache ───────────────────────────────────────────────────────────────────

class LDCache:
    """
    Simple .npz cache for LD matrices keyed by gene_id.

    Parameters
    ----------
    cache_dir : str — directory to store .npz files (created if absent)
    """

    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, gene_id: str) -> Path:
        safe = gene_id.replace("/", "_")
        return self.cache_dir / f"{safe}_ld.npz"

    def exists(self, gene_id: str) -> bool:
        return self._path(gene_id).exists()

    def save(self, gene_id: str, R: np.ndarray, snp_ids: list[str]) -> None:
        np.savez_compressed(
            self._path(gene_id),
            R=R,
            snp_ids=np.array(snp_ids, dtype=str),
        )

    def load(self, gene_id: str) -> tuple[np.ndarray, list[str]]:
        data = np.load(self._path(gene_id), allow_pickle=False)
        return data["R"], list(data["snp_ids"])


# ── Core LD computation functions ─────────────────────────────────────────────

def compute_ld_block(
    X_block: np.ndarray,
    epsilon: float = 1e-6,
    repair_psd: bool = True,
) -> np.ndarray:
    """
    Compute the LD (correlation) matrix for a single block.

    Parameters
    ----------
    X_block : np.ndarray (p_block, n_samples) — standardized dosages
    epsilon : float — minimum eigenvalue for PSD repair
    repair_psd : bool — apply Higham (2002) nearest correlation matrix if needed

    Returns
    -------
    R_block : np.ndarray (p_block, p_block)
    """
    n = X_block.shape[1]
    R = X_block @ X_block.T / n
    np.fill_diagonal(R, 1.0)
    R = 0.5 * (R + R.T)

    if repair_psd:
        min_eig = np.linalg.eigvalsh(R).min()
        if min_eig < epsilon:
            R = nearest_psd(R, epsilon=epsilon)

    return R


def compute_ld_gene(
    geno: GenotypeMatrix,
    ld_index: LDBlockIndex,
    chrom: str,
    gene_start: int,
    gene_stop: int,
    flank_bp: int = 1_000_000,
    cross_block_zero: bool = True,
    repair_psd: bool = True,
    min_snps_per_block: int = 5,
    epsilon: float = 1e-6,
) -> tuple[np.ndarray, list[str], dict]:
    """
    Compute a block-diagonal LD matrix for a gene's cis-window.

    Parameters
    ----------
    geno : GenotypeMatrix
    ld_index : LDBlockIndex
    chrom : str — chromosome (without 'chr' prefix)
    gene_start, gene_stop : int — gene body coordinates (bp)
    flank_bp : int — flanking region on each side [1 Mb]
    cross_block_zero : bool — zero out between-block entries [True]
    repair_psd : bool — apply Higham nearest_psd per block [True]
    min_snps_per_block : int — skip blocks with fewer SNPs [5]
    epsilon : float — minimum eigenvalue for PSD repair

    Returns
    -------
    R : np.ndarray (p, p) — block-diagonal LD matrix
    snp_ids : list[str] — SNPs in block order
    meta : dict — {'block_ids', 'block_slices', 'n_samples', 'n_snps_per_block'}
    """
    window_start = max(0, gene_start - flank_bp)
    window_end   = gene_stop + flank_bp
    block_ids    = ld_index.get_blocks_for_window(chrom, window_start, window_end)

    if not block_ids:
        return np.zeros((0, 0)), [], {}

    # Collect candidate SNPs per block (only those in the position file)
    block_candidates: dict[int, list[str]] = {}
    for bid in block_ids:
        snps = ld_index.get_snps_in_block(bid)
        if len(snps) >= min_snps_per_block:
            block_candidates[bid] = snps

    if not block_candidates:
        warnings.warn(
            f"No blocks with ≥{min_snps_per_block} SNPs found for "
            f"chr{chrom}:{gene_start}-{gene_stop} ±{flank_bp//1000}kb.",
            RuntimeWarning, stacklevel=2,
        )
        return np.zeros((0, 0)), [], {}

    # Load all candidate SNPs in one file pass
    all_candidates = [s for snps in block_candidates.values() for s in snps]
    X_raw, found_ids = geno.load_snps(all_candidates, standardize=True)

    if X_raw.shape[0] == 0:
        return np.zeros((0, 0)), [], {}

    n_samples  = X_raw.shape[1]
    found_set  = set(found_ids)
    row_lookup = {s: i for i, s in enumerate(found_ids)}

    # Build ordered SNP list block by block; skip blocks with too few found SNPs
    ordered_snps: list[str]    = []
    block_slices: dict[int, tuple[int, int]] = {}
    n_snps_per_block: dict[int, int] = {}

    for bid, candidates in block_candidates.items():
        block_snps = [s for s in candidates if s in found_set]
        if len(block_snps) < min_snps_per_block:
            continue
        start_idx = len(ordered_snps)
        ordered_snps.extend(block_snps)
        end_idx = len(ordered_snps)
        block_slices[bid] = (start_idx, end_idx)
        n_snps_per_block[bid] = end_idx - start_idx

    if not ordered_snps:
        return np.zeros((0, 0)), [], {}

    p = len(ordered_snps)

    # Reindex X to match ordered_snps
    row_indices = np.array([row_lookup[s] for s in ordered_snps])
    X = X_raw[row_indices, :]   # (p, n_samples)

    # Build LD matrix
    if cross_block_zero:
        R = np.zeros((p, p), dtype=np.float32)
        for bid, (s, e) in block_slices.items():
            X_b = X[s:e, :]
            R[s:e, s:e] = compute_ld_block(X_b, epsilon=epsilon, repair_psd=repair_psd)
    else:
        R = X @ X.T / n_samples
        np.fill_diagonal(R, 1.0)
        R = 0.5 * (R + R.T).astype(np.float32)
        if repair_psd:
            R = nearest_psd(R, epsilon=epsilon)

    meta = {
        "block_ids":         list(block_slices.keys()),
        "block_slices":      block_slices,
        "n_samples":         n_samples,
        "n_snps_per_block":  n_snps_per_block,
        "cross_block_zero":  cross_block_zero,
        "flank_bp":          flank_bp,
    }

    return R.astype(np.float64), ordered_snps, meta


def compute_ld_batch(
    geno: GenotypeMatrix,
    ld_index: LDBlockIndex,
    gene_regions: list[dict],
    flank_bp: int = 1_000_000,
    cross_block_zero: bool = True,
    repair_psd: bool = True,
    min_snps_per_block: int = 5,
    cache: LDCache | None = None,
    verbose: bool = False,
) -> dict[str, tuple[np.ndarray, list[str], dict]]:
    """
    Compute block-diagonal LD matrices for a list of gene regions.

    Parameters
    ----------
    geno : GenotypeMatrix
    ld_index : LDBlockIndex
    gene_regions : list[dict]
        Each dict must have: 'gene_id' (str), 'chrom' (str),
        'gene_start' (int), 'gene_stop' (int).
        Optional: 'flank_bp' (int) to override the global flank_bp.
    flank_bp : int — default flanking region [1 Mb]
    cross_block_zero : bool [True]
    repair_psd : bool [True]
    min_snps_per_block : int [5]
    cache : LDCache or None — if provided, cache/load results by gene_id
    verbose : bool

    Returns
    -------
    dict mapping gene_id → (R, snp_ids, meta)
    Empty (R, [], {}) stored for genes with no SNPs found.
    """
    results: dict[str, tuple[np.ndarray, list[str], dict]] = {}

    for i, region in enumerate(gene_regions):
        gene_id    = region["gene_id"]
        chrom      = str(region["chrom"])
        gene_start = int(region["gene_start"])
        gene_stop  = int(region["gene_stop"])
        fb         = int(region.get("flank_bp", flank_bp))

        # Cache hit
        if cache is not None and cache.exists(gene_id):
            R, snp_ids = cache.load(gene_id)
            results[gene_id] = (R, snp_ids, {"source": "cache"})
            if verbose:
                print(f"[{i+1}/{len(gene_regions)}] {gene_id}: loaded from cache "
                      f"({len(snp_ids)} SNPs)")
            continue

        R, snp_ids, meta = compute_ld_gene(
            geno, ld_index,
            chrom=chrom,
            gene_start=gene_start,
            gene_stop=gene_stop,
            flank_bp=fb,
            cross_block_zero=cross_block_zero,
            repair_psd=repair_psd,
            min_snps_per_block=min_snps_per_block,
        )

        if len(snp_ids) > 0 and cache is not None:
            cache.save(gene_id, R, snp_ids)

        results[gene_id] = (R, snp_ids, meta)

        if verbose:
            n_bl = len(meta.get("block_ids", []))
            print(f"[{i+1}/{len(gene_regions)}] {gene_id} "
                  f"chr{chrom}:{gene_start}-{gene_stop} ±{fb//1000}kb → "
                  f"{len(snp_ids)} SNPs, {n_bl} blocks")

    return results


# ── Private helpers ───────────────────────────────────────────────────────────

def _norm_chrom(chrom: str) -> str:
    """Strip leading 'chr' prefix and return as string."""
    return str(chrom).lstrip("chr").strip()


def _load_bed(bed_file: str) -> pd.DataFrame:
    """Load LDetect BED file → DataFrame with columns chr, start, end, block_id.
    Handles both headered (CHROM/Start/End) and header-less BED formats,
    including hg38 files where the first row may be chrX/chrY/chrM.
    """
    raw = pd.read_csv(bed_file, sep="\t", header=None, low_memory=False)
    # A data row has a recognisable chromosome identifier after stripping "chr".
    # Sex / mitochondrial chroms (X, Y, M, MT) must not be mistaken for headers.
    first_stripped = str(raw.iloc[0, 0]).strip().lower().lstrip("chr")
    _VALID_CHROM_SUFFIXES = {
        str(i) for i in range(1, 26)
    } | {"x", "y", "m", "mt"}
    is_data_row = first_stripped in _VALID_CHROM_SUFFIXES
    if not is_data_row:
        raw = raw.iloc[1:].reset_index(drop=True)   # drop header row
    raw.columns = ["chr", "start", "end"]
    raw["chr"]   = raw["chr"].astype(str).apply(_norm_chrom)
    raw["start"] = raw["start"].astype(np.int64)
    raw["end"]   = raw["end"].astype(np.int64)
    raw["block_id"] = range(len(raw))
    return raw


def _load_pos(pos_file: str) -> pd.DataFrame:
    """Load SNP position file → DataFrame with columns snpid, chr, pos."""
    pos = pd.read_csv(pos_file, sep="\t", low_memory=False)
    # Normalise column names
    col_map = {}
    for col in pos.columns:
        lc = col.lower()
        if lc in ("snpid", "snp", "snp_id", "variant_id", "rsid"):
            col_map[col] = "snpid"
        elif lc in ("chr", "chrom", "chromosome"):
            col_map[col] = "chr"
        elif lc in ("pos", "position", "bp", "bp_position"):
            col_map[col] = "pos"
    pos = pos.rename(columns=col_map)
    pos["chr"] = pos["chr"].astype(str).apply(_norm_chrom)
    pos["snpid"] = pos["snpid"].astype(str)
    return pos[["snpid", "chr", "pos"]]


def _invert(snp_to_block: dict[str, int]) -> dict[int, list[str]]:
    """Invert snp→block mapping to block→[snps]."""
    out: dict[int, list[str]] = {}
    for snp, bid in snp_to_block.items():
        out.setdefault(bid, []).append(snp)
    return out
