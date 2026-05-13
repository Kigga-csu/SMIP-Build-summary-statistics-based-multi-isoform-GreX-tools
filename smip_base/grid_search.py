"""
smip/grid_search.py — Dynamic SUMMIT-style hyperparameter grid search for SMIP.

Mathematical foundations
------------------------
Lambda upper bounds are derived from KKT stationarity conditions at B = 0.
For the objective  min_B  ½ tr(B^T R B − 2 C^T B) + penalties(B):

  Univariate (element-wise L1/ElasticNet):
      λ_max = max_{i,k} |C[i,k]|

  SparseGroup Lasso  (λ_g ‖B[i,:]‖₂ + λ_s |B[i,k]|):
      λ_g_max = max_i  ‖C[i,:]‖₂   [row-norm KKT]
      λ_s_max = max_{i,k} |C[i,k]| [element KKT]

  MRCE — adds graphical lasso on Ω:
      λ_Ω_max = max_{j≠k} |S[j,k]| [off-diagonal residual-covariance KKT at B=0]

Grid expansion — O(nlambda) not O(nlambda^K)
--------------------------------------------
A single global dial  t_k ∈ log-space([λ_g_max × min_ratio, λ_g_max], nlambda)
is expanded into a multi-dimensional grid via n_mixes structural configurations:

    w_g ∈ linspace(0.9, 0.1, n_mixes),   w_s = 1 − w_g
    λ_g[k,m] = w_g[m] × t_k
    λ_s[k,m] = w_s[m] × (λ_s_max / λ_g_max) × t_k

This yields  nlambda × n_mixes  combinations.  For MRCE, an independent
λ_Ω dimension is crossed in, giving  nlambda × n_mixes × nlambda_omega  total.

EBIC (multivariate Gaussian, summary-statistics form)
------------------------------------------------------
    EBIC(B) = n·log|Σ_E(B)| + log(n)·df + 2γ·log(p·K)·df
    Σ_E(B)  = S − C^T B − B^T C + B^T R B

Connection to SUMMIT
--------------------
SUMMIT derives λ_max = max_i |r_i| (scalar marginal correlation) and sweeps
a 10 000-point binary-search path then refines to 100 points.  We generalise:
  • r_i (1-column) → C[i,:] (K-column), norm-based bounds
  • SUMMIT's adj-R² on held-out individual data → EBIC on summary statistics
  • SUMMIT's 9 ridge mixes × 100 λ → n_mixes structural configs × nlambda

Reference
---------
  SUMMIT: mainbody_cpp_pos_precise.R, lines 506–612
  KKT for SparseGroup: Yuan & Lin 2006, Simon et al. 2013
  EBIC: Chen & Chen 2008 (BIC_ext), extended to multivariate logdet here
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from smip.selection import ebic_score, _compute_r2_with_C


# ── Model-type tags ────────────────────────────────────────────────────────────

_TYPE_SPARSEGROUP = "sparsegroup"
_TYPE_MRCE        = "mrce"
_TYPE_UNIVARIATE  = "univariate"
_TYPE_UNKNOWN     = "unknown"


def _detect_model_type(estimator) -> str:
    """Identify model family from class name (avoids circular imports)."""
    name = type(estimator).__name__.lower()
    if "mrce" in name:
        return _TYPE_MRCE
    if "sparsegroup" in name:
        return _TYPE_SPARSEGROUP
    if "univariate" in name or "elasticnet" in name:
        return _TYPE_UNIVARIATE
    return _TYPE_UNKNOWN


# ── KKT lambda-bound helpers (pure NumPy) ────────────────────────────────────

def lambda_max_group(C: np.ndarray) -> float:
    """
    λ_g_max = max_i ‖C[i,:]‖₂

    At B = 0 the subgradient of the group penalty λ_g Σ_i ‖B[i,:]‖₂ at row i
    is any vector with L2 norm ≤ λ_g.  The loss gradient at B = 0 is −C[i,:],
    so the KKT condition requires ‖C[i,:]‖₂ ≤ λ_g for every row i.
    """
    return float(np.max(np.linalg.norm(C, axis=1)))


def lambda_max_sparse(C: np.ndarray) -> float:
    """
    λ_s_max = max_{i,k} |C[i,k]|

    KKT for the element-wise L1 penalty at B = 0 requires |C[i,k]| ≤ λ_s.
    Equivalent to SUMMIT's  lambda.max = max(|r|)  when K = 1.
    """
    return float(np.max(np.abs(C)))


def lambda_max_omega(S: np.ndarray, eps: float = 1e-12) -> float:
    """
    λ_Ω_max = max_{j ≠ k} |S[j,k]|

    At B = 0 the residual covariance is Σ_E = S.  The graphical-lasso KKT
    condition at Ω = S^{−1} requires |[S]_{j,k}| ≤ λ_Ω for all j ≠ k.
    Falls back to 0.1 × max|S| for 1×1 or diagonal S.
    """
    K = S.shape[0]
    if K <= 1:
        return float(np.max(np.abs(S))) * 0.1
    mask = ~np.eye(K, dtype=bool)
    val  = float(np.max(np.abs(S[mask])))
    return val if val > eps else float(np.max(np.abs(S))) * 0.1


def _log_path(lmax: float, min_ratio: float, n: int) -> np.ndarray:
    """
    Descending log-spaced path: λ_k = lmax · exp(−k/(n−1) · log(1/min_ratio))

    Mirrors SUMMIT:  exp(seq(log(lmax), log(lmin), length = n))
    """
    lmin = max(lmax * min_ratio, 1e-15)
    return np.exp(np.linspace(np.log(lmax), np.log(lmin), n))


# ── Grid generators (one per model family) ───────────────────────────────────

def _grid_univariate(
    C: np.ndarray,
    nlambda: int,
    min_ratio: float,
) -> list[dict]:
    """
    Univariate ElasticNet: nlambda × 2 alpha configs = 2·nlambda combinations.

    Two alpha configs mirror SUMMIT's Lasso (α=1) and ElNet (α=0.5):
        λ_l1 = α · λ,   λ_l2 = (1−α) · λ
    """
    lmax = lambda_max_sparse(C)
    path = _log_path(lmax, min_ratio, nlambda)
    grid = []
    for t in path:
        for al1, al2 in [(1.0, 0.0), (0.5, 0.5)]:
            grid.append({"lambda_l1": float(al1 * t), "lambda_l2": float(al2 * t)})
    return grid


def _grid_sparsegroup(
    C: np.ndarray,
    nlambda: int,
    min_ratio: float,
    lambda_r: float,
    n_mixes: int = 3,
) -> list[dict]:
    """
    SparseGroup: nlambda × n_mixes combinations.

    Global dial t sweeps log-uniformly from λ_g_max to λ_g_max × min_ratio.
    For each config weight w_g ∈ linspace(0.9, 0.1, n_mixes):
        λ_g = w_g · t
        λ_s = (1−w_g) · (λ_s_max / λ_g_max) · t    ← maintains relative scale
    The ratio (λ_s_max / λ_g_max) ≤ 1 by the Cauchy–Schwarz inequality.
    """
    lg_max = lambda_max_group(C)
    ls_max = lambda_max_sparse(C)
    ratio  = ls_max / max(lg_max, 1e-15)   # maps group scale → sparse scale
    path   = _log_path(lg_max, min_ratio, nlambda)
    wg_arr = np.linspace(0.9, 0.1, n_mixes)

    grid = []
    for t in path:
        for wg in wg_arr:
            ws = 1.0 - wg
            grid.append({
                "lambda_g": float(wg * t),
                "lambda_s": float(ws * ratio * t),
                "lambda_r": float(lambda_r),
            })
    return grid


def _grid_mrce(
    C: np.ndarray,
    S: np.ndarray,
    nlambda: int,
    min_ratio: float,
    nlambda_omega: int,
    min_ratio_omega: float,
    lambda_r: float,
    n_mixes: int = 3,
) -> list[dict]:
    """
    MRCE: (nlambda × n_mixes) × nlambda_omega joint combinations.

    (λ_g, λ_s) dimension: same mix-ratio expansion as SparseGroup.
    λ_Ω dimension: independent log path from λ_Ω_max to λ_Ω_max × min_ratio_omega.
    Total grid size: nlambda × n_mixes × nlambda_omega.
    """
    sg_grid = _grid_sparsegroup(C, nlambda, min_ratio, lambda_r, n_mixes)
    lo_max  = lambda_max_omega(S)
    lo_path = _log_path(lo_max, min_ratio_omega, nlambda_omega)

    grid = []
    for sg_p in sg_grid:
        for lo in lo_path:
            grid.append({**sg_p, "lambda_omega": float(lo)})
    return grid


# ── Module-level parallel worker ─────────────────────────────────────────────

def _fit_one_worker(
    blueprint,
    params: dict,
    R: np.ndarray,
    C: np.ndarray,
    S: np.ndarray,
    n: int,
    gamma: float,
    df_method: str,
    extra_kwargs: dict,
) -> tuple[dict, Any, float, float, int, float]:
    """
    Fit one model variant and return (params, model, ebic, ll, df, mean_r2).

    Module-level so joblib can pickle it across process boundaries.
    All SMIP models accept  .fit(R, C, S=None, **kwargs), so a single call
    path works for all families — no dispatch on model type is needed.
    """
    model = copy.deepcopy(blueprint)
    for k, v in params.items():
        setattr(model, k, v)
    try:
        model.fit(R, C, S, **extra_kwargs)
        B = model.B_
        ebic_val, ll, df = ebic_score(B, R, C, S, n,
                                       gamma=gamma, df_method=df_method)
        _, mean_r2 = _compute_r2_with_C(B, R, C, S)
        return params, model, float(ebic_val), float(ll), int(df), float(mean_r2)
    except Exception:
        return params, None, np.inf, np.nan, 0, np.nan


# ── SummaryDynamicGridSearch ──────────────────────────────────────────────────

class SummaryDynamicGridSearch:
    """
    Dynamic, KKT-calibrated hyperparameter grid search for SMIP models.

    Replaces hand-specified fixed grids with data-driven grids whose upper
    bounds are derived from KKT conditions (λ_max is computed from C and S,
    not guessed).  Evaluates each candidate by multivariate EBIC and returns
    the best estimator.

    Parameters
    ----------
    estimator : SMIP model
        Any model implementing .fit(R, C, S=None, **kwargs) and .B_.
        Model family auto-detected: SparseGroup, MRCE, or Univariate.
    nlambda : int
        Points on the primary log-spaced lambda path.  Default 50.
        Effective grid sizes (with defaults):
            Univariate  :  50 × 2          =   100 fits
            SparseGroup :  50 × 3          =   150 fits
            MRCE        :  50 × 3 × 10     = 1 500 fits
        Increase for finer search; decrease for speed.
    min_ratio : float
        λ_min = λ_max × min_ratio.
        Mirrors SUMMIT's lambda.min.ratio = 1e-3 (default 1e-3).
    nlambda_omega : int
        Points on the λ_Ω path for MRCE (default 10).
    min_ratio_omega : float
        λ_Ω_min / λ_Ω_max (default 1e-2).
    n_mixes : int
        Number of (w_g, w_s) mix configurations, spread from
        group-dominant (w_g=0.9) to sparse-dominant (w_g=0.1).  Default 3.
    lambda_r : float
        Fixed ridge added to SG / MRCE for numerical stability (default 0.01).
    gamma : float
        EBIC complexity penalty weight γ.
        0.0 → standard BIC;  0.5 → moderate;  1.0 → strict (default).
    df_method : str
        'element' (default) counts all nonzero entries;
        'row' counts nonzero rows × K.
    n_jobs : int
        Parallel workers via joblib (1 = serial; -1 = all CPU cores).
    verbose : bool
        Print lambda bounds, grid size, and best result (default False).

    Attributes (populated after fit())
    ------------------------------------
    best_estimator_ : fitted model with minimum EBIC
    best_params_    : dict of best hyperparameter values
    best_score_     : float, minimum EBIC achieved
    cv_results_     : pd.DataFrame, one row per grid point, sorted by EBIC asc
    lambda_bounds_  : dict with keys lambda_g_max, lambda_s_max, lambda_omega_max

    Examples
    --------
    >>> from smip.models.smip_sg import SMIPSparseGroup
    >>> from smip.grid_search import SummaryDynamicGridSearch
    >>> gs = SummaryDynamicGridSearch(SMIPSparseGroup(), n_jobs=-1, verbose=True)
    >>> gs.fit(R, C, S, n=500)
    >>> B_best = gs.best_estimator_.B_
    >>> print(gs.top_k(5))
    """

    def __init__(
        self,
        estimator,
        nlambda: int = 50,
        min_ratio: float = 1e-3,
        nlambda_omega: int = 10,
        min_ratio_omega: float = 1e-2,
        n_mixes: int = 3,
        lambda_r: float = 0.01,
        gamma: float = 1.0,
        df_method: str = "element",
        n_jobs: int = 1,
        verbose: bool = False,
    ) -> None:
        self.estimator       = estimator
        self.nlambda         = nlambda
        self.min_ratio       = min_ratio
        self.nlambda_omega   = nlambda_omega
        self.min_ratio_omega = min_ratio_omega
        self.n_mixes         = n_mixes
        self.lambda_r        = lambda_r
        self.gamma           = gamma
        self.df_method       = df_method
        self.n_jobs          = n_jobs
        self.verbose         = verbose

        self.best_estimator_: Any          = None
        self.best_params_:    dict         = {}
        self.best_score_:     float        = np.inf
        self.cv_results_:     pd.DataFrame = pd.DataFrame()
        self.lambda_bounds_:  dict         = {}

    # ── properties ────────────────────────────────────────────────────────────

    @property
    def model_type(self) -> str:
        """Auto-detected model family: 'sparsegroup', 'mrce', or 'univariate'."""
        return _detect_model_type(self.estimator)

    @property
    def expected_grid_size(self) -> int:
        """Number of grid points that will be evaluated (before any failures)."""
        mtype = self.model_type
        if mtype == _TYPE_UNIVARIATE:
            return self.nlambda * 2
        if mtype == _TYPE_SPARSEGROUP:
            return self.nlambda * self.n_mixes
        if mtype == _TYPE_MRCE:
            return self.nlambda * self.n_mixes * self.nlambda_omega
        return 0

    # ── public API ────────────────────────────────────────────────────────────

    def compute_lambda_bounds(
        self, C: np.ndarray, S: np.ndarray
    ) -> dict[str, float]:
        """
        Compute KKT-derived lambda upper bounds from the data matrices.

        Called automatically by fit().  Also available for inspection before
        fitting so you can sanity-check the scale of the generated grid.

        Returns
        -------
        dict with keys 'lambda_g_max', 'lambda_s_max', 'lambda_omega_max'
        """
        bounds = {
            "lambda_g_max":     lambda_max_group(C),
            "lambda_s_max":     lambda_max_sparse(C),
            "lambda_omega_max": lambda_max_omega(S),
        }
        self.lambda_bounds_ = bounds
        return bounds

    def generate_grid(
        self, C: np.ndarray, S: np.ndarray
    ) -> list[dict]:
        """
        Build the complete parameter grid from the data.

        Returns
        -------
        list[dict] — one dict per (λ_g, λ_s, …) candidate combination
        """
        mtype = self.model_type
        if mtype == _TYPE_UNIVARIATE:
            return _grid_univariate(C, self.nlambda, self.min_ratio)
        if mtype == _TYPE_SPARSEGROUP:
            return _grid_sparsegroup(
                C, self.nlambda, self.min_ratio, self.lambda_r, self.n_mixes
            )
        if mtype == _TYPE_MRCE:
            return _grid_mrce(
                C, S,
                self.nlambda, self.min_ratio,
                self.nlambda_omega, self.min_ratio_omega,
                self.lambda_r, self.n_mixes,
            )
        raise ValueError(
            f"Cannot auto-generate a grid for model type '{mtype}' "
            f"(class: {type(self.estimator).__name__}). "
            "Supported families: SparseGroup, MRCE, Univariate/ElasticNet. "
            "Ensure the class name contains one of: "
            "'sparsegroup', 'mrce', 'univariate', 'elasticnet'."
        )

    def fit(
        self,
        R: np.ndarray,
        C: np.ndarray,
        S: np.ndarray,
        n: int,
        **fit_kwargs,
    ) -> "SummaryDynamicGridSearch":
        """
        Run the full dynamic grid search and select the best model by EBIC.

        Parameters
        ----------
        R : ndarray (p, p)   LD matrix  X^T X / n
        C : ndarray (p, K)   marginal correlations  X^T Y / n
        S : ndarray (K, K)   expression covariance  Y^T Y / n
        n : int              sample size (used for EBIC penalty)
        **fit_kwargs         forwarded to every model's .fit() call
                             (e.g. warm_start, Omega for SparseGroup)

        Returns
        -------
        self  (best_estimator_, best_params_, cv_results_ populated)
        """
        self.compute_lambda_bounds(C, S)
        grid  = self.generate_grid(C, S)
        mtype = self.model_type

        if self.verbose:
            b = self.lambda_bounds_
            print(
                f"[DynamicGridSearch]  model={mtype}  "
                f"grid={len(grid)} pts  n_jobs={self.n_jobs}\n"
                f"  λ_g_max={b['lambda_g_max']:.5f}  "
                f"λ_s_max={b['lambda_s_max']:.5f}  "
                f"λ_Ω_max={b['lambda_omega_max']:.5f}"
            )

        raw = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_one_worker)(
                self.estimator, params, R, C, S, n,
                self.gamma, self.df_method, fit_kwargs,
            )
            for params in grid
        )

        best_ebic = np.inf
        rows: list[dict] = []

        for params, model, ebic_val, ll, df, mean_r2 in raw:
            rows.append({
                **params,
                "ebic":     round(float(ebic_val), 4),
                "ll_score": round(float(ll), 6)     if not np.isnan(ll)      else np.nan,
                "df":       int(df),
                "mean_r2":  round(float(mean_r2), 4) if not np.isnan(mean_r2) else np.nan,
            })
            if ebic_val < best_ebic and model is not None:
                best_ebic            = ebic_val
                self.best_estimator_ = model
                self.best_params_    = params
                self.best_score_     = ebic_val

        self.cv_results_ = (
            pd.DataFrame(rows)
            .sort_values("ebic")
            .reset_index(drop=True)
        )
        self.cv_results_.index.name = "rank"

        if self.verbose and self.best_params_:
            print(
                f"  ✓ best EBIC = {self.best_score_:.3f}  "
                f"params = {self.best_params_}"
            )

        return self

    # ── convenience helpers ───────────────────────────────────────────────────

    def top_k(self, k: int = 10) -> pd.DataFrame:
        """Return the top-k combinations by EBIC (ascending)."""
        if self.cv_results_.empty:
            raise RuntimeError("Call .fit() before .top_k().")
        return self.cv_results_.head(k)

    def plot_ebic_path(self, ax=None, **scatter_kwargs):
        """
        Scatter plot of EBIC vs. log₁₀(primary lambda) for visual diagnostics.

        The primary lambda is lambda_g for SparseGroup/MRCE, lambda_l1 for
        Univariate.  The best lambda is highlighted with a red dashed line.
        Requires matplotlib.

        Parameters
        ----------
        ax : matplotlib Axes or None
        **scatter_kwargs : passed to ax.scatter()

        Returns
        -------
        ax : matplotlib Axes
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            warnings.warn("matplotlib is required for plot_ebic_path().")
            return None

        if self.cv_results_.empty:
            warnings.warn("No results available — call .fit() first.")
            return None

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))

        lam_col = next(
            (c for c in ("lambda_g", "lambda_l1") if c in self.cv_results_.columns),
            None,
        )
        if lam_col is None:
            warnings.warn("No primary lambda column found in cv_results_.")
            return ax

        sub = self.cv_results_.dropna(subset=["ebic", lam_col])
        sub = sub[sub[lam_col] > 0]

        scatter_kwargs.setdefault("s", 6)
        scatter_kwargs.setdefault("alpha", 0.4)
        ax.scatter(np.log10(sub[lam_col]), sub["ebic"], **scatter_kwargs)

        best_lam = self.best_params_.get(lam_col)
        if best_lam is not None and best_lam > 0:
            ax.axvline(
                np.log10(best_lam), color="tab:red",
                linestyle="--", linewidth=1.4, label=f"best {lam_col}",
            )

        ax.set_xlabel(f"log₁₀({lam_col})")
        ax.set_ylabel("EBIC")
        ax.set_title(f"EBIC solution path  [{self.model_type}]")
        ax.legend(fontsize=9)
        return ax
