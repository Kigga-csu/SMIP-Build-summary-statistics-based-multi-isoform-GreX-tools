import numpy as np
import pandas as pd
from scipy.linalg import pinvh

# Column name variants accepted for the t-statistic
_T_STAT_ALIASES = ("t-stat", "t_stat", "tstat", "t.stat", "T_STAT", "T-STAT")


def build_C_from_summary(summary_df, method="z_exact", n=None):
    """
    Builds the C matrix (p × K) from long-format QTL summary statistics.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Long-format with columns: snp_id, feature_id, and method-specific columns.
    method : str
        - 'z_exact'            C = z / sqrt(z² + n - 2)   [DEFAULT; exact r conversion]
        - 'z_sqrt_n'           C = z / sqrt(n)             [approximate]
        - 'beta_t_stat'        C = t / sqrt(t² + n - 2)   [for data with beta + t-stat only]
        - 'beta_standardized'  C = beta
        - 'beta_unstandardized'  C = beta * sd_X / sd_U
    n : int or None
        Global sample size. Required for z_exact/z_sqrt_n when no per-row 'n' column
        is present, and mandatory for beta_t_stat.

    Returns
    -------
    C : np.ndarray (p, K)
    snps : list[str]
    features : list[str]
    n_matrix : np.ndarray (p, K)  per-cell sample sizes (zeros if unavailable)
    """
    df = summary_df.copy()

    # Normalize t-statistic column name to internal alias
    for alias in _T_STAT_ALIASES:
        if alias in df.columns:
            df = df.rename(columns={alias: "_t_"})
            break

    # ---- compute scalar value per row ----------------------------------------
    if method == "z_exact":
        _require(df, ["snp_id", "feature_id", "z"], method, n, needs_n=True)
        n_series = n if n is not None else df["n"]
        df["_val"] = df["z"] / np.sqrt(df["z"] ** 2 + n_series - 2)

    elif method == "z_sqrt_n":
        _require(df, ["snp_id", "feature_id", "z"], method, n, needs_n=True)
        n_series = n if n is not None else df["n"]
        df["_val"] = df["z"] / np.sqrt(n_series)

    elif method == "beta_t_stat":
        if "_t_" not in df.columns:
            raise ValueError(
                f"method='beta_t_stat' requires a t-statistic column. "
                f"Expected one of {_T_STAT_ALIASES}. Found: {list(df.columns)}"
            )
        if n is None:
            raise ValueError("method='beta_t_stat' requires n (sample size) as a parameter.")
        t = df["_t_"]
        df["_val"] = t / np.sqrt(t ** 2 + n - 2)

    elif method == "beta_standardized":
        _require(df, ["snp_id", "feature_id", "beta"], method)
        df["_val"] = df["beta"]

    elif method == "beta_unstandardized":
        _require(df, ["snp_id", "feature_id", "beta", "phenotype_sd"], method)
        if "genotype_sd" in df.columns:
            sd_X = df["genotype_sd"]
        elif "maf" in df.columns:
            sd_X = np.sqrt(2 * df["maf"] * (1 - df["maf"]))
        else:
            raise ValueError(
                "method='beta_unstandardized' needs 'genotype_sd' or 'maf' column."
            )
        df["_val"] = df["beta"] * sd_X / df["phenotype_sd"]

    else:
        raise ValueError(
            f"Unknown method '{method}'. Valid: z_exact, z_sqrt_n, beta_t_stat, "
            "beta_standardized, beta_unstandardized"
        )

    # ---- vectorized pivot: O(N log N) vs O(N) Python loop --------------------
    C_df = df.pivot_table(
        index="snp_id", columns="feature_id", values="_val", aggfunc="mean"
    )
    C = C_df.to_numpy(dtype=float)
    snps = list(C_df.index)
    features = list(C_df.columns)

    # ---- build n_matrix -------------------------------------------------------
    if "n" in df.columns:
        n_df = df.pivot_table(
            index="snp_id", columns="feature_id", values="n", aggfunc="mean"
        )
        n_matrix = (
            n_df.reindex(index=C_df.index, columns=C_df.columns)
            .to_numpy(dtype=float)
        )
    elif n is not None:
        n_matrix = np.full(C.shape, fill_value=float(n))
    else:
        n_matrix = np.zeros(C.shape)

    return C, snps, features, n_matrix


def _require(df, cols, method, n=None, needs_n=False):
    missing = [c for c in cols if c not in df.columns]
    if needs_n and n is None and "n" not in df.columns:
        missing.append("n (per-row column or global parameter)")
    if missing:
        raise ValueError(
            f"method='{method}' missing required inputs: {missing}. "
            f"Available columns: {list(df.columns)}"
        )


def shrink_covariance(S, eta=None, epsilon=1e-6, method="oas", n=None):
    """
    Regularizes a K×K sample covariance matrix S.

    method='oas'       Oracle Approximating Shrinkage (Chen et al. 2010) toward
                       (tr(S)/K) * I. Requires n. [DEFAULT]
    method='ledoit_wolf'  Analytical Ledoit-Wolf (2004). Requires n.
    method='diagonal'  S_eta = (1-eta)*S + eta*diag(S) + epsilon*I  [fallback]

    Parameters
    ----------
    S : np.ndarray (K, K) — sample covariance or correlation matrix
    eta : float or None — diagonal mixing weight for method='diagonal'
    epsilon : float — ridge added after shrinkage for PD guarantee
    method : str — 'oas', 'ledoit_wolf', or 'diagonal'
    n : int or None — sample size, required for 'oas' and 'ledoit_wolf'
    """
    K = S.shape[0]
    S = 0.5 * (S + S.T)   # enforce symmetry

    if method in ("oas", "ledoit_wolf"):
        if n is None:
            raise ValueError(
                f"method='{method}' requires n (sample size). "
                "Pass n=<int> or use method='diagonal'."
            )
        trS = np.trace(S)
        trS2 = np.trace(S @ S)
        mu = trS / K

        if method == "oas":
            # Chen, Wiesel, Eldar, Hero (2010) IEEE Trans. Signal Process., Eq. 23
            numerator = (1.0 - 2.0 / K) * trS2 + trS ** 2
            denominator = (n + 1.0 - 2.0 / K) * (trS2 - trS ** 2 / K)
        else:  # ledoit_wolf
            # Ledoit & Wolf (2004) JMVA analytical oracle estimator toward mu*I
            numerator = trS2 + trS ** 2
            denominator = (n + 1.0) * (trS2 - trS ** 2 / K)

        if denominator < 1e-12:
            rho = 1.0
        else:
            rho = float(np.clip(numerator / denominator, 0.0, 1.0))

        Sigma = (1.0 - rho) * S + rho * mu * np.eye(K)

    elif method == "diagonal":
        if eta is None:
            eta = 0.1
        S_diag = np.diag(np.diag(S))
        Sigma = (1.0 - eta) * S + eta * S_diag

    else:
        raise ValueError(
            f"Unknown shrinkage method '{method}'. Valid: oas, ledoit_wolf, diagonal"
        )

    Sigma += epsilon * np.eye(K)
    return Sigma


def safe_inverse_psd(Sigma):
    """Stable pseudo-inverse of a PSD matrix via eigen-decomposition."""
    Sigma = 0.5 * (Sigma + Sigma.T)
    return pinvh(Sigma)
