"""
smip.plotting — Matplotlib visualisations for benchmark results.

All functions accept a DataFrame produced by reporting.run_benchmark()
(or its aggregated form from reporting.aggregate_benchmark()) and write
figures to disk.

Primary entry points
--------------------
plot_frobenius_comparison()   Frobenius error  mean ± SD by model × architecture
plot_r2_comparison()          Mean R²          mean ± SD by model × architecture
plot_support_recovery()       F1 / precision / recall by model × architecture
plot_lambda_selection()       Histogram of EBIC-selected hyperparameters
plot_benchmark_suite()        Calls all four and saves to an output directory
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless rendering; no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Shared style ───────────────────────────────────────────────────────────────

_MODEL_COLORS = {
    "SparseGroup_EBIC": "#2166ac",   # blue
    "Univariate_EBIC":  "#d6604d",   # red-orange
    "MRCE_EBIC":        "#4dac26",   # green
    "MVEnet_EBIC":      "#8073ac",   # purple
}
_DEFAULT_COLOR = "#888888"

_RC = {
    "font.size":       10,
    "axes.titlesize":  11,
    "axes.labelsize":  10,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "legend.fontsize":  9,
    "figure.dpi":      150,
}


def _model_color(model: str) -> str:
    return _MODEL_COLORS.get(model, _DEFAULT_COLOR)


def _save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def _grouped_barplot(
    df_raw: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    out_path: str | Path,
    lower_is_better: bool = True,
) -> None:
    """
    Grouped barplot: x-axis = architecture, grouped bars = models.
    Error bars show ± 1 SD across seeds.
    """
    with plt.rc_context(_RC):
        architectures = sorted(df_raw["architecture"].unique())
        models = sorted(df_raw["model"].unique())

        agg = (
            df_raw.groupby(["architecture", "model"])[metric]
            .agg(["mean", "std"])
            .reset_index()
        )

        n_arch  = len(architectures)
        n_model = len(models)
        width   = 0.7 / n_model
        x       = np.arange(n_arch)

        fig, ax = plt.subplots(figsize=(max(4, 2.5 * n_arch), 4))

        for i, model in enumerate(models):
            sub    = agg[agg["model"] == model].set_index("architecture")
            means  = [sub.loc[a, "mean"] if a in sub.index else 0.0 for a in architectures]
            stds   = [sub.loc[a, "std"]  if a in sub.index else 0.0 for a in architectures]
            offset = (i - (n_model - 1) / 2) * width
            ax.bar(
                x + offset, means, width * 0.9,
                yerr=stds, capsize=4,
                color=_model_color(model), alpha=0.85,
                label=model, error_kw={"linewidth": 1.2},
            )

        ax.set_xticks(x)
        ax.set_xticklabels([a.replace("_", "\n") for a in architectures])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", framealpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        n_seeds = df_raw["seed"].nunique()
        ax.text(
            0.99, 0.98,
            f"n_seeds = {n_seeds}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="#555555",
        )

        fig.tight_layout()
        _save(fig, out_path)


# ── Public plot functions ──────────────────────────────────────────────────────

def plot_frobenius_comparison(
    df: pd.DataFrame,
    out_path: str | Path = "frobenius_error.png",
) -> None:
    """
    Grouped barplot of Frobenius error (‖B̂ − B_true‖_F), mean ± SD.

    Lower bars are better. Error bars = 1 SD across seeds.
    """
    _grouped_barplot(
        df, metric="frobenius_error",
        ylabel="‖B̂ − B_true‖_F  (lower is better)",
        title="Frobenius Error — EBIC-tuned models",
        out_path=out_path,
        lower_is_better=True,
    )


def plot_r2_comparison(
    df: pd.DataFrame,
    out_path: str | Path = "mean_r2.png",
) -> None:
    """
    Grouped barplot of mean in-sample R² per isoform, mean ± SD.
    """
    _grouped_barplot(
        df, metric="mean_r2",
        ylabel="Mean R²  (higher is better)",
        title="In-sample R² — EBIC-tuned models",
        out_path=out_path,
        lower_is_better=False,
    )


def plot_support_recovery(
    df: pd.DataFrame,
    out_path: str | Path = "support_recovery.png",
) -> None:
    """
    Three-panel plot: F1, Precision, Recall (row-level SNP support recovery).
    """
    with plt.rc_context(_RC):
        architectures = sorted(df["architecture"].unique())
        models = sorted(df["model"].unique())

        agg = (
            df.groupby(["architecture", "model"])[["f1", "precision", "recall"]]
            .agg(["mean", "std"])
            .reset_index()
        )
        agg.columns = [
            "architecture", "model",
            "f1_mean", "f1_std",
            "prec_mean", "prec_std",
            "rec_mean", "rec_std",
        ]

        metrics = [
            ("f1_mean",   "f1_std",   "F1 score"),
            ("prec_mean", "prec_std", "Precision"),
            ("rec_mean",  "rec_std",  "Recall"),
        ]

        n_arch  = len(architectures)
        n_model = len(models)
        width   = 0.7 / n_model
        x       = np.arange(n_arch)

        fig, axes = plt.subplots(1, 3, figsize=(max(9, 3 * n_arch), 4), sharey=True)

        for ax, (m_col, s_col, label) in zip(axes, metrics):
            for i, model in enumerate(models):
                sub    = agg[agg["model"] == model].set_index("architecture")
                means  = [sub.loc[a, m_col] if a in sub.index else 0.0 for a in architectures]
                stds   = [sub.loc[a, s_col] if a in sub.index else 0.0 for a in architectures]
                offset = (i - (n_model - 1) / 2) * width
                ax.bar(
                    x + offset, means, width * 0.9,
                    yerr=stds, capsize=4,
                    color=_model_color(model), alpha=0.85,
                    label=model, error_kw={"linewidth": 1.2},
                )
            ax.set_xticks(x)
            ax.set_xticklabels([a.replace("_", "\n") for a in architectures])
            ax.set_title(label)
            ax.set_ylim(0, 1.05)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        axes[0].set_ylabel("Score")
        handles = [
            mpatches.Patch(color=_model_color(m), label=m)
            for m in models
        ]
        fig.legend(handles=handles, loc="lower center", ncol=n_model,
                   bbox_to_anchor=(0.5, -0.02), framealpha=0.8)
        fig.suptitle("SNP Support Recovery — EBIC-tuned models", fontsize=11, y=1.02)
        fig.tight_layout()
        _save(fig, out_path)


def plot_lambda_selection(
    df: pd.DataFrame,
    out_path: str | Path = "lambda_selection.png",
) -> None:
    """
    Histogram of EBIC-selected λ values across seeds, split by architecture.

    Shows which part of the hyperparameter grid was most informative —
    if all seeds cluster at the grid boundary, the grid needs extension.
    """
    with plt.rc_context(_RC):
        architectures = sorted(df["architecture"].unique())
        models = sorted(df["model"].unique())

        fig, axes = plt.subplots(
            len(models), len(architectures),
            figsize=(4 * len(architectures), 3 * len(models)),
            squeeze=False,
        )

        for row_i, model in enumerate(models):
            for col_j, arch in enumerate(architectures):
                ax  = axes[row_i][col_j]
                sub = df[(df["model"] == model) & (df["architecture"] == arch)]

                if sub.empty or "selected_lambda_g" not in sub.columns:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center",
                            transform=ax.transAxes)
                    continue

                vals = sub["selected_lambda_g"].dropna()
                ax.hist(vals, bins=10, color=_model_color(model), alpha=0.75, edgecolor="white")
                ax.set_xlabel("selected λ*")
                ax.set_ylabel("count")
                ax.set_title(f"{model}\n{arch.replace('_', ' ')}", fontsize=9)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

        fig.suptitle("Distribution of EBIC-selected Hyperparameters", fontsize=11)
        fig.tight_layout()
        _save(fig, out_path)


def plot_convergence_trace(
    objective_trace: list[float],
    title: str = "FISTA convergence",
    out_path: str | Path = "convergence.png",
) -> None:
    """
    Line plot of the FISTA objective trace from a single model fit.
    """
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(objective_trace, linewidth=1.2, color="#2166ac")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Objective")
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        _save(fig, out_path)


# ── Suite runner ───────────────────────────────────────────────────────────────

def plot_benchmark_suite(
    df: pd.DataFrame,
    out_dir: str | Path = "plots",
) -> None:
    """
    Generate the full set of benchmark plots and save them to `out_dir`.

    Produces:
        frobenius_error.png
        mean_r2.png
        support_recovery.png
        lambda_selection.png
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_frobenius_comparison(df, out_dir / "frobenius_error.png")
    plot_r2_comparison(df, out_dir / "mean_r2.png")
    plot_support_recovery(df, out_dir / "support_recovery.png")
    plot_lambda_selection(df, out_dir / "lambda_selection.png")
