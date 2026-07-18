"""
eda.py
======
Exploratory Data Analysis module. Generates every plot required by the
project specification and saves them to reports/figures/.

Run as a module:
    python -m cvdrisk.features.eda
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from cvdrisk.config import FIGURES_DIR, PROCESSED_DATA_DIR, TARGET_COL
from cvdrisk.preprocessing.load_data import load_dataframe

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", palette="muted")

NUMERIC_PLOT_COLS = [
    "age", "bmi", "waist_circumference", "sbp", "dbp",
    "total_cholesterol", "hdl_cholesterol", "ldl_cholesterol", "triglycerides",
    "hba1c", "fasting_glucose", "insulin", "hscrp",
]


def plot_missing_values(df_raw: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Bar chart of missingness rate per raw feature column (pre-imputation).

    Parameters
    ----------
    df_raw : pd.DataFrame
        Cleaned but NOT-yet-imputed cohort (so true missingness is shown).
    out_dir : Path
        Output directory for the figure.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    miss = df_raw.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(miss))))
    sns.barplot(x=miss.values * 100, y=miss.index, ax=ax, color="#4C72B0")
    ax.set_xlabel("Missing (%)")
    ax.set_title("Missing Value Analysis (pre-imputation, fasting-subsample labs included)")
    fig.tight_layout()
    path = out_dir / "missing_values.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Correlation heatmap of numeric features + target.

    Parameters
    ----------
    df : pd.DataFrame
        Imputed numeric data (e.g. the model-ready train split).
    out_dir : Path
        Output directory for the figure.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    cols = [c for c in NUMERIC_PLOT_COLS if c in df.columns] + [TARGET_COL]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    path = out_dir / "correlation_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_target_distribution(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Bar chart of CVD class balance.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain the target column.
    out_dir : Path
        Output directory for the figure.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["No CVD (0)", "CVD (1)"]
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, counts.values, color=["#4C72B0", "#C44E52"])
    for bar, count in zip(bars, counts.values):
        pct = 100 * count / counts.sum()
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{count}\n({pct:.1f}%)", ha="center", va="bottom")
    ax.set_ylabel("Participants")
    ax.set_title("CVD Target Class Distribution")
    fig.tight_layout()
    path = out_dir / "target_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_feature_distributions(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Grid of histograms for key numeric features.

    Parameters
    ----------
    df : pd.DataFrame
        Imputed numeric data.
    out_dir : Path
        Output directory for the figure.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    cols = [c for c in NUMERIC_PLOT_COLS if c in df.columns]
    n_cols = 4
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color="#55A868")
        axes[i].set_title(col)
    for j in range(len(cols), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Feature Distributions", y=1.02, fontsize=14)
    fig.tight_layout()
    path = out_dir / "feature_distributions.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_pairplot(df: pd.DataFrame, out_dir: Path = FIGURES_DIR, sample_n: int = 1000) -> Path:
    """Pairwise scatter/KDE grid for a clinically relevant feature subset.

    Parameters
    ----------
    df : pd.DataFrame
        Imputed data including the target.
    out_dir : Path
        Output directory for the figure.
    sample_n : int
        Pair plots are O(n^2) to render; subsample for speed/readability
        on the full ~5,400-row training set.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    cols = ["age", "bmi", "sbp", "total_cholesterol", "hba1c"]
    cols = [c for c in cols if c in df.columns]
    plot_df = df[cols + [TARGET_COL]].copy()
    if len(plot_df) > sample_n:
        plot_df = plot_df.sample(sample_n, random_state=42)
    plot_df[TARGET_COL] = plot_df[TARGET_COL].map({0: "No CVD", 1: "CVD"})

    g = sns.pairplot(plot_df, hue=TARGET_COL, diag_kind="kde",
                      palette={"No CVD": "#4C72B0", "CVD": "#C44E52"}, plot_kws={"alpha": 0.5, "s": 15})
    g.fig.suptitle("Pairwise Feature Relationships by CVD Status", y=1.02)
    path = out_dir / "pairplot.png"
    g.fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(g.fig)
    return path


def plot_cholesterol_analysis(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Cholesterol-fraction comparison by CVD status.

    Parameters
    ----------
    df : pd.DataFrame
        Imputed data including the target and lipid columns.
    out_dir : Path
        Output directory for the figure.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    cols = ["total_cholesterol", "hdl_cholesterol", "ldl_cholesterol", "triglycerides"]
    cols = [c for c in cols if c in df.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 5))
    plot_df = df.copy()
    plot_df["CVD Status"] = plot_df[TARGET_COL].map({0: "No CVD", 1: "CVD"})
    for ax, col in zip(axes, cols):
        sns.boxplot(data=plot_df, x="CVD Status", y=col, hue="CVD Status", ax=ax,
                    palette={"No CVD": "#4C72B0", "CVD": "#C44E52"}, legend=False)
        ax.set_title(col.replace("_", " ").title())
    fig.suptitle("Lipid Profile by CVD Status", y=1.03, fontsize=14)
    fig.tight_layout()
    path = out_dir / "cholesterol_analysis.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_categorical_vs_target(
    df: pd.DataFrame, col: str, title: str, out_dir: Path = FIGURES_DIR
) -> Path:
    """Stacked-bar CVD prevalence by a categorical feature.

    Parameters
    ----------
    df : pd.DataFrame
        Imputed data including the target and ``col``.
    col : str
        Categorical column to break prevalence down by.
    title : str
        Plot title (e.g. "Diabetes vs CVD").
    out_dir : Path
        Output directory for the figure.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    prevalence = df.groupby(col)[TARGET_COL].agg(["mean", "count"]).reset_index()
    prevalence["mean"] *= 100
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(prevalence[col].astype(str), prevalence["mean"], color="#C44E52")
    for bar, n in zip(bars, prevalence["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"n={n}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("CVD Prevalence (%)")
    ax.set_title(title)
    fig.tight_layout()
    fname = title.lower().replace(" ", "_") + ".png"
    path = out_dir / fname
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_full_eda(out_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate every required EDA figure and save to ``out_dir``.

    Parameters
    ----------
    out_dir : Path
        Destination directory (created if missing).

    Returns
    -------
    list[Path]
        Paths to every figure produced.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_cohort = load_dataframe(PROCESSED_DATA_DIR / "clean_cohort.parquet")
    train = load_dataframe(PROCESSED_DATA_DIR / "train_unclipped.parquet")

    paths = []
    paths.append(plot_missing_values(clean_cohort, out_dir))
    paths.append(plot_correlation_heatmap(train, out_dir))
    paths.append(plot_target_distribution(train, out_dir))
    paths.append(plot_feature_distributions(train, out_dir))
    paths.append(plot_pairplot(train, out_dir))
    paths.append(plot_cholesterol_analysis(train, out_dir))
    paths.append(plot_categorical_vs_target(train, "diabetes", "Diabetes vs CVD", out_dir))
    paths.append(plot_categorical_vs_target(train, "smoking_status", "Smoking vs CVD", out_dir))

    logger.info("Generated %d EDA figures in %s", len(paths), out_dir)
    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_full_eda()
