"""
plots.py
========
Evaluation visualizations: ROC curves, Precision-Recall curves,
confusion matrices, and calibration curves -- for single models and for
multi-model overlay comparisons.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from cvdrisk.config import FIGURES_DIR

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")


def plot_roc_curves(
    model_probas: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path = FIGURES_DIR / "roc_curves.png",
    title: str = "ROC Curves",
) -> Path:
    """Overlay ROC curves for multiple models on one figure.

    Parameters
    ----------
    model_probas : dict[str, tuple[np.ndarray, np.ndarray]]
        Mapping {model_name: (y_true, y_proba)}.
    out_path : Path
        Output file path.
    title : str
        Plot title.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (y_true, y_proba) in model_probas.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        from sklearn.metrics import auc as sk_auc
        auc_val = sk_auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pr_curves(
    model_probas: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path = FIGURES_DIR / "pr_curves.png",
    title: str = "Precision-Recall Curves",
) -> Path:
    """Overlay Precision-Recall curves for multiple models on one figure.

    Parameters
    ----------
    model_probas : dict[str, tuple[np.ndarray, np.ndarray]]
        Mapping {model_name: (y_true, y_proba)}.
    out_path : Path
        Output file path.
    title : str
        Plot title.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    from sklearn.metrics import average_precision_score

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (y_true, y_proba) in model_probas.items():
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        ap = average_precision_score(y_true, y_proba)
        ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    prevalence = next(iter(model_probas.values()))[0].mean()
    ax.axhline(prevalence, color="k", linestyle="--", alpha=0.4, label=f"Baseline (prevalence={prevalence:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str,
    out_path: Path | None = None,
) -> Path:
    """Plot a single model's confusion matrix as an annotated heatmap.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels.
    y_pred : np.ndarray
        Hard binary predictions (post-threshold).
    model_name : str
        Used in the title and default filename.
    out_path : Path, optional
        Output file path; defaults to
        ``FIGURES_DIR / f"confusion_matrix_{model_name}.png"``.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    if out_path is None:
        safe_name = model_name.lower().replace(" ", "_")
        out_path = FIGURES_DIR / f"confusion_matrix_{safe_name}.png"

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No CVD", "CVD"], yticklabels=["No CVD", "CVD"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix: {model_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_calibration_curves(
    model_probas: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path = FIGURES_DIR / "calibration_curves.png",
    n_bins: int = 10,
    title: str = "Calibration Curves",
) -> Path:
    """Overlay calibration (reliability) curves for multiple models.

    Parameters
    ----------
    model_probas : dict[str, tuple[np.ndarray, np.ndarray]]
        Mapping {model_name: (y_true, y_proba)}.
    out_path : Path
        Output file path.
    n_bins : int
        Number of probability bins.
    title : str
        Plot title.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (y_true, y_proba) in model_probas.items():
        frac_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=n_bins, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfectly calibrated")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
