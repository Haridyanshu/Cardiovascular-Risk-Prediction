"""
metrics.py
==========
Classification evaluation metrics required by the project specification:
accuracy, precision, recall, F1, ROC-AUC, PR-AUC, MCC, balanced accuracy,
plus bootstrap confidence intervals for ROC-AUC.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from cvdrisk.config import RANDOM_SEED

logger = logging.getLogger(__name__)


def compute_all_metrics(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Compute the full required metric suite at a given decision threshold.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels.
    y_proba : np.ndarray
        Predicted probability of the positive class.
    threshold : float, default 0.5
        Probability cutoff for converting to hard predictions for the
        threshold-dependent metrics (accuracy, precision, recall, F1,
        MCC, balanced accuracy). ROC-AUC and PR-AUC are threshold-free.

    Returns
    -------
    dict[str, float]
        Keys: accuracy, precision, recall, f1, roc_auc, pr_auc, mcc,
        balanced_accuracy.
    """
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def bootstrap_roc_auc_ci(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = RANDOM_SEED,
) -> dict[str, float]:
    """Compute a bootstrap confidence interval for ROC-AUC.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels.
    y_proba : np.ndarray
        Predicted probability of the positive class.
    n_bootstrap : int
        Number of bootstrap resamples.
    confidence : float
        Confidence level (e.g. 0.95 for a 95% CI).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    dict[str, float]
        {"point_estimate", "ci_lower", "ci_upper", "n_bootstrap"}.
        Resamples that happen to contain only one class are skipped
        (ROC-AUC is undefined for a single class) and do not count
        toward ``n_bootstrap``.
    """
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    n = len(y_true)

    point_estimate = roc_auc_score(y_true, y_proba)
    scores = []
    attempts = 0
    max_attempts = n_bootstrap * 3  # guard against pathological all-one-class data
    while len(scores) < n_bootstrap and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], y_proba[idx]))

    alpha = 1 - confidence
    lower = float(np.percentile(scores, 100 * alpha / 2))
    upper = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return {
        "point_estimate": float(point_estimate),
        "ci_lower": lower,
        "ci_upper": upper,
        "n_bootstrap": len(scores),
    }


def model_comparison_table(
    results: dict[str, dict[str, float]]
) -> pd.DataFrame:
    """Assemble a tidy comparison table from {model_name: metrics_dict}.

    Parameters
    ----------
    results : dict[str, dict[str, float]]
        Mapping of model identifier (e.g. "xgboost_smote_class_weight")
        to its metrics dict from :func:`compute_all_metrics`.

    Returns
    -------
    pd.DataFrame
        One row per model, sorted by ROC-AUC descending.
    """
    df = pd.DataFrame(results).T
    if "roc_auc" in df.columns:
        df = df.sort_values("roc_auc", ascending=False)
    return df.round(4)
