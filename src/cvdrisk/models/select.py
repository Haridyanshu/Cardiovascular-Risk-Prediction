"""
select.py
=========
Automatic best-model selection (primary metric: ROC-AUC, tie-break:
PR-AUC, per the project spec) and clinical risk stratification
(Low/Medium/High) from predicted probabilities.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def select_best_model(results: dict[str, dict[str, float]]) -> str:
    """Pick the best {model}_{imbalance_strategy} key by ROC-AUC, then PR-AUC.

    Parameters
    ----------
    results : dict[str, dict[str, float]]
        Mapping of model identifier to its validation metrics dict
        (must contain "roc_auc" and "pr_auc" keys).

    Returns
    -------
    str
        The key of the best-performing model/strategy combination.
    """
    if not results:
        raise ValueError("results is empty; nothing to select from.")

    ranked = sorted(
        results.items(),
        key=lambda kv: (kv[1]["roc_auc"], kv[1]["pr_auc"]),
        reverse=True,
    )
    best_key, best_metrics = ranked[0]
    logger.info(
        "Best model: %s (ROC-AUC=%.4f, PR-AUC=%.4f)",
        best_key, best_metrics["roc_auc"], best_metrics["pr_auc"],
    )
    return best_key


def stratify_risk(
    y_proba: np.ndarray, low_threshold: float = 0.05, high_threshold: float = 0.20
) -> pd.Series:
    """Bucket predicted probabilities into clinical Low/Medium/High risk tiers.

    Thresholds default to the commonly used ASCVD-style cut points
    (<5% low, 5-20% intermediate/medium, >20% high 10-year risk), which
    are also consistent with the Framingham risk-category convention
    used elsewhere in this project, making the ML and Framingham
    stratifications directly comparable.

    Parameters
    ----------
    y_proba : np.ndarray
        Predicted probability of CVD (0-1 scale).
    low_threshold : float, default 0.05
        Upper bound (exclusive) of the "Low" tier.
    high_threshold : float, default 0.20
        Lower bound (inclusive) of the "High" tier.

    Returns
    -------
    pd.Series
        Categorical series in {"Low", "Medium", "High"}.
    """
    y_proba = np.asarray(y_proba)
    bins = [-np.inf, low_threshold, high_threshold, np.inf]
    labels = ["Low", "Medium", "High"]
    return pd.cut(y_proba, bins=bins, labels=labels)


def risk_stratification_table(y_true: np.ndarray, risk_tier: pd.Series) -> pd.DataFrame:
    """Observed CVD prevalence within each predicted risk tier.

    Used to validate that the stratification is well-calibrated in
    practice: prevalence should increase monotonically from Low to High.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels.
    risk_tier : pd.Series
        Output of :func:`stratify_risk`.

    Returns
    -------
    pd.DataFrame
        Columns: risk_tier, n, n_cvd_positive, observed_prevalence_pct.
    """
    df = pd.DataFrame({"risk_tier": risk_tier, "cvd": np.asarray(y_true)})
    summary = df.groupby("risk_tier", observed=True).agg(
        n=("cvd", "size"), n_cvd_positive=("cvd", "sum")
    ).reset_index()
    summary["observed_prevalence_pct"] = round(
        100 * summary["n_cvd_positive"] / summary["n"], 2
    )
    return summary
