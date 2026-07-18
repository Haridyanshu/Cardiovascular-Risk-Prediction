"""
statistical_tests.py
=====================
Statistical significance testing for comparing two classifiers' (or a
classifier vs. Framingham's) performance on the same test set:

    - DeLong's test: compares two correlated ROC-AUCs (Hanley-style
      structural-components implementation, no external stats package
      required beyond numpy/scipy).
    - McNemar's test: compares paired binary predictions' discordant
      error rates between two models (uses ``statsmodels`` if available,
      otherwise falls back to a manual chi-square/exact-binomial
      computation so this module has no hard external dependency).
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- 
# DeLong's test for two correlated ROC-AUCs
# --------------------------------------------------------------------------- 
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute midranks, used internally by the DeLong covariance estimator.

    Parameters
    ----------
    x : np.ndarray
        1-D array of scores to rank (ties receive the average rank).

    Returns
    -------
    np.ndarray
        Midranks, same length and order as ``x``.
    """
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute AUC and its DeLong structural-component variance for one model.

    Implements the fast O(N log N) DeLong covariance estimator
    (Sun & Xu, 2014), which is algebraically equivalent to the original
    DeLong et al. (1988) U-statistic formulation.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels (0/1).
    y_scores : np.ndarray
        Predicted scores/probabilities.

    Returns
    -------
    (auc, cov) : tuple[float, np.ndarray]
        Point estimate of AUC and the 1x1... actually returns the
        structural components needed for covariance with another model
        (see :func:`delong_roc_test`).
    """
    pos = y_scores[y_true == 1]
    neg = y_scores[y_true == 0]
    m, n = len(pos), len(neg)

    tx = _compute_midrank(pos)
    ty = _compute_midrank(neg)
    tz = _compute_midrank(np.concatenate([pos, neg]))

    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m

    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    return auc, v01, v10


def delong_roc_test(
    y_true: np.ndarray, y_scores_a: np.ndarray, y_scores_b: np.ndarray
) -> dict[str, float]:
    """DeLong's test for the difference between two correlated ROC-AUCs.

    Use this to test whether one model's ROC-AUC is statistically
    significantly different from another's (e.g. ML model vs.
    Framingham), evaluated on the SAME test set (the paired/correlated
    structure is what makes DeLong's test more powerful than treating
    the two AUCs as independent).

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels, shared by both models.
    y_scores_a : np.ndarray
        Predicted scores/probabilities from model A.
    y_scores_b : np.ndarray
        Predicted scores/probabilities from model B.

    Returns
    -------
    dict[str, float]
        {"auc_a", "auc_b", "auc_difference", "z_statistic", "p_value"}.
    """
    y_true = np.asarray(y_true)
    auc_a, v01_a, v10_a = _fast_delong(y_true, np.asarray(y_scores_a))
    auc_b, v01_b, v10_b = _fast_delong(y_true, np.asarray(y_scores_b))

    m = len(v01_a)  # number of positives
    n = len(v10_a)  # number of negatives

    s01 = np.cov(np.vstack([v01_a, v01_b])) / m
    s10 = np.cov(np.vstack([v10_a, v10_b])) / n
    s = s01 + s10

    auc_diff = auc_a - auc_b
    var_diff = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    var_diff = max(var_diff, 1e-12)  # numerical floor against exact-zero variance

    z = auc_diff / np.sqrt(var_diff)
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    return {
        "auc_a": float(auc_a),
        "auc_b": float(auc_b),
        "auc_difference": float(auc_diff),
        "z_statistic": float(z),
        "p_value": float(p_value),
    }


# --------------------------------------------------------------------------- 
# McNemar's test for paired binary predictions
# --------------------------------------------------------------------------- 
def mcnemar_test(
    y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray, exact: bool = True
) -> dict[str, float]:
    """McNemar's test on two models' paired binary predictions.

    Tests whether the two models' DISCORDANT errors (cases where exactly
    one model is wrong) are symmetric. A small p-value indicates the
    models' error patterns differ systematically, not just their
    aggregate accuracy.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels.
    y_pred_a : np.ndarray
        Hard binary predictions from model A (post-threshold).
    y_pred_b : np.ndarray
        Hard binary predictions from model B (post-threshold).
    exact : bool, default True
        Use the exact binomial test (recommended when the discordant
        count b+c < 25, per standard McNemar guidance); otherwise use
        the chi-square approximation with continuity correction.

    Returns
    -------
    dict[str, float]
        {"n_a_correct_b_wrong", "n_a_wrong_b_correct", "statistic",
        "p_value", "test_type"}.
    """
    y_true = np.asarray(y_true)
    a_correct = (np.asarray(y_pred_a) == y_true)
    b_correct = (np.asarray(y_pred_b) == y_true)

    n_a_correct_b_wrong = int(np.sum(a_correct & ~b_correct))
    n_a_wrong_b_correct = int(np.sum(~a_correct & b_correct))
    n_discordant = n_a_correct_b_wrong + n_a_wrong_b_correct

    if exact or n_discordant < 25:
        p_value = float(
            2 * stats.binom.cdf(min(n_a_correct_b_wrong, n_a_wrong_b_correct), n_discordant, 0.5)
        ) if n_discordant > 0 else 1.0
        p_value = min(p_value, 1.0)
        statistic = float(min(n_a_correct_b_wrong, n_a_wrong_b_correct))
        test_type = "exact_binomial"
    else:
        statistic = (abs(n_a_correct_b_wrong - n_a_wrong_b_correct) - 1) ** 2 / n_discordant
        p_value = float(1 - stats.chi2.cdf(statistic, df=1))
        test_type = "chi_square_continuity_corrected"

    return {
        "n_a_correct_b_wrong": n_a_correct_b_wrong,
        "n_a_wrong_b_correct": n_a_wrong_b_correct,
        "statistic": float(statistic),
        "p_value": p_value,
        "test_type": test_type,
    }
