"""
imbalance.py
============
Class-imbalance handling strategies, compared head-to-head per the
project specification:

    1. Baseline          -- no rebalancing
    2. Class weights      -- inverse-frequency sample/class weighting
    3. SMOTE               -- synthetic minority oversampling (train split only)
    4. SMOTE + class weights -- both combined

SMOTE is applied ONLY to the training split, fit after train/val/test
splitting and after imputation/encoding (so synthetic points are
generated in fully-numeric feature space), and NEVER to validation or
test data, which must reflect the true real-world class distribution
for honest evaluation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from cvdrisk.config import RANDOM_SEED, TARGET_COL

logger = logging.getLogger(__name__)

IMBALANCE_STRATEGIES = ("baseline", "class_weight", "smote", "smote_class_weight")


def compute_balanced_class_weights(y: pd.Series) -> dict[int, float]:
    """Compute inverse-frequency class weights for binary classification.

    Parameters
    ----------
    y : pd.Series
        Binary target (0/1).

    Returns
    -------
    dict[int, float]
        Mapping {0: weight_for_negative, 1: weight_for_positive},
        directly usable as ``class_weight=`` in sklearn/XGBoost/LightGBM
        estimators that accept a dict.
    """
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    weight_map = dict(zip(classes.tolist(), weights.tolist()))
    logger.info("Balanced class weights: %s", weight_map)
    return weight_map


def apply_smote(
    X_train: pd.DataFrame, y_train: pd.Series, random_state: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply SMOTE oversampling to the training split only.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features (fully numeric -- post encoding/scaling).
    y_train : pd.Series
        Training binary target.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    (X_resampled, y_resampled) : tuple[pd.DataFrame, pd.Series]
        Training data with synthetic minority-class samples added so
        both classes are balanced 1:1.

    Raises
    ------
    ImportError
        If ``imbalanced-learn`` is not installed. Install it via
        ``pip install imbalanced-learn`` (see requirements.txt).
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError as exc:
        raise ImportError(
            "imbalanced-learn is required for SMOTE. Install it with: "
            "pip install imbalanced-learn"
        ) from exc

    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    logger.info(
        "SMOTE: %d -> %d training rows (class balance now %s)",
        len(X_train), len(X_res), pd.Series(y_res).value_counts().to_dict(),
    )
    return X_res, y_res


@dataclass
class ImbalanceConfig:
    """Bundle describing how to prepare training data + fit kwargs for a
    given imbalance-handling strategy, so a single training loop can
    iterate over all four strategies uniformly.

    Attributes
    ----------
    strategy : str
        One of :data:`IMBALANCE_STRATEGIES`.
    X_train : pd.DataFrame
        (Possibly SMOTE-resampled) training features.
    y_train : pd.Series
        (Possibly SMOTE-resampled) training target.
    class_weight : dict[int, float] | None
        Class weight dict to pass to the estimator's ``class_weight``
        argument, or ``None`` if not applicable to this strategy.
    """

    strategy: str
    X_train: pd.DataFrame
    y_train: pd.Series
    class_weight: dict[int, float] | None


def build_imbalance_configs(
    X_train: pd.DataFrame, y_train: pd.Series, random_state: int = RANDOM_SEED
) -> dict[str, ImbalanceConfig]:
    """Build all four imbalance-handling configurations from one training split.

    Parameters
    ----------
    X_train : pd.DataFrame
        Original (non-resampled) training features.
    y_train : pd.Series
        Original (non-resampled) training target.
    random_state : int
        Seed for reproducibility (used by SMOTE).

    Returns
    -------
    dict[str, ImbalanceConfig]
        Keyed by strategy name; each value carries the training data
        and class_weight argument appropriate for that strategy.
    """
    class_weights = compute_balanced_class_weights(y_train)
    X_smote, y_smote = apply_smote(X_train, y_train, random_state)

    return {
        "baseline": ImbalanceConfig("baseline", X_train, y_train, None),
        "class_weight": ImbalanceConfig("class_weight", X_train, y_train, class_weights),
        "smote": ImbalanceConfig("smote", X_smote, y_smote, None),
        "smote_class_weight": ImbalanceConfig(
            "smote_class_weight", X_smote, y_smote, class_weights
        ),
    }
