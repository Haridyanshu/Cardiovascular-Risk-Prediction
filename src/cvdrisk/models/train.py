"""
train.py
========
Model training for all four required algorithms:
    1. Logistic Regression (baseline, scaled features)
    2. Random Forest        (unscaled features)
    3. XGBoost               (unscaled features)
    4. LightGBM              (unscaled features)

Each model is trained per the project spec's imbalance-handling
strategies (baseline / class_weight / SMOTE / SMOTE+class_weight) and
hyperparameter-tuned with Optuna against validation ROC-AUC.

Tree models intentionally receive UNSCALED features (tree splits are
scale-invariant); Logistic Regression receives the StandardScaler-scaled
features fit in ``cvdrisk.features.engineer.fit_scaler``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from cvdrisk.config import RANDOM_SEED

logger = logging.getLogger(__name__)


@dataclass
class TrainedModel:
    """Container bundling a fitted estimator with its identifying metadata.

    Attributes
    ----------
    name : str
        Model family name, e.g. "random_forest".
    imbalance_strategy : str
        Which imbalance-handling strategy produced the training data
        this model was fit on.
    estimator : Any
        The fitted sklearn-compatible estimator.
    best_params : dict
        Hyperparameters selected by tuning (empty dict if untuned).
    feature_names : list[str]
        Column order the estimator expects at predict time.
    """

    name: str
    imbalance_strategy: str
    estimator: Any
    best_params: dict
    feature_names: list[str]

    def predict_proba_positive(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(CVD=1) for each row, reindexing columns defensively.

        Parameters
        ----------
        X : pd.DataFrame
            Feature frame; columns are reindexed to ``self.feature_names``
            so column-order mismatches between splits can't silently
            corrupt predictions.

        Returns
        -------
        np.ndarray
            Positive-class probability per row.
        """
        X_aligned = X.reindex(columns=self.feature_names, fill_value=0)
        return self.estimator.predict_proba(X_aligned)[:, 1]


# --------------------------------------------------------------------------- 
# Logistic Regression
# --------------------------------------------------------------------------- 
def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    class_weight: dict[int, float] | None = None,
    C: float = 1.0,
    random_state: int = RANDOM_SEED,
) -> LogisticRegression:
    """Fit an L2-regularized Logistic Regression baseline.

    Parameters
    ----------
    X_train : pd.DataFrame
        SCALED training features (StandardScaler-transformed).
    y_train : pd.Series
        Training target.
    class_weight : dict[int, float], optional
        Per-class weights; ``None`` for baseline/SMOTE-only strategies.
    C : float
        Inverse regularization strength.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    LogisticRegression
        Fitted estimator.
    """
    model = LogisticRegression(
        C=C, class_weight=class_weight, max_iter=2000,
        random_state=random_state, solver="lbfgs",
    )
    model.fit(X_train, y_train)
    return model


# --------------------------------------------------------------------------- 
# Random Forest
# --------------------------------------------------------------------------- 
def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    class_weight: dict[int, float] | None = None,
    n_estimators: int = 300,
    max_depth: int | None = 10,
    min_samples_leaf: int = 5,
    random_state: int = RANDOM_SEED,
) -> RandomForestClassifier:
    """Fit a Random Forest classifier.

    Parameters
    ----------
    X_train : pd.DataFrame
        UNSCALED training features.
    y_train : pd.Series
        Training target.
    class_weight : dict[int, float], optional
        Per-class weights; ``None`` for baseline/SMOTE-only strategies.
    n_estimators : int
        Number of trees.
    max_depth : int, optional
        Max tree depth (None = unlimited, risk of overfitting on a
        ~5,400-row training set -- tuning typically pulls this down).
    min_samples_leaf : int
        Minimum samples per leaf (regularization against overfitting).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    RandomForestClassifier
        Fitted estimator.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, class_weight=class_weight,
        random_state=random_state, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


# --------------------------------------------------------------------------- 
# XGBoost
# --------------------------------------------------------------------------- 
def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    class_weight: dict[int, float] | None = None,
    n_estimators: int = 300,
    max_depth: int = 5,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    random_state: int = RANDOM_SEED,
):
    """Fit an XGBoost classifier.

    Requires the ``xgboost`` package (see requirements.txt).

    Parameters
    ----------
    X_train : pd.DataFrame
        UNSCALED training features.
    y_train : pd.Series
        Training target.
    class_weight : dict[int, float], optional
        If provided, converted to XGBoost's ``scale_pos_weight``
        (ratio of negative-class weight to positive-class weight),
        since XGBoost's sklearn API does not accept a full class_weight
        dict directly.
    n_estimators, max_depth, learning_rate, subsample, colsample_bytree : various
        Standard XGBoost hyperparameters, tunable via Optuna
        (see ``cvdrisk.models.tune``).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    xgboost.XGBClassifier
        Fitted estimator.

    Raises
    ------
    ImportError
        If xgboost is not installed.
    """
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "xgboost is required for this model. Install it with: pip install xgboost"
        ) from exc

    scale_pos_weight = 1.0
    if class_weight is not None:
        scale_pos_weight = class_weight[1] / class_weight[0]

    model = XGBClassifier(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
        subsample=subsample, colsample_bytree=colsample_bytree,
        scale_pos_weight=scale_pos_weight, eval_metric="auc",
        random_state=random_state, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


# --------------------------------------------------------------------------- 
# LightGBM
# --------------------------------------------------------------------------- 
def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    class_weight: dict[int, float] | None = None,
    n_estimators: int = 300,
    max_depth: int = -1,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    random_state: int = RANDOM_SEED,
):
    """Fit a LightGBM classifier.

    Requires the ``lightgbm`` package (see requirements.txt).

    Parameters
    ----------
    X_train : pd.DataFrame
        UNSCALED training features.
    y_train : pd.Series
        Training target.
    class_weight : dict[int, float], optional
        Passed directly to LightGBM's native ``class_weight`` argument.
    n_estimators, max_depth, num_leaves, learning_rate, subsample, colsample_bytree : various
        Standard LightGBM hyperparameters, tunable via Optuna.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    lightgbm.LGBMClassifier
        Fitted estimator.

    Raises
    ------
    ImportError
        If lightgbm is not installed.
    """
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise ImportError(
            "lightgbm is required for this model. Install it with: pip install lightgbm"
        ) from exc

    model = LGBMClassifier(
        n_estimators=n_estimators, max_depth=max_depth, num_leaves=num_leaves,
        learning_rate=learning_rate, subsample=subsample, colsample_bytree=colsample_bytree,
        class_weight=class_weight, random_state=random_state, n_jobs=-1, verbose=-1,
    )
    model.fit(X_train, y_train)
    return model


MODEL_TRAINERS: dict[str, Callable] = {
    "logistic_regression": train_logistic_regression,
    "random_forest": train_random_forest,
    "xgboost": train_xgboost,
    "lightgbm": train_lightgbm,
}

# Models that require unscaled (raw, tree-split-friendly) feature input.
TREE_MODELS = {"random_forest", "xgboost", "lightgbm"}


def quick_validation_score(
    estimator: Any, X_val: pd.DataFrame, y_val: pd.Series
) -> dict[str, float]:
    """Compute ROC-AUC and PR-AUC on a validation split for quick comparison.

    Parameters
    ----------
    estimator : Any
        Fitted sklearn-compatible classifier.
    X_val : pd.DataFrame
        Validation features (scaled or unscaled, matching what the
        estimator was trained on).
    y_val : pd.Series
        Validation target.

    Returns
    -------
    dict[str, float]
        {"roc_auc": ..., "pr_auc": ...}
    """
    proba = estimator.predict_proba(X_val)[:, 1]
    return {
        "roc_auc": roc_auc_score(y_val, proba),
        "pr_auc": average_precision_score(y_val, proba),
    }
