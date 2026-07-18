"""
tune.py
=======
Hyperparameter tuning via Optuna, optimizing validation ROC-AUC (the
project's stated primary model-selection metric) for each of the four
model families.

Each ``tune_*`` function returns the best hyperparameter dict found;
callers then re-fit the corresponding ``cvdrisk.models.train.train_*``
function with those parameters on the full training data (and, for the
final model, optionally on train+val before evaluating on the held-out
test set -- see ``cvdrisk.models.select``).
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.metrics import roc_auc_score

from cvdrisk.config import RANDOM_SEED

logger = logging.getLogger(__name__)

N_TRIALS_DEFAULT = 50


def _require_optuna():
    """Import optuna lazily with a clear, actionable error if missing.

    Returns
    -------
    module
        The imported ``optuna`` module.

    Raises
    ------
    ImportError
        If optuna is not installed.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        return optuna
    except ImportError as exc:
        raise ImportError(
            "optuna is required for hyperparameter tuning. Install it with: "
            "pip install optuna"
        ) from exc


def tune_logistic_regression(
    X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series,
    n_trials: int = N_TRIALS_DEFAULT, random_state: int = RANDOM_SEED,
) -> dict:
    """Tune Logistic Regression's regularization strength C via Optuna.

    Parameters
    ----------
    X_train, y_train : pd.DataFrame, pd.Series
        SCALED training data.
    X_val, y_val : pd.DataFrame, pd.Series
        SCALED validation data, used as the tuning objective.
    n_trials : int
        Number of Optuna trials.
    random_state : int
        Seed for the Optuna sampler and the model.

    Returns
    -------
    dict
        Best hyperparameters, e.g. {"C": 0.43}.
    """
    optuna = _require_optuna()
    from cvdrisk.models.train import train_logistic_regression

    def objective(trial):
        C = trial.suggest_float("C", 1e-3, 1e2, log=True)
        model = train_logistic_regression(X_train, y_train, C=C, random_state=random_state)
        proba = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, proba)

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info("LogReg best ROC-AUC=%.4f, params=%s", study.best_value, study.best_params)
    return study.best_params


def tune_random_forest(
    X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series,
    n_trials: int = N_TRIALS_DEFAULT, random_state: int = RANDOM_SEED,
) -> dict:
    """Tune Random Forest hyperparameters via Optuna.

    Parameters
    ----------
    X_train, y_train : pd.DataFrame, pd.Series
        UNSCALED training data.
    X_val, y_val : pd.DataFrame, pd.Series
        UNSCALED validation data, used as the tuning objective.
    n_trials : int
        Number of Optuna trials.
    random_state : int
        Seed for the Optuna sampler and the model.

    Returns
    -------
    dict
        Best hyperparameters (n_estimators, max_depth, min_samples_leaf,
        max_features).
    """
    optuna = _require_optuna()
    from cvdrisk.models.train import train_random_forest

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        }
        model = train_random_forest(X_train, y_train, random_state=random_state, **params)
        proba = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, proba)

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info("RandomForest best ROC-AUC=%.4f, params=%s", study.best_value, study.best_params)
    return study.best_params


def tune_xgboost(
    X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series,
    n_trials: int = N_TRIALS_DEFAULT, random_state: int = RANDOM_SEED,
) -> dict:
    """Tune XGBoost hyperparameters via Optuna.

    Parameters
    ----------
    X_train, y_train : pd.DataFrame, pd.Series
        UNSCALED training data.
    X_val, y_val : pd.DataFrame, pd.Series
        UNSCALED validation data, used as the tuning objective.
    n_trials : int
        Number of Optuna trials.
    random_state : int
        Seed for the Optuna sampler and the model.

    Returns
    -------
    dict
        Best hyperparameters (n_estimators, max_depth, learning_rate,
        subsample, colsample_bytree).
    """
    optuna = _require_optuna()
    from cvdrisk.models.train import train_xgboost

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        model = train_xgboost(X_train, y_train, random_state=random_state, **params)
        proba = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, proba)

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info("XGBoost best ROC-AUC=%.4f, params=%s", study.best_value, study.best_params)
    return study.best_params


def tune_lightgbm(
    X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series,
    n_trials: int = N_TRIALS_DEFAULT, random_state: int = RANDOM_SEED,
) -> dict:
    """Tune LightGBM hyperparameters via Optuna.

    Parameters
    ----------
    X_train, y_train : pd.DataFrame, pd.Series
        UNSCALED training data.
    X_val, y_val : pd.DataFrame, pd.Series
        UNSCALED validation data, used as the tuning objective.
    n_trials : int
        Number of Optuna trials.
    random_state : int
        Seed for the Optuna sampler and the model.

    Returns
    -------
    dict
        Best hyperparameters (n_estimators, num_leaves, learning_rate,
        subsample, colsample_bytree).
    """
    optuna = _require_optuna()
    from cvdrisk.models.train import train_lightgbm

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 7, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        model = train_lightgbm(X_train, y_train, random_state=random_state, **params)
        proba = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, proba)

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info("LightGBM best ROC-AUC=%.4f, params=%s", study.best_value, study.best_params)
    return study.best_params


TUNERS = {
    "logistic_regression": tune_logistic_regression,
    "random_forest": tune_random_forest,
    "xgboost": tune_xgboost,
    "lightgbm": tune_lightgbm,
}
