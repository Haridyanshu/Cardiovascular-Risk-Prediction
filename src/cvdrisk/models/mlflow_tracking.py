"""
mlflow_tracking.py
===================
MLflow experiment tracking integration.

Wraps the training + evaluation pipeline in MLflow run contexts so every
experiment is fully logged and reproducible from the UI or programmatically.

If mlflow is not installed, every function in this module raises a clear
ImportError pointing to the install command, so the main pipeline can
still run without tracking if needed.

Usage (from the main training script):

    from cvdrisk.models.mlflow_tracking import start_run, log_model_run

    with start_run(experiment_name="cvdrisk_nhanes_2021_2023"):
        metrics = compute_all_metrics(y_test, proba)
        log_model_run(
            run_name="random_forest_class_weight",
            params=best_params,
            metrics=metrics,
            estimator=rf_model,
            feature_names=feature_names,
        )
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

from cvdrisk.config import MODELS_DIR, RANDOM_SEED

logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "cvdrisk_nhanes_2021_2023"


def _require_mlflow():
    """Import mlflow lazily with a clear, actionable error if missing."""
    try:
        import mlflow
        return mlflow
    except ImportError as exc:
        raise ImportError(
            "mlflow is required for experiment tracking. Install it with: "
            "pip install mlflow"
        ) from exc


@contextmanager
def start_run(
    experiment_name: str = EXPERIMENT_NAME, run_name: str | None = None
) -> Generator[Any, None, None]:
    """Context manager that creates/uses an MLflow experiment and active run.

    Parameters
    ----------
    experiment_name : str
        MLflow experiment name; created if it doesn't exist.
    run_name : str, optional
        Descriptive run name for the MLflow UI.

    Yields
    ------
    mlflow.ActiveRun
        The active MLflow run, inside the context.

    Example
    -------
    >>> with start_run(run_name="rf_class_weight_optuna") as run:
    ...     mlflow.log_metric("roc_auc", 0.87)
    """
    mlflow = _require_mlflow()
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("random_seed", RANDOM_SEED)
        yield run


def log_model_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    estimator: Any,
    feature_names: list[str],
    ci: dict[str, float] | None = None,
    experiment_name: str = EXPERIMENT_NAME,
) -> None:
    """Log a complete model training run to MLflow.

    Parameters
    ----------
    run_name : str
        Descriptive name for the run (e.g. "xgboost_smote_class_weight").
    params : dict[str, Any]
        Hyperparameter dict to log (``mlflow.log_params``).
    metrics : dict[str, float]
        Evaluation metrics (``mlflow.log_metrics``).
    estimator : Any
        Fitted sklearn-compatible estimator (logged as ``mlflow.sklearn``
        model artifact).
    feature_names : list[str]
        Column names, logged as a tag for traceability.
    ci : dict[str, float], optional
        Bootstrap confidence interval dict; logged as additional metrics
        if provided (``roc_auc_ci_lower``, ``roc_auc_ci_upper``).
    experiment_name : str
        MLflow experiment name.
    """
    mlflow = _require_mlflow()

    with start_run(experiment_name=experiment_name, run_name=run_name) as _:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if ci:
            mlflow.log_metrics({
                "roc_auc_ci_lower": ci["ci_lower"],
                "roc_auc_ci_upper": ci["ci_upper"],
            })
        mlflow.set_tag("feature_names", ",".join(feature_names[:10]) + "...")
        mlflow.set_tag("n_features", len(feature_names))

        try:
            model_type = type(estimator).__name__
            if model_type == "XGBClassifier":
                import mlflow.xgboost
                mlflow.xgboost.log_model(estimator, name="model")
            elif model_type == "LGBMClassifier":
                import mlflow.lightgbm
                mlflow.lightgbm.log_model(estimator, name="model")
            else:
                import mlflow.sklearn
                mlflow.sklearn.log_model(estimator, name="model")
        except Exception as e:
            logger.warning("Could not log model artifact: %s", e)

    logger.info("Logged MLflow run '%s': metrics=%s", run_name, metrics)
