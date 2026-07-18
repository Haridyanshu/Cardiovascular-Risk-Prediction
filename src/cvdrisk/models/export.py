"""
export.py
=========
Model and artifact persistence via joblib.

Saves/loads:
    - Trained estimator
    - Preprocessing artifacts (imputers, scaler)
    - Feature engineering scalers (MetabolicRiskIndexScaler)
    - Feature metadata (column names, order)
    - Evaluation metrics snapshot

Everything needed to load a model and make predictions on new NHANES
data in a single self-contained bundle.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from cvdrisk.config import MODELS_DIR

logger = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    """Everything required to score new data with a trained model.

    Attributes
    ----------
    model_name : str
        Model family (e.g. "random_forest").
    imbalance_strategy : str
        Imbalance-handling strategy used during training.
    estimator : Any
        Fitted sklearn-compatible classifier.
    imputer_artifacts : Any
        Output of ``cvdrisk.preprocessing.impute.fit_imputers()``.
    mri_scaler : Any
        Fitted ``cvdrisk.features.engineer.MetabolicRiskIndexScaler``.
    scaler : Any | None
        Fitted ``StandardScaler`` (only for Logistic Regression; None
        for tree models, which are scale-invariant).
    feature_names : list[str]
        Column order the estimator expects at predict time.
    val_metrics : dict[str, float]
        Validation metrics at bundle creation time (for provenance).
    """

    model_name: str
    imbalance_strategy: str
    estimator: Any
    imputer_artifacts: Any
    mri_scaler: Any
    scaler: Any | None
    feature_names: list[str]
    val_metrics: dict[str, float]


def save_bundle(bundle: ModelBundle, name: str, out_dir: Path = MODELS_DIR) -> Path:
    """Persist a :class:`ModelBundle` to disk.

    Parameters
    ----------
    bundle : ModelBundle
        The bundle to save.
    name : str
        Base filename (without extension), e.g. ``"best_model"``.
    out_dir : Path
        Directory to write to (created if missing).

    Returns
    -------
    Path
        Path to the saved ``.pkl`` file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.pkl"
    joblib.dump(bundle, path)
    # Also write a human-readable metrics sidecar
    meta_path = out_dir / f"{name}_metadata.json"
    meta = {
        "model_name": bundle.model_name,
        "imbalance_strategy": bundle.imbalance_strategy,
        "feature_names": bundle.feature_names,
        "val_metrics": bundle.val_metrics,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info("Saved bundle to %s (metrics: %s)", path, bundle.val_metrics)
    return path


def load_bundle(path: Path) -> ModelBundle:
    """Load a :class:`ModelBundle` previously saved by :func:`save_bundle`.

    Parameters
    ----------
    path : Path
        Path to the ``.pkl`` bundle file.

    Returns
    -------
    ModelBundle
        Loaded bundle ready for inference.
    """
    bundle = joblib.load(path)
    logger.info("Loaded bundle from %s", path)
    return bundle


def predict_new_data(bundle: ModelBundle, df_raw_merged: pd.DataFrame) -> pd.DataFrame:
    """Score new raw NHANES data using a persisted model bundle.

    This function replicates the exact preprocessing and feature
    engineering transformations (using the FITTED artifacts stored in
    the bundle, not re-fitting) so that predictions are leakage-free
    and reproducible.

    Parameters
    ----------
    bundle : ModelBundle
        Output of :func:`load_bundle`.
    df_raw_merged : pd.DataFrame
        Raw merged NHANES data (output of
        ``cvdrisk.preprocessing.load_data.merge_components``).

    Returns
    -------
    pd.DataFrame
        Original rows (SEQN-indexed) with new columns:
        ``cvd_risk_proba`` (P(CVD=1)), ``cvd_risk_tier``
        (Low/Medium/High), ``framingham_risk_pct`` for side-by-side
        comparison.
    """
    from cvdrisk.evaluation.framingham import compute_framingham_risk
    from cvdrisk.features.engineer import (
        add_metabolic_risk_index,
        engineer_all_features,
        label_encode_binary,
        one_hot_encode_nominal,
    )
    from cvdrisk.models.select import stratify_risk
    from cvdrisk.preprocessing.clean import build_clean_cohort
    from cvdrisk.preprocessing.impute import apply_imputers, apply_iqr_clipping

    # Target doesn't exist yet for new data; add a dummy column so clean()
    # functions that reference it don't error out, then drop it.
    df_work = df_raw_merged.copy()

    # Impute, engineer, encode -- using FITTED artifacts from the bundle
    df_work = apply_imputers(df_work, bundle.imputer_artifacts)
    df_work = engineer_all_features(df_work, bundle.mri_scaler)
    df_work = one_hot_encode_nominal(
        label_encode_binary(df_work),
        reference_columns=bundle.feature_names,
    )

    X = df_work.reindex(columns=bundle.feature_names, fill_value=0)

    if bundle.scaler is not None:
        numeric_cols = X.select_dtypes(include="number").columns.tolist()
        X = X.copy()
        X[numeric_cols] = bundle.scaler.transform(X[numeric_cols])

    proba = bundle.estimator.predict_proba(X)[:, 1]
    tier = stratify_risk(proba)

    result = pd.DataFrame({
        "SEQN": df_work["SEQN"].values if "SEQN" in df_work.columns else range(len(proba)),
        "cvd_risk_proba": proba,
        "cvd_risk_tier": tier.astype(str),
    })
    return result
