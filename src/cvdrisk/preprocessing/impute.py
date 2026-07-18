"""
impute.py
=========
Missing-value imputation and IQR-based outlier treatment.

Per the project specification:
    - Numerical features  -> median imputation
    - Categorical features -> most-frequent (mode) imputation
    - Outliers detected via IQR; both a clipped and an unclipped version
      of the dataset are produced so models can be compared with and
      without outlier clipping.

All imputers are fit ONLY on the training split and applied to
validation/test to avoid data leakage; this module exposes fit/transform
separately for that reason rather than a single fit_transform on the
whole dataset.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)

NUMERIC_FEATURES = [
    "age", "bmi", "waist_circumference", "weight_kg", "height_cm",
    "total_cholesterol", "hdl_cholesterol", "ldl_cholesterol", "triglycerides",
    "hba1c", "fasting_glucose", "insulin", "hscrp", "sbp", "dbp",
    "sedentary_minutes",
]
CATEGORICAL_FEATURES = [
    "sex", "race_ethnicity", "smoking_status",
    "diabetes", "hypertension", "high_cholesterol_dx",
]


@dataclass
class ImputationArtifacts:
    """Container for fitted imputers, returned so they can be persisted
    with :mod:`joblib` alongside the trained model for inference-time use.

    Attributes
    ----------
    numeric_imputer : SimpleImputer
        Fitted median imputer for ``numeric_cols``.
    categorical_imputer : SimpleImputer
        Fitted most-frequent imputer for ``categorical_cols``.
    numeric_cols : list[str]
        Numeric columns the imputers were fit on, in order.
    categorical_cols : list[str]
        Categorical columns the imputers were fit on, in order.
    """

    numeric_imputer: SimpleImputer
    categorical_imputer: SimpleImputer
    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)


def fit_imputers(
    df_train: pd.DataFrame,
    numeric_cols: list[str] = NUMERIC_FEATURES,
    categorical_cols: list[str] = CATEGORICAL_FEATURES,
) -> ImputationArtifacts:
    """Fit median/most-frequent imputers on the training split only.

    Parameters
    ----------
    df_train : pd.DataFrame
        Training split. Imputation statistics (medians, modes) are
        learned exclusively from this data.
    numeric_cols : list[str]
        Numeric columns to impute by median.
    categorical_cols : list[str]
        Categorical columns to impute by most-frequent value.

    Returns
    -------
    ImputationArtifacts
        Fitted imputers ready to ``.transform()`` any split.
    """
    numeric_cols = [c for c in numeric_cols if c in df_train.columns]
    categorical_cols = [c for c in categorical_cols if c in df_train.columns]

    num_imputer = SimpleImputer(strategy="median")
    num_imputer.fit(df_train[numeric_cols])

    cat_imputer = SimpleImputer(strategy="most_frequent")
    cat_imputer.fit(df_train[categorical_cols])

    logger.info(
        "Fitted imputers on %d training rows: %d numeric cols (median), "
        "%d categorical cols (mode)",
        len(df_train), len(numeric_cols), len(categorical_cols),
    )
    return ImputationArtifacts(num_imputer, cat_imputer, numeric_cols, categorical_cols)


def apply_imputers(df: pd.DataFrame, artifacts: ImputationArtifacts) -> pd.DataFrame:
    """Apply previously-fitted imputers to any split (train/val/test).

    Parameters
    ----------
    df : pd.DataFrame
        Data to impute. Must contain the same columns the imputers were
        fit on.
    artifacts : ImputationArtifacts
        Output of :func:`fit_imputers`.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with missing values filled in-place for the
        configured numeric/categorical columns. Other columns
        (identifiers, target) pass through unchanged.
    """
    out = df.copy()
    out[artifacts.numeric_cols] = artifacts.numeric_imputer.transform(out[artifacts.numeric_cols])
    out[artifacts.categorical_cols] = artifacts.categorical_imputer.transform(
        out[artifacts.categorical_cols]
    )
    return out


def compute_iqr_bounds(
    df_train: pd.DataFrame,
    cols: list[str] = NUMERIC_FEATURES,
    k: float = 1.5,
    df_train_observed: pd.DataFrame | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute IQR-based outlier bounds from the training split.

    Parameters
    ----------
    df_train : pd.DataFrame
        Training split. Used directly if ``df_train_observed`` is not
        supplied.
    cols : list[str]
        Numeric columns to compute bounds for.
    k : float, default 1.5
        IQR multiplier; the classic Tukey fence uses 1.5.
    df_train_observed : pd.DataFrame, optional
        If provided, quantiles are computed from this (pre-imputation)
        frame instead of ``df_train``. This matters for features with
        heavy structural missingness (e.g. fasting-subsample labs like
        insulin/LDL/triglycerides/glucose, ~60% missing): computing
        quantiles AFTER median imputation collapses Q1=Q3=median for
        such columns, producing a degenerate zero-width IQR. Passing the
        pre-imputation frame avoids this; NaNs are skipped automatically
        by ``pd.Series.quantile``.

    Returns
    -------
    dict[str, tuple[float, float]]
        Mapping of column -> (lower_bound, upper_bound).
    """
    source = df_train_observed if df_train_observed is not None else df_train
    bounds = {}
    for col in cols:
        if col not in source.columns:
            continue
        q1, q3 = source[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            logger.warning(
                "Column '%s' has IQR=0 (>=50%% of observed values identical); "
                "skipping outlier bounds for this column.", col
            )
            continue
        bounds[col] = (q1 - k * iqr, q3 + k * iqr)
    return bounds


def apply_iqr_clipping(
    df: pd.DataFrame, bounds: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    """Clip numeric columns to their precomputed IQR (Tukey fence) bounds.

    Parameters
    ----------
    df : pd.DataFrame
        Data to clip.
    bounds : dict[str, tuple[float, float]]
        Output of :func:`compute_iqr_bounds`.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with each configured column clipped in-place.
    """
    out = df.copy()
    n_clipped_total = 0
    for col, (lo, hi) in bounds.items():
        if col not in out.columns:
            continue
        n_clipped = int(((out[col] < lo) | (out[col] > hi)).sum())
        n_clipped_total += n_clipped
        out[col] = out[col].clip(lower=lo, upper=hi)
    logger.info("IQR clipping: %d total values clipped across %d columns",
                n_clipped_total, len(bounds))
    return out


def count_outliers(df: pd.DataFrame, bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Summarize how many values fall outside IQR bounds per column.

    Used for the EDA report and the "with vs. without clipping" comparison
    table required by the project spec.

    Parameters
    ----------
    df : pd.DataFrame
        Data to check.
    bounds : dict[str, tuple[float, float]]
        Output of :func:`compute_iqr_bounds`.

    Returns
    -------
    pd.DataFrame
        Columns: feature, lower_bound, upper_bound, n_outliers, pct_outliers.
    """
    rows = []
    for col, (lo, hi) in bounds.items():
        if col not in df.columns:
            continue
        n_out = int(((df[col] < lo) | (df[col] > hi)).sum())
        rows.append({
            "feature": col,
            "lower_bound": round(lo, 2),
            "upper_bound": round(hi, 2),
            "n_outliers": n_out,
            "pct_outliers": round(100 * n_out / len(df), 2),
        })
    return pd.DataFrame(rows).sort_values("pct_outliers", ascending=False).reset_index(drop=True)
