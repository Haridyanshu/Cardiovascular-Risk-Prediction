"""
engineer.py
===========
Feature engineering: derived clinical ratios/indices, encoding, and
scaling.

All engineered ratio features are guarded against division-by-zero /
divide-by-NaN using ``np.where`` so a zero or missing denominator
produces NaN rather than +/-inf, which would otherwise silently poison
downstream median imputation statistics if engineering ran before
imputation. In this pipeline, engineering runs AFTER imputation (no
missing inputs survive into these formulas), but the guards are kept as
a defensive measure for direct/standalone use of this module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def add_clinical_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Add lipid-ratio and composite clinical features.

    Adds
    ----
    cholesterol_hdl_ratio : total_cholesterol / hdl_cholesterol
    ldl_hdl_ratio         : ldl_cholesterol / hdl_cholesterol
    triglyceride_hdl_ratio: triglycerides / hdl_cholesterol
    mean_arterial_pressure: DBP + 1/3 * (SBP - DBP)
    pulse_pressure        : SBP - DBP
    insulin_resistance_proxy : fasting_glucose * insulin / 405
        (a HOMA-IR-style proxy; 405 is the standard HOMA-IR constant for
        glucose in mg/dL and insulin in uIU/mL)
    metabolic_risk_index  : unweighted z-score-free composite of
        BMI, triglycerides, fasting glucose, and inverted HDL, rescaled
        to 0-1 by min-max within the supplied frame (intended for use
        on the training split's fitted ranges -- see
        :func:`fit_metabolic_risk_index_scaler` for the leakage-safe
        version used in the modelling pipeline).

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned, imputed feature frame.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with the new columns appended.
    """
    out = df.copy()

    def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
        denom = denominator.replace(0, np.nan)
        return numerator / denom

    out["cholesterol_hdl_ratio"] = _safe_ratio(out["total_cholesterol"], out["hdl_cholesterol"])
    out["ldl_hdl_ratio"] = _safe_ratio(out["ldl_cholesterol"], out["hdl_cholesterol"])
    out["triglyceride_hdl_ratio"] = _safe_ratio(out["triglycerides"], out["hdl_cholesterol"])

    out["mean_arterial_pressure"] = out["dbp"] + (out["sbp"] - out["dbp"]) / 3.0
    out["pulse_pressure"] = out["sbp"] - out["dbp"]

    # HOMA-IR-style proxy (standard formula: glucose[mg/dL] * insulin[uIU/mL] / 405)
    out["insulin_resistance_proxy"] = (out["fasting_glucose"] * out["insulin"]) / 405.0

    return out


def add_bmi_category(df: pd.DataFrame) -> pd.DataFrame:
    """Add a WHO-standard categorical BMI bucket.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``bmi``.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with a new ``bmi_category`` column in
        {"Underweight", "Normal", "Overweight", "Obese"}.
    """
    out = df.copy()
    bins = [-np.inf, 18.5, 25, 30, np.inf]
    labels = ["Underweight", "Normal", "Overweight", "Obese"]
    out["bmi_category"] = pd.cut(out["bmi"], bins=bins, labels=labels, right=False)
    out["bmi_category"] = out["bmi_category"].astype("object")
    return out


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Add a clinically-conventional age-decade bucket.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``age``.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with a new ``age_group`` column.
    """
    out = df.copy()
    bins = [18, 30, 40, 50, 60, 70, 80, np.inf]
    labels = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
    out["age_group"] = pd.cut(out["age"], bins=bins, labels=labels, right=False)
    out["age_group"] = out["age_group"].astype("object")
    return out


@dataclass
class MetabolicRiskIndexScaler:
    """Leakage-safe min-max composite for the metabolic risk index.

    Fit min/max bounds on the training split only, then apply identically
    to validation/test, so the index is comparable and reproducible.

    Attributes
    ----------
    components : list[str]
        Feature columns combined into the index.
    mins_ : dict[str, float]
        Fitted per-component minimums (HDL stored inverted -- see fit()).
    maxs_ : dict[str, float]
        Fitted per-component maximums.
    """

    components: list[str] = field(
        default_factory=lambda: ["bmi", "triglycerides", "fasting_glucose", "hdl_cholesterol"]
    )
    mins_: dict[str, float] = field(default_factory=dict)
    maxs_: dict[str, float] = field(default_factory=dict)

    def fit(self, df_train: pd.DataFrame) -> "MetabolicRiskIndexScaler":
        """Fit min/max bounds from the training split.

        HDL is protective (higher = lower risk), so it is inverted
        (``-hdl_cholesterol``) before computing bounds, ensuring all four
        components point in the same "higher = more risk" direction.

        Parameters
        ----------
        df_train : pd.DataFrame
            Training split, post-imputation.

        Returns
        -------
        MetabolicRiskIndexScaler
            ``self``, for chaining.
        """
        working = df_train.copy()
        working["hdl_cholesterol"] = -working["hdl_cholesterol"]
        for col in self.components:
            self.mins_[col] = float(working[col].min())
            self.maxs_[col] = float(working[col].max())
        return self

    def transform(self, df: pd.DataFrame) -> pd.Series:
        """Compute the 0-1 metabolic risk index for any split.

        Parameters
        ----------
        df : pd.DataFrame
            Data to score; must contain ``self.components``.

        Returns
        -------
        pd.Series
            Mean of min-max-normalized (and HDL-inverted) component
            scores, in [0, 1] for in-range values (out-of-range
            validation/test values clip naturally outside [0,1], which is
            informative rather than an error).
        """
        working = df.copy()
        working["hdl_cholesterol"] = -working["hdl_cholesterol"]
        normalized = pd.DataFrame(index=df.index)
        for col in self.components:
            span = self.maxs_[col] - self.mins_[col]
            normalized[col] = (working[col] - self.mins_[col]) / span if span else 0.0
        return normalized.mean(axis=1)


def add_metabolic_risk_index(
    df: pd.DataFrame, scaler: MetabolicRiskIndexScaler
) -> pd.DataFrame:
    """Attach the metabolic risk index column using a pre-fitted scaler.

    Parameters
    ----------
    df : pd.DataFrame
        Data to score.
    scaler : MetabolicRiskIndexScaler
        Fitted on the training split via ``scaler.fit(train_df)``.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with a new ``metabolic_risk_index`` column.
    """
    out = df.copy()
    out["metabolic_risk_index"] = scaler.transform(out)
    return out


def engineer_all_features(
    df: pd.DataFrame, mri_scaler: MetabolicRiskIndexScaler | None = None
) -> pd.DataFrame:
    """Run the full feature-engineering pipeline in the documented order.

    Parameters
    ----------
    df : pd.DataFrame
        Imputed, IQR-clipped split (train, val, or test).
    mri_scaler : MetabolicRiskIndexScaler, optional
        If not provided, a new scaler is fit on ``df`` itself -- only
        appropriate when ``df`` IS the training split. For val/test,
        always pass the scaler fitted on train.

    Returns
    -------
    pd.DataFrame
        Frame with all engineered columns appended.
    """
    out = add_clinical_ratios(df)
    out = add_bmi_category(out)
    out = add_age_group(out)

    if mri_scaler is None:
        mri_scaler = MetabolicRiskIndexScaler().fit(out)
    out = add_metabolic_risk_index(out, mri_scaler)

    return out


# --------------------------------------------------------------------------- 
# Encoding
# --------------------------------------------------------------------------- 
BINARY_COLS = ["sex", "diabetes", "hypertension", "high_cholesterol_dx"]
NOMINAL_COLS = ["race_ethnicity", "smoking_status", "bmi_category", "age_group"]


def label_encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode binary columns to {0, 1} ints.

    ``sex`` is mapped explicitly (Male=1, Female=0) for clinical
    interpretability; the remaining binary columns are already 0/1 floats
    from preprocessing and are simply cast to int.

    Parameters
    ----------
    df : pd.DataFrame
        Engineered feature frame.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with binary columns as int 0/1.
    """
    out = df.copy()
    out["sex"] = out["sex"].map({"Male": 1, "Female": 0}).astype(int)
    for col in ["diabetes", "hypertension", "high_cholesterol_dx"]:
        out[col] = out[col].astype(int)
    return out


def one_hot_encode_nominal(
    df: pd.DataFrame, reference_columns: list[str] | None = None
) -> pd.DataFrame:
    """One-hot encode nominal (multi-category) columns.

    Parameters
    ----------
    df : pd.DataFrame
        Frame with raw nominal columns (race_ethnicity, smoking_status,
        bmi_category, age_group).
    reference_columns : list[str], optional
        The full set of dummy-column names produced on the TRAINING
        split. When encoding validation/test, pass this in so that any
        category absent from that particular split still produces a
        (all-zero) column, keeping column sets identical across splits.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with nominal columns replaced by one-hot dummies.
    """
    out = pd.get_dummies(df, columns=[c for c in NOMINAL_COLS if c in df.columns],
                          prefix=NOMINAL_COLS, dtype=int)
    if reference_columns is not None:
        missing = [c for c in reference_columns if c not in out.columns]
        for c in missing:
            out[c] = 0
        extra = [c for c in out.columns if c.startswith(tuple(f"{p}_" for p in NOMINAL_COLS))
                 and c not in reference_columns]
        out = out.drop(columns=extra)
    return out


def fit_scaler(df_train_numeric: pd.DataFrame) -> StandardScaler:
    """Fit a StandardScaler for Logistic Regression on numeric columns only.

    Tree-based models (Random Forest, XGBoost, LightGBM) are scale
    invariant and intentionally use the UNSCALED features (see
    ``cvdrisk.models`` training functions), per the project spec.

    Parameters
    ----------
    df_train_numeric : pd.DataFrame
        Numeric-only columns of the training split.

    Returns
    -------
    StandardScaler
        Fitted scaler.
    """
    scaler = StandardScaler()
    scaler.fit(df_train_numeric)
    return scaler
