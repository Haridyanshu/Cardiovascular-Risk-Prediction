"""
framingham.py
=============
Traditional Framingham Risk Score (FRS) -- 2008 General CVD risk
(D'Agostino et al., Circulation 2008) -- implemented from the published
sex-specific coefficients, for head-to-head comparison against the ML
models.

This is the "10-year general cardiovascular disease risk" version of
Framingham (covers CHD, stroke, peripheral artery disease, and heart
failure), chosen because it is the variant that most closely matches the
composite CHD/heart-attack/CHF outcome used as this project's target.

Reference coefficients (D'Agostino RB Sr, Vasan RS, Pencina MJ, et al.
"General Cardiovascular Risk Profile for Use in Primary Care: The
Framingham Heart Study." Circulation. 2008;117:743-753.)
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- 
# Sex-specific coefficients, baseline survival, and mean terms
# (Circulation 2008;117:743-753, Table 2 -- "non-laboratory" lipid model)
# --------------------------------------------------------------------------- 
_MEN = {
    "ln_age": 3.06117,
    "ln_tc": 1.12370,
    "ln_hdl": -0.93263,
    "ln_sbp_treated": 1.99881,
    "ln_sbp_untreated": 1.93303,
    "smoker": 0.65451,
    "diabetes": 0.57367,
    "mean_xb": 23.9802,
    "baseline_survival": 0.88936,
}

_WOMEN = {
    "ln_age": 2.32888,
    "ln_tc": 1.20904,
    "ln_hdl": -0.70833,
    "ln_sbp_treated": 2.82263,
    "ln_sbp_untreated": 2.76157,
    "smoker": 0.52873,
    "diabetes": 0.69154,
    "mean_xb": 26.1931,
    "baseline_survival": 0.95012,
}


def _framingham_row_risk(
    age: float,
    is_male: bool,
    total_chol: float,
    hdl_chol: float,
    sbp: float,
    on_htn_treatment: bool,
    is_smoker: bool,
    has_diabetes: bool,
) -> float:
    """Compute 10-year general CVD risk (%) for a single participant.

    Parameters
    ----------
    age : float
        Age in years (model is validated for 30-74).
    is_male : bool
        Biological sex flag.
    total_chol : float
        Total cholesterol, mg/dL.
    hdl_chol : float
        HDL cholesterol, mg/dL.
    sbp : float
        Systolic blood pressure, mmHg.
    on_htn_treatment : bool
        Whether the participant is on antihypertensive medication.
    is_smoker : bool
        Current smoker flag.
    has_diabetes : bool
        Diabetes history flag.

    Returns
    -------
    float
        Estimated 10-year general CVD risk, as a percentage (0-100).
    """
    coef = _MEN if is_male else _WOMEN
    ln_sbp_coef = coef["ln_sbp_treated"] if on_htn_treatment else coef["ln_sbp_untreated"]

    xb = (
        coef["ln_age"] * math.log(age)
        + coef["ln_tc"] * math.log(total_chol)
        + coef["ln_hdl"] * math.log(hdl_chol)
        + ln_sbp_coef * math.log(sbp)
        + coef["smoker"] * (1.0 if is_smoker else 0.0)
        + coef["diabetes"] * (1.0 if has_diabetes else 0.0)
    )
    risk = 1 - coef["baseline_survival"] ** math.exp(xb - coef["mean_xb"])
    return max(0.0, min(100.0, 100 * risk))


def compute_framingham_risk(df: pd.DataFrame) -> pd.Series:
    """Vectorized Framingham 10-year general CVD risk over a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain (post-imputation, readable-name) columns: ``age``,
        ``sex`` ("Male"/"Female" or 1/0 already label-encoded),
        ``total_cholesterol``, ``hdl_cholesterol``, ``sbp``,
        ``hypertension`` (used as a treated-on-medication proxy, since
        NHANES does not directly distinguish "on antihypertensive
        medication" within the variables collected for this project --
        documented as a known FRS-comparison limitation in the README),
        ``smoking_status`` (or already-derived boolean), ``diabetes``.

    Returns
    -------
    pd.Series
        Estimated 10-year general CVD risk (%) per row, aligned to
        ``df.index``. Rows outside the validated 30-74 age range still
        receive a score (the formula is defined for all positive ages)
        but should be interpreted cautiously, consistent with standard
        Framingham usage guidance.
    """
    work = df.copy()

    age = work["age"].clip(lower=1.0).to_numpy(dtype=float)
    total_chol = work["total_cholesterol"].clip(lower=1.0).to_numpy(dtype=float)
    hdl_chol = work["hdl_cholesterol"].clip(lower=1.0).to_numpy(dtype=float)
    sbp = work["sbp"].clip(lower=1.0).to_numpy(dtype=float)

    is_male = (work["sex"] == "Male").to_numpy() if pd.api.types.is_string_dtype(work["sex"]) \
        else work["sex"].astype(bool).to_numpy()

    if "smoking_status" in work.columns and pd.api.types.is_string_dtype(work["smoking_status"]):
        is_smoker = (work["smoking_status"] == "current").to_numpy()
    else:
        is_smoker = work.get("smoking_status", pd.Series(False, index=work.index)).astype(bool).to_numpy()

    has_diabetes = work["diabetes"].astype(bool).to_numpy()
    on_treatment = work["hypertension"].astype(bool).to_numpy()

    ln_age = np.log(age)
    ln_tc = np.log(total_chol)
    ln_hdl = np.log(hdl_chol)
    ln_sbp = np.log(sbp)

    risks = np.empty(len(work))
    for sex_mask, coef in ((is_male, _MEN), (~is_male, _WOMEN)):
        if not sex_mask.any():
            continue
        ln_sbp_coef = np.where(on_treatment[sex_mask], coef["ln_sbp_treated"], coef["ln_sbp_untreated"])
        xb = (
            coef["ln_age"] * ln_age[sex_mask]
            + coef["ln_tc"] * ln_tc[sex_mask]
            + coef["ln_hdl"] * ln_hdl[sex_mask]
            + ln_sbp_coef * ln_sbp[sex_mask]
            + coef["smoker"] * is_smoker[sex_mask].astype(float)
            + coef["diabetes"] * has_diabetes[sex_mask].astype(float)
        )
        risk = 1 - coef["baseline_survival"] ** np.exp(xb - coef["mean_xb"])
        risks[sex_mask] = np.clip(100 * risk, 0.0, 100.0)

    return pd.Series(risks, index=work.index, name="framingham_risk_pct")


def framingham_risk_category(risk_pct: pd.Series) -> pd.Series:
    """Bucket Framingham risk percentages into standard clinical tiers.

    Parameters
    ----------
    risk_pct : pd.Series
        Output of :func:`compute_framingham_risk`.

    Returns
    -------
    pd.Series
        Categorical series in {"Low (<10%)", "Intermediate (10-20%)",
        "High (>20%)"}.
    """
    bins = [-np.inf, 10, 20, np.inf]
    labels = ["Low (<10%)", "Intermediate (10-20%)", "High (>20%)"]
    return pd.cut(risk_pct, bins=bins, labels=labels)
