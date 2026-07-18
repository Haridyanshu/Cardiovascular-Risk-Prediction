"""
clean.py
========
Cohort selection and raw-variable derivation.

This module turns the wide, NHANES-coded merged table into a clean,
readably-named, adult-only analytic cohort, ready for missing-value
imputation and feature engineering. It deliberately does NOT impute or
scale -- those are separate, explicitly logged pipeline stages (see
``impute.py`` and ``cvdrisk.features``) so every transformation is
auditable independently.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from cvdrisk.config import RAW_TO_READABLE, TARGET_COL

logger = logging.getLogger(__name__)

MIN_ADULT_AGE = 18  # Framingham and MCQ160 history are only defined for adults.

# NHANES special missing/refusal codes that appear on categorical
# questionnaire items used directly as features (not just the target).
QUESTIONNAIRE_MISSING_CODES = {7, 9, 77, 99, 777, 999, 7777, 9999}


def select_adult_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict the merged dataset to adults (age >= 18).

    NHANES administers the medical-conditions history questions
    (MCQ160B/C/E) only to adults, and the Framingham Risk Score itself is
    only validated for adults aged 30-74. Restricting the cohort here
    avoids structural missingness being mistaken for "undetermined" CVD
    status downstream.

    Parameters
    ----------
    df : pd.DataFrame
        Merged NHANES dataset with raw ``RIDAGEYR`` column.

    Returns
    -------
    pd.DataFrame
        Filtered to participants aged >= 18, index reset.
    """
    before = len(df)
    out = df[df["RIDAGEYR"] >= MIN_ADULT_AGE].reset_index(drop=True)
    logger.info("Adult cohort filter: %d -> %d participants (age >= %d)",
                before, len(out), MIN_ADULT_AGE)
    return out


def _clean_questionnaire_codes(series: pd.Series) -> pd.Series:
    """Replace NHANES refused/don't-know sentinel codes with NaN.

    Parameters
    ----------
    series : pd.Series
        Raw questionnaire column, possibly containing 7/9/77/99/etc.

    Returns
    -------
    pd.Series
        Same values, with sentinel codes replaced by NaN.
    """
    return series.where(~series.isin(QUESTIONNAIRE_MISSING_CODES), np.nan)


def derive_blood_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """Average up to 3 oscillometric BP readings into single SBP/DBP columns.

    NHANES BPXO_L records up to three systolic/diastolic readings per
    participant. Per standard NHANES analytic guidance, we average all
    non-missing readings (the first reading is conventionally discarded
    in some analyses to reduce the "white coat" effect, but averaging
    all available readings is the more robust default when only 1-2
    readings are present, which is common in this cycle).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain BPXOSY1-3 and BPXODI1-3.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with new ``sbp`` and ``dbp`` columns (row-wise mean
        of available readings; NaN only if all readings are missing).
    """
    out = df.copy()
    sbp_cols = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]
    dbp_cols = ["BPXODI1", "BPXODI2", "BPXODI3"]
    out["sbp"] = out[sbp_cols].mean(axis=1, skipna=True)
    out["dbp"] = out[dbp_cols].mean(axis=1, skipna=True)
    return out


def derive_smoking_status(df: pd.DataFrame) -> pd.DataFrame:
    """Derive a 3-level current smoking status from SMQ020 / SMQ040.

    Logic (standard NHANES smoking-status derivation):
      - Never smoker:  SMQ020 == 2 (smoked fewer than 100 cigarettes lifetime)
      - Current smoker: SMQ020 == 1 AND SMQ040 in {1, 2} (every day / some days)
      - Former smoker:  SMQ020 == 1 AND SMQ040 == 3 (not at all now)

    Parameters
    ----------
    df : pd.DataFrame
        Must contain SMQ020 and SMQ040.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with a new categorical ``smoking_status`` column
        in {"never", "former", "current", NaN}.
    """
    out = df.copy()
    smq020 = _clean_questionnaire_codes(out["SMQ020"])
    smq040 = _clean_questionnaire_codes(out["SMQ040"])

    status = pd.Series(np.nan, index=out.index, dtype="object")
    status[smq020 == 2] = "never"
    status[(smq020 == 1) & (smq040.isin([1, 2]))] = "current"
    status[(smq020 == 1) & (smq040 == 3)] = "former"
    out["smoking_status"] = status
    return out


def derive_diabetes_hypertension(df: pd.DataFrame) -> pd.DataFrame:
    """Derive binary diabetes and hypertension history flags.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain DIQ010 and BPQ020.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with binary ``diabetes`` (1 = Yes or Borderline, 0 = No)
        and ``hypertension`` (1 = Yes, 0 = No) columns.
    """
    out = df.copy()
    diq010 = _clean_questionnaire_codes(out["DIQ010"])
    out["diabetes"] = diq010.isin([1, 3]).astype("float64").where(diq010.notna(), np.nan)

    bpq020 = _clean_questionnaire_codes(out["BPQ020"])
    out["hypertension"] = (bpq020 == 1).astype("float64").where(bpq020.notna(), np.nan)
    return out


def derive_physical_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Derive a clipped sedentary-minutes-per-day feature from PAD680.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain PAD680 (self-reported sedentary minutes/day).

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with ``sedentary_minutes`` clipped to a plausible
        physiological range [0, 1380] (23 hours), with NHANES refusal
        codes (7777, 9999) converted to NaN.
    """
    out = df.copy()
    sed = _clean_questionnaire_codes(out["PAD680"])
    out["sedentary_minutes"] = sed.clip(lower=0, upper=1380)
    return out


def select_and_rename_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select the modelling-relevant columns and rename to readable names.

    Parameters
    ----------
    df : pd.DataFrame
        Output of the various ``derive_*`` functions plus the target.

    Returns
    -------
    pd.DataFrame
        Slim DataFrame with only readable feature columns, the target,
        and SEQN retained as an identifier.
    """
    direct_map = {
        raw: readable
        for raw, readable in RAW_TO_READABLE.items()
        if raw in df.columns and raw not in ("BPXOSY1", "BPXOSY2", "BPXOSY3",
                                              "BPXODI1", "BPXODI2", "BPXODI3",
                                              "SMQ020", "SMQ040", "DIQ010", "BPQ020",
                                              "PAD680")
    }
    out = df[["SEQN", TARGET_COL] + list(direct_map.keys())].rename(columns=direct_map)

    derived_cols = [
        "sbp", "dbp", "smoking_status", "diabetes", "hypertension", "sedentary_minutes",
    ]
    for col in derived_cols:
        out[col] = df[col]

    # Sex: 1 = Male, 2 = Female -> readable categorical
    out["sex"] = out["sex"].map({1: "Male", 2: "Female"})

    # Race/ethnicity per NHANES RIDRETH3 coding
    race_map = {
        1: "Mexican American",
        2: "Other Hispanic",
        3: "Non-Hispanic White",
        4: "Non-Hispanic Black",
        6: "Non-Hispanic Asian",
        7: "Other/Multi-Racial",
    }
    out["race_ethnicity"] = out["race_ethnicity"].map(race_map)

    return out


def clean_invalid_clinical_values(df: pd.DataFrame) -> pd.DataFrame:
    """Set physiologically implausible measurements to NaN.

    These bounds are intentionally generous (data-entry / sensor-error
    catches, not clinical outlier trimming -- that happens later and
    separately in the IQR-based outlier-treatment step) so that real but
    extreme patients are not lost at this stage.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned, readably-named feature DataFrame.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with implausible values replaced by NaN.
    """
    out = df.copy()
    bounds = {
        "bmi": (10, 90),
        "sbp": (60, 260),
        "dbp": (30, 160),
        "total_cholesterol": (50, 500),
        "hdl_cholesterol": (5, 200),
        "ldl_cholesterol": (10, 400),
        "triglycerides": (10, 3000),
        "hba1c": (3, 20),
        "fasting_glucose": (30, 600),
        "insulin": (0, 900),
        "hscrp": (0, 200),
        "waist_circumference": (40, 200),
        "weight_kg": (20, 300),
        "height_cm": (100, 230),
    }
    for col, (lo, hi) in bounds.items():
        if col not in out.columns:
            continue
        mask = (out[col] < lo) | (out[col] > hi)
        n_invalid = int(mask.sum())
        if n_invalid:
            logger.info("Invalidated %d out-of-range values in '%s' (bounds=%s)",
                        n_invalid, col, (lo, hi))
        out.loc[mask, col] = np.nan
    return out


def build_clean_cohort(merged_with_target: pd.DataFrame) -> pd.DataFrame:
    """Run the full cohort-selection + derivation + cleaning pipeline.

    Parameters
    ----------
    merged_with_target : pd.DataFrame
        Output of :func:`cvdrisk.preprocessing.build_target.build_cvd_target`.

    Returns
    -------
    pd.DataFrame
        Adult-only, readably-named, validity-checked analytic cohort with
        a determinate (non-NaN) ``cvd`` target.
    """
    df = select_adult_cohort(merged_with_target)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    logger.info("After dropping undetermined CVD target: %d participants", len(df))

    df = derive_blood_pressure(df)
    df = derive_smoking_status(df)
    df = derive_diabetes_hypertension(df)
    df = derive_physical_activity(df)

    df = select_and_rename_features(df)
    df = clean_invalid_clinical_values(df)

    before = len(df)
    df = df.drop_duplicates(subset="SEQN").reset_index(drop=True)
    if len(df) != before:
        logger.warning("Dropped %d duplicate SEQN rows in final cohort.", before - len(df))

    logger.info("Final clean cohort: %d participants, %d columns", *df.shape)
    return df
