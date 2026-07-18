"""
build_target.py
================
Constructs the binary cardiovascular disease (CVD) outcome label from
NHANES self-reported medical-conditions history (MCQ_L).

CVD = 1  if the participant ever reported ANY of:
            - Coronary heart disease       (MCQ160C)
            - Heart attack / myocardial infarction (MCQ160E)
            - Congestive heart failure     (MCQ160B)
CVD = 0  if the participant explicitly reported "No" to all three.
CVD = NaN if all three are missing (not asked / refused / don't know),
          since we cannot determine status -- these rows are dropped
          from the modelling cohort and counted in the cohort-flow log.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from cvdrisk.config import CVD_SOURCE_VARS, NHANES_MISSING_CODES, NHANES_YES, TARGET_COL

logger = logging.getLogger(__name__)


def _clean_yes_no(series: pd.Series) -> pd.Series:
    """Convert a raw NHANES 1/2/7/9 coded series to 1/0/NaN.

    Parameters
    ----------
    series : pd.Series
        Raw NHANES variable coded 1=Yes, 2=No, 7=Refused, 9=Don't know.

    Returns
    -------
    pd.Series
        Same index, values in {0.0, 1.0, NaN}.
    """
    s = series.copy()
    s = s.where(~s.isin(NHANES_MISSING_CODES), np.nan)
    return (s == NHANES_YES).astype("float64").where(s.notna(), np.nan)


def build_cvd_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add a binary ``cvd`` target column and per-condition flag columns.

    Parameters
    ----------
    df : pd.DataFrame
        Merged NHANES dataset containing the raw MCQ160B/C/E columns.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with new columns: one cleaned 0/1/NaN flag per
        condition in :data:`cvdrisk.config.CVD_SOURCE_VARS`, plus the
        combined ``cvd`` target column.
    """
    missing_source_cols = [c for c in CVD_SOURCE_VARS if c not in df.columns]
    if missing_source_cols:
        raise KeyError(
            f"Missing required CVD source columns: {missing_source_cols}. "
            f"Ensure MCQ_L.xpt was included in the merge."
        )

    out = df.copy()
    flag_cols = []
    for raw_col, readable_name in CVD_SOURCE_VARS.items():
        flag_col = f"flag_{readable_name}"
        out[flag_col] = _clean_yes_no(out[raw_col])
        flag_cols.append(flag_col)

    all_missing = out[flag_cols].isna().all(axis=1)
    any_yes = (out[flag_cols] == 1).any(axis=1)

    out[TARGET_COL] = np.where(all_missing, np.nan, any_yes.astype("float64"))

    n_total = len(out)
    n_undetermined = int(all_missing.sum())
    n_positive = int((out[TARGET_COL] == 1).sum())
    n_negative = int((out[TARGET_COL] == 0).sum())
    logger.info(
        "CVD target built: total=%d, positive=%d (%.2f%%), negative=%d, "
        "undetermined/dropped=%d",
        n_total,
        n_positive,
        100 * n_positive / max(n_total - n_undetermined, 1),
        n_negative,
        n_undetermined,
    )
    return out


def cohort_flow_summary(df_before: pd.DataFrame, df_after: pd.DataFrame) -> pd.DataFrame:
    """Produce a simple cohort-attrition table for the dataset-flow diagram.

    Parameters
    ----------
    df_before : pd.DataFrame
        Dataset prior to target-based filtering.
    df_after : pd.DataFrame
        Dataset after dropping rows with an undetermined target.

    Returns
    -------
    pd.DataFrame
        Two-row summary table (stage, n_participants) suitable for
        rendering in the README / report as a cohort flow diagram.
    """
    return pd.DataFrame(
        {
            "stage": [
                "NHANES 2021-2023 merged cohort (SEQN-level)",
                "Determinate CVD status (target dropna)",
            ],
            "n_participants": [len(df_before), len(df_after)],
        }
    )
