"""
split.py
========
Stratified 70/15/15 train/validation/test split.

Splitting happens BEFORE imputation, outlier-bound computation, encoding,
and scaling so that every one of those steps can be fit exclusively on
the training set and applied to validation/test without leakage.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from cvdrisk.config import RANDOM_SEED, TARGET_COL, TEST_SIZE, TRAIN_SIZE, VAL_SIZE

logger = logging.getLogger(__name__)


def stratified_train_val_test_split(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    train_size: float = TRAIN_SIZE,
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into stratified train/validation/test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Full analytic cohort, including the target column.
    target_col : str
        Column to stratify on (the binary CVD label).
    train_size, val_size, test_size : float
        Proportions; must sum to 1.0. Defaults to 70/15/15.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    (train_df, val_df, test_df) : tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        Index is reset on each split.
    """
    assert abs(train_size + val_size + test_size - 1.0) < 1e-9

    train_df, temp_df = train_test_split(
        df,
        train_size=train_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    relative_val_size = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=relative_val_size,
        stratify=temp_df[target_col],
        random_state=random_state,
    )

    for name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        prevalence = split_df[target_col].mean()
        logger.info("%-5s split: n=%d, CVD prevalence=%.2f%%",
                    name, len(split_df), 100 * prevalence)

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
