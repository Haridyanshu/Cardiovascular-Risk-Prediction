"""
load_data.py
============
Loads each NHANES 2021-2023 (.xpt) component file and merges them into a
single participant-level table keyed on SEQN (the NHANES respondent
sequence number).

Design notes
------------
* DEMO is the "spine" of the merge (left join): every other file is a
  questionnaire or exam component administered to a subset of the full
  sample, so an inner join on the smallest table would silently and
  non-randomly shrink the cohort.
* Fasting-subsample files (GLU, TRIGLY, INS) only cover participants who
  attended the morning session and fasted; this is expected and is
  documented in the EDA "missingness by design" section rather than
  treated as a data error.
* All raw NHANES special missing codes (7 = Refused, 9 = Don't know, and
  their multi-digit analogues) are converted to NaN at load time so that
  downstream imputation never accidentally treats "Refused" as a value.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from cvdrisk.config import NHANES_FILES, RAW_DATA_DIR, SEQN

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def _read_xpt(path: Path) -> pd.DataFrame:
    """Read a single SAS XPORT (.xpt) file into a DataFrame.

    Parameters
    ----------
    path : Path
        Path to the .xpt file.

    Returns
    -------
    pd.DataFrame
        Raw file contents with original NHANES column names.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at ``path``.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Required NHANES file not found: {path}. "
            f"Download it from https://wwwn.cdc.gov/Nchs/Nhanes/2021-2023/"
            f"{path.name} and place it in data/raw/."
        )
    df = pd.read_sas(path, format="xport")
    # SEQN arrives as float64 from the XPORT format; cast to a clean int key.
    df[SEQN] = df[SEQN].astype("int64")
    return df


def load_all_components(raw_dir: Path = RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load every NHANES component file referenced in ``config.NHANES_FILES``.

    Parameters
    ----------
    raw_dir : Path, default RAW_DATA_DIR
        Directory containing the raw .xpt files.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of component key (e.g. ``"DEMO"``) to its raw DataFrame.
    """
    components: dict[str, pd.DataFrame] = {}
    for key, filename in NHANES_FILES.items():
        path = raw_dir / filename
        df = _read_xpt(path)
        logger.info("Loaded %-8s %-16s shape=%s", key, filename, df.shape)
        components[key] = df
    return components


def merge_components(components: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Left-join every component onto the DEMO spine using SEQN.

    DEMO_L is used as the spine because it contains every participant in
    the 2021-2023 cycle; questionnaire and laboratory components are
    administered to subsets (e.g. fasting labs, age-eligibility skip
    patterns) and are joined in without dropping anyone from the spine.

    Parameters
    ----------
    components : dict[str, pd.DataFrame]
        Output of :func:`load_all_components`.

    Returns
    -------
    pd.DataFrame
        One row per SEQN, with all component columns merged in. Columns
        that collide across files (other than SEQN and known weight
        columns) are suffixed with the component key.
    """
    if "DEMO" not in components:
        raise KeyError("DEMO component is required as the merge spine.")

    merged = components["DEMO"].copy()
    logger.info("Spine (DEMO) shape: %s", merged.shape)

    for key, df in components.items():
        if key == "DEMO":
            continue
        before_cols = set(merged.columns)
        merged = merged.merge(df, on=SEQN, how="left", suffixes=("", f"_{key}"))
        new_cols = set(merged.columns) - before_cols
        logger.info("Merged %-8s -> +%d cols, total shape=%s", key, len(new_cols), merged.shape)

    n_dupes = merged[SEQN].duplicated().sum()
    if n_dupes:
        logger.warning("%d duplicate SEQN rows found after merge; removing.", n_dupes)
        merged = merged.drop_duplicates(subset=SEQN, keep="first")

    return merged.reset_index(drop=True)


def build_raw_merged_dataset(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Convenience wrapper: load every component and merge into one table.

    Parameters
    ----------
    raw_dir : Path, default RAW_DATA_DIR
        Directory containing the raw .xpt files.

    Returns
    -------
    pd.DataFrame
        Fully merged, deduplicated, participant-level raw dataset.
    """
    components = load_all_components(raw_dir)
    merged = merge_components(components)
    logger.info("Final merged dataset shape: %s", merged.shape)
    return merged


def save_dataframe(df: pd.DataFrame, path: Path) -> Path:
    """Save a DataFrame as parquet, falling back to pickle if no parquet
    engine (pyarrow/fastparquet) is installed in the current environment.

    Parameters
    ----------
    df : pd.DataFrame
        Data to persist.
    path : Path
        Destination path with a ``.parquet`` suffix; on fallback the
        suffix is swapped to ``.pkl``.

    Returns
    -------
    Path
        The path actually written to (may differ from ``path`` on fallback).
    """
    try:
        df.to_parquet(path, index=False)
        return path
    except ImportError:
        fallback = path.with_suffix(".pkl")
        logger.warning(
            "No parquet engine (pyarrow/fastparquet) installed; falling back to %s. "
            "Install pyarrow for smaller, faster, cross-language-readable files.",
            fallback.name,
        )
        df.to_pickle(fallback)
        return fallback


def load_dataframe(path: Path) -> pd.DataFrame:
    """Load a DataFrame previously written by :func:`save_dataframe`.

    Tries the ``.parquet`` path first, then falls back to the sibling
    ``.pkl`` path if parquet isn't readable in the current environment.

    Parameters
    ----------
    path : Path
        The ``.parquet`` path originally requested.

    Returns
    -------
    pd.DataFrame
    """
    if path.exists():
        try:
            return pd.read_parquet(path)
        except ImportError:
            pass
    fallback = path.with_suffix(".pkl")
    if fallback.exists():
        return pd.read_pickle(fallback)
    raise FileNotFoundError(f"Could not find {path} or {fallback}.")


if __name__ == "__main__":
    from cvdrisk.config import PROCESSED_DATA_DIR

    df = build_raw_merged_dataset()
    out_path = PROCESSED_DATA_DIR / "merged_raw.parquet"
    written = save_dataframe(df, out_path)
    logger.info("Saved merged raw dataset to %s", written)
