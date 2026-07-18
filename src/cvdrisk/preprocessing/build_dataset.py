"""
build_dataset.py
=================
End-to-end orchestration script: raw NHANES .xpt files -> modelling-ready
train/val/test splits, persisted to data/processed/.

Run as a module:
    python -m cvdrisk.preprocessing.build_dataset

This script is the single source of truth for pipeline ORDER. Every
stage logs what it did; running it twice is idempotent (it always
rebuilds from the raw merged dataset).
"""

from __future__ import annotations

import json
import logging

from cvdrisk.config import PROCESSED_DATA_DIR, RANDOM_SEED
from cvdrisk.features.engineer import (
    MetabolicRiskIndexScaler,
    engineer_all_features,
    label_encode_binary,
    one_hot_encode_nominal,
)
from cvdrisk.preprocessing.build_target import build_cvd_target, cohort_flow_summary
from cvdrisk.preprocessing.clean import build_clean_cohort
from cvdrisk.preprocessing.impute import (
    apply_imputers,
    apply_iqr_clipping,
    compute_iqr_bounds,
    count_outliers,
    fit_imputers,
)
from cvdrisk.preprocessing.load_data import build_raw_merged_dataset, load_dataframe, save_dataframe
from cvdrisk.preprocessing.split import stratified_train_val_test_split

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> None:
    """Run the full preprocessing + feature engineering pipeline and
    persist every intermediate artifact needed by downstream notebooks,
    the EDA module, the modelling pipeline, and the README's reported
    cohort-flow numbers.
    """
    raw_path = PROCESSED_DATA_DIR / "merged_raw.parquet"
    if raw_path.exists() or raw_path.with_suffix(".pkl").exists():
        logger.info("Found existing merged raw dataset, loading from cache.")
        merged_raw = load_dataframe(raw_path)
    else:
        merged_raw = build_raw_merged_dataset()
        save_dataframe(merged_raw, raw_path)

    with_target = build_cvd_target(merged_raw)
    clean_cohort = build_clean_cohort(with_target)

    flow = cohort_flow_summary(merged_raw, clean_cohort)
    flow.to_csv(PROCESSED_DATA_DIR / "cohort_flow.csv", index=False)
    logger.info("Cohort flow:\n%s", flow.to_string(index=False))

    save_dataframe(clean_cohort, PROCESSED_DATA_DIR / "clean_cohort.parquet")

    train, val, test = stratified_train_val_test_split(clean_cohort, random_state=RANDOM_SEED)
    train_observed = train.copy()  # snapshot pre-imputation values for IQR bound computation

    # Imputation: fit on train only
    imputer_artifacts = fit_imputers(train)
    train = apply_imputers(train, imputer_artifacts)
    val = apply_imputers(val, imputer_artifacts)
    test = apply_imputers(test, imputer_artifacts)

    # Outlier bounds: fit on train's ORIGINAL (pre-impute) observed values
    bounds = compute_iqr_bounds(train, df_train_observed=train_observed)
    outlier_report = count_outliers(train, bounds)
    outlier_report.to_csv(PROCESSED_DATA_DIR / "outlier_report.csv", index=False)

    # Produce BOTH clipped and unclipped versions, per spec, for comparison
    train_unclipped, val_unclipped, test_unclipped = train.copy(), val.copy(), test.copy()
    train_clipped = apply_iqr_clipping(train, bounds)
    val_clipped = apply_iqr_clipping(val, bounds)
    test_clipped = apply_iqr_clipping(test, bounds)

    # Feature engineering (fit metabolic risk index scaler on clipped train)
    mri_scaler = MetabolicRiskIndexScaler().fit(train_clipped)
    train_feat = engineer_all_features(train_clipped, mri_scaler)
    val_feat = engineer_all_features(val_clipped, mri_scaler)
    test_feat = engineer_all_features(test_clipped, mri_scaler)

    train_enc = one_hot_encode_nominal(label_encode_binary(train_feat))
    val_enc = one_hot_encode_nominal(label_encode_binary(val_feat), reference_columns=train_enc.columns.tolist())
    test_enc = one_hot_encode_nominal(label_encode_binary(test_feat), reference_columns=train_enc.columns.tolist())

    # Persist everything downstream stages need
    save_dataframe(train_unclipped, PROCESSED_DATA_DIR / "train_unclipped.parquet")
    save_dataframe(val_unclipped, PROCESSED_DATA_DIR / "val_unclipped.parquet")
    save_dataframe(test_unclipped, PROCESSED_DATA_DIR / "test_unclipped.parquet")

    save_dataframe(train_enc, PROCESSED_DATA_DIR / "train_model_ready.parquet")
    save_dataframe(val_enc, PROCESSED_DATA_DIR / "val_model_ready.parquet")
    save_dataframe(test_enc, PROCESSED_DATA_DIR / "test_model_ready.parquet")

    metadata = {
        "random_seed": RANDOM_SEED,
        "n_train": len(train_enc),
        "n_val": len(val_enc),
        "n_test": len(test_enc),
        "cvd_prevalence_train": float(train_enc["cvd"].mean()),
        "cvd_prevalence_val": float(val_enc["cvd"].mean()),
        "cvd_prevalence_test": float(test_enc["cvd"].mean()),
        "model_ready_columns": train_enc.columns.tolist(),
    }
    with open(PROCESSED_DATA_DIR / "dataset_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Pipeline complete. train=%d val=%d test=%d, %d model-ready columns.",
                len(train_enc), len(val_enc), len(test_enc), train_enc.shape[1])


if __name__ == "__main__":
    main()
