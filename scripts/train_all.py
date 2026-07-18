"""
train_all.py
=============
End-to-end model training orchestration.

Usage:
    python scripts/train_all.py [--n_optuna_trials N] [--skip_smote] [--skip_mlflow]

This script:
    1. Loads model-ready train/val/test splits (runs build_dataset.py
       first if they don't exist).
    2. Trains Logistic Regression, Random Forest, XGBoost, LightGBM
       with all four imbalance-handling strategies (baseline,
       class_weight, SMOTE, SMOTE+class_weight).
    3. Tunes each model on the validation ROC-AUC via Optuna.
    4. Evaluates every model on the held-out test set.
    5. Produces evaluation plots (ROC, PR, confusion matrix, calibration).
    6. Runs permutation importance (SHAP-free) + SHAP if installed.
    7. Runs DeLong's test comparing the best ML model vs Framingham.
    8. Selects and saves the best model as models/best_model.pkl.
    9. Logs every run to MLflow (if installed).
    10. Writes a final model comparison table to reports/.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

# ---- Make sure the src/ package is importable when run as a script ----
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cvdrisk.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, TARGET_COL
from cvdrisk.evaluation.framingham import compute_framingham_risk
from cvdrisk.evaluation.metrics import (
    bootstrap_roc_auc_ci,
    compute_all_metrics,
    model_comparison_table,
)
from cvdrisk.evaluation.plots import (
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_pr_curves,
    plot_roc_curves,
)
from cvdrisk.evaluation.statistical_tests import delong_roc_test
from cvdrisk.explainability.shap_explain import (
    permutation_importance_fallback,
    plot_permutation_importance,
)
from cvdrisk.features.engineer import fit_scaler
from cvdrisk.models.export import ModelBundle, save_bundle
from cvdrisk.models.imbalance import build_imbalance_configs
from cvdrisk.models.select import select_best_model, stratify_risk, risk_stratification_table
from cvdrisk.models.train import (
    TREE_MODELS,
    MODEL_TRAINERS,
    train_logistic_regression,
    train_random_forest,
)
from cvdrisk.preprocessing.load_data import load_dataframe

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def parse_args():
    p = argparse.ArgumentParser(description="Train all CVD risk models end-to-end.")
    p.add_argument("--n_optuna_trials", type=int, default=50,
                   help="Number of Optuna trials per model (default 50).")
    p.add_argument("--skip_smote", action="store_true",
                   help="Skip SMOTE strategies (use if imbalanced-learn is not installed).")
    p.add_argument("--skip_xgboost", action="store_true",
                   help="Skip XGBoost (use if xgboost is not installed).")
    p.add_argument("--skip_lightgbm", action="store_true",
                   help="Skip LightGBM (use if lightgbm is not installed).")
    p.add_argument("--skip_mlflow", action="store_true",
                   help="Skip MLflow logging (use if mlflow is not installed).")
    p.add_argument("--skip_optuna", action="store_true",
                   help="Skip Optuna tuning; train with default hyperparameters.")
    return p.parse_args()


def load_splits():
    """Load the pre-built model-ready splits from data/processed/."""
    train = load_dataframe(PROCESSED_DATA_DIR / "train_model_ready.parquet")
    val = load_dataframe(PROCESSED_DATA_DIR / "val_model_ready.parquet")
    test = load_dataframe(PROCESSED_DATA_DIR / "test_model_ready.parquet")
    train_unclipped = load_dataframe(PROCESSED_DATA_DIR / "train_unclipped.parquet")
    test_unclipped = load_dataframe(PROCESSED_DATA_DIR / "test_unclipped.parquet")
    return train, val, test, train_unclipped, test_unclipped


def prepare_features(train, val, test):
    """Extract feature/target arrays and fit the StandardScaler on train."""
    feature_cols = [c for c in train.columns if c not in ("SEQN", TARGET_COL)]
    X_train = train[feature_cols]
    y_train = train[TARGET_COL].astype(int)
    X_val = val[feature_cols]
    y_val = val[TARGET_COL].astype(int)
    X_test = test[feature_cols]
    y_test = test[TARGET_COL].astype(int)

    numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
    scaler = fit_scaler(X_train[numeric_cols])

    def scale(X):
        Xc = X.copy()
        Xc[numeric_cols] = scaler.transform(Xc[numeric_cols])
        return Xc

    return (
        X_train, y_train, X_val, y_val, X_test, y_test,
        scale(X_train), scale(X_val), scale(X_test),
        scaler, feature_cols,
    )


def get_tuned_params(model_name, X_tr, y_tr, X_vl, y_vl, n_trials, skip_optuna):
    """Return best hyperparams from Optuna, or {} if tuning is skipped/unavailable."""
    if skip_optuna or n_trials == 0:
        return {}
    try:
        from cvdrisk.models.tune import TUNERS
        return TUNERS[model_name](X_tr, y_tr, X_vl, y_vl, n_trials=n_trials)
    except ImportError as e:
        logger.warning("Optuna not available (%s); using default hyperparameters.", e)
        return {}


def maybe_log_mlflow(skip_mlflow, run_name, params, metrics, estimator, feature_names, ci=None):
    if skip_mlflow:
        return
    try:
        from cvdrisk.models.mlflow_tracking import log_model_run
        log_model_run(run_name, params, metrics, estimator, feature_names, ci)
    except ImportError as e:
        logger.warning("MLflow not available (%s); skipping logging.", e)


def train_one_model(
    model_name, trainer_fn, X_train, y_train, X_val, y_val,
    X_test, y_test, imbalance_config, best_params, args
):
    """Train a single model+imbalance combination and return (estimator, val_metrics, test_metrics)."""
    fit_kwargs = dict(random_state=RANDOM_SEED)
    if imbalance_config.class_weight is not None:
        fit_kwargs["class_weight"] = imbalance_config.class_weight
    fit_kwargs.update(best_params)

    estimator = trainer_fn(
        imbalance_config.X_train, imbalance_config.y_train, **fit_kwargs
    )

    val_proba = estimator.predict_proba(X_val)[:, 1]
    test_proba = estimator.predict_proba(X_test)[:, 1]

    val_metrics = compute_all_metrics(y_val.values, val_proba)
    test_metrics = compute_all_metrics(y_test.values, test_proba)

    return estimator, val_metrics, test_metrics, test_proba


def main():
    args = parse_args()
    logger.info("=" * 70)
    logger.info("CVD Risk Prediction - Full Training Pipeline")
    logger.info("=" * 70)

    # Ensure processed data exists
    mr_path = PROCESSED_DATA_DIR / "train_model_ready.parquet"
    mr_pkl = mr_path.with_suffix(".pkl")
    if not mr_path.exists() and not mr_pkl.exists():
        logger.info("Model-ready splits not found. Running build_dataset.py first...")
        from cvdrisk.preprocessing.build_dataset import main as build_main
        build_main()

    train, val, test, train_unclipped, test_unclipped = load_splits()
    logger.info("Splits loaded: train=%d val=%d test=%d", len(train), len(val), len(test))

    (X_train, y_train, X_val, y_val, X_test, y_test,
     X_train_sc, X_val_sc, X_test_sc, scaler, feature_cols) = prepare_features(train, val, test)

    # Build imbalance configs
    try:
        configs = build_imbalance_configs(X_train, y_train)
        configs_scaled = build_imbalance_configs(X_train_sc, y_train)
    except ImportError:
        logger.warning("SMOTE unavailable; using baseline and class_weight strategies only.")
        from cvdrisk.models.imbalance import compute_balanced_class_weights, ImbalanceConfig
        cw = compute_balanced_class_weights(y_train)
        configs = {
            "baseline": ImbalanceConfig("baseline", X_train, y_train, None),
            "class_weight": ImbalanceConfig("class_weight", X_train, y_train, cw),
        }
        configs_scaled = {
            "baseline": ImbalanceConfig("baseline", X_train_sc, y_train, None),
            "class_weight": ImbalanceConfig("class_weight", X_train_sc, y_train, cw),
        }
        if args.skip_smote:
            pass  # already handled above

    if args.skip_smote:
        configs = {k: v for k, v in configs.items() if "smote" not in k}
        configs_scaled = {k: v for k, v in configs_scaled.items() if "smote" not in k}

    # Determine which models to run
    models_to_train = [
        ("logistic_regression", train_logistic_regression),
        ("random_forest", train_random_forest),
    ]
    if not args.skip_xgboost:
        try:
            from cvdrisk.models.train import train_xgboost
            models_to_train.append(("xgboost", train_xgboost))
        except ImportError:
            logger.warning("xgboost not installed; skipping.")
    if not args.skip_lightgbm:
        try:
            from cvdrisk.models.train import train_lightgbm
            models_to_train.append(("lightgbm", train_lightgbm))
        except ImportError:
            logger.warning("lightgbm not installed; skipping.")

    # Training loop
    all_val_results = {}
    all_test_results = {}
    all_test_probas = {}
    all_estimators = {}
    all_params = {}

    for model_name, trainer_fn in models_to_train:
        is_tree = model_name in TREE_MODELS
        use_configs = configs if is_tree else configs_scaled
        use_X_val = X_val if is_tree else X_val_sc
        use_X_test = X_test if is_tree else X_test_sc

        # Tune on the "class_weight" strategy (a representative middle ground)
        tune_config = use_configs.get("class_weight", list(use_configs.values())[0])
        best_params = get_tuned_params(
            model_name, tune_config.X_train, tune_config.y_train,
            use_X_val, y_val, args.n_optuna_trials, args.skip_optuna
        )
        all_params[model_name] = best_params

        for strategy, config in use_configs.items():
            run_key = f"{model_name}_{strategy}"
            logger.info("Training %s ...", run_key)

            estimator, val_metrics, test_metrics, test_proba = train_one_model(
                model_name, trainer_fn, config.X_train, y_train,
                use_X_val, y_val, use_X_test, y_test, config, best_params, args
            )

            all_val_results[run_key] = val_metrics
            all_test_results[run_key] = test_metrics
            all_test_probas[run_key] = test_proba
            all_estimators[run_key] = estimator

            ci = bootstrap_roc_auc_ci(y_test.values, test_proba, n_bootstrap=500)
            logger.info(
                "  %s | test ROC-AUC=%.4f [%.4f-%.4f] PR-AUC=%.4f",
                run_key, test_metrics["roc_auc"], ci["ci_lower"], ci["ci_upper"],
                test_metrics["pr_auc"]
            )

            maybe_log_mlflow(
                args.skip_mlflow, run_key, {**best_params, "strategy": strategy},
                test_metrics, estimator, feature_cols, ci
            )

    # Model selection
    best_key = select_best_model(all_val_results)
    logger.info("BEST MODEL (by val ROC-AUC): %s", best_key)

    # Save best model bundle
    best_estimator = all_estimators[best_key]
    model_name_only = best_key.rsplit("_", 1)[0]
    is_tree = model_name_only in TREE_MODELS

    from cvdrisk.preprocessing.impute import fit_imputers
    train_raw = load_dataframe(PROCESSED_DATA_DIR / "train_unclipped.parquet")
    imputer_artifacts = fit_imputers(train_raw)

    from cvdrisk.features.engineer import MetabolicRiskIndexScaler
    from cvdrisk.preprocessing.impute import apply_imputers, compute_iqr_bounds, apply_iqr_clipping
    train_imp = apply_imputers(train_raw, imputer_artifacts)
    bounds = compute_iqr_bounds(train_imp, df_train_observed=train_raw)
    train_clip = apply_iqr_clipping(train_imp, bounds)
    mri_scaler = MetabolicRiskIndexScaler().fit(train_clip)

    bundle = ModelBundle(
        model_name=model_name_only,
        imbalance_strategy=best_key.split("_")[-1],
        estimator=best_estimator,
        imputer_artifacts=imputer_artifacts,
        mri_scaler=mri_scaler,
        scaler=None if is_tree else scaler,
        feature_names=feature_cols,
        val_metrics=all_val_results[best_key],
    )
    bundle_path = save_bundle(bundle, "best_model")
    logger.info("Best model saved: %s", bundle_path)

    # ---- Evaluation plots ----
    best_test_proba = all_test_probas[best_key]
    frs_proba = compute_framingham_risk(test_unclipped).values / 100.0

    # ROC + PR curves for top models + Framingham
    top_keys = sorted(all_test_results, key=lambda k: all_test_results[k]["roc_auc"], reverse=True)[:4]
    overlay = {k: (y_test.values, all_test_probas[k]) for k in top_keys}
    overlay["Framingham Risk Score"] = (y_test.values, frs_proba)
    plot_roc_curves(overlay)
    plot_pr_curves(overlay)
    plot_calibration_curves(overlay)
    plot_confusion_matrix(
        y_test.values, (best_test_proba >= 0.5).astype(int), best_key
    )

    # Permutation importance for best model
    use_X_test_for_imp = X_test if is_tree else X_test_sc
    imp_df = permutation_importance_fallback(best_estimator, use_X_test_for_imp, y_test)
    plot_permutation_importance(imp_df)
    imp_df.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)

    # SHAP (if installed)
    try:
        from cvdrisk.explainability.shap_explain import (
            compute_shap_values, plot_shap_summary, plot_shap_bar, plot_shap_local_explanation,
        )
        X_bg = use_X_test_for_imp.sample(min(200, len(use_X_test_for_imp)), random_state=RANDOM_SEED)
        shap_vals = compute_shap_values(best_estimator, X_bg, use_X_test_for_imp.iloc[:500])
        plot_shap_summary(shap_vals)
        plot_shap_bar(shap_vals)
        plot_shap_local_explanation(shap_vals, row_index=0)
        logger.info("SHAP plots saved.")
    except ImportError:
        logger.info("shap not installed; SHAP plots skipped (permutation importance used instead).")

    # DeLong test: best ML model vs Framingham
    delong_result = delong_roc_test(y_test.values, best_test_proba, frs_proba)
    logger.info(
        "DeLong test (%s vs Framingham): AUC_ML=%.4f AUC_FRS=%.4f z=%.3f p=%.4f",
        best_key, delong_result["auc_a"], delong_result["auc_b"],
        delong_result["z_statistic"], delong_result["p_value"],
    )

    # Risk stratification table for best model
    tier = stratify_risk(best_test_proba)
    strat_table = risk_stratification_table(y_test.values, tier)
    logger.info("Risk stratification:\n%s", strat_table.to_string(index=False))

    # Save all results
    comparison = model_comparison_table(all_test_results)
    comparison.to_csv(REPORTS_DIR / "model_comparison_test.csv")
    logger.info("Model comparison table saved to reports/model_comparison_test.csv")

    delong_df = pd.DataFrame([{**delong_result, "comparison": f"{best_key}_vs_Framingham"}])
    delong_df.to_csv(REPORTS_DIR / "delong_test_results.csv", index=False)

    strat_table.to_csv(REPORTS_DIR / "risk_stratification.csv", index=False)

    logger.info("=" * 70)
    logger.info("Training complete. Best model: %s (test ROC-AUC=%.4f)",
                best_key, all_test_results[best_key]["roc_auc"])
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
