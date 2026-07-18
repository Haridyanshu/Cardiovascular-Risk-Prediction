"""
test_pipeline.py
=================
Unit and integration tests for the CVD risk prediction data pipeline.

Tests the preprocessing, feature engineering, and evaluation modules
using small, self-contained synthetic DataFrames (not the real NHANES
data) to keep tests fast, deterministic, and free of file dependencies.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Minimal pytest compatibility shim when pytest is not installed
# ---------------------------------------------------------------------------
def _ensure_pytest():
    if "pytest" not in sys.modules:
        fake = types.ModuleType("pytest")
        def raises(exc, *a, **kw):
            import contextlib
            class _CM:
                def __enter__(self): return self
                def __exit__(self, tp, val, tb):
                    if tp is None:
                        raise AssertionError(f"Expected {exc.__name__} but nothing was raised.")
                    return issubclass(tp, exc)
            return _CM()
        fake.raises = raises
        fake.fixture = lambda f: f
        fake.mark = types.SimpleNamespace(parametrize=lambda *a, **k: (lambda f: f))
        sys.modules["pytest"] = fake
    return sys.modules["pytest"]


_ensure_pytest()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_cohort(n: int = 100, seed: int = 0) -> pd.DataFrame:
    """Synthetic NHANES-shaped analytic cohort (post-clean_cohort stage)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "SEQN": range(n),
        "cvd": rng.integers(0, 2, n).astype(float),
        "age": rng.uniform(20, 80, n),
        "sex": rng.choice(["Male", "Female"], n),
        "race_ethnicity": rng.choice(["Non-Hispanic White", "Non-Hispanic Black",
                                       "Mexican American", "Non-Hispanic Asian"], n),
        "bmi": rng.uniform(18, 45, n),
        "waist_circumference": rng.uniform(60, 130, n),
        "weight_kg": rng.uniform(50, 130, n),
        "height_cm": rng.uniform(150, 195, n),
        "total_cholesterol": rng.uniform(130, 280, n),
        "hdl_cholesterol": rng.uniform(25, 90, n),
        "ldl_cholesterol": rng.uniform(50, 220, n),
        "triglycerides": rng.uniform(40, 400, n),
        "hba1c": rng.uniform(4.5, 12, n),
        "fasting_glucose": rng.uniform(70, 250, n),
        "insulin": rng.uniform(2, 60, n),
        "hscrp": rng.uniform(0.1, 20, n),
        "sbp": rng.uniform(100, 180, n),
        "dbp": rng.uniform(60, 110, n),
        "smoking_status": rng.choice(["never", "former", "current"], n),
        "diabetes": rng.choice([0.0, 1.0], n),
        "hypertension": rng.choice([0.0, 1.0], n),
        "high_cholesterol_dx": rng.choice([0.0, 1.0], n),
        "sedentary_minutes": rng.uniform(0, 600, n),
    })


# ---------------------------------------------------------------------------
# Tests: build_target
# ---------------------------------------------------------------------------
class TestBuildTarget:
    def test_cvd_positive_when_any_condition_present(self):
        from cvdrisk.preprocessing.build_target import build_cvd_target
        df = pd.DataFrame({
            "SEQN": [1, 2, 3],
            "MCQ160B": [2.0, 1.0, 2.0],  # CHF: No, Yes, No
            "MCQ160C": [2.0, 2.0, 2.0],  # CHD: all No
            "MCQ160E": [2.0, 2.0, 2.0],  # MI: all No
        })
        result = build_cvd_target(df)
        assert result.loc[0, "cvd"] == 0.0
        assert result.loc[1, "cvd"] == 1.0

    def test_cvd_nan_when_all_missing(self):
        from cvdrisk.preprocessing.build_target import build_cvd_target
        df = pd.DataFrame({
            "SEQN": [1],
            "MCQ160B": [np.nan],
            "MCQ160C": [np.nan],
            "MCQ160E": [np.nan],
        })
        result = build_cvd_target(df)
        assert pd.isna(result.loc[0, "cvd"])

    def test_refused_coded_as_nan(self):
        from cvdrisk.preprocessing.build_target import build_cvd_target
        df = pd.DataFrame({
            "SEQN": [1],
            "MCQ160B": [7.0],   # Refused
            "MCQ160C": [9.0],   # Don't know
            "MCQ160E": [2.0],   # No
        })
        result = build_cvd_target(df)
        # B=refused -> NaN, C=don't know -> NaN, E=No -> 0
        # Not all missing, so cvd=0
        assert result.loc[0, "cvd"] == 0.0

    def test_raises_on_missing_source_cols(self):
        from cvdrisk.preprocessing.build_target import build_cvd_target
        pytest = sys.modules["pytest"]
        with pytest.raises(KeyError):
            build_cvd_target(pd.DataFrame({"SEQN": [1]}))


# ---------------------------------------------------------------------------
# Tests: split
# ---------------------------------------------------------------------------
class TestSplit:
    def test_sizes_sum_to_total(self):
        from cvdrisk.preprocessing.split import stratified_train_val_test_split
        df = _make_cohort(200)
        tr, vl, te = stratified_train_val_test_split(df)
        assert len(tr) + len(vl) + len(te) == 200

    def test_stratification_preserves_prevalence(self):
        from cvdrisk.preprocessing.split import stratified_train_val_test_split
        df = _make_cohort(500)
        original_prev = df["cvd"].mean()
        tr, vl, te = stratified_train_val_test_split(df)
        for split in (tr, vl, te):
            assert abs(split["cvd"].mean() - original_prev) < 0.05

    def test_no_leakage_across_splits(self):
        from cvdrisk.preprocessing.split import stratified_train_val_test_split
        df = _make_cohort(200)
        tr, vl, te = stratified_train_val_test_split(df)
        seqn_tr = set(tr["SEQN"])
        seqn_vl = set(vl["SEQN"])
        seqn_te = set(te["SEQN"])
        assert seqn_tr.isdisjoint(seqn_vl)
        assert seqn_tr.isdisjoint(seqn_te)
        assert seqn_vl.isdisjoint(seqn_te)


# ---------------------------------------------------------------------------
# Tests: imputation
# ---------------------------------------------------------------------------
class TestImputation:
    def test_no_missing_after_impute(self):
        from cvdrisk.preprocessing.impute import fit_imputers, apply_imputers
        df = _make_cohort(100)
        df.loc[::5, "bmi"] = np.nan
        # Use np.nan (not None) for string columns -- None becomes the string
        # "None" in pandas object/string arrays, not a missing value sentinel.
        df = df.copy()
        df["smoking_status"] = df["smoking_status"].astype(object)
        df.loc[::7, "smoking_status"] = np.nan
        artifacts = fit_imputers(df)
        df_imp = apply_imputers(df, artifacts)
        assert df_imp["bmi"].isna().sum() == 0
        assert df_imp["smoking_status"].isna().sum() == 0

    def test_imputer_fit_only_on_train_not_leaks(self):
        from cvdrisk.preprocessing.impute import fit_imputers, apply_imputers
        train = _make_cohort(80)
        test = _make_cohort(20, seed=99)
        test.loc[:, "bmi"] = np.nan
        artifacts = fit_imputers(train)
        test_imp = apply_imputers(test, artifacts)
        # imputed median should be train's median, not test's NaN
        expected_fill = float(np.nanmedian(train["bmi"]))
        assert abs(test_imp["bmi"].iloc[0] - expected_fill) < 1e-9

    def test_iqr_bounds_skip_zero_iqr_columns(self):
        from cvdrisk.preprocessing.impute import compute_iqr_bounds
        df = _make_cohort(100)
        df["bmi"] = 25.0   # constant -> IQR=0 -> should be skipped
        bounds = compute_iqr_bounds(df, cols=["bmi", "sbp"])
        assert "bmi" not in bounds
        assert "sbp" in bounds


# ---------------------------------------------------------------------------
# Tests: feature engineering
# ---------------------------------------------------------------------------
class TestFeatureEngineering:
    def test_clinical_ratios_no_infinity(self):
        from cvdrisk.features.engineer import add_clinical_ratios
        df = _make_cohort(50)
        df.loc[0, "hdl_cholesterol"] = 0.0  # would cause inf without guard
        out = add_clinical_ratios(df)
        assert not np.isinf(out["cholesterol_hdl_ratio"]).any()

    def test_bmi_category_assigned_correctly(self):
        from cvdrisk.features.engineer import add_bmi_category
        df = pd.DataFrame({"bmi": [16.0, 22.0, 27.0, 35.0]})
        out = add_bmi_category(df)
        assert list(out["bmi_category"]) == ["Underweight", "Normal", "Overweight", "Obese"]

    def test_metabolic_risk_index_between_0_and_1_on_train(self):
        from cvdrisk.features.engineer import MetabolicRiskIndexScaler
        df = _make_cohort(100)
        scaler = MetabolicRiskIndexScaler().fit(df)
        idx = scaler.transform(df)
        # Should be in [0,1] for in-sample data (exact on train, not strict for OOD)
        assert (idx >= -0.05).all() and (idx <= 1.05).all()


# ---------------------------------------------------------------------------
# Tests: evaluation metrics
# ---------------------------------------------------------------------------
class TestEvaluationMetrics:
    def test_all_keys_present(self):
        from cvdrisk.evaluation.metrics import compute_all_metrics
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 100)
        p = rng.random(100)
        metrics = compute_all_metrics(y, p)
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc", "balanced_accuracy"):
            assert key in metrics

    def test_perfect_predictions(self):
        from cvdrisk.evaluation.metrics import compute_all_metrics
        y = np.array([0, 0, 1, 1])
        p = np.array([0.05, 0.05, 0.95, 0.95])
        m = compute_all_metrics(y, p)
        assert m["roc_auc"] == 1.0
        assert m["recall"] == 1.0

    def test_bootstrap_ci_contains_point_estimate(self):
        from cvdrisk.evaluation.metrics import bootstrap_roc_auc_ci
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 200)
        p = rng.random(200) + y * 0.3
        ci = bootstrap_roc_auc_ci(y, p, n_bootstrap=200)
        assert ci["ci_lower"] <= ci["point_estimate"] <= ci["ci_upper"]


# ---------------------------------------------------------------------------
# Tests: risk stratification
# ---------------------------------------------------------------------------
class TestRiskStratification:
    def test_three_tiers_assigned(self):
        from cvdrisk.models.select import stratify_risk
        proba = np.array([0.01, 0.10, 0.40])
        tiers = list(stratify_risk(proba))
        assert tiers == ["Low", "Medium", "High"]

    def test_monotone_observed_prevalence(self):
        from cvdrisk.models.select import stratify_risk, risk_stratification_table
        rng = np.random.default_rng(2)
        # Build data where higher predicted risk -> higher true CVD rate
        n = 300
        proba = rng.random(n)
        y = (rng.random(n) < proba * 0.8).astype(int)
        tier = stratify_risk(proba)
        table = risk_stratification_table(y, tier)
        prevs = table["observed_prevalence_pct"].values
        # Monotone increasing (Low < Medium < High)
        assert prevs[0] <= prevs[1] <= prevs[2]


# ---------------------------------------------------------------------------
# Runner (works without pytest installed too)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import traceback
    all_test_classes = [
        TestBuildTarget, TestSplit, TestImputation,
        TestFeatureEngineering, TestEvaluationMetrics, TestRiskStratification,
    ]
    total, passed = 0, 0
    for cls in all_test_classes:
        inst = cls()
        for name in dir(inst):
            if not name.startswith("test_"):
                continue
            total += 1
            try:
                getattr(inst, name)()
                print(f"PASS  {cls.__name__}.{name}")
                passed += 1
            except Exception:
                print(f"FAIL  {cls.__name__}.{name}")
                traceback.print_exc()
    print(f"\n{passed}/{total} passed")
    if passed < total:
        sys.exit(1)
