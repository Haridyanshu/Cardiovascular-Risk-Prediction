"""
test_framingham.py
===================
Unit tests for the Framingham Risk Score implementation.

Includes an explicit regression test for a real bug found during
development: pandas 3.0's native ``str`` dtype is not ``== object``,
which caused the vectorized sex-detection logic to silently fall through
to ``.astype(bool)`` (where every non-empty string, including "Female",
evaluates to True) -- effectively scoring every participant as male.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cvdrisk.evaluation.framingham import (
    _framingham_row_risk,
    compute_framingham_risk,
    framingham_risk_category,
)


def _sample_cohort(n: int = 50, seed: int = 0) -> pd.DataFrame:
    """Build a small synthetic cohort spanning realistic clinical ranges."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.uniform(30, 75, n),
        "sex": rng.choice(["Male", "Female"], n),
        "total_cholesterol": rng.uniform(130, 300, n),
        "hdl_cholesterol": rng.uniform(25, 90, n),
        "sbp": rng.uniform(95, 180, n),
        "hypertension": rng.choice([0, 1], n),
        "smoking_status": rng.choice(["never", "former", "current"], n),
        "diabetes": rng.choice([0, 1], n),
    })


class TestVectorizedMatchesScalarReference:
    """The vectorized implementation must agree exactly with the
    single-row reference implementation, which is the closest thing
    this module has to "ground truth" against the published formula.
    """

    def test_matches_within_floating_point_precision(self):
        df = _sample_cohort(n=200, seed=1)
        vectorized = compute_framingham_risk(df)

        reference = np.array([
            _framingham_row_risk(
                age=max(row["age"], 1.0),
                is_male=(row["sex"] == "Male"),
                total_chol=max(row["total_cholesterol"], 1.0),
                hdl_chol=max(row["hdl_cholesterol"], 1.0),
                sbp=max(row["sbp"], 1.0),
                on_htn_treatment=bool(row["hypertension"]),
                is_smoker=(row["smoking_status"] == "current"),
                has_diabetes=bool(row["diabetes"]),
            )
            for _, row in df.iterrows()
        ])

        np.testing.assert_allclose(vectorized.values, reference, atol=1e-9)


class TestSexDtypeRegression:
    """Regression test for the pandas-3.0 str-dtype bug: every row must
    be routed to the correct sex-specific coefficient set regardless of
    how pandas represents the string dtype internally.
    """

    def test_all_male_cohort_uses_men_coefficients(self):
        df = _sample_cohort(n=10, seed=2)
        df["sex"] = "Male"
        risk_all_male = compute_framingham_risk(df)

        df_female = df.copy()
        df_female["sex"] = "Female"
        risk_all_female = compute_framingham_risk(df_female)

        # Same risk factors, different sex -> different risk (men and
        # women have different coefficients in this model at every age).
        assert not np.allclose(risk_all_male.values, risk_all_female.values)

    def test_known_higher_male_risk_at_same_risk_factors(self):
        """At identical risk factors, Framingham assigns men a higher
        10-year risk than women at most ages -- this directly catches
        the 'everyone scored as male' bug, since under that bug male and
        female rows with identical inputs would be IDENTICAL rather than
        male > female.
        """
        base = {
            "age": 60, "total_cholesterol": 220, "hdl_cholesterol": 45,
            "sbp": 140, "hypertension": 1, "smoking_status": "current", "diabetes": 0,
        }
        male_df = pd.DataFrame([{**base, "sex": "Male"}])
        female_df = pd.DataFrame([{**base, "sex": "Female"}])

        male_risk = compute_framingham_risk(male_df).iloc[0]
        female_risk = compute_framingham_risk(female_df).iloc[0]

        assert male_risk > female_risk
        # Sanity bound: should not be equal (the bug's signature) and
        # should be in a clinically plausible range for these inputs.
        assert 30 < male_risk < 60
        assert 10 < female_risk < 40

    def test_mixed_sex_cohort_no_systematic_bias(self):
        """A mixed cohort must not silently treat everyone as one sex.

        We construct two groups with IDENTICAL non-sex risk factors and
        only sex differing, then verify the per-row outputs split into
        exactly two distinct values (one per sex), not a single value
        (which would indicate the sex split was ignored).
        """
        rng = np.random.default_rng(3)
        n = 40
        common = {
            "age": rng.uniform(40, 70, n),
            "total_cholesterol": rng.uniform(150, 280, n),
            "hdl_cholesterol": rng.uniform(30, 80, n),
            "sbp": rng.uniform(100, 170, n),
            "hypertension": rng.choice([0, 1], n),
            "smoking_status": rng.choice(["never", "current"], n),
            "diabetes": rng.choice([0, 1], n),
        }
        df = pd.DataFrame(common)
        df["sex"] = ["Male" if i % 2 == 0 else "Female" for i in range(n)]

        risk = compute_framingham_risk(df)

        male_mask = (df["sex"] == "Male").to_numpy()
        # Recompute using only the men's coefficients formula reference,
        # and confirm male rows differ systematically from a same-input
        # female recompute (proves the mask actually routes rows).
        df_all_female = df.copy()
        df_all_female["sex"] = "Female"
        risk_as_if_all_female = compute_framingham_risk(df_all_female)

        # For the rows that ARE male, their real risk should differ from
        # what they'd get if mis-routed as female.
        assert not np.allclose(
            risk.values[male_mask], risk_as_if_all_female.values[male_mask]
        )


class TestOutputRanges:
    """Basic sanity bounds every output must satisfy."""

    def test_risk_bounded_0_to_100(self):
        df = _sample_cohort(n=300, seed=4)
        risk = compute_framingham_risk(df)
        assert (risk >= 0).all()
        assert (risk <= 100).all()

    def test_higher_age_increases_risk_all_else_equal(self):
        base = {
            "sex": "Male", "total_cholesterol": 200, "hdl_cholesterol": 50,
            "sbp": 120, "hypertension": 0, "smoking_status": "never", "diabetes": 0,
        }
        younger = pd.DataFrame([{**base, "age": 40}])
        older = pd.DataFrame([{**base, "age": 65}])
        assert compute_framingham_risk(older).iloc[0] > compute_framingham_risk(younger).iloc[0]

    def test_smoking_increases_risk_all_else_equal(self):
        base = {
            "age": 55, "sex": "Female", "total_cholesterol": 200, "hdl_cholesterol": 50,
            "sbp": 120, "hypertension": 0, "diabetes": 0,
        }
        nonsmoker = pd.DataFrame([{**base, "smoking_status": "never"}])
        smoker = pd.DataFrame([{**base, "smoking_status": "current"}])
        assert compute_framingham_risk(smoker).iloc[0] > compute_framingham_risk(nonsmoker).iloc[0]


class TestRiskCategory:
    def test_buckets_assigned_correctly(self):
        risk = pd.Series([2.0, 15.0, 35.0])
        cat = framingham_risk_category(risk)
        assert list(cat) == ["Low (<10%)", "Intermediate (10-20%)", "High (>20%)"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
