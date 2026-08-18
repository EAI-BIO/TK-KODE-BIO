"""
Regression test suite for TK-KODE v4.0.

Run with:  pytest test_tk_kode.py -v

These tests exist to lock in the two classes of bugs found during review
(the AICc small-sample boundary bug, and the lack of real floor-censoring
support) so they can't silently regress, plus basic sanity checks on the
statistical outputs and error-handling behavior.
"""
import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location("tk_kode", os.path.join(_HERE, "TK-KODE.py"))
tk = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tk)


# ---------------------------------------------------------------------------
# _aicc: small-sample boundary regression tests
# ---------------------------------------------------------------------------

class TestAICcBoundary:
    def test_three_points_does_not_return_inf(self):
        """n_points == n_params + 1 (the undefined-correction boundary) must
        still produce a finite, comparable score instead of collapsing to inf
        for every model."""
        score = tk._aicc(n_points=3, residual_sum_sq=1.0, n_params=2)
        assert np.isfinite(score)

    def test_three_points_still_discriminates_between_fits(self):
        """A better (lower RSS) fit at n=3 must score better than a worse one --
        this is the actual bug: previously both scored +inf and tied."""
        good_fit = tk._aicc(n_points=3, residual_sum_sq=0.01, n_params=2)
        bad_fit = tk._aicc(n_points=3, residual_sum_sq=10.0, n_params=2)
        assert good_fit < bad_fit

    def test_perfect_fit_scores_best_not_worst(self):
        """residual_sum_sq <= 0 (a perfect fit) must score as the BEST
        (most negative) option, not the worst (+inf)."""
        perfect = tk._aicc(n_points=5, residual_sum_sq=0.0, n_params=2)
        imperfect = tk._aicc(n_points=5, residual_sum_sq=1.0, n_params=2)
        assert perfect < imperfect
        assert np.isneginf(perfect)

    def test_four_points_matches_original_formula(self):
        """Above the boundary, the corrected-AICc formula should be unchanged
        from the original (this was never buggy for n >= 4)."""
        n, rss, k = 6, 2.5, 2
        expected_aic = n * np.log(rss / n) + 2.0 * k
        expected_corr = (2.0 * k * (k + 1.0)) / (n - k - 1.0)
        assert tk._aicc(n, rss, k) == pytest.approx(expected_aic + expected_corr)

    def test_model_selection_end_to_end_not_stuck_on_first_model(self):
        """End-to-end: a 3-visit subject whose true shape is linear (not the
        first-listed exponential_decay) should get linear selected."""
        df = pd.DataFrame({
            "subject_id": ["P1", "P1", "P1"],
            "visit_date": ["2020-01-01", "2021-01-01", "2022-01-01"],
            "measurement_value": [100.0, 90.0, 80.0],  # perfectly linear decline
        })
        opt = tk.TKKodeOptimizer(df, progression_direction="decline")
        opt.clean_and_transform()
        opt.run_all()
        res = opt.per_subject_results["P1"]
        assert res["best_model"] == "linear"


# ---------------------------------------------------------------------------
# Tobit MLE floor-censoring
# ---------------------------------------------------------------------------

class TestTobitCensoring:
    def _plateau_df(self):
        return pd.DataFrame({
            "subject_id": ["A1"] * 5,
            "visit_date": [
                "2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01",
            ],
            "measurement_value": [100.0, 70.0, 40.0, 15.0, 14.8],  # plateaus near a floor
        })

    def test_censored_subject_uses_tobit(self):
        df = self._plateau_df()
        opt = tk.TKKodeOptimizer(df, progression_direction="decline", measurement_floor=15.0)
        opt.clean_and_transform()
        assert opt.data_quality_report["points_flagged_as_floor_censored"] >= 1
        opt.run_all()
        res = opt.per_subject_results["A1"]
        assert res["used_tobit_mle"] is True
        assert res["n_points_tobit_censored"] >= 1

    def test_uncensored_subject_does_not_use_tobit(self):
        df = pd.DataFrame({
            "subject_id": ["B1"] * 4,
            "visit_date": ["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01"],
            "measurement_value": [100.0, 90.0, 80.0, 70.0],
        })
        opt = tk.TKKodeOptimizer(df, progression_direction="decline", measurement_floor=0.0)
        opt.clean_and_transform()
        opt.run_all()
        res = opt.per_subject_results["B1"]
        assert res["used_tobit_mle"] is False
        assert res["n_points_tobit_censored"] == 0

    def test_fully_censored_subject_is_flagged_low_confidence(self):
        """A subject with fewer than 2 non-censored points should never
        silently enter the cohort aggregate."""
        df = pd.DataFrame({
            "subject_id": ["C1"] * 3,
            "visit_date": ["2020-01-01", "2021-01-01", "2022-01-01"],
            "measurement_value": [8.0, 8.1, 8.0],
        })
        opt = tk.TKKodeOptimizer(df, progression_direction="decline", measurement_floor=8.0)
        opt.clean_and_transform()
        opt.run_all()
        res = opt.per_subject_results["C1"]
        assert res["flag_low_confidence_fit"] is True
        assert len(opt.standardized_rates) == 0


# ---------------------------------------------------------------------------
# Data cleaning / error handling
# ---------------------------------------------------------------------------

class TestDataCleaningAndRobustness:
    def test_missing_required_column_raises(self):
        df = pd.DataFrame({"subject_id": ["A"], "visit_date": ["2020-01-01"]})
        with pytest.raises(ValueError):
            tk.TKKodeOptimizer(df)

    def test_bad_dates_and_non_numeric_values_are_dropped_not_crashed(self):
        df = pd.DataFrame({
            "subject_id": ["A", "A", "A", "A"],
            "visit_date": ["2020-01-01", "not-a-date", "2022-01-01", "2023-01-01"],
            "measurement_value": [10.0, 9.0, "oops", 7.0],
        })
        opt = tk.TKKodeOptimizer(df)
        clean = opt.clean_and_transform()
        assert opt.data_quality_report["rows_dropped_unparseable_date"] == 1
        assert opt.data_quality_report["rows_dropped_non_numeric_measurement"] == 1
        assert len(clean) == 2

    def test_single_visit_subject_flagged_insufficient(self):
        df = pd.DataFrame({
            "subject_id": ["S1"],
            "visit_date": ["2020-01-01"],
            "measurement_value": [50.0],
        })
        opt = tk.TKKodeOptimizer(df)
        opt.clean_and_transform()
        opt.run_all()
        assert "status" in opt.per_subject_results["S1"]

    def test_one_bad_subject_does_not_abort_whole_cohort(self, monkeypatch):
        """run_all() must isolate a per-subject exception rather than letting
        it kill the batch."""
        df = pd.DataFrame({
            "subject_id": ["OK1", "OK1", "BAD1", "BAD1"],
            "visit_date": ["2020-01-01", "2021-01-01", "2020-01-01", "2021-01-01"],
            "measurement_value": [100.0, 90.0, 50.0, 45.0],
        })
        opt = tk.TKKodeOptimizer(df, progression_direction="decline")
        opt.clean_and_transform()

        original = tk.TKKodeOptimizer.model_progression

        def flaky(self, group_id):
            if group_id == "BAD1":
                raise RuntimeError("simulated unexpected failure")
            return original(self, group_id)

        monkeypatch.setattr(tk.TKKodeOptimizer, "model_progression", flaky)
        opt.run_all()  # must not raise
        assert "status" in opt.per_subject_results["BAD1"]
        assert "OK1" in opt.per_subject_results


# ---------------------------------------------------------------------------
# Sample size math sanity checks
# ---------------------------------------------------------------------------

class TestSampleSizeMath:
    def _cohort(self):
        # Five subjects with clean linear declines of varying steepness so
        # the cohort has real, computable spread.
        rows = []
        for i, slope in enumerate([-5.0, -6.0, -7.0, -5.5, -6.5]):
            sid = f"S{i}"
            for yr in range(4):
                rows.append({
                    "subject_id": sid,
                    "visit_date": f"{2020 + yr}-01-01",
                    "measurement_value": 100.0 + slope * yr,
                })
        return pd.DataFrame(rows)

    def test_below_minimum_cohort_returns_error_not_crash(self):
        df = pd.DataFrame({
            "subject_id": ["A", "A"],
            "visit_date": ["2020-01-01", "2021-01-01"],
            "measurement_value": [100.0, 90.0],
        })
        opt = tk.TKKodeOptimizer(df, progression_direction="decline")
        opt.clean_and_transform()
        opt.run_all()
        result = opt.compute_required_sample_size()
        assert "error" in result

    def test_sufficient_cohort_produces_positive_sample_size(self):
        opt = tk.TKKodeOptimizer(self._cohort(), progression_direction="decline")
        opt.clean_and_transform()
        opt.run_all()
        result = opt.compute_required_sample_size(
            target_power=0.8, alpha=0.05, therapeutic_efficacy=0.3
        )
        assert "error" not in result
        assert result["required_sample_size_per_arm"] >= 1
        ci = result["sample_size_95pct_bootstrap_ci_per_arm"]
        assert ci[0] <= ci[1]

    def test_attrition_adjustment_increases_or_holds_sample_size(self):
        opt = tk.TKKodeOptimizer(self._cohort(), progression_direction="decline")
        opt.clean_and_transform()
        opt.run_all()
        result = opt.compute_required_sample_size(
            annual_dropout_rate=0.2, trial_duration_years=2.0
        )
        assert result["required_sample_size_per_arm_attrition_adjusted"] >= result["required_sample_size_per_arm"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
