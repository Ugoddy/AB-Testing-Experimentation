"""Unit tests for the statistics engine - checked against scipy / known values."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from abtest import (
    ExperimentConfig,
    benjamini_hochberg,
    beta_binomial_ab,
    cuped_ttest,
    holm_correction,
    mde_for_sample_size,
    obrien_fleming_boundary,
    run_full_analysis,
    sample_size_proportions,
    srm_check,
    two_proportion_ztest,
    welch_ttest,
)
from abtest.power import estimate_duration_days


# ---------- SRM ----------
def test_srm_balanced_split_passes():
    assert not srm_check(5000, 5050)["srm_detected"]


def test_srm_detects_broken_split():
    res = srm_check(5000, 5600)
    assert res["srm_detected"] and res["p_value"] < 0.001


# ---------- z-test ----------
def test_ztest_matches_chi_square():
    # A 2x2 chi-square without continuity correction equals z^2
    x_c, n_c, x_t, n_t = 120, 1000, 150, 1000
    res = two_proportion_ztest(x_c, n_c, x_t, n_t)
    table = [[x_c, n_c - x_c], [x_t, n_t - x_t]]
    chi2, p, *_ = stats.chi2_contingency(table, correction=False)
    assert res["z_stat"] ** 2 == pytest.approx(chi2, rel=1e-6)
    assert res["p_value"] == pytest.approx(p, rel=1e-6)


def test_ztest_no_difference():
    res = two_proportion_ztest(100, 1000, 100, 1000)
    assert res["p_value"] == pytest.approx(1.0)
    assert res["abs_ci_low"] < 0 < res["abs_ci_high"]


def test_ztest_rejects_bad_input():
    with pytest.raises(ValueError):
        two_proportion_ztest(20, 10, 5, 10)


# ---------- Welch ----------
def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(10, 3, 400), rng.normal(10.6, 4, 350)
    ours = welch_ttest(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    assert ours["t_stat"] == pytest.approx(ref.statistic, rel=1e-6)
    assert ours["p_value"] == pytest.approx(ref.pvalue, rel=1e-6)


# ---------- CUPED ----------
def test_cuped_reduces_variance_and_keeps_effect():
    rng = np.random.default_rng(7)
    n = 5000
    x_c, x_t = rng.normal(50, 10, n), rng.normal(50, 10, n)
    y_c = 0.8 * x_c + rng.normal(0, 5, n)
    y_t = 0.8 * x_t + rng.normal(0, 5, n) + 1.0  # true effect = 1.0
    res = cuped_ttest(y_c, x_c, y_t, x_t)
    assert res["variance_reduction"] > 0.5
    assert res["ci_width_cuped"] < res["ci_width_raw"]
    assert res["cuped"]["abs_ci_low"] < 1.0 < res["cuped"]["abs_ci_high"]


# ---------- Bayesian ----------
def test_bayes_clear_winner():
    res = beta_binomial_ab(100, 1000, 160, 1000, draws=50_000)
    assert res["prob_treatment_better"] > 0.99
    assert res["expected_loss_treatment"] < res["expected_loss_control"]


def test_bayes_identical_groups_near_half():
    res = beta_binomial_ab(100, 1000, 100, 1000, draws=50_000)
    assert 0.45 < res["prob_treatment_better"] < 0.55


# ---------- Power ----------
def test_sample_size_reference_value():
    # 10% baseline, +10% relative lift, alpha 0.05, power 0.8 -> ~14.7k per group
    res = sample_size_proportions(0.10, 0.10)
    assert 14_000 < res["n_control"] < 15_500


def test_mde_and_sample_size_are_consistent():
    n = sample_size_proportions(0.10, 0.10)["n_control"]
    assert mde_for_sample_size(0.10, n)["mde_relative"] == pytest.approx(0.10, rel=0.05)


def test_duration_rounds_up_to_full_weeks():
    res = estimate_duration_days(n_total=30_000, daily_traffic=4_000)
    assert res["days_needed"] == 8 and res["recommended_days"] == 14


# ---------- Corrections / sequential ----------
def test_holm_and_bh():
    p = [0.01, 0.04, 0.03, 0.20]
    holm = holm_correction(p)
    bh = benjamini_hochberg(p)
    assert holm[0] == pytest.approx(0.04)
    assert all(b <= h + 1e-12 for b, h in zip(bh, holm))
    assert all(a >= raw for a, raw in zip(holm, p))


def test_obrien_fleming_strict_early():
    assert obrien_fleming_boundary(0.25) > obrien_fleming_boundary(1.0)
    assert obrien_fleming_boundary(1.0) == pytest.approx(1.959964, rel=1e-5)


# ---------- Full pipeline ----------
def _toy_df(n=20_000, lift=0.2, seed=3):
    rng = np.random.default_rng(seed)
    group = rng.choice(["A", "B"], n)
    p = np.where(group == "B", 0.10 * (1 + lift), 0.10)
    return pd.DataFrame({
        "user_id": np.arange(n),
        "timestamp": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 14, n), unit="D"),
        "group": group,
        "converted": (rng.random(n) < p).astype(int),
        "device": rng.choice(["mobile", "desktop"], n),
    })


def test_full_analysis_ship():
    rep = run_full_analysis(_toy_df(), ExperimentConfig(planned_days=14))
    assert rep["decision"]["decision"] == "SHIP"
    assert len(rep["daily"]) == 14
    assert {s["value"] for s in rep["segments"]["device"]} == {"mobile", "desktop"}


def test_full_analysis_inconclusive():
    rep = run_full_analysis(_toy_df(lift=0.0, seed=11))
    assert rep["decision"]["decision"] == "INCONCLUSIVE"


def test_full_analysis_flags_srm():
    df = _toy_df()
    df = pd.concat([df, df[df.group == "B"].assign(user_id=lambda d: d.user_id + 10**6).head(3000)])
    rep = run_full_analysis(df)
    assert rep["srm"]["srm_detected"]
    assert rep["decision"]["decision"].startswith("INVALID")


def test_users_in_both_groups_are_removed():
    df = pd.DataFrame({"user_id": [1, 1, 2, 3, 4, 5], "group": ["control", "treatment", "control", "treatment",
                                                                 "control", "treatment"],
                       "converted": [0, 1, 0, 1, 1, 0]})
    rep = run_full_analysis(df)
    assert rep["n_users"] == 4
