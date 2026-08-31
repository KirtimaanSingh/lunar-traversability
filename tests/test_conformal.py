"""T4 tests: split-conformal quantile correctness, coverage guarantee (statistical), tri-state logic."""
import numpy as np
import pytest

from lunar_traversability.reliability.conformal import (
    HAZARD, SAFE, UNCERTAIN,
    MondrianConformalHazard, conformal_quantile, empirical_coverage,
)


def test_conformal_quantile_finite_sample_inflation():
    # with n=9, alpha=0.1: k=ceil(10*0.9)=9 -> the maximum, stricter than the plain 90% quantile
    scores = np.arange(1, 10, dtype=float)
    assert conformal_quantile(scores, 0.1) == 9.0


def test_conformal_quantile_small_stratum_is_conservative():
    assert conformal_quantile(np.array([]), 0.1) == float("inf")
    assert conformal_quantile(np.array([0.5]), 0.1) == float("inf")  # n=1 can't support 90%


def _synthetic(n, seed, shift=0.0):
    """Hazard cells score high, safe cells low; u correlates with score noise."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.3
    u = rng.gamma(2.0, 0.05, n)
    noise = rng.normal(0, 0.05 + 2.0 * u)
    s = np.clip(np.where(y, 0.75, 0.25) + noise + shift, 0, 1)
    return s, u, y


def test_marginal_coverage_holds_in_distribution():
    s, u, y = _synthetic(20000, seed=1)
    cal = MondrianConformalHazard(alpha=0.1, n_bins=3).fit(s, u, y)
    s2, u2, y2 = _synthetic(20000, seed=2)
    cov = empirical_coverage(cal, s2, u2, y2)
    # exchangeable draws: realised coverage must be >= nominal minus small-sample slack
    assert cov["cov_hazard"] >= 0.88
    assert cov["cov_safe"] >= 0.88


def test_coverage_degrades_under_shift_and_is_measurable():
    s, u, y = _synthetic(20000, seed=1)
    cal = MondrianConformalHazard(alpha=0.1, n_bins=3).fit(s, u, y)
    s3, u3, y3 = _synthetic(20000, seed=3, shift=-0.25)  # scores systematically depressed
    cov = empirical_coverage(cal, s3, u3, y3)
    # hazard-side coverage must drop measurably (that drop is the paper's E4 shift finding)
    assert cov["cov_hazard"] < 0.85


def test_tri_state_semantics():
    cal = MondrianConformalHazard(alpha=0.1, n_bins=1)
    s, u, y = _synthetic(5000, seed=5)
    cal.fit(s, u, y)
    out = cal.classify(np.array([0.99, 0.01, 0.5]), np.array([0.01, 0.01, 0.01]))
    assert out[0] == HAZARD
    assert out[1] == SAFE
    assert out[2] == UNCERTAIN
    assert out.dtype == np.int8


def test_high_uncertainty_bin_flags_more_uncertain():
    s, u, y = _synthetic(30000, seed=7)
    cal = MondrianConformalHazard(alpha=0.1, n_bins=3).fit(s, u, y)
    s2, u2, y2 = _synthetic(30000, seed=8)
    cov = empirical_coverage(cal, s2, u2, y2)
    fu = [b["frac_uncertain"] for b in cov["per_bin"]]
    # noise scales with u, so the top uncertainty bin must abstain more than the bottom bin
    assert fu[-1] > fu[0]
