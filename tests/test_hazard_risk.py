"""T5/T6 tests: hazard operator physics, tri-state cost semantics, risk-aware vs naive planning."""
import numpy as np

from lunar_traversability.hazard.detect import (
    HazardConfig, hazard_score, hazard_truth, pool_uncertainty, roughness, shadow_mask,
)
from lunar_traversability.navigation.risk import (
    RiskCostConfig, naive_cost, oracle_cost, path_metrics, plan, risk_aware_cost,
)
from lunar_traversability.reliability.conformal import HAZARD, SAFE, UNCERTAIN


def _terrain(seed=0, n=256):
    """Flat mid-grey terrain with one dark (shadow) square and one high-texture square."""
    rng = np.random.default_rng(seed)
    img = 0.5 + rng.normal(0, 0.005, (n, n)).astype(np.float32)
    img[40:80, 40:80] = 0.08                       # shadow block
    # rough block: strong enough to sit in the top-decile roughness regime the calibrated
    # rough_ref (0.36) treats as hazard
    img[160:200, 160:200] += rng.normal(0, 0.35, (40, 40))
    return np.clip(img, 0, 1)


def test_shadow_and_roughness_fire_in_right_places():
    img = _terrain()
    sh = shadow_mask(img)
    assert sh[50:70, 50:70].mean() > 0.9      # inside the dark block
    assert sh[120:140, 120:140].mean() < 0.05  # flat terrain
    ro = roughness(img)
    assert ro[170:190, 170:190].mean() > 3 * ro[120:140, 120:140].mean()


def test_hazard_score_and_truth_grid():
    img = _terrain()
    cfg = HazardConfig()
    score = hazard_score(img, cfg)
    truth = hazard_truth(img, cfg)
    assert score.shape == (256 // cfg.cell, 256 // cfg.cell)
    assert truth.dtype == bool
    # both planted hazards must be detected; flat terrain must not fire
    assert truth[6:9, 6:9].any() and truth[21:24, 21:24].any()
    assert not truth[14:17, 14:17].any()


def test_pool_uncertainty_matches_grid():
    var = np.ones((256, 256), np.float32)
    cfg = HazardConfig()
    assert pool_uncertainty(var, cfg).shape == (32, 32)


def _tri_state_wall():
    """SAFE field with a HAZARD wall pierced by an UNCERTAIN gap; a safe detour exists around."""
    t = np.full((21, 21), SAFE, dtype=np.int8)
    t[10, 2:19] = HAZARD
    t[10, 10] = UNCERTAIN
    t[10, 0:2] = SAFE  # detour corridor at the left edge
    return t


def test_risk_aware_prefers_safe_detour_over_uncertain_gap():
    tri = _tri_state_wall()
    cost = risk_aware_cost(tri)
    p = plan(cost, (0, 10), (20, 10))
    assert p is not None
    # crossing row 10 must happen in the safe corridor (cols 0-1), not the uncertain gap (col 10)
    crossing_cols = [c for r, c in p if r == 10]
    assert all(c < 2 for c in crossing_cols)


def test_risk_aware_crosses_uncertain_when_no_alternative():
    tri = np.full((21, 21), SAFE, dtype=np.int8)
    tri[10, :] = HAZARD
    tri[10, 10] = UNCERTAIN  # only opening
    p = plan(risk_aware_cost(tri), (0, 10), (20, 10))
    assert p is not None and (10, 10) in p


def test_confirmed_hazard_is_impassable():
    tri = np.full((5, 5), SAFE, dtype=np.int8)
    tri[2, :] = HAZARD  # full wall
    assert plan(risk_aware_cost(tri), (0, 2), (4, 2)) is None


def test_naive_planner_walks_into_missed_hazard():
    """Hazard invisible to the (smoothed) SR score but present in truth -> naive hits it."""
    score = np.zeros((21, 21), np.float32)          # SR sees nothing
    truth = np.zeros((21, 21), bool)
    truth[10, :] = True                              # real hazard wall
    naive = plan(naive_cost(score), (0, 10), (20, 10))
    m = path_metrics(naive, truth)
    assert m["found"] and m["truth_hazard_hits"] >= 1

    # risk-aware with those cells flagged UNCERTAIN still crosses (no alternative) but the
    # comparison metric shows it pays cost where naive was blind
    tri = np.full((21, 21), SAFE, dtype=np.int8)
    tri[10, :] = UNCERTAIN
    risky = plan(risk_aware_cost(tri), (0, 10), (20, 10))
    assert risky is not None


def test_path_metrics_optimality_ratio():
    truth = np.zeros((11, 11), bool)
    ocost = oracle_cost(truth)
    oracle = plan(ocost, (0, 0), (10, 10))
    m = path_metrics(oracle, truth, oracle_path=oracle)
    assert m["hit_free"] and abs(m["optimality"] - 1.0) < 1e-9
