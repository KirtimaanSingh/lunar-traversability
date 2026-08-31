"""T6 — risk-aware cost construction over the tri-state reliability map (C2).

Turns the conformal tri-state map (SAFE / UNCERTAIN / HAZARD, from ``reliability.conformal``) into
an A* cost grid, and provides the naive baseline that *trusts the SR hazard map* for the E5/E6
comparison:

* **naive** — cost from the raw SR hazard score only: hazard-scored cells are penalised, everything
  else is cheap. This planner implicitly believes hallucinated detail and misses smoothed-away
  hazards.
* **risk-aware** — confirmed hazards are impassable; *uncertain* cells (possible hallucinations /
  untrustworthy SR) are traversable but expensive, so the planner detours around them when a
  moderately longer safe route exists, yet can still cross if no alternative exists (a rover stuck
  is safer than a rover in a crater, but a map with no route is useless).

Path-quality metrics against the *ground-truth* hazard map (real OHRC): ground-truth hazard hits,
length, and cost-optimality ratio vs. an oracle planned on the truth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from lunar_traversability.navigation.astar import Node, a_star
from lunar_traversability.reliability.conformal import HAZARD, SAFE, UNCERTAIN


@dataclass(frozen=True)
class RiskCostConfig:
    base: float = 1.0             # cost of entering a safe cell
    uncertain_mult: float = 25.0  # one uncertain cell ~ 25 safe steps (~50 m at 2 m cells); E6 sweeps this
    hazard_cost: float = 1e6     # sentinel; combined with blocked_above it is impassable
    blocked_above: float = 1e5   # cells above this cost are never entered


def naive_cost(score: NDArray, *, hazard_thresh: float = 0.35,
               cfg: RiskCostConfig = RiskCostConfig()) -> NDArray:
    """Baseline: trust the SR hazard score; block detected hazards, everything else is cheap."""
    cost = np.full(score.shape, cfg.base, dtype=np.float64)
    cost[score > hazard_thresh] = cfg.hazard_cost
    return cost


def risk_aware_cost(tri_state: NDArray, cfg: RiskCostConfig = RiskCostConfig()) -> NDArray:
    """Reliability-weighted cost: HAZARD impassable, UNCERTAIN expensive, SAFE cheap."""
    cost = np.full(tri_state.shape, cfg.base, dtype=np.float64)
    cost[tri_state == UNCERTAIN] = cfg.base * cfg.uncertain_mult
    cost[tri_state == HAZARD] = cfg.hazard_cost
    return cost


def oracle_cost(truth: NDArray, cfg: RiskCostConfig = RiskCostConfig()) -> NDArray:
    """Upper bound: plan on the real OHRC-derived hazard truth."""
    cost = np.full(truth.shape, cfg.base, dtype=np.float64)
    cost[truth.astype(bool)] = cfg.hazard_cost
    return cost


def plan(cost: NDArray, start: Node, goal: Node,
         cfg: RiskCostConfig = RiskCostConfig()) -> list[Node] | None:
    return a_star(cost, start, goal, safe_max=cfg.base, blocked_above=cfg.blocked_above)


def path_metrics(path: list[Node] | None, truth: NDArray,
                 oracle_path: list[Node] | None = None) -> dict:
    """Safety/optimality of a planned path judged against the ground-truth hazard map."""
    if path is None:
        return dict(found=False, length=np.nan, truth_hazard_hits=np.nan,
                    hit_free=False, optimality=np.nan)
    hits = int(sum(truth[r, c] for r, c in path))
    length = float(sum(
        np.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        for i in range(len(path) - 1)))
    opt = np.nan
    if oracle_path is not None and len(oracle_path) > 1:
        o_len = float(sum(
            np.hypot(oracle_path[i + 1][0] - oracle_path[i][0],
                     oracle_path[i + 1][1] - oracle_path[i][1])
            for i in range(len(oracle_path) - 1)))
        if o_len > 0:
            opt = length / o_len
    return dict(found=True, length=length, truth_hazard_hits=hits,
                hit_free=hits == 0, optimality=opt)
