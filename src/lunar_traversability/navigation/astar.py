"""A* path planning on a 2-D cost grid.

Rewritten and de-duplicated from the four near-identical `Navigation_system*.py` scripts in the
legacy folder (themselves derived from isro-submission/ISRO-InterIIT, Apache-2.0). Changes vs. legacy:
  * decoupled from the hardcoded 42x43 grid, the matplotlib UI, and pixel<->node mapping;
  * operates on an arbitrary 2-D `cost` array (cost per cell to *enter* it);
  * diagonal moves are gated to avoid cutting corners next to hazards (configurable);
  * pure, importable, and unit-testable.

This is the *base* planner. The reliability-aware variant (which inflates cost in low-reliability,
likely-hallucinated regions) is built on top of this in `lunar_traversability.navigation` for contribution C2.
"""
from __future__ import annotations

from heapq import heappop, heappush

import numpy as np
from numpy.typing import NDArray

Node = tuple[int, int]

_ORTHO: tuple[Node, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAG: tuple[Node, ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def octile_distance(a: Node, b: Node) -> float:
    """Admissible heuristic for 8-connected grids (diagonal cost = sqrt(2) ~ 1.414)."""
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    return (dr + dc) + (np.sqrt(2.0) - 2.0) * min(dr, dc)


def _diagonal_allowed(r: int, c: int, cost: NDArray, safe_max: float) -> bool:
    """Disallow diagonal movement next to any non-safe orthogonal neighbour (no corner-cutting)."""
    rows, cols = cost.shape
    for dr, dc in _ORTHO:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and cost[nr, nc] > safe_max:
            return False
    return True


def a_star(
    cost: NDArray[np.floating],
    start: Node,
    goal: Node,
    *,
    allow_diagonal: bool = True,
    safe_max: float = 1.0,
    diagonal_penalty: float = np.sqrt(2.0),
    blocked_above: float | None = None,
) -> list[Node] | None:
    """Shortest least-cost path from ``start`` to ``goal`` on a cost grid.

    Parameters
    ----------
    cost : 2-D array; ``cost[r, c]`` is the cost to enter cell (r, c).
    allow_diagonal : enable 8-connectivity (gated by ``_diagonal_allowed``).
    safe_max : cells with cost <= this are "safe"; used for the corner-cutting gate.
    diagonal_penalty : multiplier applied to entry cost for diagonal moves.
    blocked_above : if set, cells with cost > this are impassable (never entered).

    Returns the path as a list of (row, col) nodes including ``start`` and ``goal``,
    or ``None`` if no path exists.
    """
    rows, cols = cost.shape
    for name, (r, c) in (("start", start), ("goal", goal)):
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError(f"{name} {(r, c)} is outside grid of shape {cost.shape}")

    def passable(node: Node) -> bool:
        return blocked_above is None or cost[node] <= blocked_above

    if not passable(goal):
        return None

    open_set: list[tuple[float, Node]] = [(0.0, start)]
    came_from: dict[Node, Node] = {}
    g_score: dict[Node, float] = {start: 0.0}

    while open_set:
        _, current = heappop(open_set)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]

        r, c = current
        moves = list(_ORTHO)
        if allow_diagonal and _diagonal_allowed(r, c, cost, safe_max):
            moves += _DIAG

        for dr, dc in moves:
            neighbor = (r + dr, c + dc)
            nr, nc = neighbor
            if not (0 <= nr < rows and 0 <= nc < cols) or not passable(neighbor):
                continue
            step = float(cost[neighbor])
            if dr != 0 and dc != 0:
                step *= diagonal_penalty
            tentative = g_score[current] + step
            if tentative < g_score.get(neighbor, np.inf):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                f = tentative + octile_distance(neighbor, goal)
                heappush(open_set, (f, neighbor))

    return None
