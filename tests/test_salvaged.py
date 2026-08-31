"""Smoke tests for the first salvaged modules (geo.haversine, navigation.a_star)."""
import numpy as np

from lunar_traversability.geo import haversine
from lunar_traversability.navigation import a_star, octile_distance


def test_haversine_zero_distance():
    assert haversine(70.0, -15.0, 70.0, -15.0) == 0.0


def test_haversine_known_separation_monotonic_and_scaled():
    # One degree of latitude on the Moon ~ R * (pi/180) ~ 30.3 km.
    d = float(haversine(0.0, 0.0, 0.0, 1.0))
    assert 30.0 < d < 30.7
    # Vectorized one-to-many broadcasting works.
    many = haversine(0.0, 0.0, np.array([0.0, 0.0]), np.array([1.0, 2.0]))
    assert many.shape == (2,)
    assert many[1] > many[0]


def test_a_star_straight_line_on_uniform_grid():
    cost = np.ones((5, 5), dtype=float)
    path = a_star(cost, (0, 0), (0, 4), allow_diagonal=False)
    assert path is not None
    assert path[0] == (0, 0) and path[-1] == (0, 4)
    assert len(path) == 5


def test_a_star_routes_around_hazard_wall():
    cost = np.ones((5, 5), dtype=float)
    cost[0:4, 2] = 100.0  # near-impassable wall with a gap at row 4
    path = a_star(cost, (0, 0), (0, 4), allow_diagonal=True, blocked_above=50.0)
    assert path is not None
    # Path must avoid every blocked wall cell.
    assert all(cost[node] <= 50.0 for node in path)


def test_a_star_no_path_when_fully_walled():
    cost = np.ones((5, 5), dtype=float)
    cost[:, 2] = 100.0  # complete wall, no gap
    path = a_star(cost, (0, 0), (0, 4), blocked_above=50.0)
    assert path is None


def test_octile_distance_diagonal():
    assert octile_distance((0, 0), (1, 1)) == np.sqrt(2.0)
