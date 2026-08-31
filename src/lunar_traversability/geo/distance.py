"""Great-circle distance utilities on the lunar sphere.

Rewritten from the haversine helper in the upstream `ohrc_tmc_preprocessing.ipynb`
(isro-submission/ISRO-InterIIT, Apache-2.0). Cleaned, typed, vectorized, and decoupled
from the notebook. Used for TMC<->OHRC corner matching during pair construction.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Volumetric mean radius of the Moon, in kilometres (IAU).
LUNAR_RADIUS_KM: float = 1737.4


def haversine(
    lon1: ArrayLike,
    lat1: ArrayLike,
    lon2: ArrayLike,
    lat2: ArrayLike,
    radius_km: float = LUNAR_RADIUS_KM,
) -> NDArray[np.float64]:
    """Great-circle distance (km) between two points (or arrays of points).

    All coordinates are in decimal degrees. Inputs broadcast against each other,
    so you can compute one-to-many distances (e.g. one corner vs. many candidates).

    Returns
    -------
    Distance(s) in kilometres, as a float64 array (0-d for scalar inputs).
    """
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(x, dtype=np.float64))
                              for x in (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * radius_km * np.arcsin(np.sqrt(a))
