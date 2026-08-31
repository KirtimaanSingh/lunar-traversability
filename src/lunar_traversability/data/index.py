"""Footprint index for Chandrayaan-2 TMC / OHRC products.

Loads the coordinate-metadata CSVs (corner lat/lon + shape + pixel resolution) into typed
``Footprint`` records. These CSVs are the *index* we ship in place of the (non-redistributable)
PRADAN imagery; the raw images are fetched separately into ``data/raw/`` (see ``data_policy.md``).

CSV schema (both TMC and OHRC), 13 columns:
    name,
    upper_left_latitude, upper_left_longitude, upper_right_latitude, upper_right_longitude,
    lower_left_latitude, lower_left_longitude, lower_right_latitude, lower_right_longitude,
    offset, shape_x, shape_y, pix_res

Longitudes are in [0, 360); latitudes in [-90, 90]. Footprints are long, thin strips.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

# Corner column order; polygon winding is UL -> UR -> LR -> LL (clockwise in lon/lat).
_CORNER_ORDER = ("upper_left", "upper_right", "lower_right", "lower_left")


def infer_instrument(name: str) -> str:
    """Return 'TMC', 'OHRC', or 'UNKNOWN' from a product name (e.g. ch2_tmc_..., ch2_ohr_...)."""
    n = name.lower()
    if "_tmc" in n:
        return "TMC"
    if "_ohr" in n:
        return "OHRC"
    return "UNKNOWN"


@dataclass(frozen=True)
class Footprint:
    """Geographic footprint + raster metadata for a single product."""

    name: str
    instrument: str
    # Polygon corners as (lon, lat) pairs in winding order UL, UR, LR, LL.
    polygon_lonlat: NDArray[np.float64]
    offset: float | None = None
    shape_x: int | None = None
    shape_y: int | None = None
    pix_res: float | None = None
    # Exact archive filename (the shapefile ``DOWNLOAD`` field, e.g. ``<product>.zip``); used for
    # download planning. ``None`` for footprints loaded from the coordinate CSVs.
    download: str | None = None

    @property
    def lons(self) -> NDArray[np.float64]:
        return self.polygon_lonlat[:, 0]

    @property
    def lats(self) -> NDArray[np.float64]:
        return self.polygon_lonlat[:, 1]

    @property
    def centroid_lonlat(self) -> tuple[float, float]:
        return float(self.lons.mean()), float(self.lats.mean())

    def bbox(self) -> tuple[float, float, float, float]:
        """(min_lon, min_lat, max_lon, max_lat). Note: not seam-aware near lon 0/360."""
        return (float(self.lons.min()), float(self.lats.min()),
                float(self.lons.max()), float(self.lats.max()))


def _corners_to_polygon(row: pd.Series) -> NDArray[np.float64]:
    pts = [(float(row[f"{c}_longitude"]), float(row[f"{c}_latitude"])) for c in _CORNER_ORDER]
    return np.asarray(pts, dtype=np.float64)


def _opt(row: pd.Series, key: str, cast):
    val = row.get(key)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        return cast(val)
    except (TypeError, ValueError):
        return None


def load_footprints(csv_path: str | Path) -> list[Footprint]:
    """Load a coordinate CSV into a list of ``Footprint`` records."""
    df = pd.read_csv(csv_path)
    required = [f"{c}_{ax}" for c in _CORNER_ORDER for ax in ("latitude", "longitude")]
    missing = [c for c in ["name", *required] if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path}: missing required columns {missing}")

    footprints: list[Footprint] = []
    for _, row in df.iterrows():
        footprints.append(
            Footprint(
                name=str(row["name"]),
                instrument=infer_instrument(str(row["name"])),
                polygon_lonlat=_corners_to_polygon(row),
                offset=_opt(row, "offset", float),
                shape_x=_opt(row, "shape_x", int),
                shape_y=_opt(row, "shape_y", int),
                pix_res=_opt(row, "pix_res", float),
            )
        )
    return footprints
