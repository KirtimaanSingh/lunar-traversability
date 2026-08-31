"""Selenographic lon/lat ↔ polar-stereographic metres, and per-pixel geometry grids.

Every Chandrayaan-2 zip ships a ``*_g_grd_*.csv`` geometry file: columns ``Longitude, Latitude,
Pixel, Scan`` sampled on a **regular grid** (every ~100 px across-track and ~100 scans along-track).
That grid is the honest basis for co-registering a TMC strip to its OHRC counterpart: it gives a
selenographic coordinate for (almost) every pixel, so alignment is a *geometric* mapping rather than
blind image matching.

Near the south pole longitude is degenerate (a few metres of ground span tens of degrees of lon), so
all matching happens in **south polar-stereographic metres** on the Moon sphere (R = 1 737 400 m), the
same seam-free metric CRS the polar footprint pairing uses. :class:`GeometryGrid` maps
image ``(scan, pixel) → (x, y) metres``; :class:`InverseGeometry` maps ``(x, y) → (scan, pixel)`` for
the wide TMC strip so an OHRC tile's ground footprint can be located in TMC pixel space.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
from numpy.typing import NDArray
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator

MOON_RADIUS_M = 1_737_400.0

# Geographic (lon/lat, degrees) and south polar-stereographic (metres) CRSs on the lunar sphere.
MOON_GEOGRAPHIC = pyproj.CRS.from_proj4(f"+proj=longlat +R={MOON_RADIUS_M} +no_defs")
MOON_SOUTH_STEREO = pyproj.CRS.from_proj4(
    f"+proj=stere +lat_0=-90 +lat_ts=-90 +lon_0=0 +k=1 +x_0=0 +y_0=0 "
    f"+R={MOON_RADIUS_M} +units=m +no_defs"
)
_TO_STEREO = pyproj.Transformer.from_crs(MOON_GEOGRAPHIC, MOON_SOUTH_STEREO, always_xy=True)


def lonlat_to_stereo(lon: NDArray, lat: NDArray) -> tuple[NDArray, NDArray]:
    """Vectorised selenographic lon/lat (deg) → south polar-stereographic (x, y) metres."""
    x, y = _TO_STEREO.transform(np.asarray(lon), np.asarray(lat))
    return np.asarray(x), np.asarray(y)


@dataclass
class GeometryGrid:
    """Forward map image ``(scan, pixel) → (x, y)`` metres, from a product's geometry CSV.

    ``scan_axis`` / ``pixel_axis`` are the sampled along-/across-track coordinates (ascending); ``x``
    and ``y`` are metre grids of shape ``(len(scan_axis), len(pixel_axis))``. Interpolation is
    bilinear and extrapolates linearly at the edges (the sampled grid stops a few px short of the
    last row/column).
    """

    scan_axis: NDArray
    pixel_axis: NDArray
    x: NDArray
    y: NDArray
    lon: NDArray   # selenographic degrees, same grid shape — kept for true (latitude-correct)
    lat: NDArray   # ground distances; the stereographic (x, y) frame is scale-distorted off-pole
    _ix: RegularGridInterpolator
    _iy: RegularGridInterpolator

    @classmethod
    def from_csv(cls, csv_path: str | Path) -> "GeometryGrid":
        df = pd.read_csv(csv_path)
        scan_axis = np.sort(df["Scan"].unique())
        pixel_axis = np.sort(df["Pixel"].unique())
        if len(df) != len(scan_axis) * len(pixel_axis):
            raise ValueError(f"{csv_path}: geometry CSV is not a full regular grid")
        grid = df.set_index(["Scan", "Pixel"]).sort_index()
        lon = grid["Longitude"].to_numpy().reshape(len(scan_axis), len(pixel_axis))
        lat = grid["Latitude"].to_numpy().reshape(len(scan_axis), len(pixel_axis))
        x, y = lonlat_to_stereo(lon, lat)
        kw = dict(bounds_error=False, fill_value=None)  # fill_value=None => linear extrapolation
        return cls(
            scan_axis=scan_axis.astype(float), pixel_axis=pixel_axis.astype(float),
            x=x, y=y, lon=lon, lat=lat,
            _ix=RegularGridInterpolator((scan_axis, pixel_axis), x, **kw),
            _iy=RegularGridInterpolator((scan_axis, pixel_axis), y, **kw),
        )

    def local_gsd_m(self) -> float:
        """True across-track metres/pixel at the grid centre, via lunar great-circle distance.

        Uses lon/lat (not the stereographic frame): the polar-stereographic scale factor grows
        away from the pole (~2× at the equator), so metre distances measured in that frame are
        only correct near the pole, while haversine is correct at every latitude.
        """
        from lunar_traversability.geo.distance import haversine  # km
        i = len(self.scan_axis) // 2
        j = len(self.pixel_axis) // 2
        j2 = j + 1 if j + 1 < len(self.pixel_axis) else j - 1
        d_km = float(haversine(self.lon[i, j], self.lat[i, j], self.lon[i, j2], self.lat[i, j2]))
        return d_km * 1000.0 / abs(self.pixel_axis[j2] - self.pixel_axis[j])

    def to_metres(self, scan: NDArray, pixel: NDArray) -> tuple[NDArray, NDArray]:
        """Image coords ``(scan, pixel)`` → ``(x, y)`` metres (arrays or scalars)."""
        pts = np.stack([np.ravel(scan), np.ravel(pixel)], axis=-1)
        shape = np.shape(scan)
        return self._ix(pts).reshape(shape), self._iy(pts).reshape(shape)


@dataclass
class InverseGeometry:
    """Inverse map ``(x, y) metres → (scan, pixel)`` image coords, via Delaunay interpolation.

    Built from a :class:`GeometryGrid`'s sample points. Queries outside the sampled hull return NaN,
    which the aligner treats as "this tile is not covered by the strip" and drops.
    """

    _scan: LinearNDInterpolator
    _pixel: LinearNDInterpolator

    @classmethod
    def from_grid(cls, grid: GeometryGrid) -> "InverseGeometry":
        sc, px = np.meshgrid(grid.scan_axis, grid.pixel_axis, indexing="ij")
        pts = np.column_stack([grid.x.ravel(), grid.y.ravel()])
        return cls(
            _scan=LinearNDInterpolator(pts, sc.ravel()),
            _pixel=LinearNDInterpolator(pts, px.ravel()),
        )

    def to_image(self, x: NDArray, y: NDArray) -> tuple[NDArray, NDArray]:
        """Metres ``(x, y)`` → fractional ``(scan, pixel)``; NaN where outside the strip."""
        pts = np.stack([np.ravel(x), np.ravel(y)], axis=-1)
        shape = np.shape(x)
        return self._scan(pts).reshape(shape), self._pixel(pts).reshape(shape)
