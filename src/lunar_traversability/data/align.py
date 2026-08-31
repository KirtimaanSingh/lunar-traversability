"""T2 co-registration: turn a TMC↔OHRC pair into aligned (LR, HR) tiles with honest QA.

Alignment is *geometric first*: each product's per-pixel selenographic geometry (``geo.projection``)
maps an OHRC tile's ground footprint into TMC pixel space, so we can resample the wide low-resolution
TMC strip onto the narrow high-resolution OHRC tile's frame. The result is a co-located pair:

* ``hr`` — the native OHRC tile (~0.25 m/px), the super-resolution target;
* ``lr`` — TMC resampled over the same ground at its native GSD (~3.2 m/px at the south pole), the
  super-resolution input. The native scale ratio is ≈13×, not the ≈20× a 5 m/px nominal would give.

Geometry alone can leave a residual sub-pixel offset (ephemeris/DEM error), so each tile is then
checked by intensity phase-correlation and tagged with a residual in OHRC pixels/metres and a response
strength. Tiles that are poorly covered, too dark (polar shadow), or fail the residual threshold are
flagged so downstream code can drop them — a silently misaligned tile poisons the SR benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.registration import phase_cross_correlation

from lunar_traversability.data.raster import read_product
from lunar_traversability.data.staging import ProductPaths
from lunar_traversability.geo.projection import GeometryGrid, InverseGeometry


@dataclass(frozen=True)
class TileAlignment:
    """One co-located (LR, HR) tile plus its alignment QA."""

    scan0: int
    pix0: int
    hr_size: int
    lr: NDArray            # TMC low-res tile, float32 in [0, 1]
    hr: NDArray            # OHRC high-res tile, float32 in [0, 1]
    residual_px: float     # intensity residual after geometric alignment, OHRC pixels
    residual_m: float      # residual in metres (residual_px * ohrc GSD)
    response: float        # phase-correlation peak strength in [0, 1]; higher = more trustworthy
    hr_valid_frac: float   # fraction of HR pixels above the illumination floor
    lr_valid_frac: float   # fraction of LR pixels above the illumination floor
    covered: bool          # TMC strip fully covers this tile's footprint

    def passes(self, *, max_residual_px: float, min_valid_frac: float,
               min_response: float) -> bool:
        """Keep-tile decision under the QA thresholds."""
        return (self.covered and self.response >= min_response
                and self.residual_px <= max_residual_px
                and self.hr_valid_frac >= min_valid_frac
                and self.lr_valid_frac >= min_valid_frac)


class PairAligner:
    """Co-register one TMC strip to one OHRC strip and cut aligned tiles.

    ``scale`` is the LR↓ factor (HR px per LR px); if ``None`` it is derived from the measured native
    GSD ratio of the two strips at the OHRC tile region, rounded to an integer.
    """

    ILLUM_FLOOR = 1e-3  # normalised intensity below this is treated as shadow/nodata

    def __init__(self, tmc: ProductPaths, ohrc: ProductPaths, *, scale: int | None = None):
        if tmc.img is None or ohrc.img is None:
            raise ValueError("PairAligner needs staged .img for both products (need_image=True)")
        self.tmc_img, self.tmc_label = read_product(tmc.label_xml, mmap=True)
        self.ohrc_img, self.ohrc_label = read_product(ohrc.label_xml, mmap=True)
        self.tmc_grid = GeometryGrid.from_csv(tmc.geom_csv)
        self.ohrc_grid = GeometryGrid.from_csv(ohrc.geom_csv)
        self.tmc_inv = InverseGeometry.from_grid(self.tmc_grid)
        self._tmc_max = np.iinfo(self.tmc_img.dtype).max
        self._ohrc_max = np.iinfo(self.ohrc_img.dtype).max
        # haversine-based GSD: correct at any latitude (the stereographic mapping frame is
        # scale-distorted off-pole; it stays fine as the *intermediate* frame since the
        # distortion cancels in the OHRC->metres->TMC round trip)
        self.ohrc_gsd = self.ohrc_grid.local_gsd_m()
        self.tmc_gsd = self.tmc_grid.local_gsd_m()
        self.scale = int(scale) if scale else max(2, round(self.tmc_gsd / self.ohrc_gsd))

    def _sample_tmc(self, scan_img: NDArray, pix_img: NDArray) -> tuple[NDArray, bool]:
        """Bilinear-sample the TMC image at fractional (scan, pixel) coords; second value=covered."""
        h, w = self.tmc_img.shape
        covered = bool(np.all(np.isfinite(scan_img)) and np.all(np.isfinite(pix_img)))
        s = np.clip(np.nan_to_num(scan_img), 0, h - 1.001)
        p = np.clip(np.nan_to_num(pix_img), 0, w - 1.001)
        s0, p0 = np.floor(s).astype(int), np.floor(p).astype(int)
        ds, dp = s - s0, p - p0
        r0, r1 = s0.min(), s0.max() + 2
        c0, c1 = p0.min(), p0.max() + 2
        win = self.tmc_img[r0:r1, c0:c1].astype(np.float32)  # small window read from memmap
        si, pi = s0 - r0, p0 - c0
        v00 = win[si, pi];       v01 = win[si, pi + 1]
        v10 = win[si + 1, pi];   v11 = win[si + 1, pi + 1]
        top = v00 * (1 - dp) + v01 * dp
        bot = v10 * (1 - dp) + v11 * dp
        return top * (1 - ds) + bot * ds, covered

    def extract_tile(self, scan0: int, pix0: int, hr_size: int) -> TileAlignment:
        """Cut the OHRC HR tile at (scan0, pix0) and its geometrically co-located TMC LR tile."""
        lr_n = hr_size // self.scale
        hr = self.ohrc_img[scan0:scan0 + hr_size, pix0:pix0 + hr_size].astype(np.float32)
        hr /= self._ohrc_max

        # LR grid cell centres, in OHRC image coords, covering the HR tile footprint.
        step = hr_size / lr_n
        idx = (np.arange(lr_n) + 0.5) * step
        gs, gp = np.meshgrid(scan0 + idx, pix0 + idx, indexing="ij")
        mx, my = self.ohrc_grid.to_metres(gs, gp)
        tscan, tpix = self.tmc_inv.to_image(mx, my)
        lr_raw, covered = self._sample_tmc(tscan, tpix)
        lr = (lr_raw / self._tmc_max).astype(np.float32)

        hr_valid = float(np.mean(hr > self.ILLUM_FLOOR))
        lr_valid = float(np.mean(lr > self.ILLUM_FLOOR))
        residual_px, response = self._intensity_residual(lr, hr)
        return TileAlignment(
            scan0=scan0, pix0=pix0, hr_size=hr_size, lr=lr, hr=hr,
            residual_px=residual_px, residual_m=residual_px * self.ohrc_gsd,
            response=response, hr_valid_frac=hr_valid, lr_valid_frac=lr_valid, covered=covered,
        )

    def _intensity_residual(self, lr: NDArray, hr: NDArray) -> tuple[float, float]:
        """Residual offset (OHRC px) and phase-correlation response after geometric alignment."""
        if lr.std() < 1e-4 or hr.std() < 1e-4:  # flat/dark tile: correlation is meaningless
            return float("nan"), 0.0
        lr_up = cv2.resize(lr, hr.shape[::-1], interpolation=cv2.INTER_CUBIC)
        shift, error, _phase = phase_cross_correlation(
            hr, lr_up, upsample_factor=10, normalization="phase")
        return float(np.hypot(*shift)), float(max(0.0, 1.0 - error))
