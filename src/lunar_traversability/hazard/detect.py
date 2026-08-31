"""T5 — hazard mapping from monocular orbital imagery (OHRC-scale), at rover cell resolution.

No public labelled lunar-hazard dataset exists at OHRC scale, so ground truth is **derived from the
OHRC image itself** with a deterministic, physically-motivated operator, and the *same operator*
applied to a super-resolved image gives the detector score. This self-consistent design (standard in
SR-downstream-task benchmarks) isolates exactly the question the paper asks: *how much of the
hazard signal survives, or is fabricated by, super-resolution?* — detector modelling error cancels.

Physical basis (monocular, low-sun polar illumination):
* **Shadows** — boulders, crater walls and scarps cast long shadows under low sun; locally dark
  cells are untraversable or adjacent to relief. Detected against a large-window local median so
  albedo trends don't fire.
* **Roughness** — high-pass texture energy at the rover length scale (~metres) marks blocky,
  cratered terrain. Computed as local std of the image minus its smoothed version.

Both cues are pooled to **cells** (default 8×8 HR px ≈ 2 m at OHRC 0.25 m/px — rover scale), then
combined into a continuous score ``score = max(shadow_frac, roughness_norm)``; ground truth is the
thresholded score on the *real* OHRC. Continuous score on SR + binary truth on OHRC feed the
conformal layer (C1) and the E3 detection benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class HazardConfig:
    cell: int = 8                 # HR px per cell side (8 px ≈ 2 m at 0.25 m/px)
    shadow_rel: float = 0.55      # cell is shadow if intensity < rel * local median
    shadow_win: int = 129         # window (px) for the local median illumination model
    rough_scale_px: int = 4       # high-pass scale (px) ~ 1 m relief at OHRC resolution
    rough_ref: float = 0.36       # roughness that saturates the score (stretched-intensity units).
                                  # Calibrated so cells exceed hazard_thresh iff their roughness is
                                  # in the top decile of cell roughness measured over 100 reference
                                  # contrast-stretched OHRC tiles (p90=0.126; 0.126/0.35≈0.36) —
                                  # "hazard" = top-tail rover-scale relief, not ordinary texture.
    hazard_thresh: float = 0.35   # score above this = hazard (for ground-truth binarisation)


def shadow_mask(img: NDArray, cfg: HazardConfig = HazardConfig()) -> NDArray:
    """Boolean per-pixel shadow map: darker than ``shadow_rel`` × local median illumination."""
    f = img.astype(np.float32)
    k = cfg.shadow_win | 1
    local = cv2.medianBlur((np.clip(f, 0, 1) * 255).astype(np.uint8), k).astype(np.float32) / 255.0
    return f < cfg.shadow_rel * np.maximum(local, 1e-3)


def roughness(img: NDArray, cfg: HazardConfig = HazardConfig()) -> NDArray:
    """Per-pixel high-pass texture energy at the rover scale (local std of the residual)."""
    f = img.astype(np.float32)
    lo = cv2.GaussianBlur(f, (0, 0), cfg.rough_scale_px)
    hi = f - lo
    return np.sqrt(np.maximum(cv2.GaussianBlur(hi * hi, (0, 0), cfg.rough_scale_px), 0.0))


def _pool(x: NDArray, cell: int, reduce: str) -> NDArray:
    h, w = x.shape
    hc, wc = h // cell, w // cell
    v = x[:hc * cell, :wc * cell].reshape(hc, cell, wc, cell)
    return v.mean(axis=(1, 3)) if reduce == "mean" else v.max(axis=(1, 3))


def hazard_score(img: NDArray, cfg: HazardConfig = HazardConfig()) -> NDArray:
    """Continuous per-cell hazard score in [0, 1] from shadow fraction and normalised roughness."""
    sh = _pool(shadow_mask(img, cfg).astype(np.float32), cfg.cell, "mean")
    ro = _pool(roughness(img, cfg), cfg.cell, "mean") / cfg.rough_ref
    return np.clip(np.maximum(sh, ro), 0.0, 1.0)


def hazard_truth(ohrc_img: NDArray, cfg: HazardConfig = HazardConfig()) -> NDArray:
    """Binary per-cell ground truth: the thresholded hazard score of the *real* OHRC image."""
    return hazard_score(ohrc_img, cfg) > cfg.hazard_thresh


def pool_uncertainty(var_map: NDArray, cfg: HazardConfig = HazardConfig()) -> NDArray:
    """Pool a per-pixel SR variance map to cells (mean), matching the hazard-score grid."""
    return _pool(var_map.astype(np.float32), cfg.cell, "mean")
