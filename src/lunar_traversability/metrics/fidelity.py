"""T7 metrics — SR fidelity, hallucination decomposition, hazard detection, path safety.

Fidelity: PSNR + SSIM (scikit-image). LPIPS is deliberately omitted: it requires a pretrained
perceptual network (unavailable in the local-only setup), and perceptual similarity is not the
question this paper asks — *fabricated vs preserved structure* is, which the hallucination
decomposition below measures directly and transparently.

Hallucination decomposition (E2). High-pass both images at the rover scale; per cell,

* ``fabricated`` — high-frequency energy the SR asserts where the real HR image has little
  (invented texture/boulders: exactly what a GAN produces and a planner must not trust);
* ``missed``     — real HR high-frequency energy the SR failed to reproduce (smoothed-away
  hazards: the bicubic failure mode);
* ``hf_corr``    — cell-wise correlation of the two high-pass maps (structure agreement).

Hazard detection (E3): precision / recall / F1 / IoU of thresholded SR hazard scores against the
OHRC-derived truth cells. Path safety (E5/E6) lives in ``navigation.risk.path_metrics``.
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.metrics import structural_similarity


def psnr(a: NDArray, b: NDArray, data_range: float = 1.0) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10.0 * np.log10(data_range ** 2 / mse)


def ssim(a: NDArray, b: NDArray, data_range: float = 1.0) -> float:
    return float(structural_similarity(a, b, data_range=data_range))


def _highpass(img: NDArray, scale_px: float) -> NDArray:
    f = img.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), scale_px)


def _cell_energy(x: NDArray, cell: int) -> NDArray:
    h, w = x.shape
    hc, wc = h // cell, w // cell
    v = (x[:hc * cell, :wc * cell] ** 2).reshape(hc, cell, wc, cell)
    return v.mean(axis=(1, 3))


def hallucination_maps(
    sr: NDArray, hr: NDArray, *, cell: int = 8, scale_px: float = 4.0,
    energy_floor: float = 1e-5,
) -> dict[str, NDArray]:
    """Per-cell fabricated / missed energy and high-frequency correlation (see module docstring)."""
    hf_sr, hf_hr = _highpass(sr, scale_px), _highpass(hr, scale_px)
    e_sr, e_hr = _cell_energy(hf_sr, cell), _cell_energy(hf_hr, cell)
    fabricated = np.maximum(e_sr - e_hr, 0.0) / (e_hr + energy_floor)
    missed = np.maximum(e_hr - e_sr, 0.0) / (e_hr + energy_floor)

    h, w = hf_sr.shape
    hc, wc = h // cell, w // cell
    a = hf_sr[:hc * cell, :wc * cell].reshape(hc, cell, wc, cell).transpose(0, 2, 1, 3)
    b = hf_hr[:hc * cell, :wc * cell].reshape(hc, cell, wc, cell).transpose(0, 2, 1, 3)
    a = a.reshape(hc, wc, -1)
    b = b.reshape(hc, wc, -1)
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    denom = np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1)) + 1e-12
    hf_corr = (a * b).sum(-1) / denom
    return dict(fabricated=fabricated, missed=missed, hf_corr=hf_corr,
                e_sr=e_sr, e_hr=e_hr)


def hallucination_summary(sr: NDArray, hr: NDArray, **kw) -> dict[str, float]:
    m = hallucination_maps(sr, hr, **kw)
    return dict(
        fabricated_mean=float(m["fabricated"].mean()),
        missed_mean=float(m["missed"].mean()),
        hf_corr_mean=float(np.nanmean(m["hf_corr"])),
    )


def detection_metrics(score: NDArray, truth: NDArray, thresh: float = 0.35) -> dict[str, float]:
    """Cell-level hazard detection quality of an SR-derived score against OHRC-derived truth."""
    pred = np.asarray(score) > thresh
    t = np.asarray(truth).astype(bool)
    tp = float(np.sum(pred & t))
    fp = float(np.sum(pred & ~t))
    fn = float(np.sum(~pred & t))
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and np.isfinite(prec + rec) and (prec + rec) else np.nan
    iou = tp / (tp + fp + fn) if tp + fp + fn else np.nan
    return dict(precision=prec, recall=rec, f1=f1, iou=iou,
                n_truth_hazard=int(t.sum()), n_pred_hazard=int(pred.sum()))
