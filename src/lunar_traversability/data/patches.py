"""T2 patch datasets: a self-supervised OHRC super-resolution set + a real cross-domain eval set.

Two products, matching the project's data strategy (see docs / RESEARCH_PLAN.md):

1. **Training / in-domain eval — self-supervised on OHRC.** Directly usable supervised TMC→OHRC pairs
   are scarce because footprint overlap rarely coincides with *joint illumination*. So SR is trained
   the standard single-image way: cut illuminated OHRC tiles (the HR target) and synthesise a matching
   low-resolution input by degrading them (MTF blur → ×scale downsample → sensor noise). Abundant.

2. **Cross-domain eval — real TMC↔OHRC overlap.** The honest test: apply SR to *real* TMC and compare
   to real OHRC where the two strips are jointly illuminated and co-registered (``align.PairAligner``).
   Scarcer, but that scarcity is itself a finding.

Both index builders write a **reproducible CSV index** (product ids + pixel offsets + stats), never
imagery, and split **by strip** so tiles from one strip never leak across train/val/test.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lunar_traversability.data.raster import read_product
from lunar_traversability.data.staging import ProductPaths, stage_product

# NOTE: lunar_traversability.data.align (→ geo.projection → pyproj) is imported lazily inside
# build_eval_pair_index: importing pyproj after torch loads the wrong libstdc++, and the
# SR-training path (superres.dataset → this module) must stay torch-compatible.


def degrade_hr_to_lr(
    hr: NDArray, scale: int, *, blur_sigma: float | None = None,
    noise_std: float = 0.0, rng: np.random.Generator | None = None,
) -> NDArray:
    """Synthesise a low-resolution input from an HR tile: MTF blur → ×scale downsample → noise.

    ``blur_sigma`` defaults to ``0.5*scale`` (a mild anti-alias / sensor-MTF proxy). Output is
    float32 clipped to ``[0, 1]`` with side ``hr.shape[0] // scale``.
    """
    sigma = 0.5 * scale if blur_sigma is None else blur_sigma
    lo = hr.astype(np.float32)
    if sigma > 0:
        lo = cv2.GaussianBlur(lo, (0, 0), sigmaX=sigma, sigmaY=sigma)
    n = hr.shape[0] // scale
    lo = cv2.resize(lo, (n, n), interpolation=cv2.INTER_AREA)
    if noise_std > 0:
        rng = rng or np.random.default_rng()
        lo = lo + rng.normal(0.0, noise_std, lo.shape).astype(np.float32)
    return np.clip(lo, 0.0, 1.0)


def acquisition_key(product: str) -> str:
    """Acquisition identity of a product: the timestamp truncated to the second.

    PRADAN ships the *same* acquisition under several product IDs (d18/d32 archive variants,
    re-dumps differing only in sub-second digits) with pixel-identical imagery. Any dataset
    decision keyed on the full product name (splits, train/eval reservation) silently treats
    those duplicates as distinct strips and leaks imagery across sets — measured, not
    hypothetical. Consecutive genuine acquisitions are minutes apart, so 1 s granularity is safe.
    """
    m = re.search(r"(\d{8}T\d{6})\d+", product)
    return m.group(1) if m else product


def strip_split(strip: str, *, val_frac: float = 0.15, test_frac: float = 0.15,
                seed: int = 0) -> str:
    """Deterministically assign a whole strip to 'train' / 'val' / 'test'.

    Hashes the strip's *acquisition key* (not its full product name) so archive variants of the
    same acquisition always co-travel into one split; splitting at strip level guarantees no
    patch from one strip appears in two splits.
    """
    h = hashlib.sha1(f"{seed}:{acquisition_key(strip)}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    if u < test_frac:
        return "test"
    if u < test_frac + val_frac:
        return "val"
    return "train"


def _illuminated(tile: NDArray, *, floor: float, min_frac: float, min_std: float) -> bool:
    """True if a tile is bright enough and textured enough to carry usable hazard/SR signal."""
    return bool(np.mean(tile > floor) >= min_frac and tile.std() >= min_std)


def iter_tile_positions(shape: tuple[int, int], size: int, stride: int) -> Iterator[tuple[int, int]]:
    h, w = shape
    for s in range(0, h - size + 1, stride):
        for p in range(0, w - size + 1, stride):
            yield s, p


@dataclass(frozen=True)
class PatchRecord:
    product: str
    scan0: int
    pix0: int
    size: int
    mean: float
    std: float
    split: str


def build_ohrc_patch_index(
    products: list[str],
    *,
    size: int = 384,
    stride: int = 384,
    illum_floor: float = 0.12,
    min_illum_frac: float = 0.6,
    min_std: float = 0.03,
    max_per_strip: int | None = 400,
    data_root: str | Path = "data/raw",
    cache_dir: str | Path = "data/interim/extracted",
    out_csv: str | Path | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Index illuminated OHRC HR tiles across ``products``, split by strip. Writes ``out_csv`` if given.

    Normalisation is per-strip by dtype max (OHRC uint8). Purging of the staged ``.img`` is left to the
    caller so repeated builds are cheap; only the small index is persisted.
    """
    rows: list[PatchRecord] = []
    for prod in products:
        p = stage_product(prod, data_root=data_root, cache_dir=cache_dir, need_image=True)
        img, _ = read_product(p.label_xml, mmap=True)
        vmax = float(np.iinfo(img.dtype).max)
        split = strip_split(prod, seed=seed)
        kept = 0
        for s0, p0 in iter_tile_positions(img.shape, size, stride):
            tile = np.asarray(img[s0:s0 + size, p0:p0 + size], dtype=np.float32) / vmax
            if _illuminated(tile, floor=illum_floor, min_frac=min_illum_frac, min_std=min_std):
                rows.append(PatchRecord(prod, s0, p0, size, float(tile.mean()),
                                        float(tile.std()), split))
                kept += 1
                if max_per_strip and kept >= max_per_strip:
                    break
    df = pd.DataFrame([asdict(r) for r in rows])
    if out_csv is not None and len(df):
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def build_eval_pair_index(
    pairs: list[tuple[str, str]],
    *,
    size: int = 384,
    stride: int = 384,
    max_residual_px: float = 24.0,
    min_valid_frac: float = 0.6,
    min_response: float = 0.05,
    max_per_pair: int | None = 200,
    data_root: str | Path = "data/raw",
    cache_dir: str | Path = "data/interim/extracted",
    out_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Index real jointly-lit, co-registered TMC↔OHRC eval tiles passing alignment QA.

    ``pairs`` is a list of ``(tmc_product, ohrc_product)``. Each kept row records the alignment
    residual and response so the eval set's quality is auditable and reproducible via ``PairAligner``.
    """
    from lunar_traversability.data.align import PairAligner  # lazy: see module-level note

    rows = []
    for tmc_name, ohrc_name in pairs:
        tmc = stage_product(tmc_name, data_root=data_root, cache_dir=cache_dir, need_image=True)
        ohrc = stage_product(ohrc_name, data_root=data_root, cache_dir=cache_dir, need_image=True)
        al = PairAligner(tmc, ohrc)
        H, W = al.ohrc_img.shape
        kept = 0
        for s0, p0 in iter_tile_positions((H, W), size, stride):
            t = al.extract_tile(s0, p0, size)
            if t.passes(max_residual_px=max_residual_px, min_valid_frac=min_valid_frac,
                        min_response=min_response):
                rows.append(dict(tmc=tmc_name, ohrc=ohrc_name, scan0=s0, pix0=p0, size=size,
                                 scale=al.scale, residual_px=t.residual_px, residual_m=t.residual_m,
                                 response=t.response, hr_mean=float(t.hr.mean()),
                                 lr_mean=float(t.lr.mean())))
                kept += 1
                if max_per_pair and kept >= max_per_pair:
                    break
    df = pd.DataFrame(rows)
    if out_csv is not None and len(df):
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df
