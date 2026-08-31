"""Torch dataset over the materialised OHRC HR tile store (``data/interim/tiles``).

Each item: a per-tile contrast-stretched HR crop and its synthetic LR counterpart
(``patches.degrade_hr_to_lr``: MTF blur → ×scale downsample → noise). The **stretch is computed
from the LR tile** (2–98 percentiles) and the same affine applied to the HR target, so the model
learns structure rather than absolute radiometry — this is what makes transfer to real TMC
(different sensor, different bit depth) meaningful. Augmentation: flips + 90° rotations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from lunar_traversability.data.patches import degrade_hr_to_lr


def robust_stretch_params(lr: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0,
                          min_range: float = 1e-3) -> tuple[float, float]:
    """Affine (offset, scale) mapping the LR tile's [p2, p98] to [0, 1]."""
    lo, hi = np.percentile(lr, [lo_pct, hi_pct])
    rng = max(float(hi - lo), min_range)
    return float(lo), 1.0 / rng


class OhrcSrDataset(Dataset):
    """(LR, HR) training pairs from the HR tile store, degradation applied on the fly."""

    def __init__(self, tiles_dir: str | Path, split: str, scale: int = 12,
                 hr_size: int = 192, noise_std: float = 0.01, augment: bool = True,
                 seed: int = 0):
        tiles_dir = Path(tiles_dir)
        self.hr_store = np.load(tiles_dir / f"{split}_hr.npy", mmap_mode="r")
        index = pd.read_csv(tiles_dir / "tiles_index.csv")
        self.index = index[index.split == split].reset_index(drop=True)
        if len(self.index) != len(self.hr_store):
            raise ValueError(f"{split}: index rows {len(self.index)} != store {len(self.hr_store)}")
        self.scale, self.hr_size = scale, hr_size
        if hr_size % scale:
            raise ValueError(f"hr_size {hr_size} must be divisible by scale {scale}")
        self.noise_std, self.augment = noise_std, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.hr_store)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        full = np.asarray(self.hr_store[i], dtype=np.float32) / 255.0
        s = self.hr_size
        if self.augment:
            y0 = self.rng.integers(0, full.shape[0] - s + 1)
            x0 = self.rng.integers(0, full.shape[1] - s + 1)
        else:
            y0 = x0 = (full.shape[0] - s) // 2
        hr = full[y0:y0 + s, x0:x0 + s]
        if self.augment:
            k = int(self.rng.integers(0, 4))
            hr = np.rot90(hr, k)
            if self.rng.random() < 0.5:
                hr = np.fliplr(hr)
            hr = np.ascontiguousarray(hr)
        lr = degrade_hr_to_lr(hr, self.scale, noise_std=self.noise_std, rng=self.rng)
        off, sc = robust_stretch_params(lr)
        lr = np.clip((lr - off) * sc, -0.5, 1.5)
        hr = np.clip((hr - off) * sc, -0.5, 1.5)
        return torch.from_numpy(lr[None]), torch.from_numpy(hr[None])
