#!/usr/bin/env python
"""Materialise the self-supervised OHRC HR tile store for SR training.

Selection logic (reproducible, leakage-safe):
1. **Evaluation reservation:** every OHRC strip appearing in a *strong* jointly-lit TMC↔OHRC pair
   (``joint_illum_survey.csv``, ``n_joint_lit >= RESERVE_MIN``) or in the mid-latitude pair list
   (``pairs.csv``) is RESERVED for cross-domain evaluation and excluded from training entirely —
   tiles from an eval strip must never be seen in training.
2. **Training strips:** all remaining OHRC strips with browse mean > BRIGHT_MEAN
   (``ohrc_illumination.csv``).
3. Illuminated 384×384 tiles are cut on a regular grid (patches.build thresholds), capped per strip,
   split train/val/test **by strip**, and stored as one uint8 array per split plus an index CSV.

Restartable: each strip's tiles are first written to ``tiles/parts/<strip>.npy`` and staged 1.2 GB
``.img`` files are purged immediately after tiling (disk headroom is ~50 GB). Re-running skips
completed strips, then reassembles the final per-split arrays.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lunar_traversability.data.patches import iter_tile_positions, strip_split
from lunar_traversability.data.raster import read_product
from lunar_traversability.data.staging import purge_image, stage_product

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW, INTERIM = ROOT / "data/raw", ROOT / "data/interim"
TILES = INTERIM / "tiles"
PARTS = TILES / "parts"

SIZE, STRIDE = 384, 384
BRIGHT_MEAN = 35.0
RESERVE_MIN = 50          # joint-lit probe tiles for a pair to count as an eval pair
MAX_PER_STRIP = 200
ILLUM_FLOOR, MIN_ILLUM_FRAC, MIN_STD = 0.12, 0.6, 0.03


def reserved_eval_strips() -> set[str]:
    res: set[str] = set()
    j = pd.read_csv(INTERIM / "joint_illum_survey.csv")
    res |= set(j[j.n_joint_lit >= RESERVE_MIN].ohrc)
    midlat = INTERIM / "pairs.csv"
    if midlat.exists():
        res |= set(pd.read_csv(midlat).ohrc)
    return res


def training_strips() -> list[str]:
    b = pd.read_csv(INTERIM / "ohrc_illumination.csv")
    res = reserved_eval_strips()
    keep = b[(b["mean"] > BRIGHT_MEAN) & ~b["product"].isin(res)]
    return sorted(keep["product"])


def tile_one_strip(prod: str) -> tuple[np.ndarray, list[dict]]:
    p = stage_product(prod, data_root=RAW, need_image=True)
    img, _ = read_product(p.label_xml, mmap=True)
    vmax = float(np.iinfo(img.dtype).max)
    tiles, rows = [], []
    for s0, p0 in iter_tile_positions(img.shape, SIZE, STRIDE):
        t = np.asarray(img[s0:s0 + SIZE, p0:p0 + SIZE])
        tf = t.astype(np.float32) / vmax
        if (np.mean(tf > ILLUM_FLOOR) >= MIN_ILLUM_FRAC and tf.std() >= MIN_STD):
            tiles.append(t.astype(np.uint8))  # OHRC is native uint8
            rows.append(dict(product=prod, scan0=s0, pix0=p0, size=SIZE,
                             mean=float(tf.mean()), std=float(tf.std())))
            if len(tiles) >= MAX_PER_STRIP:
                break
    del img
    purge_image(p)
    arr = np.stack(tiles) if tiles else np.empty((0, SIZE, SIZE), np.uint8)
    return arr, rows


def main() -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    strips = training_strips()
    print(f"training strips: {len(strips)} (reserved for eval: {len(reserved_eval_strips())})")

    for i, prod in enumerate(strips):
        part = PARTS / f"{prod}.npy"
        idx = PARTS / f"{prod}.csv"
        if part.exists() and idx.exists():
            continue
        try:
            arr, rows = tile_one_strip(prod)
        except Exception as e:
            print(f"[{i+1}/{len(strips)}] {prod}: FAILED {e}")
            continue
        np.save(part, arr)
        pd.DataFrame(rows).to_csv(idx, index=False)
        print(f"[{i+1}/{len(strips)}] {prod}: {len(arr)} tiles", flush=True)

    # assemble per-split stores
    all_rows = []
    for idx in sorted(PARTS.glob("*.csv")):
        try:
            df = pd.read_csv(idx)
        except pd.errors.EmptyDataError:
            continue  # strip yielded zero tiles
        if len(df):
            all_rows.append(df)
    index = pd.concat(all_rows, ignore_index=True)
    index["split"] = index["product"].map(lambda s: strip_split(s))
    for split, g in index.groupby("split"):
        n = len(g)
        out = np.lib.format.open_memmap(TILES / f"{split}_hr.npy", mode="w+",
                                        dtype=np.uint8, shape=(n, SIZE, SIZE))
        pos = 0
        for prod, gg in g.groupby("product", sort=True):
            part = np.load(PARTS / f"{prod}.npy", mmap_mode="r")
            out[pos:pos + len(gg)] = part[: len(gg)]  # parts are in the same scan-major order
            pos += len(gg)
        out.flush()
        print(f"{split}: {n} tiles -> tiles/{split}_hr.npy")
    index_sorted = index.sort_values(["split", "product", "scan0", "pix0"]).reset_index(drop=True)
    index_sorted.to_csv(TILES / "tiles_index.csv", index=False)
    print(f"total tiles: {len(index_sorted)} across {index_sorted['product'].nunique()} strips")


if __name__ == "__main__":
    main()
