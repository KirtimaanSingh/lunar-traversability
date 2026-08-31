#!/usr/bin/env python
"""Materialise the REAL cross-domain evaluation set: co-registered (real-TMC LR, OHRC HR) tiles.

Pairs come from ``joint_illum_survey.csv`` (strong pairs, ``n_joint_lit >= 50``); for an OHRC strip
paired with several TMC strips the best (most jointly-lit) TMC is used. These OHRC strips were
RESERVED out of SR training by ``build_tiles.py`` — zero leakage. For each pair, tiles are cut on
the OHRC grid; a tile is kept iff the TMC strip covers it and BOTH sensors are illuminated and
textured there. Alignment is geometric (sub-metre, per-pixel geometry CSVs); the intensity residual
and phase-correlation response are recorded per tile as QA diagnostics, not used as hard gates
(cross-sensor, cross-season correlation is weak even when geometry is right — measured finding).

Output (gitignored):
  data/interim/eval_tiles/hr.npy     uint8   (N, 384, 384)   real OHRC
  data/interim/eval_tiles/lr.npy     float32 (N, 32, 32)     real TMC, geometrically co-located
  data/interim/eval_tiles/index.csv  provenance + QA per tile (reproducible without imagery)
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lunar_traversability.data.align import PairAligner
from lunar_traversability.data.staging import purge_image, stage_product

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW, INTERIM = ROOT / "data/raw", ROOT / "data/interim"
OUT = INTERIM / "eval_tiles"
SIZE = 384
STRONG = 50
SCALE = 12          # fixed LR grid (3.02 m/px): matches the trained SR factor. Native TMC GSD
                    # varies by strip (3.0-5.0 m/px -> x12-x20); coarser strips give genuinely
                    # blurrier LR, recorded per tile via tmc_gsd (a property, not a bug).
# Illumination gates: absolute-DN gates bias against shadow-rich (hazard-dense) tiles and against
# dimmer-but-valid strips (browse PNGs are contrast-stretched, so browse brightness != raw DN).
# Gate on signal presence instead: modest mean floor + texture (std) floor, per sensor.
HR_MEAN_MIN, HR_STD_MIN = 0.03, 0.015     # OHRC uint8-normalised
LR_MEAN_MIN, LR_STD_MIN = 0.0015, 0.0002  # TMC 10-bit-in-uint16-normalised
MAX_PER_PAIR = 120


def select_pairs() -> pd.DataFrame:
    from lunar_traversability.data.patches import acquisition_key
    j = pd.read_csv(INTERIM / "joint_illum_survey.csv")
    strong = j[j.n_joint_lit >= STRONG].copy()
    # PRADAN ships the same acquisition under several product IDs (d18/d32 variants) with
    # pixel-identical imagery: dedupe on the acquisition key, and drop any acquisition that is
    # also present in the training tile store (train/val/test) — else eval imagery leaks.
    strong["acq"] = strong.ohrc.map(acquisition_key)
    tiles_idx = INTERIM / "tiles/tiles_index.csv"
    trained_acq = (set(pd.read_csv(tiles_idx)["product"].map(acquisition_key))
                   if tiles_idx.exists() else set())
    strong = strong[~strong.acq.isin(trained_acq)]
    # best TMC per OHRC acquisition
    return (strong.sort_values("n_joint_lit", ascending=False)
                  .groupby("acq").head(1).drop(columns="acq").reset_index(drop=True))


def select_pairs_midlat() -> pd.DataFrame:
    """Mid-latitude pairs from pairs.csv (both sensors lit at mid-lat; no illum survey needed).

    TMC names there are geometry products (``g_grd``) — map to the image product (``d_img``).
    Keep only pairs whose zips are on disk, best TMC per OHRC by coverage.
    """
    p = pd.read_csv(INTERIM / "pairs.csv")
    p["tmc"] = p["tmc"].str.replace("_g_grd_", "_d_img_")
    have = {z.stem for z in RAW.rglob("*.zip")}
    p = p[p.tmc.isin(have) & p.ohrc.isin(have)]
    return (p.sort_values("frac_ohrc_covered", ascending=False)
             .groupby("ohrc").head(1).reset_index(drop=True))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--midlat", action="store_true",
                    help="extract the mid-latitude eval set instead of the polar one")
    args = ap.parse_args()
    global OUT
    if args.midlat:
        OUT = INTERIM / "eval_tiles_midlat"
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = select_pairs_midlat() if args.midlat else select_pairs()
    print(f"eval pairs selected: {len(pairs)} (distinct OHRC strips)")

    hr_all, lr_all, rows = [], [], []
    for k, r in pairs.iterrows():
        try:
            tmc = stage_product(r.tmc, data_root=RAW, need_image=True)
            ohrc = stage_product(r.ohrc, data_root=RAW, need_image=True)
            al = PairAligner(tmc, ohrc, scale=SCALE)
        except Exception as e:
            print(f"[{k+1}/{len(pairs)}] {r.ohrc}: FAILED {e}")
            continue
        H, W = al.ohrc_img.shape
        kept = 0
        stride = SIZE  # non-overlapping
        for s0 in range(0, H - SIZE + 1, stride):
            for p0 in range(0, W - SIZE + 1, stride):
                # cheap pre-screen on a decimated HR read; full extraction (geometry interp +
                # phase correlation) only for candidates that could pass the gates
                quick = np.asarray(al.ohrc_img[s0:s0 + SIZE:8, p0:p0 + SIZE:8],
                                   np.float32) / 255.0
                if quick.mean() < HR_MEAN_MIN or quick.std() < HR_STD_MIN * 0.7:
                    continue
                t = al.extract_tile(s0, p0, SIZE)
                hr_ok = t.hr.mean() >= HR_MEAN_MIN and t.hr.std() >= HR_STD_MIN
                lr_ok = t.lr.mean() >= LR_MEAN_MIN and t.lr.std() >= LR_STD_MIN
                if not (t.covered and hr_ok and lr_ok):
                    continue
                hr_all.append((t.hr * 255).astype(np.uint8))
                # LR at exactly SIZE//scale px; aligner returns hr_size//scale
                lr_all.append(t.lr.astype(np.float32))
                rows.append(dict(
                    tmc=r.tmc, ohrc=r.ohrc, scan0=s0, pix0=p0, size=SIZE, scale=al.scale,
                    tmc_gsd=al.tmc_gsd, ohrc_gsd=al.ohrc_gsd,
                    residual_px=t.residual_px, residual_m=t.residual_m, response=t.response,
                    hr_mean=float(t.hr.mean()), hr_std=float(t.hr.std()),
                    lr_mean=float(t.lr.mean()), lr_std=float(t.lr.std()),
                ))
                kept += 1
                if kept >= MAX_PER_PAIR:
                    break
            if kept >= MAX_PER_PAIR:
                break
        purge_image(ohrc)  # OHRC strips are one-use here; TMC may serve several pairs
        print(f"[{k+1}/{len(pairs)}] {r.ohrc[:36]} x{al.scale}: kept {kept}", flush=True)

    if not hr_all:
        raise SystemExit("no eval tiles extracted — inspect thresholds")
    idx = pd.DataFrame(rows)
    np.save(OUT / "hr.npy", np.stack(hr_all))
    np.save(OUT / "lr.npy", np.stack(lr_all))
    idx.to_csv(OUT / "index.csv", index=False)
    print(f"saved {len(idx)} tiles (fixed x{SCALE} grid) from {idx.ohrc.nunique()} OHRC strips, "
          f"{idx.tmc.nunique()} TMC strips; native tmc_gsd "
          f"{idx.tmc_gsd.min():.2f}-{idx.tmc_gsd.max():.2f} m/px")
    print(f"residual_px on lit tiles: median={idx.residual_px.median():.1f} "
          f"p90={idx.residual_px.quantile(0.9):.1f}")


if __name__ == "__main__":
    main()
