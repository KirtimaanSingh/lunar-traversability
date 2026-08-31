#!/usr/bin/env python
"""Survey illumination across the downloaded archive (cheap, browse-PNG based).

Produces two reproducible CSVs under data/interim/:

* ``ohrc_illumination.csv`` — per-OHRC-strip brightness stats from the browse quick-look
  (no 1.2 GB extraction). Basis for selecting SR *training* strips.
* ``joint_illum_survey.csv`` — per (TMC, OHRC) footprint pair: how many coarse tiles of the OHRC
  strip are covered by the TMC strip AND illuminated in BOTH sensors. Basis for selecting the real
  cross-domain *evaluation* pairs. Joint illumination — not footprint overlap — is the binding
  constraint at the poles (each TMC strip is lit at its low-latitude end, while the OHRC overlap
  sits at the dark pole-ward end).
"""
from __future__ import annotations

import io
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from lunar_traversability.data.staging import find_zip, stage_product
from lunar_traversability.geo.projection import GeometryGrid, InverseGeometry

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/interim"
LIT_DN = 25  # browse-PNG DN threshold for "illuminated"


def browse_gray(product: str) -> np.ndarray | None:
    with zipfile.ZipFile(find_zip(product, RAW)) as zf:
        pngs = [n for n in zf.namelist() if n.endswith(".png") and "browse" in n]
        if not pngs:
            return None
        with zf.open(pngs[0]) as f:
            return np.asarray(Image.open(io.BytesIO(f.read())).convert("L"))


def survey_ohrc_brightness() -> pd.DataFrame:
    rows = []
    for z in sorted(RAW.rglob("ch2_ohr_*_d_img_*.zip")):
        im = browse_gray(z.stem)
        if im is None:
            continue
        rows.append(dict(
            product=z.stem, mean=float(im.mean()), p95=float(np.percentile(im, 95)),
            frac_gt30=float((im > 30).mean()), frac_gt60=float((im > 60).mean()),
        ))
    df = pd.DataFrame(rows).sort_values("mean", ascending=False)
    df.to_csv(OUT / "ohrc_illumination.csv", index=False)
    return df


def survey_joint_illumination(max_pairs_per_tmc: int = 4) -> pd.DataFrame:
    pairs = pd.read_csv(OUT / "polar_pairs.csv")
    have_tmc = {z.stem for z in RAW.rglob("ch2_tmc_*_d_img_*.zip")}
    have_ohr = {z.stem for z in RAW.rglob("ch2_ohr_*_d_img_*.zip")}
    pairs = pairs[pairs.tmc.isin(have_tmc) & pairs.ohrc.isin(have_ohr)]
    rep = (pairs.sort_values("frac_ohrc_covered", ascending=False)
                .groupby("tmc").head(max_pairs_per_tmc))

    rows = []
    for _, r in rep.iterrows():
        try:
            to = stage_product(r.tmc, data_root=RAW, need_image=False)
            oo = stage_product(r.ohrc, data_root=RAW, need_image=False)
            tb, ob = browse_gray(r.tmc), browse_gray(r.ohrc)
            tg = GeometryGrid.from_csv(to.geom_csv)
            og = GeometryGrid.from_csv(oo.geom_csv)
            tinv = InverseGeometry.from_grid(tg)
            ss = np.linspace(0, og.scan_axis.max(), 40)
            pp = np.linspace(0, og.pixel_axis.max(), 8)
            gs, gp = np.meshgrid(ss, pp, indexing="ij")
            mx, my = og.to_metres(gs, gp)
            tscan, tpix = tinv.to_image(mx, my)
            ofy = (ob.shape[0] - 1) / og.scan_axis.max()
            ofx = (ob.shape[1] - 1) / og.pixel_axis.max()
            tfy = (tb.shape[0] - 1) / tg.scan_axis.max()
            tfx = (tb.shape[1] - 1) / tg.pixel_axis.max()
            ob_v = ob[np.clip((gs * ofy).astype(int), 0, ob.shape[0] - 1),
                      np.clip((gp * ofx).astype(int), 0, ob.shape[1] - 1)]
            covered = np.isfinite(tscan) & np.isfinite(tpix)
            ii = np.clip(np.nan_to_num(tscan * tfy).astype(int), 0, tb.shape[0] - 1)
            jj = np.clip(np.nan_to_num(tpix * tfx).astype(int), 0, tb.shape[1] - 1)
            tb_v = tb[ii, jj]
            both = covered & (ob_v > LIT_DN) & (tb_v > LIT_DN)
            rows.append(dict(tmc=r.tmc, ohrc=r.ohrc, n_probe=both.size,
                             n_covered=int(covered.sum()), n_ohrc_lit=int((ob_v > LIT_DN).sum()),
                             n_joint_lit=int(both.sum()),
                             frac_joint_lit=float(both.mean())))
        except Exception as e:  # keep the survey going; record the failure
            rows.append(dict(tmc=r.tmc, ohrc=r.ohrc, n_probe=0, n_covered=-1,
                             n_ohrc_lit=-1, n_joint_lit=-1, frac_joint_lit=np.nan))
    df = pd.DataFrame(rows).sort_values("n_joint_lit", ascending=False)
    df.to_csv(OUT / "joint_illum_survey.csv", index=False)
    return df


if __name__ == "__main__":
    b = survey_ohrc_brightness()
    print(f"OHRC strips surveyed: {len(b)}; bright (mean>35): {(b['mean'] > 35).sum()}")
    j = survey_joint_illumination()
    ok = j[j.n_joint_lit > 0]
    print(f"pairs surveyed: {len(j)}; with joint-lit tiles: {len(ok)}; "
          f"strong (>=50): {(j.n_joint_lit >= 50).sum()}")
    print(j.head(15).to_string(index=False))
