#!/usr/bin/env python
"""Build the polar TMC<->OHRC download plan from the PRADAN footprint shapefiles.

Unlike ``build_pairs.py`` (mid-latitude, lon/lat CSVs), this pairs the *polar* footprints in their
shared polar-stereographic **metre** CRS via ``lunar_traversability.data.shapefiles.pair_in_projection`` -- the
only correct way to pair strips near the pole, where lon/lat geometry degenerates.

It reduces the many-to-many overlap set to a clean download plan: for each OHRC strip, the single
best **nadir** TMC counterpart (``_ncn_``; fore/aft are dropped -- nadir is what we super-resolve).
The output CSV is drop-in for ``pradan_download.py --pairs``.

Usage:
    python scripts/build_polar_pairs.py \
        --ohrc-dir data/raw/shapefiles/ohr_r1_r11_shape_ver4 \
        --tmc-dir  data/raw/shapefiles/tmc2_s1_s13_v7_shape \
        --min-coverage 0.10 --out data/interim/polar_pairs.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from lunar_traversability.data.pairing import PairOverlap
from lunar_traversability.data.shapefiles import pair_in_projection

# Shapefile basenames per pole (calibrated products).
_POLES = {
    "south": ("ch2_ohr_cal_sp", "ch2_tmc_cal_sp"),
    "north": ("ch2_ohr_cal_np", "ch2_tmc_cal_np"),
}


def _is_nadir(tmc_name: str) -> bool:
    """TMC name codes: ncn=nadir, ncf=fore, nca=aft. We super-resolve the nadir view."""
    return "_ncn_" in tmc_name


def best_per_ohrc(pairs: list[PairOverlap]) -> list[PairOverlap]:
    """Keep one TMC per OHRC: highest OHRC coverage, tie-broken by IoU then intersection area."""
    best: dict[str, PairOverlap] = {}
    for p in pairs:
        cur = best.get(p.ohrc)
        key = (p.frac_ohrc_covered, p.iou, p.intersection_area)
        if cur is None or key > (cur.frac_ohrc_covered, cur.iou, cur.intersection_area):
            best[p.ohrc] = p
    return sorted(best.values(), key=lambda p: p.frac_ohrc_covered, reverse=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ohrc-dir", default="data/raw/shapefiles/ohr_r1_r11_shape_ver4")
    ap.add_argument("--tmc-dir", default="data/raw/shapefiles/tmc2_s1_s13_v7_shape")
    ap.add_argument("--poles", nargs="+", default=["south", "north"], choices=["south", "north"])
    ap.add_argument("--min-coverage", type=float, default=0.10,
                    help="min fraction of OHRC footprint covered by TMC (default 0.10)")
    ap.add_argument("--all-views", action="store_true",
                    help="keep fore/aft TMC too (default: nadir only)")
    ap.add_argument("--out", default="data/interim/polar_pairs.csv")
    args = ap.parse_args()

    ohrc_dir, tmc_dir = Path(args.ohrc_dir), Path(args.tmc_dir)
    rows: list[tuple[str, PairOverlap]] = []
    for pole in args.poles:
        ohr_base, tmc_base = _POLES[pole]
        pairs = pair_in_projection(
            ohrc_dir / ohr_base, tmc_dir / tmc_base, min_ohrc_coverage=args.min_coverage
        )
        if not args.all_views:
            pairs = [p for p in pairs if _is_nadir(p.tmc)]
        chosen = best_per_ohrc(pairs)
        rows.extend((pole, p) for p in chosen)
        print(f"[{pole}] overlaps={len(pairs)} -> {len(chosen)} OHRC with a "
              f"{'nadir ' if not args.all_views else ''}TMC counterpart")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pole", "tmc", "ohrc", "frac_ohrc_covered", "frac_tmc_covered", "iou",
                    "intersection_area_m2"])
        for pole, p in rows:
            w.writerow([pole, p.tmc, p.ohrc, f"{p.frac_ohrc_covered:.4f}",
                        f"{p.frac_tmc_covered:.6f}", f"{p.iou:.6f}",
                        f"{p.intersection_area:.1f}"])

    distinct_tmc = len({p.tmc for _pole, p in rows})
    print(f"\nDownload plan: {len(rows)} OHRC strips + {distinct_tmc} distinct TMC strips")
    print(f"  = {len(rows) + distinct_tmc} products to fetch.")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
