#!/usr/bin/env python
"""Build the TMC<->OHRC overlapping-pair index from the coordinate CSVs.

Usage:
    python scripts/build_pairs.py \
        --tmc coordinates_tmc2.csv --ohrc coordinates_ohrc.csv \
        --min-coverage 0.10 --out data/interim/pairs.csv

Writes a CSV of overlapping pairs (one row per TMC/OHRC overlap) and prints a summary. This is the
download plan: the distinct TMC + OHRC products referenced are what must be fetched from PRADAN.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from lunar_traversability.data import find_pairs, load_footprints, unique_tmc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tmc", default="coordinates_tmc2.csv")
    ap.add_argument("--ohrc", default="coordinates_ohrc.csv")
    ap.add_argument("--min-coverage", type=float, default=0.10,
                    help="min fraction of OHRC footprint covered by TMC (default 0.10)")
    ap.add_argument("--out", default="data/interim/pairs.csv")
    args = ap.parse_args()

    tmc = load_footprints(args.tmc)
    ohrc = load_footprints(args.ohrc)
    pairs = find_pairs(tmc, ohrc, min_ohrc_coverage=args.min_coverage)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tmc", "ohrc", "frac_ohrc_covered", "frac_tmc_covered", "iou",
                    "intersection_area_deg2"])
        for p in pairs:
            w.writerow([p.tmc, p.ohrc, f"{p.frac_ohrc_covered:.4f}",
                        f"{p.frac_tmc_covered:.4f}", f"{p.iou:.6f}",
                        f"{p.intersection_area:.6f}"])

    matched_ohrc = {p.ohrc for p in pairs}
    print(f"TMC products : {len(tmc)}")
    print(f"OHRC products: {len(ohrc)}")
    print(f"Overlapping pairs (>= {args.min_coverage:.0%} OHRC coverage): {len(pairs)}")
    print(f"Distinct OHRC matched: {len(matched_ohrc)} / {len(ohrc)}")
    print(f"Distinct TMC to download: {len(unique_tmc(pairs))}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
