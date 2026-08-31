#!/usr/bin/env python
"""Download Chandrayaan-2 products from PRADAN using our computed overlap list.

Workflow (getting your session cookie):
  1. Register/log into PRADAN and open the instrument browse page:
       OHRC : https://pradan.issdc.gov.in/ch2/protected/browse.xhtml?id=ohrc
       TMC-2: https://pradan.issdc.gov.in/ch2/protected/browse.xhtml?id=tmc2
  2. Click "Download Script" and pick **python**. The portal saves a small script bound to your
     login session; its ``cookie_string`` variable is the live session credential. ANY such
     script works (even for a single product) — we only need its cookie, not its URL list.
     Keep the browser session alive; the cookie expires after ~30 min idle.
  3. Run this, pointing --from-script at that downloaded script (its cookie is extracted, its URL
     list is ignored). Products to fetch come from --pairs (our overlap CSV) or --products.
     If the cookie expires mid-run, download a fresh script and re-run: completed files are
     skipped, partial files resume. Treat the cookie like a password — never commit or log it.

Examples:
  # download every OHRC + TMC product referenced by our overlap analysis
  python scripts/pradan_download.py --from-script ohrc_2026Jul15T132507937.py \
      --pairs data/interim/pairs.csv --out data/raw

  # download a few explicit products
  python scripts/pradan_download.py --from-script <script.py> \
      --products ch2_ohr_ncp_20260103T1005176450_d_img_d18:OHRC --out data/raw

Note: PRADAN data is not redistributable — this automates only your own authorized download.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from lunar_traversability.data.pradan import PradanDownloader, load_cookie


def _products_from_pairs(pairs_csv: str) -> list[tuple[str, str]]:
    """Distinct (product, instrument) from a pairs.csv (columns: tmc, ohrc, ...)."""
    products: set[tuple[str, str]] = set()
    with open(pairs_csv, newline="") as f:
        for row in csv.DictReader(f):
            products.add((row["ohrc"], "OHRC"))
            products.add((row["tmc"], "TMC"))
    return sorted(products)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-script", help="PRADAN-generated script to read the session cookie from")
    ap.add_argument("--pairs", help="overlap CSV (from build_pairs.py) to derive products")
    ap.add_argument("--products", nargs="*", default=[],
                    help="explicit products as NAME:INSTRUMENT (e.g. ch2_ohr_..._d18:OHRC)")
    ap.add_argument("--level", default="calibrated", choices=["raw", "calibrated", "derived"])
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    products: list[tuple[str, str]] = []
    if args.pairs:
        products += _products_from_pairs(args.pairs)
    for p in args.products:
        name, _, inst = p.partition(":")
        products.append((name, inst or "OHRC"))
    if not products:
        ap.error("nothing to download: pass --pairs and/or --products")

    cookie = load_cookie(script=args.from_script)
    dl = PradanDownloader(cookie, out_dir=args.out)
    print(f"Downloading {len(products)} products to {Path(args.out).resolve()} ...")
    results = dl.download_products(products, level=args.level)
    ok = sum(r.ok for r in results)
    print(f"\nDone: {ok}/{len(results)} succeeded.")
    for r in results:
        if not r.ok:
            print(f"  FAILED {r.product}: {r.message}")


if __name__ == "__main__":
    main()
