"""Tests for the data layer: footprint index + TMC<->OHRC pairing.

Uses the real coordinate CSVs shipped at the repo root (metadata only, not imagery).
"""
from pathlib import Path

import numpy as np
import pytest

from lunar_traversability.data import (
    Footprint,
    find_pairs,
    infer_instrument,
    load_footprints,
    overlap,
)

ROOT = Path(__file__).resolve().parents[1]
TMC_CSV = ROOT / "coordinates_tmc2.csv"
OHRC_CSV = ROOT / "coordinates_ohrc.csv"

pytestmark = pytest.mark.skipif(
    not (TMC_CSV.exists() and OHRC_CSV.exists()),
    reason="coordinate CSVs not present",
)


def test_infer_instrument():
    assert infer_instrument("ch2_tmc_ncn_20191015T1021251544_g_grd_d18") == "TMC"
    assert infer_instrument("ch2_ohr_ncp_20190906T1246532096_d_img_d18") == "OHRC"
    assert infer_instrument("random") == "UNKNOWN"


def test_load_footprints_shapes():
    ohrc = load_footprints(OHRC_CSV)
    assert len(ohrc) == 24
    fp = ohrc[0]
    assert isinstance(fp, Footprint)
    assert fp.instrument == "OHRC"
    assert fp.polygon_lonlat.shape == (4, 2)
    assert fp.shape_x and fp.shape_y and fp.pix_res  # OHRC has raster metadata


def test_tmc_loads_all_rows():
    tmc = load_footprints(TMC_CSV)
    assert len(tmc) == 1082
    assert all(fp.instrument == "TMC" for fp in tmc)


def test_self_overlap_is_full():
    ohrc = load_footprints(OHRC_CSV)
    fp = ohrc[0]
    ov = overlap(fp, fp)
    assert ov is not None
    assert ov.frac_ohrc_covered == pytest.approx(1.0, abs=1e-6)
    assert ov.iou == pytest.approx(1.0, abs=1e-6)


def test_find_pairs_yields_overlaps():
    tmc = load_footprints(TMC_CSV)
    ohrc = load_footprints(OHRC_CSV)
    pairs = find_pairs(tmc, ohrc, min_ohrc_coverage=0.10)
    # There should be a non-trivial number of overlapping pairs, sorted by coverage desc.
    assert len(pairs) > 0
    covs = [p.frac_ohrc_covered for p in pairs]
    assert covs == sorted(covs, reverse=True)
    assert all(0.10 <= c <= 1.0 + 1e-9 for c in covs)


def test_disjoint_footprints_return_none():
    # Construct two clearly-disjoint footprints.
    a = Footprint("ch2_tmc_a", "TMC",
                  np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float))
    b = Footprint("ch2_ohr_b", "OHRC",
                  np.array([[50, 50], [51, 50], [51, 51], [50, 51]], dtype=float))
    assert overlap(a, b) is None
