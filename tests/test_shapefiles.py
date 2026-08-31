"""Tests for the shapefile -> Footprint reader and projected (polar) pairing.

Uses the real PRADAN footprint shapefiles under ``data/raw/shapefiles/`` (metadata only, not
imagery). Skipped when those files are not present (e.g. CI without the local data).
"""
from pathlib import Path

import pytest

from lunar_traversability.data import (
    Footprint,
    load_shapefile_footprints,
    pair_in_projection,
    read_shapefile,
)

ROOT = Path(__file__).resolve().parents[1]
OHR = ROOT / "data/raw/shapefiles/ohr_r1_r11_shape_ver4"
TMC = ROOT / "data/raw/shapefiles/tmc2_s1_s13_v7_shape"

OHR_MID = OHR / "ch2_ohr_cal"
OHR_SP = OHR / "ch2_ohr_cal_sp"
OHR_NP = OHR / "ch2_ohr_cal_np"
TMC_SP = TMC / "ch2_tmc_cal_sp"
TMC_NP = TMC / "ch2_tmc_cal_np"

pytestmark = pytest.mark.skipif(
    not OHR_SP.with_suffix(".shp").exists(),
    reason="PRADAN footprint shapefiles not present",
)


def test_midlat_loads_as_lonlat():
    fps = load_shapefile_footprints(OHR_MID)
    assert len(fps) == 76
    fp = fps[0]
    assert isinstance(fp, Footprint)
    assert fp.instrument == "OHRC"
    assert fp.polygon_lonlat.shape == (4, 2)
    lon, lat = fp.centroid_lonlat
    assert -180.0 <= lon <= 360.0 and -90.0 <= lat <= 90.0
    assert fp.download and fp.download.endswith(".zip")


def test_south_pole_reprojected_to_degrees():
    fps = load_shapefile_footprints(OHR_SP)
    assert len(fps) == 273
    lats = [fp.centroid_lonlat[1] for fp in fps]
    # Reprojected to lunar lat/lon: all clearly in the southern polar region, none left in metres.
    assert all(-90.0 <= lat <= -40.0 for lat in lats)


def test_north_pole_reprojected_to_degrees():
    fps = load_shapefile_footprints(OHR_NP)
    assert len(fps) == 3
    assert all(fp.centroid_lonlat[1] > 40.0 for fp in fps)


def test_read_shapefile_reports_crs():
    _mid_rows, mid_crs = read_shapefile(OHR_MID)
    _sp_rows, sp_crs = read_shapefile(OHR_SP)
    assert mid_crs is not None and mid_crs.is_geographic
    assert sp_crs is not None and sp_crs.is_projected


def test_polar_pairing_finds_many_pairs():
    pairs = pair_in_projection(OHR_SP, TMC_SP, min_ohrc_coverage=0.10)
    assert len(pairs) > 0
    covs = [p.frac_ohrc_covered for p in pairs]
    assert covs == sorted(covs, reverse=True)
    assert all(0.10 <= c <= 1.0 + 1e-9 for c in covs)
    # Areas are in the projected CRS units (m^2): a real OHRC strip is tens of km^2, never near zero.
    assert all(p.intersection_area > 1.0 for p in pairs)
    # The key finding: the south-polar set yields far more distinct paired OHRC than mid-latitude
    # (~6). This is where the usable TMC<->OHRC training data actually lives.
    assert len({p.ohrc for p in pairs}) > 50


def test_pairing_rejects_geographic_crs():
    # The mid-latitude TMC set is lon/lat degrees, not a projected metre CRS.
    with pytest.raises(ValueError, match="projected"):
        pair_in_projection(OHR_MID, TMC / "ch2_tmc_cal")


def test_pairing_rejects_crs_mismatch():
    # South-pole OHRC vs north-pole TMC: both projected, but different CRS (opposite poles).
    with pytest.raises(ValueError, match="CRS mismatch"):
        pair_in_projection(OHR_SP, TMC_NP)
