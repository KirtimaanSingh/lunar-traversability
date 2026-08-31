"""T1 tests for the lazy zip-staging layer (``lunar_traversability.data.staging``).

Guarded on the real starter zips under ``data/raw/`` (gitignored, not shipped), matching the
skip convention used by the other data-dependent tests. Uses ``need_image=False`` so the suite
stays fast and never extracts the ~1–2 GB ``.img`` blobs.
"""
from pathlib import Path

import pytest

from lunar_traversability.data.pds4 import parse_label
from lunar_traversability.data.staging import find_zip, stage_product

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data/raw"
TMC = "ch2_tmc_ncn_20231222T0751399116_d_img_d18"
OHRC = "ch2_ohr_ncp_20241114T0201299544_d_img_d18"

pytestmark = pytest.mark.skipif(
    not list(DATA_ROOT.rglob(f"{TMC}.zip")),
    reason="starter zips not present under data/raw (gitignored real imagery)",
)

CACHE = ROOT / "data/interim/extracted"


def test_find_zip_locates_product():
    z = find_zip(TMC, DATA_ROOT)
    assert z.name == f"{TMC}.zip"
    # tolerates the redundant .zip suffix on the product name
    assert find_zip(f"{TMC}.zip", DATA_ROOT) == z


def test_find_zip_missing_raises():
    with pytest.raises(FileNotFoundError):
        find_zip("ch2_ohr_ncp_00000000T0000000000_d_img_d18", DATA_ROOT)


@pytest.mark.parametrize("product", [TMC, OHRC])
def test_stage_metadata_only(product):
    p = stage_product(product, data_root=DATA_ROOT, cache_dir=CACHE, need_image=False)
    assert p.img is None
    assert p.label_xml.exists() and p.label_xml.suffix == ".xml"
    assert p.geom_csv.exists() and p.geom_csv.suffix == ".csv"
    # geometry CSV carries the g_grd rename, not the d_img product string
    assert "_g_grd_" in p.geom_csv.name
    # the staged label parses and identifies the right instrument
    lab = parse_label(p.label_xml)
    assert lab.instrument in ("TMC", "OHRC")
    assert lab.image is not None and lab.image.lines > 0 and lab.image.samples > 0


def test_stage_is_idempotent():
    p1 = stage_product(TMC, data_root=DATA_ROOT, cache_dir=CACHE, need_image=False)
    mtime = p1.label_xml.stat().st_mtime
    p2 = stage_product(TMC, data_root=DATA_ROOT, cache_dir=CACHE, need_image=False)
    assert p2.label_xml == p1.label_xml
    assert p2.label_xml.stat().st_mtime == mtime  # not re-extracted
