"""T2 tests for geometry projection + pair alignment (``lunar_traversability.geo.projection``, ``lunar_traversability.data.align``).

The projection round-trip test needs no imagery. The aligner test is guarded on the starter pair.
"""
from pathlib import Path

import numpy as np
import pytest

from lunar_traversability.geo.projection import lonlat_to_stereo

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data/raw"
TMC = "ch2_tmc_ncn_20231222T0751399116_d_img_d18"
OHRC = "ch2_ohr_ncp_20241114T0201299544_d_img_d18"


def test_stereo_pole_is_origin():
    # the south pole projects to the stereographic origin
    x, y = lonlat_to_stereo(np.array([0.0, 123.0]), np.array([-90.0, -90.0]))
    assert np.allclose(x, 0, atol=1e-6) and np.allclose(y, 0, atol=1e-6)


@pytest.mark.skipif(
    not list(DATA_ROOT.rglob(f"{TMC}.zip")),
    reason="starter pair zips not present (gitignored real imagery)",
)
def test_pair_aligner_geometry_and_tile_shapes():
    from lunar_traversability.data.align import PairAligner
    from lunar_traversability.data.staging import stage_product

    tmc = stage_product(TMC, data_root=DATA_ROOT, cache_dir=ROOT / "data/interim/extracted")
    ohrc = stage_product(OHRC, data_root=DATA_ROOT, cache_dir=ROOT / "data/interim/extracted")
    al = PairAligner(tmc, ohrc)
    # measured native scale ratio at the south pole is ~12-13x, not the 20x nominal
    assert 10 <= al.scale <= 16
    assert 0.2 < al.ohrc_gsd < 0.35 and 2.5 < al.tmc_gsd < 4.0

    size = 384
    t = al.extract_tile(al.ohrc_img.shape[0] // 2, al.ohrc_img.shape[1] // 2 - size // 2, size)
    assert t.hr.shape == (size, size)
    assert t.lr.shape == (size // al.scale, size // al.scale)
    assert 0.0 <= t.hr.min() and t.hr.max() <= 1.0
    assert np.isfinite(t.hr_valid_frac) and 0.0 <= t.hr_valid_frac <= 1.0
