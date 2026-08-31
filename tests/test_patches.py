"""T2 tests for degradation, strip-splitting, and tiling (``lunar_traversability.data.patches``).

The pure-logic tests need no imagery. The index-build smoke test is guarded on the starter OHRC zip.
"""
from pathlib import Path

import numpy as np
import pytest

from lunar_traversability.data.patches import (
    build_ohrc_patch_index,
    degrade_hr_to_lr,
    iter_tile_positions,
    strip_split,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data/raw"
OHRC = "ch2_ohr_ncp_20241114T0201299544_d_img_d18"


def test_degrade_shapes_and_range():
    rng = np.random.default_rng(0)
    hr = rng.random((384, 384)).astype(np.float32)
    lr = degrade_hr_to_lr(hr, scale=12, noise_std=0.01, rng=rng)
    assert lr.shape == (32, 32)
    assert lr.dtype == np.float32
    assert 0.0 <= lr.min() and lr.max() <= 1.0


def test_degrade_is_lowpass():
    # a high-frequency checkerboard should lose variance after MTF blur + downsample
    hr = np.indices((240, 240)).sum(0) % 2
    lr = degrade_hr_to_lr(hr.astype(np.float32), scale=12)
    assert lr.std() < hr.std()


def test_strip_split_deterministic_and_partitions():
    strips = [f"ch2_ohr_ncp_2024{i:04d}T0000000000_d_img_d18" for i in range(400)]
    a = {s: strip_split(s) for s in strips}
    b = {s: strip_split(s) for s in strips}
    assert a == b  # deterministic
    counts = {k: sum(v == k for v in a.values()) for k in ("train", "val", "test")}
    assert counts["train"] > counts["val"] and counts["train"] > counts["test"]
    assert all(v in ("train", "val", "test") for v in a.values())


def test_acquisition_key_and_duplicate_variants_cotravel():
    from lunar_traversability.data.patches import acquisition_key
    # d18/d32 archive variants of one acquisition differ only in sub-second digits / suffix:
    # they must share an acquisition key and always land in the same split
    a = "ch2_ohr_ncp_20210405T0640233469_d_img_d18"
    b = "ch2_ohr_ncp_20210405T0640233869_d_img_d32"
    assert acquisition_key(a) == acquisition_key(b) == "20210405T064023"
    assert strip_split(a) == strip_split(b)
    # different acquisitions (minutes apart) keep distinct keys
    c = "ch2_ohr_ncp_20210405T0442095110_d_img_d18"
    assert acquisition_key(c) != acquisition_key(a)
    # names without a timestamp fall back to the full name
    assert acquisition_key("not_a_product") == "not_a_product"


def test_iter_tile_positions_grid():
    pos = list(iter_tile_positions((800, 400), size=384, stride=384))
    assert (0, 0) in pos
    assert all(s + 384 <= 800 and p + 384 <= 400 for s, p in pos)


@pytest.mark.skipif(
    not list(DATA_ROOT.rglob(f"{OHRC}.zip")),
    reason="starter OHRC zip not present (gitignored real imagery)",
)
def test_build_ohrc_index_smoke():
    df = build_ohrc_patch_index([OHRC], size=384, stride=768, max_per_strip=20,
                                data_root=DATA_ROOT, cache_dir=ROOT / "data/interim/extracted")
    # this strip has illuminated bands, so some tiles must survive the illumination filter
    assert len(df) > 0
    assert set(df.columns) >= {"product", "scan0", "pix0", "size", "mean", "std", "split"}
    assert (df["std"] >= 0.03).all()
