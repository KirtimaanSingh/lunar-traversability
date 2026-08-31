"""T3 tests: model shapes/gradients, uncertainty decomposition, dataset stretch logic. CPU, fast."""
import numpy as np
import pytest
import torch

from lunar_traversability.superres.dataset import robust_stretch_params
from lunar_traversability.superres.infer import ensemble_sr_with_uncertainty, sr_point, sr_with_uncertainty
from lunar_traversability.superres.models import RRDBNet, SRDiscriminator, SRResNetU, gaussian_nll


@pytest.mark.parametrize("scale", [4, 12])
def test_srresnetu_shapes(scale):
    m = SRResNetU(scale=scale, ch=16, n_blocks=2)
    x = torch.rand(2, 1, 16, 16)
    mu, logvar = m(x)
    assert mu.shape == (2, 1, 16 * scale, 16 * scale)
    assert logvar.shape == mu.shape
    assert torch.isfinite(mu).all() and torch.isfinite(logvar).all()


def test_srresnetu_backward():
    m = SRResNetU(scale=4, ch=16, n_blocks=2)
    x, y = torch.rand(2, 1, 12, 12), torch.rand(2, 1, 48, 48)
    mu, logvar = m(x)
    loss = gaussian_nll(mu, logvar, y)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_rrdb_shapes_and_disc():
    g = RRDBNet(scale=12, ch=16, n_blocks=1, growth=8)
    x = torch.rand(1, 1, 8, 8)
    sr = g(x)
    assert sr.shape == (1, 1, 96, 96)
    d = SRDiscriminator(ch=16)
    logit = d(sr)
    assert logit.shape == (1, 1)


def test_unsupported_scale_raises():
    with pytest.raises(ValueError):
        SRResNetU(scale=5)


def test_mc_dropout_uncertainty_decomposition():
    m = SRResNetU(scale=4, ch=16, n_blocks=2, p_drop=0.5)
    lr = np.random.rand(12, 12).astype(np.float32)
    out = sr_with_uncertainty(m, lr, mc_samples=4, device="cpu")
    assert out["mean"].shape == (48, 48)
    assert (out["aleatoric_var"] >= 0).all() and (out["epistemic_var"] >= 0).all()
    # with p_drop=0.5 the MC samples must actually differ -> nonzero epistemic
    assert out["epistemic_var"].max() > 0
    assert np.allclose(out["total_var"], out["aleatoric_var"] + out["epistemic_var"])


def test_ensemble_epistemic_exceeds_single_member_mean():
    torch.manual_seed(0)
    members = [SRResNetU(scale=4, ch=16, n_blocks=2, p_drop=0.0) for _ in range(3)]
    lr = np.random.rand(12, 12).astype(np.float32)
    out = ensemble_sr_with_uncertainty(members, lr, mc_samples=1, device="cpu")
    # p_drop=0 kills MC variance, so all epistemic must come from seed disagreement
    assert out["epistemic_var"].max() > 0


def test_sr_point_rrdb():
    g = RRDBNet(scale=4, ch=16, n_blocks=1, growth=8)
    sr = sr_point(g, np.random.rand(12, 12).astype(np.float32), device="cpu")
    assert sr.shape == (48, 48)


def test_robust_stretch_maps_percentiles_to_unit():
    rng = np.random.default_rng(0)
    tile = rng.normal(0.4, 0.1, (64, 64)).astype(np.float32)
    off, sc = robust_stretch_params(tile)
    stretched = (tile - off) * sc
    lo, hi = np.percentile(stretched, [2, 98])
    assert abs(lo) < 1e-3 and abs(hi - 1.0) < 1e-3
