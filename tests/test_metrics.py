"""T7 tests: fidelity metrics sanity, hallucination decomposition directionality, detection PR."""
import numpy as np

from lunar_traversability.metrics.fidelity import (
    detection_metrics, hallucination_maps, hallucination_summary, psnr, ssim,
)


def _rng():
    return np.random.default_rng(0)


def test_psnr_ssim_identity_and_ordering():
    img = _rng().random((64, 64)).astype(np.float32)
    assert psnr(img, img) == 99.0
    assert abs(ssim(img, img) - 1.0) < 1e-9
    noisy = np.clip(img + _rng().normal(0, 0.1, img.shape).astype(np.float32), 0, 1)
    very_noisy = np.clip(img + _rng().normal(0, 0.3, img.shape).astype(np.float32), 0, 1)
    assert psnr(noisy, img) > psnr(very_noisy, img)
    assert ssim(noisy, img) > ssim(very_noisy, img)


def test_fabricated_fires_on_invented_texture():
    rng = _rng()
    hr = np.full((128, 128), 0.5, np.float32)               # truly smooth terrain
    sr = hr + rng.normal(0, 0.1, hr.shape).astype(np.float32)  # SR invents texture
    s = hallucination_summary(sr, hr)
    assert s["fabricated_mean"] > 10 * max(s["missed_mean"], 1e-9)


def test_missed_fires_on_smoothed_detail():
    rng = _rng()
    hr = (0.5 + rng.normal(0, 0.1, (128, 128))).astype(np.float32)  # real texture
    sr = np.full_like(hr, hr.mean())                                 # SR smooths it away
    s = hallucination_summary(sr, hr)
    assert s["missed_mean"] > 10 * max(s["fabricated_mean"], 1e-9)


def test_hf_corr_high_for_faithful_reconstruction():
    rng = _rng()
    hr = (0.5 + rng.normal(0, 0.1, (128, 128))).astype(np.float32)
    m_id = hallucination_maps(hr.copy(), hr)
    assert np.nanmean(m_id["hf_corr"]) > 0.99
    m_rand = hallucination_maps(np.roll(hr, 37, axis=0), hr)
    assert np.nanmean(m_id["hf_corr"]) > np.nanmean(m_rand["hf_corr"])


def test_detection_metrics_perfect_and_blind():
    truth = np.zeros((32, 32), bool)
    truth[10:20, 10:20] = True
    perfect = detection_metrics(truth.astype(float), truth, thresh=0.5)
    assert perfect["precision"] == 1.0 and perfect["recall"] == 1.0 and perfect["iou"] == 1.0
    blind = detection_metrics(np.zeros((32, 32)), truth, thresh=0.5)
    assert blind["recall"] == 0.0
