#!/usr/bin/env python
"""E1–E6 experiment driver. Computes per-model SR predictions once (cached), then assembles
all paper results as CSVs under results/.

Domains:
  * synthetic — held-out test split of the OHRC tile store; LR is the known degradation of the
    real HR (exchangeable with training: the conformal in-domain case).
  * real      — jointly-lit co-registered (real TMC LR, OHRC HR) eval tiles (cross-sensor shift:
    the honest case).

Models: bicubic | srresnet_u (3-seed MC-dropout ensemble, with uncertainty) | rrdb (L1) |
rrdb_gan (adversarial). GAN/RRDB have no uncertainty head — their absence from E4 is a finding,
not an omission.

Usage: PYTHONPATH=src python scripts/run_experiments.py {predict,fidelity,hazard,conformal,nav,all}
(LD_PRELOAD the conda libstdc++ — see PROJECT.md §10.)
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "data/interim/tiles"
EVAL = ROOT / "data/interim/eval_tiles"
CKPT = ROOT / "checkpoints"
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"
SCALE = 12
N_SYNTH = 400          # synthetic test tiles used (cap for runtime; >=50 strips)
MC_SAMPLES = 12
ALPHA = 0.1


# ---------------------------------------------------------------- data loading

def _stretch(lr):
    from lunar_traversability.superres.dataset import robust_stretch_params
    off, sc = robust_stretch_params(lr)
    return off, sc


def _clean_test_positions(idx: pd.DataFrame) -> np.ndarray:
    """Positions (row order within the test split) of uncontaminated test tiles.

    The tile store was split by full product name, but PRADAN ships the same acquisition under
    several product IDs (d18/d32 archive variants, pixel-identical imagery), so a few
    acquisitions span splits. Models were trained on the store as-is; the honest fix at
    evaluation time is to drop every test tile whose acquisition also appears in train or val.
    """
    from lunar_traversability.data.patches import acquisition_key
    acq = idx["product"].map(acquisition_key)
    seen = set(acq[idx.split.isin(("train", "val"))])
    test_mask = (idx.split == "test").to_numpy()
    clean = (~acq.isin(seen)).to_numpy()
    return np.where(clean[test_mask])[0]


def load_synthetic(n=N_SYNTH, seed=0):
    """(lr, hr) float32 stacks in the stretched domain, from the deduplicated *test* split."""
    from lunar_traversability.data.patches import degrade_hr_to_lr
    idx = pd.read_csv(TILES / "tiles_index.csv")
    test = idx[idx.split == "test"].reset_index(drop=True)
    store = np.load(TILES / "test_hr.npy", mmap_mode="r")
    pos = _clean_test_positions(idx)          # store rows that are safe to evaluate on
    rng = np.random.default_rng(seed)
    take = pos[rng.permutation(len(pos))[:n]]
    lrs, hrs = [], []
    for i in take:
        hr = np.asarray(store[i], np.float32) / 255.0
        lr = degrade_hr_to_lr(hr, SCALE, noise_std=0.01, rng=rng)
        off, sc = _stretch(lr)
        lrs.append(np.clip((lr - off) * sc, -0.5, 1.5))
        hrs.append(np.clip((hr - off) * sc, -0.5, 1.5))
    return np.stack(lrs), np.stack(hrs), test.iloc[take].reset_index(drop=True)


def load_real(eval_dir=EVAL):
    """(lr, hr) stacks in the stretched domain + index, from a real eval tile store.

    Legacy stores may contain the same acquisition under several product IDs (d18/d32 archive
    variants): keep one variant per acquisition and drop any acquisition that also appears in
    the training tile store (see _clean_test_positions).
    """
    from lunar_traversability.data.patches import acquisition_key
    lr = np.load(eval_dir / "lr.npy")
    hr = np.load(eval_dir / "hr.npy").astype(np.float32) / 255.0
    idx = pd.read_csv(eval_dir / "index.csv")
    acq = idx.ohrc.map(acquisition_key)
    tiles_idx = TILES / "tiles_index.csv"
    trained_acq = (set(pd.read_csv(tiles_idx)["product"].map(acquisition_key))
                   if tiles_idx.exists() else set())
    keep_variant = idx.ohrc.isin(idx.groupby(acq)["ohrc"].transform("first"))
    keep = (keep_variant & ~acq.isin(trained_acq)).to_numpy()
    if not keep.all():
        lr, hr, idx = lr[keep], hr[keep], idx[keep].reset_index(drop=True)
    lrs, hrs = [], []
    for i in range(len(lr)):
        off, sc = _stretch(lr[i])
        lrs.append(np.clip((lr[i] - off) * sc, -0.5, 1.5))
        # HR stretched by ITS own percentiles: cross-sensor radiometry differs; we compare
        # structure in a common normalised domain (documented in the paper).
        h = hr[i]
        lo, hi = np.percentile(h, [2, 98])
        hrs.append(np.clip((h - lo) / max(hi - lo, 1e-3), -0.5, 1.5))
    return np.stack(lrs), np.stack(hrs), idx


# ---------------------------------------------------------------- models

def load_models(device="cuda"):
    import torch
    from lunar_traversability.superres.models import RRDBNet, SRResNetU
    models = {}
    ens = []
    for s in (0, 1, 2):
        p = CKPT / f"srresnet_u_x12_s{s}" / "best.pt"
        if p.exists():
            m = SRResNetU(scale=SCALE).to(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=False)["model"])
            ens.append(m)
    if ens:
        models["srresnet_u"] = ens
    for name, ck in (("rrdb", CKPT / "rrdb_x12_pre" / "best.pt"),
                     ("rrdb_gan", CKPT / "rrdb_x12_gan" / "last.pt")):
        if ck.exists():
            m = RRDBNet(scale=SCALE).to(device)
            m.load_state_dict(torch.load(ck, map_location=device, weights_only=False)["model"])
            models[name] = m
    return models


def predict_all(device="cuda"):
    """Run every model over both domains once; cache mean + variance maps to results/cache."""
    import cv2
    from lunar_traversability.superres.infer import ensemble_sr_with_uncertainty, sr_point
    CACHE.mkdir(parents=True, exist_ok=True)
    models = load_models(device)
    domains = [("synthetic", load_synthetic), ("real", load_real)]
    midlat = ROOT / "data/interim/eval_tiles_midlat"
    if (midlat / "hr.npy").exists():
        domains.append(("midlat", lambda: load_real(midlat)))
    for domain, loader in domains:
        lr, hr, idx = loader()
        idx.to_csv(CACHE / f"{domain}_index.csv", index=False)
        np.save(CACHE / f"{domain}_hr.npy", hr)
        np.save(CACHE / f"{domain}_lr.npy", lr)
        # bicubic floor
        bic = np.stack([
            cv2.resize(l, (l.shape[1] * SCALE, l.shape[0] * SCALE),
                       interpolation=cv2.INTER_CUBIC) for l in lr])
        np.save(CACHE / f"{domain}_bicubic_mean.npy", bic.astype(np.float32))
        for name, model in models.items():
            out_mean = CACHE / f"{domain}_{name}_mean.npy"
            if out_mean.exists():
                continue
            means, tvars = [], []
            for i in range(len(lr)):
                if name == "srresnet_u":
                    o = ensemble_sr_with_uncertainty(model, lr[i], mc_samples=MC_SAMPLES,
                                                     device=device)
                    means.append(o["mean"])
                    tvars.append(o["total_var"])
                else:
                    means.append(sr_point(model, lr[i], device=device))
            np.save(out_mean, np.stack(means))
            if tvars:
                np.save(CACHE / f"{domain}_{name}_var.npy", np.stack(tvars))
            print(f"[predict] {domain}/{name}: {len(means)} tiles", flush=True)


MODEL_ORDER = ("bicubic", "srresnet_u", "rrdb", "rrdb_gan")


def _available(domain):
    for name in MODEL_ORDER:
        p = CACHE / f"{domain}_{name}_mean.npy"
        if p.exists():
            yield name, np.load(p)


# ---------------------------------------------------------------- E1 + E2

def run_fidelity():
    from lunar_traversability.metrics.fidelity import hallucination_summary, psnr, ssim
    rows = []
    for domain in ("synthetic", "real", "midlat"):
        if not (CACHE / f"{domain}_hr.npy").exists():
            continue
        hr = np.load(CACHE / f"{domain}_hr.npy")
        for name, sr in _available(domain):
            for i in range(len(hr)):
                h = hallucination_summary(sr[i], hr[i])
                rows.append(dict(domain=domain, model=name, tile=i,
                                 psnr=psnr(sr[i], hr[i], data_range=1.5),
                                 ssim=ssim(np.clip(sr[i], 0, 1.5), np.clip(hr[i], 0, 1.5),
                                           data_range=1.5), **h))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e1e2_fidelity_per_tile.csv", index=False)
    summary = df.groupby(["domain", "model"]).mean(numeric_only=True).drop(columns=["tile"])
    summary.to_csv(RESULTS / "e1e2_fidelity_summary.csv")
    print(summary.round(3).to_string())


def run_scale_curve():
    """E1 supplement: bicubic fidelity vs magnification on synthetic tiles (honest floor curve)."""
    import cv2
    from lunar_traversability.data.patches import degrade_hr_to_lr
    from lunar_traversability.metrics.fidelity import psnr, ssim
    idx = pd.read_csv(TILES / "tiles_index.csv")
    store = np.load(TILES / "test_hr.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    take = rng.permutation(len(idx[idx.split == 'test']))[:120]
    rows = []
    for s in (2, 3, 4, 6, 8, 12):
        for i in take:
            hr = np.asarray(store[i], np.float32) / 255.0
            hr = hr[:hr.shape[0] // s * s, :hr.shape[1] // s * s]
            lr = degrade_hr_to_lr(hr, s, noise_std=0.01, rng=rng)
            bic = cv2.resize(lr, hr.shape[::-1], interpolation=cv2.INTER_CUBIC)
            rows.append(dict(scale=s, psnr=psnr(bic, hr), ssim=ssim(bic, hr)))
    df = pd.DataFrame(rows).groupby("scale").mean()
    df.to_csv(RESULTS / "e1_scale_curve.csv")
    print(df.round(3).to_string())


# ---------------------------------------------------------------- E3

def run_hazard():
    from lunar_traversability.hazard.detect import HazardConfig, hazard_score, hazard_truth
    from lunar_traversability.metrics.fidelity import detection_metrics
    cfg = HazardConfig()
    rows = []
    for domain in ("synthetic", "real", "midlat"):
        if not (CACHE / f"{domain}_hr.npy").exists():
            continue
        hr = np.load(CACHE / f"{domain}_hr.npy")
        truths = [hazard_truth(np.clip(h, 0, 1.5), cfg) for h in hr]
        for name, sr in _available(domain):
            scores = [hazard_score(np.clip(s, 0, 1.5), cfg) for s in sr]
            m = detection_metrics(np.concatenate([s.ravel() for s in scores]),
                                  np.concatenate([t.ravel() for t in truths]),
                                  thresh=cfg.hazard_thresh)
            rows.append(dict(domain=domain, model=name, **m))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e3_hazard_detection.csv", index=False)
    print(df.round(3).to_string(index=False))


# ---------------------------------------------------------------- E4

def _cells(domain, name="srresnet_u"):
    """Flatten per-cell (score, unc, truth) for the conformal experiments."""
    from lunar_traversability.hazard.detect import HazardConfig, hazard_score, hazard_truth, pool_uncertainty
    cfg = HazardConfig()
    hr = np.load(CACHE / f"{domain}_hr.npy")
    sr = np.load(CACHE / f"{domain}_{name}_mean.npy")
    var = np.load(CACHE / f"{domain}_{name}_var.npy")
    s, u, y, tile_id = [], [], [], []
    for i in range(len(hr)):
        sc = hazard_score(np.clip(sr[i], 0, 1.5), cfg)
        s.append(sc.ravel())
        u.append(pool_uncertainty(var[i], cfg).ravel())
        y.append(hazard_truth(np.clip(hr[i], 0, 1.5), cfg).ravel())
        tile_id.append(np.full(sc.size, i))
    return (np.concatenate(s), np.concatenate(u),
            np.concatenate(y), np.concatenate(tile_id))


def run_conformal():
    from lunar_traversability.reliability.conformal import MondrianConformalHazard, empirical_coverage
    rng = np.random.default_rng(0)
    out = []

    s_syn, u_syn, y_syn, tid_syn = _cells("synthetic")
    tiles = np.unique(tid_syn)
    cal_tiles = rng.permutation(tiles)[: len(tiles) // 2]
    cal_m = np.isin(tid_syn, cal_tiles)
    cal = MondrianConformalHazard(alpha=ALPHA, n_bins=3).fit(
        s_syn[cal_m], u_syn[cal_m], y_syn[cal_m])

    cov_in = empirical_coverage(cal, s_syn[~cal_m], u_syn[~cal_m], y_syn[~cal_m])
    out.append(dict(setting="in_domain", **_flat(cov_in)))

    s_r, u_r, y_r, tid_r = _cells("real")
    cov_shift = empirical_coverage(cal, s_r, u_r, y_r)
    out.append(dict(setting="shifted_no_recal", **_flat(cov_shift)))

    if (CACHE / "midlat_srresnet_u_mean.npy").exists():
        s_m, u_m, y_m, _ = _cells("midlat")
        out.append(dict(setting="shifted_midlat_no_recal",
                        **_flat(empirical_coverage(cal, s_m, u_m, y_m))))

    # recalibrate on half the real tiles (by tile), test on the other half
    rtiles = np.unique(tid_r)
    rcal = rng.permutation(rtiles)[: len(rtiles) // 2]
    rm = np.isin(tid_r, rcal)
    cal_r = MondrianConformalHazard(alpha=ALPHA, n_bins=3).fit(s_r[rm], u_r[rm], y_r[rm])
    cov_recal = empirical_coverage(cal_r, s_r[~rm], u_r[~rm], y_r[~rm])
    out.append(dict(setting="shifted_recalibrated", **_flat(cov_recal)))

    df = pd.DataFrame(out)
    df.to_csv(RESULTS / "e4_conformal_coverage.csv", index=False)
    pd.DataFrame(cov_in["per_bin"]).assign(setting="in_domain").pipe(
        lambda a: pd.concat([a, pd.DataFrame(cov_shift["per_bin"]).assign(setting="shifted"),
                             pd.DataFrame(cov_recal["per_bin"]).assign(setting="recalibrated")])
    ).to_csv(RESULTS / "e4_conformal_per_bin.csv", index=False)
    print(df.round(3).to_string(index=False))


def _flat(cov):
    return dict(nominal=cov["nominal"], cov_hazard=cov["cov_hazard"],
                cov_safe=cov["cov_safe"], frac_uncertain=cov["frac_uncertain"])


# ---------------------------------------------------------------- E5 + E6

def run_nav(n_scenarios=60):
    """Plan on tri-state maps; naive vs risk-aware vs oracle, on BOTH domains.

    Also reports the label-conditional ground-truth hazard rates P(truth=1 | tri-state label) —
    the quantity that determines whether reliability-weighted detours can pay off at all.
    """
    for domain in ("synthetic", "real"):
        _run_nav_domain(domain, n_scenarios)


def _run_nav_domain(domain, n_scenarios):
    from lunar_traversability.hazard.detect import HazardConfig, hazard_score, hazard_truth, pool_uncertainty
    from lunar_traversability.navigation.risk import (
        RiskCostConfig, naive_cost, oracle_cost, path_metrics, plan, risk_aware_cost)
    from lunar_traversability.reliability.conformal import MondrianConformalHazard, SAFE, UNCERTAIN, HAZARD
    cfg = HazardConfig()
    rng = np.random.default_rng(0)

    s_r, u_r, y_r, tid_r = _cells(domain)
    rtiles = np.unique(tid_r)
    rcal = rng.permutation(rtiles)[: len(rtiles) // 2]
    rm = np.isin(tid_r, rcal)
    cal = MondrianConformalHazard(alpha=ALPHA, n_bins=3).fit(s_r[rm], u_r[rm], y_r[rm])

    # label informativeness on held-out cells: P(truth=1 | label)
    tri_flat = cal.classify(s_r[~rm], u_r[~rm])
    yt = y_r[~rm]
    lab_stats = {
        lname: dict(frac=float((tri_flat == lval).mean()),
                    p_truth=float(yt[tri_flat == lval].mean())
                    if (tri_flat == lval).any() else np.nan)
        for lname, lval in (("safe", SAFE), ("uncertain", UNCERTAIN), ("hazard", HAZARD))
    }
    pd.DataFrame(lab_stats).T.to_csv(RESULTS / f"e5_label_stats_{domain}.csv")
    print(f"[{domain}] label stats:", {k: {kk: round(vv, 3) for kk, vv in v.items()}
                                       for k, v in lab_stats.items()})

    hr = np.load(CACHE / f"{domain}_hr.npy")
    sr = np.load(CACHE / f"{domain}_srresnet_u_mean.npy")
    var = np.load(CACHE / f"{domain}_srresnet_u_var.npy")
    test_tiles = [int(t) for t in rtiles if t not in set(rcal)]

    kappas = (1.0, 5.0, 10.0, 25.0, 50.0, 100.0)  # E6 sweep; 25 is the headline E5 setting
    rows = []
    side = hr.shape[1] // cfg.cell
    for t in test_tiles:
        score = hazard_score(np.clip(sr[t], 0, 1.5), cfg)
        unc = pool_uncertainty(var[t], cfg)
        truth = hazard_truth(np.clip(hr[t], 0, 1.5), cfg)
        tri = cal.classify(score, unc)
        ocost = oracle_cost(truth)
        for _ in range(max(1, n_scenarios // len(test_tiles))):
            start = (int(rng.integers(side)), 0)
            goal = (int(rng.integers(side)), side - 1)
            if truth[start] or truth[goal]:
                continue
            o = plan(ocost, start, goal)
            if o is None:
                continue
            runs = [("naive", None, naive_cost(score)), ("oracle", None, ocost)]
            for k in kappas:
                kcfg = RiskCostConfig(uncertain_mult=k)
                runs.append(("risk_aware", k, risk_aware_cost(tri, kcfg)))
            for planner, kappa, cost in runs:
                p = plan(cost, start, goal)
                m = path_metrics(p, truth, oracle_path=o)
                m["hits_per_cell"] = (m["truth_hazard_hits"] / m["length"]
                                      if m["found"] and m["length"] else np.nan)
                rows.append(dict(tile=t, planner=planner, kappa=kappa, **m))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"e5e6_navigation_per_run_{domain}.csv", index=False)
    head = df[(df.planner != "risk_aware") | (df.kappa == 25.0)]
    g = head.groupby("planner").agg(
        n=("found", "size"), found=("found", "mean"), hit_free=("hit_free", "mean"),
        mean_hits=("truth_hazard_hits", "mean"), hits_per_cell=("hits_per_cell", "mean"),
        optimality=("optimality", "mean"))
    g.to_csv(RESULTS / f"e5e6_navigation_summary_{domain}.csv")
    sweep = df[df.planner == "risk_aware"].groupby("kappa").agg(
        found=("found", "mean"), hit_free=("hit_free", "mean"),
        mean_hits=("truth_hazard_hits", "mean"), hits_per_cell=("hits_per_cell", "mean"),
        optimality=("optimality", "mean"))
    sweep.to_csv(RESULTS / f"e6_kappa_sweep_{domain}.csv")
    print(f"[{domain}]")
    print(g.round(3).to_string())
    print(sweep.round(3).to_string())


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["predict", "fidelity", "scale", "hazard",
                                      "conformal", "nav", "all"])
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.stage in ("predict", "all"):
        predict_all()
    if args.stage in ("fidelity", "all"):
        run_fidelity()
    if args.stage in ("scale", "all"):
        run_scale_curve()
    if args.stage in ("hazard", "all"):
        run_hazard()
    if args.stage in ("conformal", "all"):
        run_conformal()
    if args.stage in ("nav", "all"):
        run_nav()
