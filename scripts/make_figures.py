#!/usr/bin/env python
"""Generate the paper's figures (PDF, IEEE column sizes) from results/ + results/cache/.

Figures:
  f1_qualitative.pdf   (2-col) real TMC LR | bicubic | SR mean | real OHRC HR | SR sigma
  f2_scale_curve.pdf   (1-col) bicubic PSNR & SSIM vs magnification (two stacked panels, one axis each)
  f3_coverage.pdf      (1-col) E4 conformal coverage + abstention per setting
  f4_tristate_paths.pdf(2-col) real tile: OHRC truth | tri-state map | planned paths
  f5_hallucination.pdf (1-col) E2 fabricated vs missed energy (log dot plot)

Colors: validated reference categorical slots (blue #2a78d6, green #008300, magenta #e87ba4,
yellow #eda100), fixed order; tri-state uses status-like colors with a text legend (never
color-alone). Grids recessive; marks thin; direct labels preferred over legends where clear.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RESULTS, CACHE = ROOT / "results", ROOT / "results/cache"
FIGS = ROOT / "New_paper/paper/figs"
FIGS.mkdir(parents=True, exist_ok=True)

BLUE, GREEN, MAGENTA, YELLOW = "#2a78d6", "#008300", "#e87ba4", "#eda100"
GRID = dict(color="#e5e5e5", lw=0.6)
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.linewidth": 0.6,
    "figure.dpi": 200, "savefig.bbox": "tight",
})
COL1, COL2 = 3.45, 7.1  # IEEE column widths (inches)


def _grid(ax, axis="y"):
    ax.grid(True, axis=axis, **GRID)
    ax.set_axisbelow(True)


def f1_qualitative():
    idx = pd.read_csv(CACHE / "real_index.csv")
    hr = np.load(CACHE / "real_hr.npy", mmap_mode="r")
    lr = np.load(CACHE / "real_lr.npy", mmap_mode="r")
    sr = np.load(CACHE / "real_srresnet_u_mean.npy", mmap_mode="r")
    var = np.load(CACHE / "real_srresnet_u_var.npy", mmap_mode="r")
    bic = np.load(CACHE / "real_bicubic_mean.npy", mmap_mode="r")
    # textured but not shadow-dominated tile: high std, moderate mean, <10% deep-shadow pixels,
    # AND a TMC input with real contrast (top-third lr_std) so the LR panel shows terrain,
    # not amplified sensor noise
    band = idx[(idx.hr_mean > 0.25) & (idx.hr_mean < 0.55)
               & (idx.lr_std >= idx.lr_std.quantile(0.67))]
    i = int(band.index[0])
    for j in band.sort_values("hr_std", ascending=False).index[:40]:
        if float((np.asarray(hr[int(j)]) < 0.05).mean()) < 0.10:
            i = int(j)
            break
    h = np.asarray(hr[i])
    vmin, vmax = np.percentile(h, [1, 99])  # shared display range for all image panels
    fig, ax = plt.subplots(1, 5, figsize=(COL2, 1.75))
    panels = [
        (np.asarray(lr[i]), "TMC-2 input (real, ×12)", "gray"),
        (np.asarray(bic[i]), "bicubic", "gray"),
        (np.asarray(sr[i]), "SR mean (ensemble)", "gray"),
        (h, "OHRC (real, 0.25 m/px)", "gray"),
        (np.sqrt(np.asarray(var[i])), "SR uncertainty $\\sigma$", "magma"),
    ]
    for a, (img, title, cmap) in zip(ax, panels):
        if cmap == "magma":
            a.imshow(img, cmap=cmap)
        else:
            a.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        a.set_title(title, fontsize=7)
        a.axis("off")
    fig.savefig(FIGS / "f1_qualitative.pdf")
    plt.close(fig)


def f2_scale_curve():
    df = pd.read_csv(RESULTS / "e1_scale_curve.csv")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL1, 2.25), sharex=True)
    a1.plot(df["scale"], df["psnr"], color=BLUE, lw=1.4, marker="o", ms=3)
    a1.set_ylabel("PSNR (dB)")
    _grid(a1)
    a2.plot(df["scale"], df["ssim"], color=BLUE, lw=1.4, marker="o", ms=3)
    a2.set_ylabel("SSIM")
    a2.set_xlabel("magnification factor")
    a2.set_xticks(df["scale"])
    _grid(a2)
    for a in (a1, a2):
        a.axvline(12, color="#999999", lw=0.7, ls=":")
    a1.annotate("native TMC→OHRC", xy=(11.7, float(df.psnr.max()) - 1.0), fontsize=6.5,
                ha="right", va="top", color="#52514e")
    fig.savefig(FIGS / "f2_scale_curve.pdf")
    plt.close(fig)


def f3_coverage():
    df = pd.read_csv(RESULTS / "e4_conformal_coverage.csv").set_index("setting")
    order = ["in_domain", "shifted_no_recal", "shifted_midlat_no_recal", "shifted_recalibrated"]
    labels = ["in-domain\n(synthetic)", "shifted\n(polar real)", "shifted\n(mid-lat)",
              "recalibrated\n(polar real)"]
    df = df.loc[[o for o in order if o in df.index]]
    x = np.arange(len(df))
    w = 0.27
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL1, 2.6), sharex=True,
                                 height_ratios=[2, 1])
    a1.bar(x - w / 2, df.cov_hazard, w, color=BLUE, label="hazard-class coverage")
    a1.bar(x + w / 2, df.cov_safe, w, color=GREEN, label="safe-class coverage")
    a1.axhline(0.9, color="#0b0b0b", lw=0.8, ls="--")
    # keep both the nominal-level label and the legend clear of the bars: label above the
    # bar field with a thin connector to the dashed line, legend outside the axes on top
    a1.annotate("nominal 1−α = 0.9", xy=(len(df) - 0.72, 0.905), xytext=(len(df) - 0.62, 1.09),
                fontsize=6.5, ha="right", va="bottom",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#666666"))
    a1.set_ylim(0, 1.24)
    a1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a1.set_ylabel("empirical coverage")
    a1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2,
              borderaxespad=0, handlelength=1.2, columnspacing=0.9)
    _grid(a1)
    a2.bar(x, df.frac_uncertain, 0.4, color=YELLOW)
    a2.set_ylim(0, 1.0)
    a2.set_ylabel("abstention")
    a2.set_xticks(x, [labels[order.index(i)] for i in df.index], fontsize=6.5)
    _grid(a2)
    fig.savefig(FIGS / "f3_coverage.pdf")
    plt.close(fig)


def f4_tristate_paths():
    from lunar_traversability.hazard.detect import HazardConfig, hazard_score, hazard_truth, pool_uncertainty
    from lunar_traversability.navigation.risk import naive_cost, oracle_cost, plan, risk_aware_cost
    from lunar_traversability.reliability.conformal import MondrianConformalHazard
    from matplotlib.colors import ListedColormap
    cfg = HazardConfig()
    rng = np.random.default_rng(0)
    per = pd.read_csv(RESULTS / "e5e6_navigation_per_run_real.csv")
    # a scenario where naive hit hazards but risk-aware avoided them, if any; else first found
    hr = np.load(CACHE / "real_hr.npy")
    sr = np.load(CACHE / "real_srresnet_u_mean.npy")
    var = np.load(CACHE / "real_srresnet_u_var.npy")

    # rebuild calibrator exactly as run_nav did
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_experiments import _cells, ALPHA
    s_r, u_r, y_r, tid_r = _cells("real")
    rtiles = np.unique(tid_r)
    rcal = rng.permutation(rtiles)[: len(rtiles) // 2]
    rm = np.isin(tid_r, rcal)
    cal = MondrianConformalHazard(alpha=ALPHA, n_bins=3).fit(s_r[rm], u_r[rm], y_r[rm])

    cand = per[(per.planner == "naive") & (per.truth_hazard_hits > 3)]
    t = int(cand.tile.iloc[0]) if len(cand) else int(per.tile.iloc[0])
    score = hazard_score(np.clip(sr[t], 0, 1.5), cfg)
    unc = pool_uncertainty(var[t], cfg)
    truth = hazard_truth(np.clip(hr[t], 0, 1.5), cfg)
    tri = cal.classify(score, unc)
    side = tri.shape[0]
    costs = (("naive", naive_cost(score)), ("risk-aware", risk_aware_cost(tri)),
             ("oracle", oracle_cost(truth)))
    paths = {}
    srng = np.random.default_rng(7)
    for _ in range(40):  # find a scenario where all three planners (incl. oracle) succeed
        start = (int(srng.integers(side)), 0)
        goal = (int(srng.integers(side)), side - 1)
        if truth[start] or truth[goal]:
            continue
        trial = {name: plan(cost, start, goal) for name, cost in costs}
        if all(p is not None for p in trial.values()):
            paths = trial
            break
    if not paths:
        paths = {name: plan(cost, (side // 3, 0), (side // 2, side - 1))
                 for name, cost in costs}

    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.05))
    ax[0].imshow(np.clip(hr[t], 0, 1.2), cmap="gray")
    ax[0].set_title("real OHRC + derived hazards", fontsize=7)
    yy, xx = np.where(truth)
    ax[0].scatter(xx * cfg.cell + cfg.cell / 2, yy * cfg.cell + cfg.cell / 2,
                  s=0.9, c=MAGENTA, alpha=0.7, lw=0)
    tri_cmap = ListedColormap(["#f2f1ee", "#f3c96b", "#8c2d2d"])
    ax[1].imshow(tri, cmap=tri_cmap, vmin=0, vmax=2)
    ax[1].set_title("conformal tri-state (safe/uncert./hazard)", fontsize=7)
    ax[2].imshow(np.clip(hr[t], 0, 1.2), cmap="gray")
    ax[2].set_title("planned paths vs truth hazards", fontsize=7)
    ax[2].scatter(xx * cfg.cell + cfg.cell / 2, yy * cfg.cell + cfg.cell / 2,
                  s=0.9, c=MAGENTA, alpha=0.5, lw=0)
    styles = {"oracle": (GREEN, "--", 1.9), "naive": (BLUE, "-", 1.5),
              "risk-aware": (YELLOW, "-", 1.5)}
    for name in ("oracle", "naive", "risk-aware"):  # oracle first, dashed, so overlaps stay legible
        p = paths.get(name)
        if p:
            c, ls, lw = styles[name]
            pr = np.array(p) * cfg.cell + cfg.cell / 2
            ax[2].plot(pr[:, 1], pr[:, 0], color=c, ls=ls, lw=lw, label=name)
    # legend below the panel so it never occludes image content
    ax[2].legend(loc="upper left", bbox_to_anchor=(-0.02, 0.0), ncol=3, fontsize=6.5,
                 frameon=False, handlelength=1.4, columnspacing=1.0, borderaxespad=0)
    for a in ax:
        a.axis("off")
    fig.savefig(FIGS / "f4_tristate_paths.pdf")
    plt.close(fig)


def f5_hallucination():
    df = pd.read_csv(RESULTS / "e1e2_fidelity_summary.csv")
    df = df[df.model.isin(["bicubic", "srresnet_u", "rrdb", "rrdb_gan"])] \
        if "model" in df.columns else df
    piv_f = df.pivot_table(index="domain", columns="model", values="fabricated_mean")
    piv_m = df.pivot_table(index="domain", columns="model", values="missed_mean")
    doms = ["synthetic", "real", "midlat"]
    models = [m for m in ("bicubic", "srresnet_u", "rrdb", "rrdb_gan") if m in piv_f.columns]
    colors = {"bicubic": "#52514e", "srresnet_u": BLUE, "rrdb": GREEN, "rrdb_gan": MAGENTA}
    names = {"bicubic": "bicubic", "srresnet_u": "SRResNet-U", "rrdb": "RRDB", "rrdb_gan": "RRDB-GAN"}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL1, 2.45), sharex=True)
    y = np.arange(len(doms))
    for k, m in enumerate(models):
        off = (k - (len(models) - 1) / 2) * 0.18
        a1.scatter(piv_f.loc[doms, m], y + off, color=colors[m], s=14, label=names[m])
        a2.scatter(piv_m.loc[doms, m], y + off, color=colors[m], s=14)
    for a, lab in ((a1, "fabricated"), (a2, "missed")):
        a.set_xscale("log")
        a.set_yticks(y, ["synthetic", "real (polar)", "real (mid-lat)"])
        a.invert_yaxis()
        _grid(a, axis="x")
        # panel tag inside the axes (sharex hides the top panel's tick labels, so a shared
        # x-label + in-panel tags is the unambiguous labelling)
        a.text(0.99, 0.04, lab, transform=a.transAxes, ha="right", va="bottom",
               fontsize=7, color="#52514e", style="italic")
    a2.set_xlabel("high-frequency energy ratio (vs OHRC truth)")
    fig.legend(*a1.get_legend_handles_labels(), frameon=False, fontsize=6.5, ncol=4,
               loc="lower left", bbox_to_anchor=(0.13, 0.965), handletextpad=0.3,
               columnspacing=0.8)
    fig.savefig(FIGS / "f5_hallucination.pdf")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (f1_qualitative, f2_scale_curve, f3_coverage, f4_tristate_paths, f5_hallucination):
        try:
            fn()
            print(f"[fig] {fn.__name__} ok")
        except Exception as e:
            print(f"[fig] {fn.__name__} FAILED: {e}")
