# Lunar-Traversability — Research & Implementation Plan

> Working title of the contribution: **Reliability-Aware Lunar Traversability from
> Cross-Resolution Orbital Data.** (Project/repo name "Lunar-Traversability" is retained for continuity and
> can be rebranded later; it is not load-bearing.)

## 1. Context & motivation
ISRO's Chandrayaan-2 carries TMC-2 (wide coverage, ~5 m/px) and OHRC (narrow, ~0.25 m/px). OHRC
covers <5% of the Moon; TMC covers ~90%. The original project tried to super-resolve TMC toward
OHRC detail (a ~20x factor) and then build a hazard map + A* route from the *enhanced* image.

That premise is scientifically fragile: 20x single-image SR **hallucinates** sub-resolution
features (boulders, small craters). Feeding a hallucinated image into a *safety-critical* rover
hazard map can invent or erase hazards. Prior submissions were rejected for exactly this kind of
"apply known models" thinness (ICICKE: lacks novelty; ICDCCS: lacks quantitative rigor).

## 2. The gap we exploit (validated against literature)
Every individual component is already published (uncertainty-aware satellite SR, image-guided/lunar
DEM SR, SR-uncertainty→segmentation in medical imaging, risk-aware planetary planning, GeoSR-Bench's
"SR metrics ≠ downstream task quality"). The **unoccupied** combination is:

1. Treating **SR reconstruction uncertainty as a navigation risk** — existing planetary planners model
   traversability/slip and assume the map is real; none separate *measured* hazards from *hallucinated*
   ones introduced by enhancement.
2. **Orbital-imagery-only global pre-planning** (vs the onboard/local-sensor risk-planning literature).
3. A **lunar TMC→OHRC-validated benchmark** for the above (does not exist publicly).

## 3. Thesis & contributions
**Thesis:** When you must navigate on super-resolved orbital imagery (the only option over ~95% of the
Moon), the planner must distinguish measured hazards from SR hallucinations, and SR reconstruction
uncertainty — *statistically calibrated against real OHRC* — is the signal that lets it do so safely.

**Contributions:**
- **C1 (novel kernel):** A **conformal hazard-reliability** layer that converts SR + uncertainty into
  hazard labels with a *distribution-free statistical guarantee* (calibrated on TMC↔OHRC overlap),
  yielding three classes: confirmed-hazard / possible-hallucination / safe. Honest treatment of the
  TMC→OHRC distribution shift (where the guarantee holds vs. breaks) is part of the contribution, not
  a flaw to hide.
- **C2 (system):** A full, reproducible, orbital-only pipeline: SR (with uncertainty) → reliability-aware
  hazard map → **risk-aware A\*** whose cost distrusts low-reliability (likely-hallucinated) regions.
- **C3 (benchmark + finding):** A PRADAN-compliant, reproducible TMC↔OHRC evaluation protocol (code +
  metadata/coordinate index, NOT redistributed imagery) and the honest finding of whether/when SR helps
  vs. harms lunar hazard detection, measured against OHRC ground truth.

## 4. The novel kernel (C1) in detail
- Base SR models emit a predictive distribution (MC-dropout / deep-ensemble / or a heteroscedastic head)
  → per-pixel reconstruction uncertainty. (This part reuses established uncertainty-aware SR; it is not
  the claim.)
- A hazard detector runs on the SR output → candidate hazard cells with a score.
- **Conformal calibration:** using TMC↔OHRC overlap regions where OHRC gives ground-truth hazards, we
  calibrate a nonconformity score (combining hazard score + SR uncertainty) to produce prediction sets
  with guaranteed coverage at level 1−α. Output per cell: confirmed-hazard / possible-hallucination /
  safe, with valid error rates under exchangeability.
- **Honest distribution-shift analysis:** quantify coverage degradation as we move from in-overlap
  (exchangeable) to out-of-overlap (shifted) terrain; explore shift-robust conformal variants
  (e.g., weighted/Mondrian conformal) as the scientific core.

## 5. Pipeline architecture (maps to `src/lunar_traversability/`)
- `data/`     — PRADAN access, PDS4/XML metadata parse, .img→.npz, TMC↔OHRC pairing & affine alignment.
- `geo/`      — haversine (lunar radius), coordinate↔pixel, corner interpolation, affine utils.
- `superres/` — BiCubic, SRGAN, ESRGAN, SwinIR, + one diffusion SR; uncertainty heads/wrappers; training.
- `reliability/` — **conformal hazard-reliability kernel (C1)**.
- `hazard/`   — hazard mapping; measured-vs-hallucinated map; (optional) DEM slope/roughness fusion.
- `navigation/` — risk-aware A\* (reliability-weighted cost), heuristics, path metrics.
- `metrics/`  — PSNR, SSIM, LPIPS, hallucination metrics, hazard precision/recall/IoU, path optimality.
- `viz/`      — figures for the paper.

## 6. Data strategy (PRADAN-compliant)
- PRADAN Chandrayaan-2 data: free for non-profit scientific use, **NOT redistributable** without ISRO
  permission; mandatory acknowledgement + "Chandrayaan-II" in abstract. See `docs/data_policy.md`.
- We release **code + a metadata/coordinate index + download/reproduce scripts**, never the raw imagery.
- Raw imagery is re-fetched from PRADAN into `data/raw/` (gitignored). Coordinate CSVs (23 OHRC / 1082
  TMC corner records) seed pairing. More OHRC exists now (203+ products through Nov 2025) → expand pairs.
- Ground truth for hazards: derive from OHRC imagery (and, where available, OHRC-stereo / LRO NAC DTM,
  Kaguya TC, SLDEM2015) for slope/roughness cross-checks.

## 7. Experiments & evaluation
- E1: SR fidelity vs OHRC (PSNR/SSIM/LPIPS) per model, per magnification (2x/4x/…/20x) — show degradation.
- E2: Hallucination quantification — true vs fabricated detail against OHRC ground truth.
- E3: Hazard detection precision/recall/IoU: raw TMC vs SR-TMC vs real OHRC.
- E4: Conformal reliability — empirical coverage in-overlap vs under shift; calibration curves.
- E5: Risk-aware navigation — path safety (real-hazard hits), optimality ratio, success rate, vs naive A*.
- E6 (ablation): does reliability-weighting reduce unsafe paths vs trusting the raw SR hazard map?

## 8. Compute
- Local: RTX 4060 Laptop (8 GB) — dev, inference, light fine-tuning at small patch sizes.
- Paid cloud (reasonable cost): heavier SR/diffusion training. Keep configs cloud-portable.

## 9. Milestones (no hard deadline; quality first; arXiv preprint is the guaranteed deliverable)
1. Repo scaffold, env, attribution, data-policy. ← in progress
2. Data layer: re-acquire pairs from PRADAN; build aligned TMC↔OHRC patch set + index.
3. SR baselines + uncertainty (PyTorch); E1/E2.
4. Hazard mapping + OHRC ground-truth labels; E3.
5. Conformal hazard-reliability kernel; E4 (the novelty).
6. Risk-aware navigation; E5/E6.
7. Paper (LaTeX, IEEE/Springer format) + figures; arXiv preprint; venue submission (e.g., CVIP round).

## 10. Key risks & mitigations
- OHRC hazard ground-truth must be built (annotation/DEM-derived) — biggest dependency; start early.
- Distribution shift may weaken conformal guarantees — turned into the scientific story (shift-robust conformal).
- Small number of real pairs — patch-level sampling, augmentation, and careful held-out splits.
- 8 GB VRAM — small patches locally, heavy training on cloud.
- Provenance/licensing — Apache-2.0 attribution retained (NOTICE/THIRD_PARTY); no PRADAN redistribution.
