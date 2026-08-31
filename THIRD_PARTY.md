# Third-Party Provenance

This project began as a cleanup/rebuild of a messy research folder that mixed original work with
code borrowed (under permissive licenses) from public repositories. This file documents provenance
so reviewers and reusers can see exactly what is original, reused, or rewritten. It also satisfies
Apache-2.0 attribution and academic-integrity expectations.

## Primary upstream source
**`isro-submission/ISRO-InterIIT`** — Apache License 2.0
<https://github.com/isro-submission/ISRO-InterIIT>

This was an Inter-IIT Tech Meet 11.0 submission to ISRO's Chandrayaan super-resolution problem.
The original Lunar-Traversability folder inherited its top-level files from this repo:
`README.md` (original), `LICENSE`, `coordinates_ohrc.csv`, `coordinates_tmc2.csv`,
`ohrc_tmc_preprocessing.ipynb`, `new_map.py`, `executable_1.ipynb`, `train_model/`, `demonstration/`.

Its `train_model/` ESRGAN code (RRDBNet, VGG28, warmup/interpolate generator) itself derived from the
Google Summer of Code TensorFlow **E2_ESRGAN** reference implementation (also Apache-2.0).

## What we do with it (reuse / rewrite / discard)
| Upstream item | Action in Lunar-Traversability | Reason |
|---|---|---|
| `coordinates_ohrc.csv`, `coordinates_tmc2.csv` | **Reuse** (metadata index) | Useful coordinate corner records; not raw imagery |
| `haversine` (preprocessing nb) | **Rewrite** into `src/lunar_traversability/geo/` | Small, clean, but extracted + typed + tested |
| ESRGAN `train_model/` (missing `lib/`, broken entrypoint) | **Discard / re-implement** in PyTorch | TF SavedModel not used; rebuild on PyTorch |
| `new_map.py` (atlas stitching) | **Discard** | Broken (undefined vars, typos); rewrite if needed |
| `Navigation_system*.py` (4 near-duplicates) | **Rewrite** one clean A\* into `src/lunar_traversability/navigation/` | De-duplicate; decouple hardcoded grid |
| Hazard-mapping notebook logic | **Rewrite** into `src/lunar_traversability/hazard/` | Salvage density-map logic; parameterize |
| `demonstration/model/` (TF SavedModel) | **Discard** | TF not in target env; PyTorch rebuild |
| Large output artifacts / `Lunar_Atlas.tif` | **Keep locally, gitignore** | Evidence only; never committed |

## Original (Lunar-Traversability) work
The conformal hazard-reliability kernel, the reliability-aware hazard map (measured-vs-hallucinated),
the risk-aware navigation cost, the evaluation/benchmark protocol, the PyTorch SR + uncertainty
training, and all module architecture under `src/lunar_traversability/` are original to this project.

## Note
The author of this rebuild is the sole worker on Lunar-Traversability and has no affiliation with the upstream
team; attribution here is for license compliance and academic integrity only.
