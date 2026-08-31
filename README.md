# Lunar-Traversability — Reliability-Aware Lunar Traversability from Cross-Resolution Orbital Data

Lunar-Traversability studies safe rover route planning on the Moon using **orbital imagery only** (no rover
live-view), built from ISRO Chandrayaan-2 data: wide low-resolution **TMC-2** (~5 m/px nominal,
~3.2 m/px measured at the south pole) and narrow high-resolution **OHRC** (~0.25 m/px).

The core scientific problem: enhancing TMC-2 toward OHRC detail is a large-factor (×12.8 native)
super-resolution (SR) task that **hallucinates** sub-resolution features. Using such an enhanced
image for a *safety-critical* hazard map can invent or erase hazards. Lunar-Traversability addresses this
directly:

> Super-resolve TMC-2 with calibrated **reconstruction uncertainty**, convert it into a hazard map
> that statistically separates **measured** hazards from **hallucinated** ones (a Mondrian
> split-conformal guarantee, stratified by SR uncertainty), and plan **risk-aware** A\* rover paths
> that distrust low-reliability regions — evaluated against real OHRC.

Every number and figure in the accompanying paper regenerates from the scripts below. The
manuscript source is not distributed in this repository.

## Pipeline (modular, PyTorch)

`data → super-resolution (+uncertainty) → conformal hazard-reliability → risk-aware A* navigation`

Package layout under [`src/lunar_traversability/`](src/lunar_traversability/):

| module | role |
|---|---|
| `data/` | PRADAN download, PDS4 labels, raster access, staging, TMC↔OHRC pairing, alignment, patch/tile datasets |
| `geo/` | selenographic geometry: polar-stereographic projection, per-pixel geometry grids, lunar haversine |
| `superres/` | SR models (SRResNet-U heteroscedastic ensemble, RRDB, RRDB-GAN), training, uncertainty inference |
| `reliability/` | Mondrian class-conditional split-conformal calibration → tri-state SAFE/UNCERTAIN/HAZARD |
| `hazard/` | deterministic shadow + rover-scale-roughness hazard operator (truth and detector) |
| `navigation/` | A\* on cost grids + naive/risk-aware/oracle cost construction |
| `metrics/` | PSNR/SSIM, fabricated/missed high-frequency energy, detection PR/F1/IoU |

## Environment

```bash
micromamba create -n hzrdmp -f environment.yml
export PYTHONPATH=$PWD/src
micromamba run -n hzrdmp python -m pytest tests/ -q     # test suite
```

GPU note: if importing `torch` together with `cv2`/`pyproj` crashes with a `CXXABI` error,
preload the environment's libstdc++ first:

```bash
export LD_PRELOAD=$HOME/micromamba/envs/hzrdmp/lib/libstdc++.so.6
```

## Getting the data (PRADAN)

Chandrayaan-2 data is free for non-profit scientific use from ISRO's PRADAN portal but is **not
redistributable**, so this repository ships **code and metadata indexes only — never imagery**.
You download the imagery yourself with your own PRADAN session:

1. Register/log in at PRADAN and open the OHRC browse page:
   <https://pradan.issdc.gov.in/ch2/protected/browse.xhtml?id=ohrc>
   (for TMC-2 use the same page with `?id=tmc2`).
2. Click **Download Script** and choose **python**. The portal generates a small script tied to
   your login session.
3. Open the downloaded script in a text editor and copy the value of its `cookie_string`
   variable — this is your live session credential.
4. Run the bulk downloader against the product plan shipped in this repo, passing either the
   whole portal script or the cookie:

   ```bash
   # from the portal-generated script (recommended; cookie is extracted automatically)
   micromamba run -n hzrdmp python scripts/pradan_download.py \
       --from-script ~/Downloads/ohrc_YYYYmmmDD...py \
       --pairs data/interim/polar_pairs.csv --out data/raw
   ```

   The downloader resumes safely, verifies sizes, and throttles politely. The full polar set
   (244 OHRC + 21 TMC products) is ≈132 GB.

**Session cookies expire** (~30 min idle): if downloads start failing with logins/401s, generate a
fresh Download Script and re-run — completed files are skipped. Treat the cookie like a password:
never commit it, never log it (the portal scripts and `ohrc_*.py`/`tmc_*.py` are gitignored).

Sensor/product documentation (data-product user guides for OHRC and TMC-2) is available from the
PRADAN portal's Documents section.

## Reproducing the paper

All intermediate *metadata* needed to rebuild the datasets deterministically is versioned in
`data/interim/` (CSV indexes: product IDs, pixel offsets, per-tile stats — no imagery). With the
raw zips in `data/raw/`:

```bash
export PYTHONPATH=$PWD/src
export LD_PRELOAD=$HOME/micromamba/envs/hzrdmp/lib/libstdc++.so.6
R="micromamba run -n hzrdmp python"

$R scripts/build_polar_pairs.py        # footprint pairing plan (metre-space polar CRS)
$R scripts/survey_illumination.py      # OHRC brightness survey + joint-illumination probe
$R scripts/build_tiles.py              # self-supervised OHRC tile store (train/val/test by strip)
$R scripts/build_eval_tiles.py         # real cross-sensor eval tiles (geometry co-located)
$R scripts/build_eval_tiles.py --midlat
$R scripts/train_sr.py                 # SR model queue (resumable; ~5 h on an 8 GB GPU)
$R scripts/run_experiments.py all      # E1–E6 → results/*.csv
$R scripts/make_figures.py             # regenerates all paper figures (PDF)
```

Known data caveats you should expect to reproduce (measured, and reported in the paper): PRADAN
ships some acquisitions twice under distinct product IDs (pixel-identical imagery, sub-second
timestamp differences) — all dataset splits here key on the acquisition timestamp to prevent
leakage; and per-pixel geometry labels of such duplicate variants can disagree by kilometres, which
bounds achievable TMC↔OHRC co-registration.

## Data & licensing

- Chandrayaan-2 TMC-2/OHRC data © ISRO, obtained via **PRADAN**, free for non-profit scientific
  use, **not redistributable**; this repo contains no imagery. See
  [`docs/data_policy.md`](docs/data_policy.md).
- Publications using this data must carry ISRO's acknowledgement: "This research is based to a
  significant extent on the results obtained from data of the Chandrayaan-II, second lunar mission
  of the Indian Space Research Organisation (ISRO), archived at the Indian Space Science Data
  Centre (ISSDC)." The word "Chandrayaan-II" must also appear in the abstract.
- Code is licensed under Apache-2.0 ([`LICENSE`](LICENSE)). Third-party code is credited in
  [`NOTICE`](NOTICE) and [`THIRD_PARTY.md`](THIRD_PARTY.md).
