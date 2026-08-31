# PRADAN / Chandrayaan-2 Data Formats — working notes

Distilled from the official **OHRC** and **TMC2 PDS4 Data Products User Guides** (SAC/ISRO, v2.0
Nov 2020), stored in `documentation_PRADAN/`. This is the reference for the data-access code.

## Product levels (Table 2 / Table 3)
| Instrument | Raw (L0) | Calibrated (L1) | Derived (L2) |
|---|---|---|---|
| **TMC-2** | yes | yes (radiometrically corrected, **seleno-tagged**) | **yes — incl. ortho & DEM** |
| **OHRC**  | yes | yes (radiometrically corrected, **seleno-tagged**) | **no** |

- **Calibrated = radiometrically corrected + selenographic coordinates** → this is what we use for
  georeferenced pairing/alignment (Raw lacks correction/geo-tagging).
- **TMC-2 Derived includes DEM/ortho** → ISRO *does* publish TMC-derived lunar DEMs. This is our
  ISRO-native DEM source for the DEM-fusion part of the pipeline (no need to rely only on SLDEM/LRO).
- **OHRC has no ISRO DEM** → consistent with 2026 arXiv work generating OHRC *stereo* DEMs themselves.

## Image file format (the .img reader spec)
- The image is **generic binary** (`.img`). To read it you MUST get **width, height, and data type
  from the PDS4 label** (`.xml`). The label is self-describing — no external spec strictly needed,
  though the per-instrument SIS PDFs give the full schema.
- Plan: parse the PDS4 XML label → `Array_2D_Image` axes (line/sample counts) + `Element_Array`
  data type + byte offset → then `np.fromfile`/`np.frombuffer` with the right dtype/endianness and
  reshape to (lines, samples). Our coordinate CSVs already captured `shape_x/shape_y/pix_res` from
  these labels (data type still to be read from the label).

## Product zip layout (per observation)
```
data/{raw|calibrated|derived}/YYYYMMDD/<product>.img + .xml      <- the image + PDS4 label
browse/.../YYYYMMDD/<product>_b_brw_*.png + .xml                 <- SUB-SAMPLED quick-look (NOT full res)
geometry/calibrated/YYYYMMDD/<product>...                        <- per-pixel selenographic geometry
miscellaneous/raw/YYYYMMDD/<product>.{lbr,oat,oath,spm}          <- orbit/attitude/sun params
```

## Naming convention
`ch2_<ins>_<sensor>_<YYYYMMDDTHHMMSSffffff>_<lvl>_img_<...>.{img,xml}`
- `<ins>`: `tmc` | `ohr`
- `<sensor>`: TMC = `nrf` (fore) / `nrn` (nadir) / `nra` (aft) — a stereo triplet per observation;
  OHRC = `ncp` / `ncn`.
- For 2-D super-resolution toward OHRC we use the **TMC nadir (`nrn`)** view (closest viewing geometry
  to OHRC). The fore/aft (`nrf`/`nra`) views are what enable TMC stereo DEMs.

## "Other Downloads" bundles (what the user found) — verdict
| Bundle | Size | Verdict |
|---|---|---|
| `OHRC_ShapeFiles.zip` / `TMC2_ShapeFiles.zip` | 130 KB / 4.3 MB | **GET** — full-archive footprint coverage → recompute ALL latest overlaps |
| `ch2_*_pds_dp_archive_sis.pdf` | ~3.3 MB ea | **GET** — authoritative format/label spec |
| `ohr.zip` / `tmc.zip` | ~4.7 / 4.9 MB | **GET** — small; inspect (likely collection index/sample) |
| `browse_{raw,calibrated}_YYYY.zip` | 1.1–6.7 GB | **SKIP** — sub-sampled quick-looks, useless as SR ground truth |
| `browse_derived.zip` | 4.5 GB | SKIP for now (derived previews) |
| `geometry_calibrated_*.zip` | 0.8–1.4 GB | DEFER — only if we need per-pixel geometry for sub-pixel alignment |

**Full-resolution images** for the overlapping pairs are fetched **per product (Calibrated)** via the
PRADAN MapBrowse/search interface — they are NOT in these year-wise bundles (far too large to bundle).
