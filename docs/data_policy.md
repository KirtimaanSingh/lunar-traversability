# Data Policy & Access (ISRO PRADAN / Chandrayaan-2)

Lunar-Traversability uses Chandrayaan-2 **TMC-2** and **OHRC** data from ISRO's PRADAN portal
(<https://pradan.issdc.gov.in/ch2/>). **Read this before adding any data to the repo.**

## Terms (from PRADAN Chandrayaan-2 disclaimer & acknowledgement pages)
- ✅ Free for **non-profit scientific use**.
- ❌ ISRO **owns** the data and holds copyright ("All the data received from CH-2 remains the property
  of ISRO").
- ❌ **No redistribution**: "users do not have the right to copy, lease or loan the satellite data
  without the prior permission of ISRO/DOS." This covers raw data **and derivative products**.
- ❌ **No commercial use** (including sale/resale of data or derived products).
- 📌 **Mandatory acknowledgement** of ISRO/ISSDC, and the word **"Chandrayaan-II" must appear in the
  abstract** of any publication using the data.

## What this means for Lunar-Traversability
- This repository **never** contains raw or derived PRADAN imagery. `data/` is **gitignored**.
- We ship only: code, a **metadata/coordinate index** (corner lat/lon, shapes, pixel resolution),
  download/reproduce scripts, and derived **metrics/figures** that are not the imagery itself.
- Reviewers reproduce results by fetching imagery themselves from PRADAN using the provided index.
- If a hosted benchmark is ever desired, it requires **prior written permission from ISRO/DOS**.

## Required acknowledgement (to include in the paper)
Use the official Chandrayaan-II acknowledgement wording from the PRADAN acknowledgement page, and
ensure "Chandrayaan-II" appears in the abstract.

## Other (freely redistributable) datasets we may use for cross-checks
- **SLDEM2015** (LOLA+Kaguya, ~59 m/px) — CC BY-NC-ND.
- **Kaguya TC DTMs** (~35 m/px) — public domain (JAXA/USGS/NASA).
- **LRO NAC stereo DTMs** (1–5 m/px) — public domain.
These have their own licenses; track per-dataset attribution if used.
