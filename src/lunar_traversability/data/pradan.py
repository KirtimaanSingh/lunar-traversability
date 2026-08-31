"""Authenticated bulk download of Chandrayaan-2 products from ISRO PRADAN.

PRADAN downloads require a logged-in browser session. The portal hands you a per-session Python
script (containing a ``cookie_string`` + a list of product URLs). We reuse that mechanism but drive
it from *our* computed overlap list: extract the session cookie from any PRADAN-generated script,
build product URLs ourselves, and download with resume/retry.

Security: the session cookie is a live credential. It is read from a gitignored PRADAN script or the
``PRADAN_COOKIE`` env var, never hard-coded, never logged, and never committed (see .gitignore).

PRADAN terms forbid redistribution of the data; this only automates *your own* authorized download.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests

URL_PREFIX = "https://pradan.issdc.gov.in"
_COLLECTION = {"OHRC": ("ohr_collection", "ohrc"), "TMC": ("tmc_collection", "tmc2")}
_DATE_RE = re.compile(r"(\d{8})T\d{6,}")
_COOKIE_RE = re.compile(r'cookie_string\s*=\s*"([^"]*)"')


def extract_cookie_from_script(script_path: str | Path) -> str:
    """Pull the ``cookie_string`` out of a PRADAN-generated download script."""
    text = Path(script_path).read_text()
    m = _COOKIE_RE.search(text)
    if not m or not m.group(1).strip():
        raise ValueError(f"No cookie_string found in {script_path}")
    return m.group(1)


def load_cookie(*, script: str | Path | None = None) -> str:
    """Resolve the session cookie from a PRADAN script, else the PRADAN_COOKIE env var."""
    if script:
        return extract_cookie_from_script(script)
    env = os.environ.get("PRADAN_COOKIE", "").strip()
    if env:
        return env
    raise ValueError("Provide a PRADAN script (script=...) or set PRADAN_COOKIE.")


def product_download_path(product_name: str, instrument: str, *, level: str = "calibrated") -> str:
    """Build the PRADAN download path (with query suffix) for a product name.

    Example (OHRC, level=calibrated):
      /ch2/protected/downloadData/POST_OD/isda_archive/ch2_bundle/cho_bundle/nop/
      ohr_collection/data/calibrated/20260103/ch2_ohr_ncp_20260103T1005176450_d_img_d18.zip?ohrc
    """
    inst = instrument.upper()
    if inst not in _COLLECTION:
        raise ValueError(f"instrument must be OHRC or TMC, got {instrument!r}")
    collection, query = _COLLECTION[inst]
    m = _DATE_RE.search(product_name)
    if not m:
        raise ValueError(f"Cannot find YYYYMMDD date token in {product_name!r}")
    yyyymmdd = m.group(1)
    return (f"/ch2/protected/downloadData/POST_OD/isda_archive/ch2_bundle/cho_bundle/nop/"
            f"{collection}/data/{level}/{yyyymmdd}/{product_name}.zip?{query}")


@dataclass
class DownloadResult:
    product: str
    path: Path
    ok: bool
    message: str = ""


class PradanDownloader:
    """Resume-capable downloader for PRADAN products using a session cookie."""

    def __init__(self, cookie: str, out_dir: str | Path = "data/raw",
                 *, max_retries: int = 5, retry_wait_s: int = 30, chunk_mb: int = 8):
        self.headers = {"Cookie": cookie}
        self.out_dir = Path(out_dir)
        self.max_retries = max_retries
        self.retry_wait_s = retry_wait_s
        self.chunk = chunk_mb * 1024 * 1024
        self.session = requests.Session()

    def _download_one(self, path: str) -> DownloadResult:
        url = URL_PREFIX + path
        rel = path.split("?")[0].lstrip("/")
        product = Path(rel).name
        final = self.out_dir / rel
        partial = final.with_suffix(final.suffix + ".part")
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            return DownloadResult(product, final, True, "already present")

        for attempt in range(1, self.max_retries + 1):
            try:
                hdrs = dict(self.headers)
                resume = partial.stat().st_size if partial.exists() else 0
                if resume:
                    hdrs["Range"] = f"bytes={resume}-"
                with self.session.get(url, headers=hdrs, stream=True,
                                      timeout=(30, 600), allow_redirects=False) as r:
                    if r.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status_code}")
                    # Only a 206 actually honors our Range and streams the *remaining* bytes, so we
                    # may append. PRADAN often answers a Range request with 200 (the WHOLE file); in
                    # that case appending would duplicate data and corrupt the file -- overwrite from
                    # the start instead.
                    append = bool(resume) and r.status_code == 206
                    expected = r.headers.get("Content-Length")
                    with open(partial, "ab" if append else "wb") as f:
                        for chunk in r.iter_content(chunk_size=self.chunk):
                            if chunk:
                                f.write(chunk)
                # Guard against truncated streams that did not raise (e.g. silent short read).
                got = partial.stat().st_size
                if expected is not None and not append and got != int(expected):
                    raise RuntimeError(f"size mismatch: got {got}, expected {expected}")
                partial.rename(final)
                return DownloadResult(product, final, True, f"{got / 1e6:.1f} MB")
            except Exception as e:  # network/limit/session errors -> retry
                if attempt < self.max_retries:
                    time.sleep(self.retry_wait_s)
                else:
                    return DownloadResult(product, final, False, f"failed: {e}")
        return DownloadResult(product, final, False, "exhausted retries")

    def download_products(self, products: list[tuple[str, str]],
                          *, level: str = "calibrated") -> list[DownloadResult]:
        """Download ``[(product_name, instrument), ...]``; returns per-product results."""
        results = []
        for name, inst in products:
            path = product_download_path(name, inst, level=level)
            res = self._download_one(path)
            results.append(res)
            print(f"[{'ok ' if res.ok else 'ERR'}] {res.product}: {res.message}")
        return results
