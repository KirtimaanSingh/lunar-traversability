"""T1 staging: resolve a Chandrayaan-2 product name to usable on-disk paths.

The 265 downloaded products live as ``<product>.zip`` archives under ``data/raw/…`` (gitignored).
Each zip holds a large ``.img`` raster, its detached PDS4 ``.xml`` label, and a per-pixel
selenographic-geometry ``.csv`` (columns ``Longitude,Latitude,Pixel,Scan`` sampled every 100 px).

Extracting all 265 archives would cost ~+300 GB, so we extract **lazily, per product, with a cache**:
the small label + geometry CSV are cheap and always staged; the ~1.2 GB ``.img`` is staged only when
``need_image=True`` and can be purged afterwards. Member paths are discovered by suffix from the zip
namelist rather than reconstructed, so the code is robust to date-folder / ``d_img``↔``g_grd`` quirks.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_ROOT = Path("data/raw")
DEFAULT_CACHE_DIR = Path("data/interim/extracted")


@dataclass(frozen=True)
class ProductPaths:
    """Resolved on-disk paths for one staged product. ``img`` is ``None`` when not staged."""

    product: str
    zip_path: Path
    label_xml: Path
    geom_csv: Path
    img: Path | None

    def __post_init__(self) -> None:
        for p in (self.zip_path, self.label_xml, self.geom_csv):
            if not Path(p).exists():
                raise FileNotFoundError(p)


def find_zip(product: str, data_root: str | Path = DEFAULT_DATA_ROOT) -> Path:
    """Locate ``<product>.zip`` anywhere under ``data_root`` (product may carry the ``.zip``)."""
    product = product[:-4] if product.endswith(".zip") else product
    matches = sorted(Path(data_root).rglob(f"{product}.zip"))
    if not matches:
        raise FileNotFoundError(f"No zip for product {product!r} under {data_root}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous product {product!r}: {len(matches)} zips match")
    return matches[0]


def _member_by_suffix(names: list[str], product: str, suffix: str, *, group: str) -> str:
    """Pick the single archive member under ``group/`` ending in ``suffix``.

    ``group`` is a path fragment that must appear in the member ('data/' for the image and label,
    'geometry/' for the CSV). Each Chandrayaan-2 zip holds exactly one image, one detached label,
    and one geometry CSV, so a group+suffix match is unambiguous — no fragile name reconstruction
    (the geometry CSV renames ``d_img``→``g_grd``, which name-matching would trip over).
    """
    hits = [n for n in names if group in n and n.endswith(suffix)]
    if not hits:
        raise KeyError(f"{product}: no {group}*{suffix} member in archive")
    if len(hits) > 1:
        raise KeyError(f"{product}: {len(hits)} candidate {group}*{suffix} members: {hits}")
    return hits[0]


def stage_product(
    product: str,
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    need_image: bool = True,
) -> ProductPaths:
    """Stage ``product`` from its zip into ``cache_dir/<product>/`` and return resolved paths.

    Idempotent: members already present are not re-extracted. The label ``.xml`` and geometry
    ``.csv`` are always staged; the ``.img`` only when ``need_image`` is true.
    """
    product = product[:-4] if product.endswith(".zip") else product
    zip_path = find_zip(product, data_root)
    out_dir = Path(cache_dir) / product
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        xml_member = _member_by_suffix(names, product, ".xml", group="data/")
        csv_member = _member_by_suffix(names, product, ".csv", group="geometry/")
        img_member = _member_by_suffix(names, product, ".img", group="data/")

        label_xml = _extract_member(zf, xml_member, out_dir)
        geom_csv = _extract_member(zf, csv_member, out_dir)
        # The reader locates the .img via the label's file_name in the SAME dir as the .xml,
        # so the image must land next to the label under its real basename.
        img = _extract_member(zf, img_member, out_dir) if need_image else None

    return ProductPaths(product=product, zip_path=zip_path,
                        label_xml=label_xml, geom_csv=geom_csv, img=img)


def _extract_member(zf: zipfile.ZipFile, member: str, out_dir: Path) -> Path:
    """Extract one member to ``out_dir/<basename>`` (flattened), skipping if already present."""
    dest = out_dir / Path(member).name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with zf.open(member) as src, open(dest, "wb") as dst:
        while chunk := src.read(1 << 20):
            dst.write(chunk)
    return dest


def purge_image(paths: ProductPaths) -> None:
    """Delete the staged ``.img`` (the big file) but keep the small label + geometry CSV."""
    if paths.img is not None and Path(paths.img).exists():
        Path(paths.img).unlink()
