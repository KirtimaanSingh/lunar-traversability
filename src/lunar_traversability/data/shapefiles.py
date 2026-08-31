"""Shapefile -> ``Footprint`` reader for the ISRO PRADAN OHRC / TMC footprint archives.

PRADAN ships the product footprints as ESRI shapefiles (``.shp`` + ``.dbf`` + ``.prj``), split by
region:

* mid-latitude sets (``ch2_ohr_cal``, ``ch2_tmc_cal``) are in **geographic lon/lat degrees**
  (``GCS_Moon_2000``);
* polar sets (``*_sp`` south, ``*_np`` north) are in **polar-stereographic metres** on the Moon
  sphere (R = 1 737 400 m). Their DBF ``UL_LAT``/``UL_LON`` columns are mislabelled -- they hold
  projected northing/easting in metres, not degrees. We therefore ignore the DBF corner columns and
  use the ``.shp`` geometry, reprojecting it with the CRS from the sibling ``.prj``.

Two entry points:

* :func:`load_shapefile_footprints` -- returns lon/lat :class:`~lunar_traversability.data.index.Footprint` records
  (reprojecting polar geometry to degrees). Good for display, indexing, and pairing the mid-latitude
  strips.
* :func:`pair_in_projection` -- pairs OHRC vs TMC **in their shared projected metre CRS**. This is the
  correct way to pair polar strips: near the pole a footprint can span ~360 deg of longitude, so
  lon/lat polygon overlap degenerates, whereas the stereographic metre CRS is seam-free with true
  areas in m^2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyproj
import shapefile  # pyshp
from shapely.geometry import Polygon

from lunar_traversability.data.index import Footprint, infer_instrument
from lunar_traversability.data.pairing import PairOverlap, overlap_polygons

# Default DBF column holding the product id and the exact archive filename.
_NAME_FIELD = "PRODUCT_ID"
_DOWNLOAD_FIELD = "DOWNLOAD"


def _dedup_ring(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Drop the trailing closing vertex a shapefile ring repeats (``last == first``)."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return pts


def _read_prj(shp_path: Path) -> pyproj.CRS | None:
    prj = shp_path.with_suffix(".prj")
    if not prj.exists():
        return None
    return pyproj.CRS.from_wkt(prj.read_text())


def read_shapefile(
    shp_path: str | Path,
    *,
    name_field: str = _NAME_FIELD,
    download_field: str = _DOWNLOAD_FIELD,
) -> tuple[list[tuple[str, str | None, list[tuple[float, float]]]], pyproj.CRS | None]:
    """Low-level read: ``([(name, download, native_ring), ...], crs)`` in the shapefile's own CRS.

    ``native_ring`` is the first polygon ring in the file's native coordinates (lon/lat degrees for
    the mid-latitude sets, projected metres for the polar sets), with the closing vertex removed.
    """
    path = Path(shp_path).with_suffix(".shp")
    reader = shapefile.Reader(str(path))
    field_names = [f[0] for f in reader.fields[1:]]
    if name_field not in field_names:
        raise ValueError(f"{path}: shapefile has no '{name_field}' field (has {field_names})")

    rows: list[tuple[str, str | None, list[tuple[float, float]]]] = []
    for sr in reader.iterShapeRecords():
        rec = dict(zip(field_names, sr.record))
        name = str(rec[name_field])
        download = str(rec[download_field]).strip() if rec.get(download_field) else None
        rows.append((name, download, _dedup_ring(sr.shape.points)))
    return rows, _read_prj(path)


def load_shapefile_footprints(
    shp_path: str | Path,
    *,
    name_field: str = _NAME_FIELD,
    download_field: str = _DOWNLOAD_FIELD,
) -> list[Footprint]:
    """Load a footprint shapefile as lon/lat :class:`Footprint` records.

    Polar (projected-metre) shapefiles are reprojected to their geographic lon/lat CRS. Longitudes
    follow pyproj output (roughly ``[-180, 180)``); latitudes are ``[-90, 90]``.
    """
    rows, crs = read_shapefile(
        shp_path, name_field=name_field, download_field=download_field
    )
    transform = None
    if crs is not None and crs.is_projected:
        transform = pyproj.Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True).transform

    footprints: list[Footprint] = []
    for name, download, ring in rows:
        pts = ring
        if transform is not None:
            pts = [transform(x, y) for x, y in ring]
        footprints.append(
            Footprint(
                name=name,
                instrument=infer_instrument(name),
                polygon_lonlat=np.asarray(pts, dtype=np.float64),
                download=download,
            )
        )
    return footprints


def pair_in_projection(
    ohrc_shp: str | Path,
    tmc_shp: str | Path,
    *,
    min_ohrc_coverage: float = 0.10,
    name_field: str = _NAME_FIELD,
    download_field: str = _DOWNLOAD_FIELD,
) -> list[PairOverlap]:
    """Pair OHRC vs TMC footprint shapefiles in their shared projected CRS (seam-free, true areas).

    Both shapefiles must be in the **same** projected CRS (e.g. the two ``*_sp`` south-polar sets, or
    the two ``*_np`` north-polar sets). Intersection areas are in the CRS units (m^2 for the polar
    stereographic sets); coverage fractions and IoU are dimensionless. Returns pairs with at least
    ``min_ohrc_coverage`` of the OHRC footprint inside a TMC footprint, sorted by that fraction
    descending.
    """
    o_rows, o_crs = read_shapefile(ohrc_shp, name_field=name_field, download_field=download_field)
    t_rows, t_crs = read_shapefile(tmc_shp, name_field=name_field, download_field=download_field)
    if o_crs is None or t_crs is None:
        raise ValueError("both shapefiles must carry a .prj CRS for projected pairing")
    if not (o_crs.is_projected and t_crs.is_projected):
        raise ValueError(
            "pair_in_projection expects projected (metre) CRSs; for lon/lat sets build Footprints "
            "with load_shapefile_footprints and use lunar_traversability.data.pairing.find_pairs"
        )
    if not o_crs.equals(t_crs):
        raise ValueError(f"CRS mismatch: OHRC {o_crs.name!r} vs TMC {t_crs.name!r}")

    def _poly(ring: list[tuple[float, float]]) -> Polygon:
        p = Polygon(ring)
        return p if p.is_valid else p.buffer(0)

    tmc_bounds = [
        (name, p, p.bounds)
        for name, _dl, ring in t_rows
        if len(ring) >= 3
        for p in (_poly(ring),)
    ]

    pairs: list[PairOverlap] = []
    for oname, _dl, oring in o_rows:
        if len(oring) < 3:
            continue
        opoly = _poly(oring)
        omin_x, omin_y, omax_x, omax_y = opoly.bounds
        for tname, tpoly, (tmin_x, tmin_y, tmax_x, tmax_y) in tmc_bounds:
            if (tmax_x < omin_x or tmin_x > omax_x
                    or tmax_y < omin_y or tmin_y > omax_y):
                continue
            ov = overlap_polygons(tpoly, opoly, tmc_name=tname, ohrc_name=oname)
            if ov is not None and ov.frac_ohrc_covered >= min_ohrc_coverage:
                pairs.append(ov)
    pairs.sort(key=lambda p: p.frac_ohrc_covered, reverse=True)
    return pairs
