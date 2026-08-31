"""TMC <-> OHRC overlap detection and pair construction.

Given footprint indices for the wide TMC strips and the narrow high-res OHRC strips, find the
(TMC, OHRC) pairs whose ground footprints overlap. These pairs are the foundation of the
super-resolution benchmark: OHRC provides high-resolution ground truth for the co-located TMC region.

Geometry uses shapely polygons in (lon, lat) degrees. Overlap *ratios* (fractions of a footprint's
area that are shared) are robust to the mild area distortion of using raw degrees for small regions;
absolute areas in degree^2 are only used for ranking. Limitations: not seam-aware across lon 0/360,
and degree-area distortion grows near the poles -- both flagged for later equal-area refinement.
"""
from __future__ import annotations

from dataclasses import dataclass

from shapely.geometry import Polygon

from lunar_traversability.data.index import Footprint


def to_polygon(fp: Footprint) -> Polygon:
    """Shapely polygon (lon, lat) for a footprint; ``buffer(0)`` repairs minor self-intersections."""
    poly = Polygon(fp.polygon_lonlat)
    return poly if poly.is_valid else poly.buffer(0)


@dataclass(frozen=True)
class PairOverlap:
    """One overlapping (TMC, OHRC) pair with overlap statistics."""

    tmc: str
    ohrc: str
    intersection_area: float          # degree^2 (ranking only)
    frac_ohrc_covered: float          # share of OHRC footprint inside the TMC footprint
    frac_tmc_covered: float           # share of TMC footprint inside the OHRC footprint
    iou: float


def overlap_polygons(
    tmc_poly: Polygon, ohrc_poly: Polygon, *, tmc_name: str, ohrc_name: str
) -> PairOverlap | None:
    """Overlap stats for two already-built polygons in a shared planar CRS, or ``None`` if disjoint.

    The coordinate system is left to the caller: pass lon/lat degrees (areas in degree^2) or a
    projected metre CRS (areas in m^2). The coverage *fractions* and IoU are dimensionless either way.
    Near the poles, degree geometry degenerates (a strip can span ~360 deg of longitude), so polar
    pairing should pass polygons in the shared polar-stereographic metre CRS -- see
    ``lunar_traversability.data.shapefiles.pair_in_projection``.
    """
    a, b = tmc_poly, ohrc_poly
    if not a.intersects(b):
        return None
    inter = a.intersection(b).area
    if inter <= 0.0:
        return None
    union = a.area + b.area - inter
    return PairOverlap(
        tmc=tmc_name,
        ohrc=ohrc_name,
        intersection_area=inter,
        frac_ohrc_covered=inter / b.area if b.area else 0.0,
        frac_tmc_covered=inter / a.area if a.area else 0.0,
        iou=inter / union if union else 0.0,
    )


def overlap(tmc: Footprint, ohrc: Footprint) -> PairOverlap | None:
    """Compute overlap stats for a TMC/OHRC footprint pair (lon/lat), or ``None`` if disjoint."""
    return overlap_polygons(
        to_polygon(tmc), to_polygon(ohrc), tmc_name=tmc.name, ohrc_name=ohrc.name
    )


def find_pairs(
    tmc_footprints: list[Footprint],
    ohrc_footprints: list[Footprint],
    *,
    min_ohrc_coverage: float = 0.10,
) -> list[PairOverlap]:
    """Find all overlapping TMC/OHRC pairs.

    Parameters
    ----------
    min_ohrc_coverage : keep a pair only if at least this fraction of the OHRC footprint lies
        within the TMC footprint (default 10%). OHRC is the high-res ground truth, so we rank by
        how much of it has a TMC counterpart.

    Returns pairs sorted by ``frac_ohrc_covered`` descending.
    """
    pairs: list[PairOverlap] = []
    for ohrc in ohrc_footprints:
        ob = to_polygon(ohrc)
        omin_lon, omin_lat, omax_lon, omax_lat = ob.bounds
        for tmc in tmc_footprints:
            # Cheap bounding-box reject before the exact intersection.
            tmin_lon, tmin_lat, tmax_lon, tmax_lat = to_polygon(tmc).bounds
            if (tmax_lon < omin_lon or tmin_lon > omax_lon
                    or tmax_lat < omin_lat or tmin_lat > omax_lat):
                continue
            ov = overlap(tmc, ohrc)
            if ov is not None and ov.frac_ohrc_covered >= min_ohrc_coverage:
                pairs.append(ov)
    pairs.sort(key=lambda p: p.frac_ohrc_covered, reverse=True)
    return pairs


def unique_tmc(pairs: list[PairOverlap]) -> set[str]:
    """Distinct TMC products referenced by a set of pairs (for download planning)."""
    return {p.tmc for p in pairs}
