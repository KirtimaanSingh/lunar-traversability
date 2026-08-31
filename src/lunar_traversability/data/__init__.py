"""Data access: footprint index, TMC<->OHRC pairing, PDS4 labels, raster IO."""
from lunar_traversability.data.index import Footprint, infer_instrument, load_footprints
from lunar_traversability.data.pairing import (
    PairOverlap,
    find_pairs,
    overlap,
    overlap_polygons,
    to_polygon,
    unique_tmc,
)
from lunar_traversability.data.pds4 import (
    PDS4_DTYPE_MAP,
    ImageArraySpec,
    ProductLabel,
    parse_label,
)
from lunar_traversability.data.pradan import (
    PradanDownloader,
    load_cookie,
    product_download_path,
)
from lunar_traversability.data.raster import read_image, read_product

_LAZY_SHAPEFILE_API = ("load_shapefile_footprints", "pair_in_projection", "read_shapefile")


def __getattr__(name: str):
    # lunar_traversability.data.shapefiles pulls in pyproj, whose libproj needs the conda libstdc++; importing
    # it after torch (which loads the system libstdc++ first) fails. Lazy-loading keeps the
    # torch-facing paths (superres.*) pyproj-free while preserving the public API.
    if name in _LAZY_SHAPEFILE_API:
        from lunar_traversability.data import shapefiles

        return getattr(shapefiles, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "PradanDownloader",
    "load_cookie",
    "product_download_path",
    "Footprint",
    "load_footprints",
    "infer_instrument",
    "PairOverlap",
    "overlap",
    "overlap_polygons",
    "find_pairs",
    "to_polygon",
    "unique_tmc",
    "load_shapefile_footprints",
    "pair_in_projection",
    "read_shapefile",
    "parse_label",
    "ProductLabel",
    "ImageArraySpec",
    "PDS4_DTYPE_MAP",
    "read_image",
    "read_product",
]
