"""PDS4 detached-label parser for Chandrayaan-2 TMC/OHRC image products.

Format is per the official OHRC/TMC2 PDS4 Data Products & Archive SIS (SAC/ISRO). Each `.img` is
raw binary described by a detached `.xml` PDS4 label whose `Array_2D_Image` element gives the byte
offset, axis sizes (Line=rows, Sample=cols), element data type, and axis index order. Corner
coordinates live under `Geometry_Parameters` (System_Level and the more accurate Refined corners).

We parse namespace-agnostically (`{*}tag`) so the same code handles the pds/v1 default namespace
without hard-coding the information-model version.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from lunar_traversability.data.index import Footprint, infer_instrument

# PDS4 Element_Array data_type -> numpy dtype (endianness encoded). See SIS Table 23 + note:
# "UnsignedLSB2 is UInt16, SignedLSB2 is Int16, Unsigned Byte is 8 bit".
PDS4_DTYPE_MAP: dict[str, str] = {
    "UnsignedByte": "u1",
    "SignedByte": "i1",
    "UnsignedLSB2": "<u2", "UnsignedMSB2": ">u2",
    "SignedLSB2": "<i2", "SignedMSB2": ">i2",
    "UnsignedLSB4": "<u4", "UnsignedMSB4": ">u4",
    "SignedLSB4": "<i4", "SignedMSB4": ">i4",
    "IEEE754LSBSingle": "<f4", "IEEE754MSBSingle": ">f4",
    "IEEE754LSBDouble": "<f8", "IEEE754MSBDouble": ">f8",
}

_CORNERS = ("upper_left", "upper_right", "lower_right", "lower_left")  # polygon winding order


@dataclass(frozen=True)
class ImageArraySpec:
    """Everything needed to read the raw `.img` for a product."""

    file_name: str            # data file named by the label (e.g. ch2_ohr_..._d_img_g26.img)
    offset: int               # byte offset of array data within the file
    lines: int                # Axis_Array 'Line'  -> rows
    samples: int              # Axis_Array 'Sample' -> cols
    dtype: str                # numpy dtype string, e.g. 'u1', '<u2'
    last_index_fastest: bool  # True -> C order; False -> Fortran order

    @property
    def shape(self) -> tuple[int, int]:
        return (self.lines, self.samples)

    @property
    def expected_bytes(self) -> int:
        return self.lines * self.samples * np.dtype(self.dtype).itemsize


@dataclass(frozen=True)
class ProductLabel:
    """Parsed PDS4 label: identity, image spec, footprint, and key parameters."""

    lid: str
    instrument: str
    processing_level: str | None
    start_time: str | None
    stop_time: str | None
    image: ImageArraySpec | None
    footprint: Footprint | None
    pix_res_m: float | None


def _txt(elem, path: str) -> str | None:
    found = elem.find(path)
    return found.text.strip() if found is not None and found.text else None


def _corner_polygon(geom) -> NDArray[np.float64] | None:
    """Build (lon, lat) winding-order polygon from a coordinate block element."""
    pts = []
    for c in _CORNERS:
        lat = _txt(geom, f"{{*}}{c}_latitude")
        lon = _txt(geom, f"{{*}}{c}_longitude")
        if lat is None or lon is None:
            return None
        pts.append((float(lon), float(lat)))
    return np.asarray(pts, dtype=np.float64)


def _parse_image_array(root) -> ImageArraySpec | None:
    fa = root.find(".//{*}File_Area_Observational")
    arr = root.find(".//{*}Array_2D_Image")
    if fa is None or arr is None:
        return None
    file_name = _txt(fa, "{*}File/{*}file_name") or ""
    offset = int(_txt(arr, "{*}offset") or 0)
    order = (_txt(arr, "{*}axis_index_order") or "Last Index Fastest").lower()
    dtype_pds = _txt(arr, "{*}Element_Array/{*}data_type") or "UnsignedByte"
    if dtype_pds not in PDS4_DTYPE_MAP:
        raise ValueError(f"Unsupported PDS4 data_type: {dtype_pds!r}")

    axes: dict[str, int] = {}
    for ax in arr.findall("{*}Axis_Array"):
        name = _txt(ax, "{*}axis_name")
        n = _txt(ax, "{*}elements")
        if name and n:
            axes[name.lower()] = int(n)
    if "line" not in axes or "sample" not in axes:
        raise ValueError(f"Array_2D_Image missing Line/Sample axes; got {list(axes)}")

    return ImageArraySpec(
        file_name=file_name,
        offset=offset,
        lines=axes["line"],
        samples=axes["sample"],
        dtype=PDS4_DTYPE_MAP[dtype_pds],
        last_index_fastest="last index fastest" in order,
    )


def parse_label(xml_path: str | Path) -> ProductLabel:
    """Parse a Chandrayaan-2 PDS4 detached label into a :class:`ProductLabel`."""
    root = ET.parse(xml_path).getroot()

    lid = _txt(root, ".//{*}Identification_Area/{*}logical_identifier") or ""
    instrument = "OHRC" if ":ohr" in lid or "_ohr_" in lid else (
        "TMC" if ":tmc" in lid or "_tmc_" in lid else infer_instrument(Path(xml_path).name))
    level = _txt(root, ".//{*}Primary_Result_Summary/{*}processing_level")
    start = _txt(root, ".//{*}Time_Coordinates/{*}start_date_time")
    stop = _txt(root, ".//{*}Time_Coordinates/{*}stop_date_time")
    pix_res = _txt(root, ".//{*}Product_Parameters/{*}RESOLUTION")  # may be absent/placeholder

    image = _parse_image_array(root)

    # Prefer Refined corners; fall back to System_Level.
    geom_block = root.find(".//{*}Refined_Corner_Coordinates")
    if geom_block is None:
        geom_block = root.find(".//{*}System_Level_Coordinates")
    footprint = None
    if geom_block is not None:
        poly = _corner_polygon(geom_block)
        if poly is not None:
            footprint = Footprint(
                name=image.file_name if image else lid,
                instrument=instrument,
                polygon_lonlat=poly,
                shape_x=image.samples if image else None,
                shape_y=image.lines if image else None,
            )

    try:
        pix_res_m = float(pix_res) if pix_res not in (None, "--") else None
    except ValueError:
        pix_res_m = None

    return ProductLabel(
        lid=lid, instrument=instrument, processing_level=level,
        start_time=start, stop_time=stop, image=image,
        footprint=footprint, pix_res_m=pix_res_m,
    )
