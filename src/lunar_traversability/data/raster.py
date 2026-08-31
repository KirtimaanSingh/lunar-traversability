"""Read Chandrayaan-2 `.img` raster data described by a PDS4 label.

The `.img` is a headerless binary blob; the PDS4 label (see ``pds4.py``) supplies dtype, shape,
byte offset, and axis order. OHRC images are ~1.2 GB (101075 x 12000 uint8), so reading is
memory-mapped by default; pass ``mmap=False`` to load into RAM.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from lunar_traversability.data.pds4 import ImageArraySpec, ProductLabel, parse_label


def read_image(img_path: str | Path, spec: ImageArraySpec, *, mmap: bool = True) -> NDArray:
    """Read a `.img` into a 2-D array (rows=Line, cols=Sample) using its label spec."""
    img_path = Path(img_path)
    actual = img_path.stat().st_size - spec.offset
    if actual < spec.expected_bytes:
        raise ValueError(
            f"{img_path.name}: file has {actual} bytes after offset, "
            f"label expects {spec.expected_bytes} for shape {spec.shape} dtype {spec.dtype}")
    order = "C" if spec.last_index_fastest else "F"
    if mmap:
        return np.memmap(img_path, dtype=spec.dtype, mode="r",
                         offset=spec.offset, shape=spec.shape, order=order)
    count = spec.lines * spec.samples
    with img_path.open("rb") as f:
        f.seek(spec.offset)
        buf = np.frombuffer(f.read(count * np.dtype(spec.dtype).itemsize), dtype=spec.dtype)
    return buf.reshape(spec.shape, order=order)


def read_product(xml_path: str | Path, *, mmap: bool = True) -> tuple[NDArray, ProductLabel]:
    """Parse a detached label and read its co-located `.img` (same directory)."""
    xml_path = Path(xml_path)
    label = parse_label(xml_path)
    if label.image is None:
        raise ValueError(f"{xml_path.name}: label has no Array_2D_Image")
    img_path = xml_path.with_name(label.image.file_name) if label.image.file_name \
        else xml_path.with_suffix(".img")
    return read_image(img_path, label.image, mmap=mmap), label
