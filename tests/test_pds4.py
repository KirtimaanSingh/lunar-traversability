"""Tests for the PDS4 label parser + .img reader.

Uses a synthetic label transcribed from the OHRC SIS Appendix D sample (small dimensions) and a
matching synthetic binary, so we validate parsing + reshape + dtype mapping without a real product.
"""
import numpy as np
import pytest

from lunar_traversability.data import PDS4_DTYPE_MAP, parse_label, read_image, read_product

# Minimal but faithful PDS4 Product_Observational label (4x3 UnsignedByte image).
LABEL_TEMPLATE = """<?xml version="1.0"?>
<Product_Observational xmlns="http://pds.nasa.gov/pds4/pds/v1">
  <Identification_Area>
    <logical_identifier>urn:isro:isda:ch2_cho:ohr_calibrated:ch2_ohr_ncp_20200302t0105126060_d_img_g26</logical_identifier>
  </Identification_Area>
  <Observation_Area>
    <Time_Coordinates>
      <start_date_time>2020-03-02T01:05:12.6060Z</start_date_time>
      <stop_date_time>2020-03-02T01:05:28.9896Z</stop_date_time>
    </Time_Coordinates>
    <Primary_Result_Summary>
      <processing_level>Calibrated</processing_level>
    </Primary_Result_Summary>
    <Mission_Area>
      <Geometry_Parameters>
        <Refined_Corner_Coordinates>
          <upper_left_latitude unit="deg">-71.018205</upper_left_latitude>
          <upper_left_longitude unit="deg">23.219009</upper_left_longitude>
          <upper_right_latitude unit="deg">-71.014050</upper_right_latitude>
          <upper_right_longitude unit="deg">22.921632</upper_right_longitude>
          <lower_left_latitude unit="deg">-70.175621</lower_left_latitude>
          <lower_left_longitude unit="deg">23.312214</lower_left_longitude>
          <lower_right_latitude unit="deg">-70.171791</lower_right_latitude>
          <lower_right_longitude unit="deg">23.027298</lower_right_longitude>
        </Refined_Corner_Coordinates>
      </Geometry_Parameters>
    </Mission_Area>
  </Observation_Area>
  <File_Area_Observational>
    <File><file_name>{img_name}</file_name></File>
    <Array_2D_Image>
      <offset unit="byte">0</offset>
      <axes>2</axes>
      <axis_index_order>Last Index Fastest</axis_index_order>
      <Element_Array><data_type>UnsignedByte</data_type></Element_Array>
      <Axis_Array><axis_name>Line</axis_name><elements>4</elements><sequence_number>1</sequence_number></Axis_Array>
      <Axis_Array><axis_name>Sample</axis_name><elements>3</elements><sequence_number>2</sequence_number></Axis_Array>
    </Array_2D_Image>
  </File_Area_Observational>
</Product_Observational>
"""


@pytest.fixture
def product(tmp_path):
    img = np.arange(12, dtype=np.uint8).reshape(4, 3)  # rows=Line=4, cols=Sample=3
    img_name = "ch2_ohr_ncp_20200302T0105126060_d_img_g26.img"
    (tmp_path / img_name).write_bytes(img.tobytes(order="C"))
    xml = tmp_path / "ch2_ohr_ncp_20200302T0105126060_d_img_g26.xml"
    xml.write_text(LABEL_TEMPLATE.format(img_name=img_name))
    return xml, img


def test_dtype_map_core():
    assert PDS4_DTYPE_MAP["UnsignedByte"] == "u1"
    assert PDS4_DTYPE_MAP["UnsignedLSB2"] == "<u2"
    assert PDS4_DTYPE_MAP["SignedMSB2"] == ">i2"


def test_parse_label_image_spec(product):
    xml, _ = product
    label = parse_label(xml)
    assert label.instrument == "OHRC"
    assert label.processing_level == "Calibrated"
    assert label.image is not None
    assert label.image.shape == (4, 3)
    assert label.image.dtype == "u1"
    assert label.image.last_index_fastest is True
    assert label.image.expected_bytes == 12


def test_parse_label_footprint(product):
    xml, _ = product
    label = parse_label(xml)
    fp = label.footprint
    assert fp is not None and fp.polygon_lonlat.shape == (4, 2)
    # First corner is upper_left = (lon, lat) = (23.219009, -71.018205).
    assert fp.polygon_lonlat[0] == pytest.approx([23.219009, -71.018205])


def test_read_product_roundtrip(product):
    xml, original = product
    arr, label = read_product(xml, mmap=False)
    assert arr.shape == (4, 3)
    assert np.array_equal(arr, original)


def test_read_product_memmap(product):
    xml, original = product
    arr, _ = read_product(xml, mmap=True)
    assert np.array_equal(np.asarray(arr), original)


def test_truncated_file_raises(tmp_path, product):
    xml, _ = product
    # Overwrite the .img with too few bytes.
    (tmp_path / "ch2_ohr_ncp_20200302T0105126060_d_img_g26.img").write_bytes(b"\x00\x01")
    with pytest.raises(ValueError, match="expects"):
        read_product(xml, mmap=False)
