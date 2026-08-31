"""Tests for PRADAN URL construction + cookie extraction + resume logic (no network)."""
import pytest

from lunar_traversability.data.pradan import (
    PradanDownloader,
    extract_cookie_from_script,
    load_cookie,
    product_download_path,
)


class _FakeResponse:
    def __init__(self, status_code: int, body: bytes):
        self.status_code = status_code
        self._body = body
        self.headers = {"Content-Length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, chunk_size: int):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]


class _FakeSession:
    """Returns a fixed status/body regardless of the (ignored) Range header."""

    def __init__(self, status_code: int, body: bytes):
        self._status = status_code
        self._body = body
        self.range_seen: str | None = None

    def get(self, url, *, headers, stream, timeout, allow_redirects):
        self.range_seen = headers.get("Range")
        return _FakeResponse(self._status, self._body)


def test_ohrc_path_matches_real_example():
    # This is the exact path PRADAN used for the product the user downloaded.
    path = product_download_path(
        "ch2_ohr_ncp_20260103T1005176450_d_img_d18", "OHRC", level="calibrated")
    assert path == (
        "/ch2/protected/downloadData/POST_OD/isda_archive/ch2_bundle/cho_bundle/nop/"
        "ohr_collection/data/calibrated/20260103/"
        "ch2_ohr_ncp_20260103T1005176450_d_img_d18.zip?ohrc")


def test_tmc_path_uses_tmc_collection():
    path = product_download_path(
        "ch2_tmc_ncn_20191015T1021251544_d_img_d18", "TMC", level="calibrated")
    assert "tmc_collection" in path and path.endswith(".zip?tmc2")
    assert "/20191015/" in path


def test_bad_instrument_rejected():
    with pytest.raises(ValueError):
        product_download_path("ch2_ohr_ncp_20260103T1005176450_d_img_d18", "SAR")


def test_missing_date_rejected():
    with pytest.raises(ValueError, match="date token"):
        product_download_path("no_date_here", "OHRC")


def test_extract_cookie_from_script(tmp_path):
    script = tmp_path / "ohrc_session.py"
    script.write_text('foo = 1\ncookie_string = "JSESSIONID=abc;FGTServer=xyz;"\nbar = 2\n')
    assert extract_cookie_from_script(script) == "JSESSIONID=abc;FGTServer=xyz;"
    assert load_cookie(script=script).startswith("JSESSIONID=")


def test_load_cookie_requires_a_source(monkeypatch):
    monkeypatch.delenv("PRADAN_COOKIE", raising=False)
    with pytest.raises(ValueError):
        load_cookie()


# --- resume logic (regression for the append-on-200 corruption bug) ---------------------------

_FULL = b"FULLZIPCONTENT" * 100  # pretend product bytes


def _run(dl, session, name="ch2_ohr_ncp_20260103T1005176450_d_img_d18"):
    dl.session = session
    path = product_download_path(name, "OHRC")
    res = dl._download_one(path)
    final = dl.out_dir / path.split("?")[0].lstrip("/")
    return res, final


def test_resume_with_200_overwrites_not_appends(tmp_path):
    """PRADAN answers a Range request with 200 (the whole file); we must overwrite, not append."""
    dl = PradanDownloader("cookie=x", out_dir=tmp_path)
    path = product_download_path("ch2_ohr_ncp_20260103T1005176450_d_img_d18", "OHRC")
    partial = (dl.out_dir / path.split("?")[0].lstrip("/")).with_suffix(".zip.part")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(b"PARTIALJUNK" * 10)  # leftover from an interrupted attempt

    session = _FakeSession(200, _FULL)
    res, final = _run(dl, session)
    assert session.range_seen is not None  # we did ask to resume
    assert res.ok
    assert final.read_bytes() == _FULL  # exactly the file, no duplicated/leftover bytes
    assert not partial.exists()


def test_fresh_download_size_mismatch_fails(tmp_path):
    """A short read that does not raise is caught by the Content-Length guard."""
    class _ShortResponse(_FakeResponse):
        def __init__(self):
            super().__init__(200, _FULL)
            self.headers = {"Content-Length": str(len(_FULL) + 999)}  # server promises more

    class _ShortSession(_FakeSession):
        def get(self, url, **kw):
            return _ShortResponse()

    dl = PradanDownloader("cookie=x", out_dir=tmp_path, max_retries=1)
    res, _final = _run(dl, _ShortSession(200, _FULL))
    assert not res.ok
    assert "size mismatch" in res.message
