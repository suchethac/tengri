# SPDX-License-Identifier: BSD-3-Clause
"""Tests for SSP data setup and download helpers."""

import os
import urllib.error
from types import MappingProxyType

import pytest

from tengri._data_setup import (
    _KNOWN_SSPS,
    DEFAULT_SSP,
    SSP_BASE_URL,
    catalog_short_name,
    download_ssp,
    list_known_ssps,
)

pytestmark = pytest.mark.contract

# The default is the hosted nebular-baked grid (#3465); its file name is in the registry.
DEFAULT_FILENAME = _KNOWN_SSPS[DEFAULT_SSP].filename
# The mocked-download tests below fake the bytes of a catalog grid to test where the file
# lands, so they unpin its digest and size (``_unpinned``); the integrity checks themselves
# are tested in test_ssp_download_integrity.py.
MOCK_NAME = "fsps_mist_c3k_a_chabrier"
MOCK_FILENAME = f"{MOCK_NAME}.h5"


@pytest.fixture
def _unpinned(monkeypatch):
    """``MOCK_NAME`` without its pinned SHA-256 and size, so fake bytes can stand in for it."""
    monkeypatch.setitem(
        _KNOWN_SSPS, MOCK_NAME, _KNOWN_SSPS[MOCK_NAME]._replace(sha256=None, nbytes=None)
    )


@pytest.mark.unit
def test_list_known_ssps_includes_default():
    """Verify the default FSPS PARSEC+MILES Chabrier SSP is in the known list."""
    # Returns a _RegistryTable since #1285; ``.to_dict()`` is the old shape.
    ssps = list_known_ssps().to_dict("filename")
    assert "fsps_prsc_miles_chabrier" in ssps
    assert ssps["fsps_prsc_miles_chabrier"] == "fsps_prsc_miles_chabrier.h5"


@pytest.mark.unit
def test_list_known_ssps_returns_copy():
    """Verify that list_known_ssps returns a new dict, not the internal dict."""
    ssps1 = list_known_ssps()
    ssps2 = list_known_ssps()
    assert ssps1 == ssps2
    assert ssps1 is not ssps2, "must not hand out the internal catalog"


@pytest.mark.unit
@pytest.mark.usefixtures("_unpinned")
def test_download_ssp_skips_existing(tmp_path, monkeypatch):
    """An existing file is not downloaded again (pinned files: test_ssp_download_integrity)."""
    # Pre-create the target file with non-zero size
    target_file = tmp_path / MOCK_FILENAME
    target_file.write_bytes(b"existing data")
    mtime_before = target_file.stat().st_mtime

    # Monkeypatch urlopen to fail if called
    def mock_urlopen(*args, **kwargs):
        raise RuntimeError("urlopen should not be called when file exists")

    monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)

    # Call download_ssp with the existing file path
    result = download_ssp(MOCK_NAME, dest=tmp_path)

    # Verify file wasn't modified
    assert result == target_file
    assert target_file.read_bytes() == b"existing data"
    assert target_file.stat().st_mtime == mtime_before


@pytest.mark.unit
@pytest.mark.usefixtures("_unpinned")
def test_download_ssp_uses_env_var(tmp_path, monkeypatch):
    """Verify that TENGRI_DATA_DIR env var is respected."""
    # Set the env var
    monkeypatch.setenv("TENGRI_DATA_DIR", str(tmp_path))

    # Mock the download to avoid network calls
    def mock_urlopen(url, timeout=None):
        class FakeResponse:
            status = 200
            headers = MappingProxyType({})

            def read(self, chunk_size):
                # Return 16 bytes total: 2 chunks of 8 bytes
                if not hasattr(self, "_bytes_read"):
                    self._bytes_read = 0
                if self._bytes_read < 16:
                    chunk = b"x" * min(8, 16 - self._bytes_read)
                    self._bytes_read += len(chunk)
                    return chunk
                return b""

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)

    # Call download_ssp with force=True (to override any existing file)
    result = download_ssp(MOCK_NAME, force=True)

    # Verify file was created in the env var directory
    expected_path = tmp_path / MOCK_FILENAME
    assert result == expected_path
    assert expected_path.exists()
    assert expected_path.stat().st_size == 16


@pytest.mark.unit
def test_download_ssp_unknown_name(tmp_path):
    """Verify that download_ssp raises KeyError for unknown SSP names."""
    with pytest.raises(KeyError, match="Unknown SSP name"):
        download_ssp(name="nonexistent_ssp", dest=tmp_path)


@pytest.mark.unit
@pytest.mark.usefixtures("_unpinned")
def test_download_ssp_default_dest_uses_cwd(tmp_path, monkeypatch):
    """Verify that default dest uses 'data/' relative to current directory.

    Both halves of the isolation matter, and only one of them used to be here.
    ``chdir`` alone does not pin the destination: $TENGRI_DATA_DIR OUTRANKS the
    cwd-relative default (that is the whole point of #1431/#1582), so with the
    variable set — the documented way to keep grids on a scratch filesystem —
    this test does not merely fail. ``force=True`` makes it OVERWRITE whatever
    real file sits at that name in the user's data directory, and the fake
    response body below is eight bytes of ``b"x"``. That is how a 66 MB SSP
    became an 8-byte stub on a developer machine.
    """

    # Change to tmp_path and neutralize the higher-precedence env var, so the
    # cwd-relative default is what is actually under test.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TENGRI_DATA_DIR", raising=False)
    assert "TENGRI_DATA_DIR" not in os.environ, (
        "this test asserts the CWD-relative default; with $TENGRI_DATA_DIR set "
        "it would write into that directory instead — and overwrite it"
    )

    # Mock the download
    def mock_urlopen(url, timeout=None):
        class FakeResponse:
            status = 200
            headers = MappingProxyType({})

            def read(self, chunk_size):
                if not hasattr(self, "_bytes_read"):
                    self._bytes_read = 0
                if self._bytes_read < 8:
                    chunk = b"x" * 8
                    self._bytes_read += 8
                    return chunk
                return b""

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)

    # Call with force=True to override any existing file
    result = download_ssp(MOCK_NAME, force=True)

    # Verify file was created in data/ directory (relative to tmp_path)
    expected_file = tmp_path / "data" / MOCK_FILENAME
    assert expected_file.exists()
    assert result.name == MOCK_FILENAME
    assert result.parent.name == "data"


@pytest.mark.unit
@pytest.mark.usefixtures("_unpinned")
def test_download_ssp_creates_dest_directory(tmp_path, monkeypatch):
    """Verify that download_ssp creates the destination directory if needed."""
    dest = tmp_path / "subdir" / "another"
    assert not dest.exists()

    # Mock the download
    def mock_urlopen(url, timeout=None):
        class FakeResponse:
            status = 200
            headers = MappingProxyType({})

            def read(self, chunk_size):
                if not hasattr(self, "_bytes_read"):
                    self._bytes_read = 0
                if self._bytes_read < 8:
                    chunk = b"x" * 8
                    self._bytes_read += 8
                    return chunk
                return b""

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)

    # Call download_ssp
    result = download_ssp(MOCK_NAME, dest=dest, force=True)

    # Verify directory was created
    assert dest.exists()
    assert result.parent == dest


@pytest.mark.unit
def test_hosted_download_with_wrong_bytes_is_refused_and_leaves_nothing(tmp_path, monkeypatch):
    """A hosted grid that fails its SHA-256 is discarded, with no partial file left (#3465)."""

    class WrongBytes:
        status = 200
        headers = MappingProxyType({})

        def __init__(self):
            self._sent = False

        def read(self, chunk_size):
            if self._sent:
                return b""
            self._sent = True
            return b"not the grid"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    seen = []

    def mock_urlopen(url, timeout=None):
        seen.append(url)
        return WrongBytes()

    monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)
    # The fake body is 12 bytes, so the pinned size refuses it before the digest is computed.
    with pytest.raises(RuntimeError, match="Size mismatch"):
        download_ssp(DEFAULT_SSP, dest=tmp_path, force=True, progress=False)
    # The downloader sends a HEAD (a Request) and then the GET; the GET names the hosted URL.
    assert seen[-1] == _KNOWN_SSPS[DEFAULT_SSP].base_url + DEFAULT_FILENAME
    assert not (tmp_path / DEFAULT_FILENAME).exists()
    assert not (tmp_path / (DEFAULT_FILENAME + ".partial")).exists()


@pytest.mark.unit
def test_one_ssp_registry_hosts_the_nebular_grids_with_checksums():
    """The hosted nebular-baked grids are ordinary registry entries, checksum and size set (#3465).

    A second table for them once let ``list_known_ssps()`` and ``download_ssp()`` disagree
    about what exists. One registry, with hosting and checksum as entry fields, keeps them
    in step.
    """
    hosted = [name for name, e in _KNOWN_SSPS.items() if e.base_url != SSP_BASE_URL]
    assert set(hosted) == {"mist_c3k_hr_chabrier_wNE", "mist_c3k_hr_chabrier_noNE"}
    for name in hosted:
        entry = _KNOWN_SSPS[name]
        assert entry.sha256 is not None and len(entry.sha256) == 64
        assert entry.nbytes is not None and entry.nbytes > 0


@pytest.mark.unit
def test_download_ssp_builds_the_url_from_the_entry(tmp_path, monkeypatch):
    """Every registry entry is fetched from its own ``base_url`` under its own filename."""
    seen = []

    def refuse(url, timeout=None):
        seen.append(url)
        raise urllib.error.URLError("no network in this test")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    for name, entry in _KNOWN_SSPS.items():
        seen.clear()
        with pytest.raises(RuntimeError, match="Failed to download"):
            download_ssp(name, dest=tmp_path, force=True, progress=False)
        assert seen and seen[-1] == entry.base_url + entry.filename, name


@pytest.mark.unit
def test_catalog_short_name_inverts_every_registry_entry():
    """The filename lookup is the one inverse of the registry: name -> filename -> name."""
    for name, entry in _KNOWN_SSPS.items():
        assert catalog_short_name(entry.filename) == name
