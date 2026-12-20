# SPDX-License-Identifier: BSD-3-Clause
"""SSP downloads are checked against the pinned digest and size, and the server's length (#3282).

Every grid :func:`tengri.download_ssp` can fetch carries the host's SHA-256 and byte count.
A transfer shorter than the response's ``Content-Length``, a file whose size differs from
the pinned one, or one whose digest differs is refused, and nothing is left at the
destination. An unknown length (failed HEAD, no header) is not a length of zero.
"""

import hashlib
import re
import urllib.request

import pytest

from tengri import _data_setup
from tengri._data_setup import _CATALOG_SSP_FILENAMES, _KNOWN_SSPS, _fetch_file

pytestmark = pytest.mark.contract

URL = "https://example.org/ssp/grid.h5"
BODY = b"tengri-ssp-grid-bytes" * 100


class _Response:
    """An HTTP response with a body and, optionally, a ``Content-Length``."""

    def __init__(self, body: bytes, length: int | None):
        self._body = body
        self._pos = 0
        self.status = 200
        self.headers = {} if length is None else {"Content-Length": str(length)}

    def read(self, size: int = -1) -> bytes:
        end = len(self._body) if size < 0 else self._pos + size
        chunk = self._body[self._pos : end]
        self._pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serve(monkeypatch, body: bytes, length: int | None, *, head_fails: bool = False):
    """Route ``urllib.request.urlopen`` to a fake server sending ``body``."""

    def urlopen(request, timeout=None):
        if isinstance(request, urllib.request.Request) and request.get_method() == "HEAD":
            if head_fails:
                raise OSError("HEAD refused")
            return _Response(b"", length)
        return _Response(body, length)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


def _fetch(tmp_path, *, sha256=None, nbytes=None):
    return _fetch_file(
        URL,
        tmp_path / "grid.h5",
        exists_label="grid",
        done_label="grid",
        force=False,
        progress=False,
        sha256=sha256,
        nbytes=nbytes,
    )


def test_every_known_ssp_is_pinned():
    """All entries carry a 64-hex SHA-256 and a positive byte count."""
    for name, entry in _KNOWN_SSPS.items():
        assert entry.sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", entry.sha256), name
        assert isinstance(entry.nbytes, int) and entry.nbytes > 0, name


def test_every_catalog_file_has_a_digest_row():
    """A catalog filename absent from ssp_sha256sums.txt would download unchecked."""
    missing = sorted(set(_CATALOG_SSP_FILENAMES.values()) - set(_data_setup._CATALOG_DIGESTS))
    assert not missing


def test_short_read_is_refused_and_leaves_nothing(tmp_path, monkeypatch):
    _serve(monkeypatch, BODY[:100], length=len(BODY))
    with pytest.raises(RuntimeError, match="Short read"):
        _fetch(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_size_other_than_pinned_is_refused_and_leaves_nothing(tmp_path, monkeypatch):
    """Both pinned, as for every real grid: a file one byte short fails size before hash."""
    short = BODY[:-1]
    _serve(monkeypatch, short, length=len(short))
    with pytest.raises(RuntimeError, match="Size mismatch"):
        _fetch(tmp_path, sha256=hashlib.sha256(BODY).hexdigest(), nbytes=len(BODY))
    assert list(tmp_path.iterdir()) == []


def test_wrong_bytes_of_the_right_size_are_refused(tmp_path, monkeypatch):
    _serve(monkeypatch, BODY, length=len(BODY))
    wrong = hashlib.sha256(b"another grid").hexdigest()
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _fetch(tmp_path, sha256=wrong, nbytes=len(BODY))
    assert list(tmp_path.iterdir()) == []


def test_pinned_bytes_are_accepted(tmp_path, monkeypatch):
    _serve(monkeypatch, BODY, length=len(BODY))
    path = _fetch(tmp_path, sha256=hashlib.sha256(BODY).hexdigest(), nbytes=len(BODY))
    assert path.read_bytes() == BODY


def test_unknown_length_is_not_zero(tmp_path, monkeypatch):
    """No Content-Length anywhere and nothing pinned: a length of 0 would refuse the body."""
    _serve(monkeypatch, BODY, length=None, head_fails=True)
    path = _fetch(tmp_path)
    assert path.read_bytes() == BODY


def _cached(tmp_path, body: bytes):
    """A file already at the destination, as a previous run left it."""
    path = tmp_path / "grid.h5"
    path.write_bytes(body)
    return path


def _no_network(monkeypatch):
    def urlopen(*args, **kwargs):
        raise AssertionError("a cache hit must not touch the network")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


def test_cache_hit_of_the_wrong_size_is_refused(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    _cached(tmp_path, BODY[:-1])
    with pytest.raises(RuntimeError, match="expected 2100"):
        _fetch(tmp_path, sha256=hashlib.sha256(BODY).hexdigest(), nbytes=len(BODY))


def test_cache_hit_of_the_right_size_but_wrong_bytes_is_refused(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    _cached(tmp_path, BODY[::-1])
    with pytest.raises(RuntimeError, match="not the published grid"):
        _fetch(tmp_path, sha256=hashlib.sha256(BODY).hexdigest(), nbytes=len(BODY))


def test_cache_hit_is_hashed_once_then_trusted_by_its_marker(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    _cached(tmp_path, BODY)
    calls = []
    real = _data_setup._sha256_file
    monkeypatch.setattr(_data_setup, "_sha256_file", lambda p: calls.append(p) or real(p))
    digest = hashlib.sha256(BODY).hexdigest()
    _fetch(tmp_path, sha256=digest, nbytes=len(BODY))
    _fetch(tmp_path, sha256=digest, nbytes=len(BODY))
    assert len(calls) == 1
    assert (tmp_path / "grid.h5.sha256-verified").is_file()


def test_a_file_changed_after_its_check_is_hashed_again(tmp_path, monkeypatch):
    """Same size, new bytes: the marker no longer matches the modification time."""
    _no_network(monkeypatch)
    path = _cached(tmp_path, BODY)
    digest = hashlib.sha256(BODY).hexdigest()
    _fetch(tmp_path, sha256=digest, nbytes=len(BODY))
    path.write_bytes(BODY[::-1])
    import os

    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    with pytest.raises(RuntimeError, match="not the published grid"):
        _fetch(tmp_path, sha256=digest, nbytes=len(BODY))


def test_a_verified_download_leaves_a_marker(tmp_path, monkeypatch):
    _serve(monkeypatch, BODY, length=len(BODY))
    _fetch(tmp_path, sha256=hashlib.sha256(BODY).hexdigest(), nbytes=len(BODY))
    assert (tmp_path / "grid.h5.sha256-verified").is_file()


def test_tracked_fsps_grid_matches_its_pin():
    """The tracked copy is canonical (owner 2026-12-20): its pin is its own digest and size."""
    from tengri._data_setup import _CATALOG_DIGESTS, find_data

    path = find_data("fsps_prsc_miles_chabrier.h5")
    if path is None:
        pytest.skip("data/fsps_prsc_miles_chabrier.h5 is not present")
    sha, nbytes = _CATALOG_DIGESTS["fsps_prsc_miles_chabrier.h5"]
    assert path.stat().st_size == nbytes
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
