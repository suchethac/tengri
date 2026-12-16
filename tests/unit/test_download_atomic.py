# SPDX-License-Identifier: BSD-3-Clause
"""Downloads publish through atomic_path: no shared partial name, no leftover file (#3609).

The URL opener is replaced, so nothing here touches the network.
"""

from __future__ import annotations

import threading
import urllib.request
from typing import ClassVar

import pytest

from tengri._data_setup import download_ssp, download_template

pytestmark = pytest.mark.unit

PAYLOAD = bytes(range(256)) * 64  # 16 KiB, two 8 KiB chunks


class _Response:
    status = 200
    headers: ClassVar[dict[str, str]] = {}

    def __init__(self, chunks, after_first_chunk=None, fail_after_first=False):
        self._chunks = list(chunks)
        self._after_first_chunk = after_first_chunk
        self._fail = fail_after_first
        self._served = 0

    def read(self, chunk_size=-1):
        if self._served == 1:
            if self._after_first_chunk is not None:
                self._after_first_chunk()
            if self._fail:
                raise ConnectionResetError("connection reset by peer")
        if not self._chunks:
            return b""
        self._served += 1
        return self._chunks.pop(0)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _install(monkeypatch, make_response):
    def fake_urlopen(url, timeout=None):
        if isinstance(url, urllib.request.Request):  # the HEAD for the size
            return _Response([])
        return make_response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)


def _two_chunks():
    return [PAYLOAD[:8192], PAYLOAD[8192:]]


def _template(dest):
    return download_template("unit_test_template.h5", dest=dest)


def _ssp(dest):
    return download_ssp("unit_test_grid.h5", dest=dest, progress=False)


@pytest.mark.parametrize("download", [_template, _ssp], ids=["template", "ssp"])
def test_midway_failure_leaves_nothing_and_a_retry_succeeds(tmp_path, monkeypatch, download):
    _install(monkeypatch, lambda: _Response(_two_chunks(), fail_after_first=True))
    with pytest.raises(ConnectionResetError):
        download(tmp_path)
    assert list(tmp_path.iterdir()) == []

    _install(monkeypatch, lambda: _Response(_two_chunks()))
    path = download(tmp_path)
    assert path.read_bytes() == PAYLOAD
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


@pytest.mark.parametrize("download", [_template, _ssp], ids=["template", "ssp"])
def test_concurrent_downloads_of_one_file_do_not_share_a_temp_file(
    tmp_path, monkeypatch, download
):
    barrier = threading.Barrier(2, timeout=10)
    _install(monkeypatch, lambda: _Response(_two_chunks(), after_first_chunk=barrier.wait))
    results: list[object] = []

    def run():
        try:
            results.append(download(tmp_path))
        except BaseException as exc:
            results.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)

    assert [r for r in results if isinstance(r, BaseException)] == []
    assert len(results) == 2
    (final,) = tmp_path.iterdir()
    assert final.read_bytes() == PAYLOAD
