# SPDX-License-Identifier: BSD-3-Clause
import hashlib
import urllib.error

import pytest

from tengri import _data_setup

pytestmark = pytest.mark.contract

BODY = b"fixed ssp grid bytes"
FILENAME = "mirror-grid.h5"
MIRROR_URL = "https://mirror.example/ssp/"
BASE_URL = "https://base.example/ssp/"


def _entry():
    return _data_setup._SSPEntry(
        filename=FILENAME,
        base_url=BASE_URL,
        sha256=hashlib.sha256(BODY).hexdigest(),
        nbytes=len(BODY),
        mirror_url=MIRROR_URL,
    )


def _patch_download(monkeypatch, failing_urls):
    calls = []

    def fake_download(url, dest, chunk_size=8192, progress=True):
        calls.append(url)
        if url in failing_urls:
            raise urllib.error.URLError(f"failed {url}")
        dest.write_bytes(BODY)

    monkeypatch.setattr(_data_setup, "_download_file", fake_download)
    return calls


def test_mirror_works_requests_only_mirror(tmp_path, monkeypatch):
    monkeypatch.setitem(_data_setup._KNOWN_SSPS, "mirror-test", _entry())
    calls = _patch_download(monkeypatch, failing_urls=set())

    path = _data_setup.download_ssp("mirror-test", dest=tmp_path, progress=False)

    assert calls == [MIRROR_URL + FILENAME]
    assert path.read_bytes() == BODY


def test_mirror_failure_falls_back_to_base(tmp_path, monkeypatch):
    monkeypatch.setitem(_data_setup._KNOWN_SSPS, "mirror-test", _entry())
    calls = _patch_download(monkeypatch, failing_urls={MIRROR_URL + FILENAME})

    path = _data_setup.download_ssp("mirror-test", dest=tmp_path, progress=False)

    assert calls == [MIRROR_URL + FILENAME, BASE_URL + FILENAME]
    assert path.read_bytes() == BODY


def test_both_fail_names_every_url(tmp_path, monkeypatch):
    monkeypatch.setitem(_data_setup._KNOWN_SSPS, "mirror-test", _entry())
    mirror = MIRROR_URL + FILENAME
    base = BASE_URL + FILENAME
    calls = _patch_download(monkeypatch, failing_urls={mirror, base})

    with pytest.raises(RuntimeError) as caught:
        _data_setup.download_ssp("mirror-test", dest=tmp_path, progress=False)

    message = str(caught.value)
    assert calls == [mirror, base]
    assert mirror in message
    assert base in message
    assert "failed " + mirror in message
    assert "failed " + base in message


def test_default_entries_mirror_and_other_entries_do_not():
    mirrored = {
        "mist_c3k_hr_chabrier_wNE",
        "mist_c3k_hr_chabrier_noNE",
    }
    for name, entry in _data_setup._KNOWN_SSPS.items():
        expected = _data_setup.GITHUB_SSP_BASE_URL if name in mirrored else None
        assert entry.mirror_url == expected
    assert mirrored <= set(_data_setup._KNOWN_SSPS)


def test_corrupt_cached_file_reports_the_cache_not_the_sources(tmp_path, monkeypatch):
    monkeypatch.setitem(_data_setup._KNOWN_SSPS, "mirror-test", _entry())
    calls = _patch_download(monkeypatch, failing_urls=set())
    (tmp_path / FILENAME).write_bytes(b"truncated")

    with pytest.raises(RuntimeError) as caught:
        _data_setup.download_ssp("mirror-test", dest=tmp_path, progress=False)

    assert calls == []
    assert "every source" not in str(caught.value)
