# SPDX-License-Identifier: BSD-3-Clause
"""Contract: a template download is pinned to a commit and checked against its SHA-256."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

import tengri._data_setup as ds

pytestmark = pytest.mark.contract

_NAME = "fritz2006_torus_grid.h5"
_TRACKED = Path(__file__).resolve().parents[2] / "data" / _NAME


def _serve(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> list[str]:
    """Replace the network fetch with ``payload``; return the list of requested URLs."""
    urls: list[str] = []

    def fake(url: str, dest: Path, **_kwargs) -> None:
        urls.append(url)
        Path(dest).write_bytes(payload)

    monkeypatch.setattr(ds, "_download_file", fake)
    return urls


def test_pinned_digest_is_the_tracked_file() -> None:
    payload = _TRACKED.read_bytes()
    assert ds._TEMPLATE_DIGESTS[_NAME] == (hashlib.sha256(payload).hexdigest(), len(payload))


def test_download_requests_a_fixed_commit_and_keeps_the_bytes(monkeypatch, tmp_path) -> None:
    payload = _TRACKED.read_bytes()
    urls = _serve(monkeypatch, payload)
    got = ds.download_template(_NAME, dest=tmp_path)
    assert got.read_bytes() == payload
    assert len(urls) == 1
    assert re.fullmatch(
        rf"https://raw\.githubusercontent\.com/suchethac/tengri/[0-9a-f]{{40}}/data/{_NAME}",
        urls[0],
    )


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda b: bytes([b[0] ^ 1]) + b[1:], "SHA-256 mismatch"),
        (lambda b: b[:-1], "Size mismatch"),
    ],
    ids=["flipped-bit", "truncated"],
)
def test_damaged_download_is_refused(monkeypatch, tmp_path, damage, message) -> None:
    _serve(monkeypatch, damage(_TRACKED.read_bytes()))
    with pytest.raises(RuntimeError, match=message):
        ds.download_template(_NAME, dest=tmp_path)
    assert not (tmp_path / _NAME).exists()
