# SPDX-License-Identifier: BSD-3-Clause
"""The IGM sub-band cache bounds its in-process memo and its failed writes (#3612, #3609).

The memo keeps at most two tables, evicting the least recently used, because the
largest table is ~0.7 GB and the disk copy serves repeats. A write that fails
mid-way leaves no temporary file behind and warns once per process, since the
cache is optional and must not fail a build.
"""

from __future__ import annotations

import errno
import warnings

import numpy as np
import pytest

from tengri.components.igm import _subband_cache as sc
from tengri.utils import precomp_cache

pytestmark = pytest.mark.bounds


@pytest.fixture
def cache_on(tmp_path, monkeypatch):
    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TENGRI_DISABLE_PRECOMP_CACHE", raising=False)
    sc.clear_memo()
    yield tmp_path
    sc.clear_memo()


@pytest.fixture
def key():
    return sc.cache_key(np.linspace(1000.0, 2000.0, 5), np.array([0.5, 1.5, 2.5]), "inoue")


def test_memo_holds_two_tables_and_evicts_least_recently_used(cache_on):
    for i in range(5):
        sc.memo_put(f"k{i}", np.zeros(3))
    held = [sc.memo_get(f"k{i}") is not None for i in range(5)]
    assert held == [False, False, False, True, True]

    sc.memo_get("k3")  # k3 becomes most recently used, so k4 is the eviction victim
    sc.memo_put("k5", np.zeros(3))
    assert sc.memo_get("k3") is not None
    assert sc.memo_get("k4") is None
    assert sc.memo_get("k5") is not None


def test_failed_store_leaves_no_temp_file_and_warns_once(cache_on, key, monkeypatch):
    def write_partial_then_fail(path, **_kwargs):
        with open(path, "wb") as fh:
            fh.write(b"partial table bytes")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(precomp_cache, "_WARNED_DIRS", set())
    monkeypatch.setattr(np, "savez_compressed", write_partial_then_fail)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sc.store(key, np.zeros((3, 4, 5)))
        sc.store(key, np.zeros((3, 4, 5)))

    assert list(cache_on.iterdir()) == []
    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert len(messages) == 1
    assert str(cache_on) in messages[0]
    assert "No space left on device" in messages[0]


def test_successful_store_round_trips_and_leaves_no_temp_file(cache_on, key):
    table = np.linspace(0.0, 1.0, 60).reshape(3, 4, 5)
    sc.store(key, table)
    np.testing.assert_array_equal(sc.load(key, expected_shape=(3, 4, 5)), table)
    assert [p.name for p in cache_on.iterdir()] == [f"igm_subband_{key}.npz"]
