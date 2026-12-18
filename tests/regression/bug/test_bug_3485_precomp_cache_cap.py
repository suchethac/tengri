# SPDX-License-Identifier: BSD-3-Clause
"""Regression: the precompute cache has no size cap (#3485).

``~/.cache/tengri_precomp`` persists the photometry z-table, the IGM sub-band
and exact-fold tables and the IGM rest-frame node tables: content-hashed
``*.npz`` files written once and read on every build. Nothing evicted them --
the cache sat at 24 GB on one machine while the JAX compile cache beside it
held its 8 GiB cap.

These tests pin the mirror of the JAX cap (#1507, #3623): an LRU trim at
import, non-blocking, down to 80 % of the budget, 0 = unbounded, and clearing
through ``tengri.clear_cache()``.

Everything runs on tmp dirs; the real cache is never touched.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import filelock
import pytest

import tengri
from tengri.utils import jax_cache, precomp_cache

pytestmark = pytest.mark.regression_bug

ENTRY_BYTES = 512


def _age(p, seconds=3600):
    os.utime(p, (time.time() - seconds, time.time() - seconds))


def _fill(d, n, size=ENTRY_BYTES, prefix="ztable", suffix=".npz", age=True):
    """n entries, oldest first (i=0 oldest); entry i last used i seconds after the epoch."""
    for i in range(n):
        p = d / f"{prefix}_{i:03d}{suffix}"
        p.write_bytes(b"x" * size)
        if age:
            _age(p)


@pytest.fixture(autouse=True)
def _scratch_cache(tmp_path, monkeypatch):
    """Opt into the disk cache under a tmp dir; never touch the real one."""
    monkeypatch.delenv("TENGRI_DISABLE_PRECOMP_CACHE", raising=False)
    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", str(tmp_path))
    return tmp_path


def test_trim_deletes_oldest_entries_first(tmp_path):
    _fill(tmp_path, 5)
    freed = precomp_cache.trim_precomp_cache(tmp_path, 2 * ENTRY_BYTES)  # target 1.6 KB
    assert freed > 0
    assert jax_cache.cache_size_bytes(tmp_path) <= int(0.8 * 2 * ENTRY_BYTES)
    survivors = {p.name for p in tmp_path.glob("*.npz")}
    assert "ztable_000.npz" not in survivors and "ztable_004.npz" in survivors
    # oldest-first: survivors are the newest contiguous block
    assert sorted(survivors) == [f"ztable_{i:03d}.npz" for i in range(5 - len(survivors), 5)]


def test_trim_noop_within_budget(tmp_path):
    _fill(tmp_path, 5)
    assert precomp_cache.trim_precomp_cache(tmp_path, 10**6) == 0
    assert len(list(tmp_path.glob("*.npz"))) == 5


def test_trim_leaves_recently_used_entries(tmp_path):
    for i in range(3):
        p = tmp_path / f"ztable_{i:03d}.npz"
        p.write_bytes(b"x" * ENTRY_BYTES)
        _age(p)
    fresh = tmp_path / "ztable_999.npz"
    fresh.write_bytes(b"x" * (4 * ENTRY_BYTES))  # just written: inside the grace window
    freed = precomp_cache.trim_precomp_cache(tmp_path, 3 * ENTRY_BYTES)
    assert freed == 3 * ENTRY_BYTES
    assert sorted(p.name for p in tmp_path.glob("*.npz")) == ["ztable_999.npz"]


def test_trim_leaves_other_files_alone(tmp_path):
    _fill(tmp_path, 5)
    (tmp_path / "notes.txt").write_bytes(b"y" * 5000)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "ztable_999.npz").write_bytes(b"z" * 5000)
    precomp_cache.trim_precomp_cache(tmp_path, 1024)
    assert (tmp_path / "notes.txt").exists()
    assert (tmp_path / "sub" / "ztable_999.npz").exists()


def test_trim_skipped_when_another_process_holds_the_lock(tmp_path):
    _fill(tmp_path, 5)
    lock = filelock.FileLock(tmp_path / ".tengri-trim.lock", timeout=10)
    lock.acquire()
    try:
        t0 = time.monotonic()
        assert precomp_cache.trim_precomp_cache(tmp_path, 1024) == 0
        assert time.monotonic() - t0 < 2.0
        assert len(list(tmp_path.glob("*.npz"))) == 5
    finally:
        lock.release()
    assert precomp_cache.trim_precomp_cache(tmp_path, 1024) > 0


def test_enable_trims_an_oversized_directory(tmp_path):
    _fill(tmp_path, 5)
    out = precomp_cache.enable_precomp_cache(tmp_path, max_size_bytes=ENTRY_BYTES)
    assert out == tmp_path
    assert jax_cache.cache_size_bytes(tmp_path) <= int(0.8 * ENTRY_BYTES)


def test_enable_reads_budget_from_env_and_skips_when_disabled(tmp_path, monkeypatch):
    _fill(tmp_path, 5)
    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_MAX_GB", "0.0000001")  # ~100 bytes
    precomp_cache.enable_precomp_cache()  # no args: resolved default dir + env budget
    assert list(tmp_path.glob("*.npz")) == []

    _fill(tmp_path, 5)
    monkeypatch.setenv("TENGRI_DISABLE_PRECOMP_CACHE", "1")
    out = precomp_cache.enable_precomp_cache()
    assert out is None
    assert len(list(tmp_path.glob("*.npz"))) == 5


def test_default_cap_matches_jax_default():
    assert precomp_cache.DEFAULT_MAX_CACHE_BYTES == jax_cache.DEFAULT_MAX_CACHE_BYTES
    assert precomp_cache.DEFAULT_MAX_CACHE_BYTES == 8 * 1024**3
    assert precomp_cache.UNBOUNDED_CACHE == jax_cache.UNBOUNDED_CACHE == -1


def test_resolve_max_size_env_and_garbage(monkeypatch):
    monkeypatch.delenv("TENGRI_PRECOMP_CACHE_MAX_GB", raising=False)
    assert precomp_cache._resolve_max_size(None) == precomp_cache.DEFAULT_MAX_CACHE_BYTES

    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_MAX_GB", "2.5")
    assert precomp_cache._resolve_max_size(None) == int(2.5 * 1024**3)

    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_MAX_GB", "0")
    assert precomp_cache._resolve_max_size(None) == precomp_cache.UNBOUNDED_CACHE

    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_MAX_GB", "not-a-number")
    assert precomp_cache._resolve_max_size(None) == precomp_cache.DEFAULT_MAX_CACHE_BYTES

    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_MAX_GB", "2.5")
    assert precomp_cache._resolve_max_size(3 * 1024**3) == 3 * 1024**3


def test_cache_dir_disabled_or_default(monkeypatch):
    monkeypatch.setenv("TENGRI_DISABLE_PRECOMP_CACHE", "1")
    assert precomp_cache.cache_dir() is None
    monkeypatch.delenv("TENGRI_DISABLE_PRECOMP_CACHE", raising=False)

    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", "/tmp/explicit_cache")
    assert precomp_cache.cache_dir() == Path("/tmp/explicit_cache")

    monkeypatch.delenv("TENGRI_PRECOMP_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", "/tmp/home_stub")
    assert precomp_cache.cache_dir() == Path("/tmp/home_stub/.cache/tengri_precomp")


def test_default_dir_resolution_uses_env(monkeypatch):
    monkeypatch.delenv("TENGRI_PRECOMP_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", "/tmp/home_stub")
    assert precomp_cache.default_cache_dir() == Path("/tmp/home_stub/.cache/tengri_precomp")


def test_clear_cache_empties_both_and_counts_bytes(tmp_path, monkeypatch):
    jax_dir = tmp_path / "jax_cache"
    jax_cache_sub = jax_dir / "sub"
    jax_cache_sub.mkdir(parents=True)
    precomp_dir = tmp_path / "precomp"
    precomp_dir.mkdir()
    (jax_dir / "a.bin").write_bytes(b"x" * 1024)
    (jax_cache_sub / "b.bin").write_bytes(b"y" * 1024)
    for i in range(3):
        (precomp_dir / f"ztable_{i:03d}.npz").write_bytes(b"z" * ENTRY_BYTES)

    monkeypatch.setattr(jax_cache, "_ENABLED_DIR", jax_dir)
    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", str(precomp_dir))

    freed = tengri.clear_cache()
    assert jax_dir.exists() and precomp_dir.exists()
    assert list(jax_dir.iterdir()) == []
    assert list(precomp_dir.iterdir()) == []
    assert freed == 2048 + 3 * ENTRY_BYTES


def test_clear_precomp_cache_missing_dir(tmp_path):
    missing = tmp_path / "does_not_exist"
    assert precomp_cache.clear_precomp_cache(missing) == 0
