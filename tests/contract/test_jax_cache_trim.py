# SPDX-License-Identifier: BSD-3-Clause
"""tengri trims its own JAX compilation cache; JAX runs uncapped (#3623)."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import filelock
import jax
import pytest

from tengri.utils import jax_cache

pytestmark = pytest.mark.contract

ENTRY = 1000  # bytes per cache file


def _fill(d, n):
    """n entries, entry i last used i seconds after the epoch (i=0 oldest)."""
    for i in range(n):
        for suffix in ("-cache", "-atime"):
            p = d / f"k{i:03d}{suffix}"
            p.write_bytes(b"x" * ENTRY)
            os.utime(p, (1_000_000 + i, 1_000_000 + i))


def test_trim_deletes_oldest_whole_entries_under_target(tmp_path):
    _fill(tmp_path, 20)  # 40 000 B
    freed = jax_cache.trim_cache(tmp_path, 30_000)  # target 24 000 B
    assert jax_cache.cache_size_bytes(tmp_path) <= 24_000
    assert freed == 40_000 - jax_cache.cache_size_bytes(tmp_path)
    survivors = {p.name for p in tmp_path.glob("k*-cache")}
    assert "k000-cache" not in survivors and "k019-cache" in survivors
    # whole entries: every marker has its artifact and vice versa
    assert {n[:-6] for n in survivors} == {p.name[:-6] for p in tmp_path.glob("k*-atime")}
    # oldest-first: survivors are the newest contiguous block
    assert sorted(survivors) == [f"k{i:03d}-cache" for i in range(20 - len(survivors), 20)]


def test_trim_noop_within_budget(tmp_path):
    _fill(tmp_path, 5)
    assert jax_cache.trim_cache(tmp_path, 10**6) == 0
    assert len(list(tmp_path.glob("k*-cache"))) == 5


def test_trim_does_not_block_when_another_process_holds_the_lock(tmp_path):
    _fill(tmp_path, 20)
    lock = tmp_path / ".tengri-trim.lock"
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import filelock,sys,time;"
            f"l=filelock.FileLock({str(lock)!r});l.acquire();print('held',flush=True);time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        t0 = time.monotonic()
        assert jax_cache.trim_cache(tmp_path, 30_000) == 0
        assert time.monotonic() - t0 < 2.0
        assert len(list(tmp_path.glob("k*-cache"))) == 20
    finally:
        holder.kill()
        holder.wait()
    with filelock.FileLock(lock, timeout=5):  # released: next trim works
        pass
    assert jax_cache.trim_cache(tmp_path, 30_000) > 0


def test_jax_is_uncapped_when_a_budget_is_set(monkeypatch, tmp_path):
    """Capped JAX takes an eviction lock on every write (#3623)."""
    monkeypatch.setattr(jax_cache, "_ENABLED_DIR", None)
    monkeypatch.delenv("TENGRI_DISABLE_JAX_CACHE", raising=False)
    monkeypatch.setenv("TENGRI_JAX_CACHE_MAX_GB", "2")
    jax_cache.enable_persistent_cache(tmp_path)
    assert jax.config.jax_compilation_cache_max_size == jax_cache.UNBOUNDED_CACHE


def test_enable_trims_an_oversized_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(jax_cache, "_ENABLED_DIR", None)
    monkeypatch.delenv("TENGRI_DISABLE_JAX_CACHE", raising=False)
    _fill(tmp_path, 20)
    jax_cache.enable_persistent_cache(tmp_path, max_size_bytes=30_000)
    assert jax_cache.cache_size_bytes(tmp_path) <= 24_000
