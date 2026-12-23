# SPDX-License-Identifier: BSD-3-Clause
"""tengri trims its own JAX compilation cache; JAX runs uncapped (#3623)."""

from __future__ import annotations

import logging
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


def test_trim_leaves_recently_used_entries(tmp_path):
    _fill(tmp_path, 20)
    for p in tmp_path.glob("k019-*"):
        os.utime(p)  # just now
    jax_cache.trim_cache(tmp_path, 1)
    assert [p.name for p in tmp_path.glob("k*-cache")] == ["k019-cache"]


def test_trim_touches_only_cache_entries_in_the_directory(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    target_file = outside / "precious"
    target_file.write_bytes(b"keep" * 1000)
    d = tmp_path / "cache"
    d.mkdir()
    _fill(d, 20)
    (d / "notes.txt").write_bytes(b"y" * 5000)
    sub = d / "sub"
    sub.mkdir()
    (sub / "k999-cache").write_bytes(b"z" * 5000)
    (sub / "other.bin").write_bytes(b"z" * 5000)
    (d / "link-cache").symlink_to(target_file)
    os.utime(target_file, (1, 1))  # stat() follows the link, so age the target
    jax_cache.trim_cache(d, 1)
    assert not list(d.glob("k0*-cache"))
    assert not (d / "link-cache").exists() and not (d / "link-cache").is_symlink()
    assert target_file.read_bytes() == b"keep" * 1000
    assert (d / "notes.txt").exists() and (d / ".tengri-trim.lock").exists()
    assert (sub / "k999-cache").exists() and (sub / "other.bin").exists()


def test_compile_survives_entry_deleted_between_exists_and_read(monkeypatch, tmp_path):
    """JAX's uncapped get() is exists() then read_bytes(); a trim in between is a miss."""
    import pathlib
    import warnings

    from jax._src import compilation_cache as cc

    monkeypatch.setattr(jax_cache, "_ENABLED_DIR", None)
    monkeypatch.delenv("TENGRI_DISABLE_JAX_CACHE", raising=False)
    monkeypatch.setenv("TENGRI_JAX_CACHE_MAX_GB", "2")
    jax_cache.enable_persistent_cache(tmp_path, min_compile_time_secs=0)
    cc.reset_cache()

    def f(x):
        return x * 3.0 + 1.0

    jax.jit(f)(1.0).block_until_ready()  # writes the entry
    assert list(tmp_path.glob("*-cache"))
    jax.clear_caches()

    real_exists, hit = pathlib.Path.exists, []

    def exists_then_trim(self):
        ok = real_exists(self)
        if ok and self.name.endswith("-cache") and not hit:
            hit.append(self)
            for q in tmp_path.glob("*-*"):  # what an expired-entry trim does
                q.unlink()
        return ok

    monkeypatch.setattr(pathlib.Path, "exists", exists_then_trim)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = jax.jit(f)(2.0).block_until_ready()
    assert hit and float(out) == 7.0
    assert any("Error reading persistent compilation cache" in str(x.message) for x in w)


def _fill_uncapped(d, n, age_s=3600):
    """Entries as uncapped JAX writes them: ``-cache`` only, ``i`` s apart, ``age_s`` old."""
    base = time.time() - age_s
    for i in range(n):
        p = d / f"k{i:03d}-cache"
        p.write_bytes(b"x" * ENTRY)
        os.utime(p, (base + i, base + i))


def test_import_trims_entries_jax_wrote_without_atime_markers(monkeypatch, tmp_path):
    """Repair must not restamp old entries as just-used and hide them from the trim (#3623)."""
    monkeypatch.setattr(jax_cache, "_ENABLED_DIR", None)
    monkeypatch.delenv("TENGRI_DISABLE_JAX_CACHE", raising=False)
    _fill_uncapped(tmp_path, 40)  # 40 000 B, no markers, an hour old
    jax_cache.enable_persistent_cache(tmp_path, max_size_bytes=30_000)
    assert jax_cache.cache_size_bytes(tmp_path) <= 24_000
    survivors = {p.name for p in tmp_path.glob("k*-cache")}
    assert "k000-cache" not in survivors and "k039-cache" in survivors


def test_repaired_marker_carries_the_artifacts_mtime(tmp_path):
    _fill_uncapped(tmp_path, 3)
    assert jax_cache.repair_orphaned_atimes(tmp_path) == 3
    for i in range(3):
        cache, marker = tmp_path / f"k{i:03d}-cache", tmp_path / f"k{i:03d}-atime"
        stamp = int.from_bytes(marker.read_bytes(), "little")
        assert stamp == cache.stat().st_mtime_ns == marker.stat().st_mtime_ns


def test_repair_reports_at_info_not_above(tmp_path, caplog, monkeypatch):
    """Orphans are routine under shared caches: the repair is an INFO, never a warning."""
    # Any earlier logging.config.dictConfig() (default disable_existing_loggers=True)
    # disables this already-created logger, and caplog.at_level does not undo that (#4126).
    monkeypatch.setattr(jax_cache.logger, "disabled", False)
    _fill_uncapped(tmp_path, 3)
    with caplog.at_level(logging.INFO, logger="tengri.utils.jax_cache"):
        assert jax_cache.repair_orphaned_atimes(tmp_path) == 3
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
    infos = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(infos) == 1
    assert "Repaired 3" in infos[0].getMessage()


def test_import_tengri_prints_nothing_about_a_repair(monkeypatch, tmp_path):
    """A shared-cache orphan must not reach a notebook's stderr at import (#1661)."""
    _fill_uncapped(tmp_path, 1)
    proc = subprocess.run(
        [sys.executable, "-c", "import tengri"],
        capture_output=True,
        text=True,
        env={**os.environ, "TENGRI_JAX_CACHE_DIR": str(tmp_path)},
    )
    assert "Repaired" not in proc.stdout
    assert "Repaired" not in proc.stderr
