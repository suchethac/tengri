# SPDX-License-Identifier: BSD-3-Clause
"""Truncated ionspec cache is a miss, and a failed result write keeps the old file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tengri.components.nebular import ionizing_spectrum as ion

pytestmark = pytest.mark.regression_bug

GOOD = b"good previous content\n"


def _grids(n_met=2, n_age=3, n_wave=64):
    wave = np.linspace(100.0, 10000.0, n_wave)
    lgmet = np.linspace(-2.0, 0.0, n_met)
    flux = np.ones((n_met, n_age, n_wave))
    return wave, flux, lgmet


def _cache_path(key) -> Path:
    return ion._ionspec_disk_cache_dir() / f"{ion._fingerprint_hash(key)}.npz"


@pytest.mark.parametrize("size", [0, 10])
def test_truncated_ionspec_cache_is_a_miss_and_is_rebuilt(tmp_path, monkeypatch, size):
    monkeypatch.setattr(ion, "_ionspec_disk_cache_dir", lambda: tmp_path)
    ion._IONSPEC_TABLE_CACHE.clear()
    try:
        wave, flux, lgmet = _grids()
        key = ion._ssp_fingerprint(wave, flux, lgmet)
        path = _cache_path(key)
        path.write_bytes(b"\x00" * size)

        # A truncated file is a miss, not a crash.
        assert ion._load_ionspec_disk(key) is None

        # Rebuilding through the public precompute entry point repairs the file.
        result = ion.precompute_ionizing_params_table(wave, flux, lgmet)
        assert np.isfinite(result["logqion_table"]).all()
        assert ion._load_ionspec_disk(key) is not None
    finally:
        ion._IONSPEC_TABLE_CACHE.clear()


def test_partially_written_ionspec_cache_is_a_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(ion, "_ionspec_disk_cache_dir", lambda: tmp_path)
    wave, flux, lgmet = _grids()
    key = ion._ssp_fingerprint(wave, flux, lgmet)
    ion._store_ionspec_disk(
        key,
        {
            "ionspec_table": np.zeros(3),
            "logqion_table": np.zeros(3),
            "n_met": 2,
            "n_age": 3,
        },
    )
    path = _cache_path(key)
    data = path.read_bytes()
    path.write_bytes(data[: max(1, len(data) // 2)])

    assert ion._load_ionspec_disk(key) is None


def test_fitresult_save_failure_mid_write_keeps_old_file(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    from tengri.results import FitRecord, FitResult

    class _WriterDied(RuntimeError):
        pass

    def _partial_then_die(target):
        Path(target).write_bytes(b"partial bytes")
        raise _WriterDied("writer died mid-write")

    monkeypatch.setattr(h5py, "File", lambda path, *a, **k: _partial_then_die(path))
    target = tmp_path / "result.h5"
    target.write_bytes(GOOD)
    rec = FitRecord.capture(wall_time_seconds=1.0, random_seed=7)
    result = FitResult(inner={"samples": {"param": np.array([1.0, 2.0])}}, record=rec)

    with pytest.raises(_WriterDied):
        result.save(str(target))

    assert target.read_bytes() == GOOD
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]
