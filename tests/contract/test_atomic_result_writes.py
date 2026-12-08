# SPDX-License-Identifier: BSD-3-Clause
"""Result and cache writers publish through atomic_path.

A writer that opens its final path directly destroys the previous good file
before the new bytes are complete, and leaves a truncated file behind when the
process dies or the disk fills. Each site below writes to a temporary file
beside the target and renames it on success, so a write that raises keeps the
old file and leaves no temporary file in the directory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.contract

GOOD = b"good previous content\n"


class _WriterDied(RuntimeError):
    """Stands in for a crash or a full disk part way through a write."""


def _partial_then_die(target) -> None:
    Path(target).write_bytes(b"partial bytes")
    raise _WriterDied("writer died mid-write")


def _seed_target(directory: Path, name: str) -> Path:
    target = directory / name
    target.write_bytes(GOOD)
    return target


def _assert_old_file_kept(target: Path) -> None:
    assert target.read_bytes() == GOOD
    assert sorted(p.name for p in target.parent.iterdir()) == [target.name]


def test_save_filter_failed_write_keeps_old_curve(tmp_path, monkeypatch):
    from tengri.observation.filters import _save_filter

    target = _seed_target(tmp_path, "F_test.dat")
    monkeypatch.setattr(np, "savetxt", lambda fname, *a, **k: _partial_then_die(fname))

    with pytest.raises(_WriterDied):
        _save_filter(target, np.arange(3.0), np.ones(3))

    _assert_old_file_kept(target)


def test_save_filter_round_trip(tmp_path):
    from tengri.observation.filters import _save_filter

    target = tmp_path / "F_test.dat"
    wave = np.array([1.0, 2.0, 3.0])
    trans = np.array([0.1, 0.5, 0.2])

    _save_filter(target, wave, trans)

    np.testing.assert_allclose(np.loadtxt(target), np.column_stack([wave, trans]), rtol=1e-6)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["F_test.dat"]


def _fit_result():
    import numpy as np

    from tengri.results import FitRecord, FitResult

    rec = FitRecord.capture(wall_time_seconds=1.0, random_seed=7)
    return FitResult(inner={"samples": {"param": np.array([1.0, 2.0])}}, record=rec)


def test_fitresult_save_failed_write_keeps_old_file(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")

    target = _seed_target(tmp_path, "result.h5")
    monkeypatch.setattr(h5py, "File", lambda path, *a, **k: _partial_then_die(path))

    with pytest.raises(_WriterDied):
        _fit_result().save(str(target))

    _assert_old_file_kept(target)


def test_fitresult_save_round_trip(tmp_path):
    pytest.importorskip("h5py")
    from tengri.results import FitResult

    target = tmp_path / "result.h5"
    _fit_result().save(str(target))

    loaded = FitResult.load(str(target))
    assert loaded.record.random_seed == 7
    assert sorted(p.name for p in tmp_path.iterdir()) == ["result.h5"]


def _sbi_data():
    import jax.numpy as jnp

    return {
        "theta": jnp.array([[1.0, 2.0], [3.0, 4.0]]),
        "x": jnp.array([[10.0, 20.0], [30.0, 40.0]]),
        "param_names": ["dust_tau_bc", "met_logzsol"],
        "x_type": "photometry",
    }


def test_sbi_training_data_failed_write_keeps_old_file(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    from tengri.inference.backends.sbi import save_sbi_training_data

    target = _seed_target(tmp_path, "sbi.h5")
    monkeypatch.setattr(h5py, "File", lambda path, *a, **k: _partial_then_die(path))

    with pytest.raises(_WriterDied):
        save_sbi_training_data(_sbi_data(), str(target))

    _assert_old_file_kept(target)


def test_sbi_training_data_round_trip(tmp_path):
    pytest.importorskip("h5py")
    from tengri.inference.backends.sbi import load_sbi_training_data, save_sbi_training_data

    target = tmp_path / "sbi.h5"
    save_sbi_training_data(_sbi_data(), str(target))

    loaded = load_sbi_training_data(str(target))
    assert loaded["param_names"] == ["dust_tau_bc", "met_logzsol"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sbi.h5"]


@pytest.mark.parametrize(("name", "module_name"), [("out.yaml", "yaml"), ("out.json", "json")])
def test_save_config_failed_write_keeps_old_file(tmp_path, monkeypatch, name, module_name):
    from tengri.config import serialize

    if module_name == "yaml":
        pytest.importorskip("yaml")
    target = _seed_target(tmp_path, name)
    module = getattr(serialize, module_name)
    monkeypatch.setattr(module, "dump", lambda obj, fp, **k: _partial_then_die(fp.name))

    with pytest.raises(_WriterDied):
        serialize.save_config_to_file({"a": 1.0}, target)

    _assert_old_file_kept(target)


@pytest.mark.parametrize("name", ["out.yaml", "out.json"])
def test_save_config_round_trip(tmp_path, name):
    from tengri.config.serialize import load_config_from_file, save_config_to_file

    if name.endswith(".yaml"):
        pytest.importorskip("yaml")
    target = tmp_path / name
    save_config_to_file({"a": 1.0}, target)

    assert load_config_from_file(target) == {"a": 1.0}
    assert sorted(p.name for p in tmp_path.iterdir()) == [name]
