# SPDX-License-Identifier: BSD-3-Clause
"""A table build whose cache write fails warns once and returns the same table (#4088).

The write used to be dropped without a message when the directory was read-only or full,
and to crash the build when the directory could not be created.
"""

from __future__ import annotations

import errno
import warnings

import numpy as np
import pytest

from tengri.components.nebular import ionizing_spectrum as ion
from tengri.components.stellar.sps import precompute as pc
from tengri.utils import precomp_cache
from tengri.utils.filter_convention import FilterConvention

pytestmark = pytest.mark.regression_bug


@pytest.fixture(autouse=True)
def _cache_on(monkeypatch):
    monkeypatch.delenv("TENGRI_DISABLE_PRECOMP_CACHE", raising=False)
    monkeypatch.setattr(precomp_cache, "_WARNED_DIRS", set())


def _build(ssp):
    """Build a small z-table; return it with the cache warnings it gave."""
    wave = np.linspace(4000.0, 5000.0, 51)
    trans = np.where((wave > 4100) & (wave < 4900), 1.0, 0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = pc.precompute_photometry_ztable(
            ssp, [wave], [trans], n_z=3, z_max=1.0, convention=FilterConvention.BESSELL
        )
    return table, [str(w.message) for w in caught if "not writable" in str(w.message)]


def _uncreatable(tmp_path, monkeypatch):
    # A parent that is a file fails for root too, unlike a permission bit.
    (tmp_path / "file").write_text("")
    return tmp_path / "file" / "cache"


def _full_disk(tmp_path, monkeypatch):
    def write_partial_then_fail(path, **_arrays):
        with open(path, "wb") as fh:
            fh.write(b"partial table bytes")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(np, "savez", write_partial_then_fail)
    return tmp_path


@pytest.mark.parametrize("fault", [_uncreatable, _full_disk])
def test_failed_ztable_write_warns_once_and_returns_the_table(
    fault, synthetic_ssp_wide, tmp_path, monkeypatch
):
    monkeypatch.setenv("TENGRI_DISABLE_PRECOMP_CACHE", "1")
    expected, _ = _build(synthetic_ssp_wide)
    monkeypatch.delenv("TENGRI_DISABLE_PRECOMP_CACHE")

    cache_dir = fault(tmp_path, monkeypatch)
    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", str(cache_dir))
    table, first = _build(synthetic_ssp_wide)
    _, second = _build(synthetic_ssp_wide)

    assert len(first) == 1 and str(cache_dir) in first[0]
    assert second == []
    assert not list(tmp_path.glob("**/*ztable*"))
    for name in expected._fields:
        np.testing.assert_array_equal(getattr(table, name), getattr(expected, name), err_msg=name)


def test_ztable_write_succeeds_in_a_new_directory(synthetic_ssp_wide, tmp_path, monkeypatch):
    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", str(tmp_path / "new" / "cache"))
    _, messages = _build(synthetic_ssp_wide)
    assert messages == []
    assert len(list((tmp_path / "new" / "cache").glob("ztable_*.npz"))) == 1


@pytest.mark.parametrize("fault", [_uncreatable, _full_disk])
def test_failed_ionspec_write_warns_once(fault, tmp_path, monkeypatch):
    cache_dir = fault(tmp_path, monkeypatch)
    monkeypatch.setenv("TENGRI_JAX_CACHE_DIR", str(cache_dir))
    wave = np.linspace(100.0, 10000.0, 64)
    lgmet = np.linspace(-2.0, 0.0, 2)
    messages = []
    for _ in range(2):
        monkeypatch.setattr(ion, "_IONSPEC_TABLE_CACHE", type(ion._IONSPEC_TABLE_CACHE)())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = ion.precompute_ionizing_params_table(wave, np.ones((2, 3, 64)), lgmet)
        assert np.isfinite(result["logqion_table"]).all()
        messages.append([str(w.message) for w in caught if "Precompute cache" in str(w.message)])
    assert len(messages[0]) == 1 and "ionspec_tables" in messages[0][0]
    assert messages[1] == []
