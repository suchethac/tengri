# SPDX-License-Identifier: BSD-3-Clause
"""The exact-fold table is filled without changing its stacked representation."""

from __future__ import annotations

import numpy as np
import pytest

import tengri
from tengri.components.igm import _subband_cache, exact_fold
from tengri.utils.band_projection import BandSpec
from tengri.utils.filter_convention import FilterConvention

pytestmark = pytest.mark.contract


def test_preallocated_table_matches_stack_reference(ssp_data_fsps, monkeypatch):
    monkeypatch.setenv("TENGRI_DISABLE_PRECOMP_CACHE", "1")
    _subband_cache.clear_memo()
    phot = tengri.Photometry.from_names(["galex_fuv", "galex_nuv", "sdss_z"])
    filters = tuple(zip(phot.filter_waves, phot.filter_trans, strict=False))
    bands = BandSpec(
        filters=([fw for fw, _ in filters], [ft for _, ft in filters]),
        convention=FilterConvention.BESSELL,
        n_subbands=3,
        lyc_gate=False,
    )
    z_grid = np.array([0.1, 0.5, 1.0, 2.0, 3.0], dtype=np.float64)
    filters_for_host = list(zip(*bands.filters, strict=True))
    wave_rest, templates_T, filter_arrays = exact_fold._host_inputs(
        ssp_data_fsps, filters_for_host
    )
    transmissions = exact_fold._transmission_table("inoue", wave_rest, z_grid)
    folds = [
        exact_fold.subband_fold(
            ssp_data_fsps,
            bands,
            float(z),
            igm_model="inoue",
            transmission=transmission,
            wave_rest=wave_rest,
            templates_T=templates_T,
            filter_arrays=filter_arrays,
        )
        for z, transmission in zip(z_grid, transmissions)
    ]
    expected = np.stack(
        [
            np.stack([getattr(fold, name) for fold in folds])
            for name in exact_fold.SubbandFold._fields
        ]
    )
    actual = exact_fold.subband_fold_table(ssp_data_fsps, bands, z_grid, igm_model="inoue")
    for name, reference in zip(exact_fold.SubbandFold._fields, expected):
        np.testing.assert_array_equal(getattr(actual, name), reference)
    _subband_cache.clear_memo()


def test_empty_z_grid_raises_and_caches_nothing(ssp_data_fsps, monkeypatch, tmp_path):
    monkeypatch.delenv("TENGRI_DISABLE_PRECOMP_CACHE", raising=False)
    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", str(tmp_path))
    _subband_cache.clear_memo()
    phot = tengri.Photometry.from_names(["galex_fuv", "sdss_z"])
    filters = tuple(zip(phot.filter_waves, phot.filter_trans, strict=False))
    bands = BandSpec(
        filters=([fw for fw, _ in filters], [ft for _, ft in filters]),
        convention=FilterConvention.BESSELL,
        n_subbands=3,
        lyc_gate=False,
    )
    empty = np.zeros(0, dtype=np.float64)
    with pytest.raises(ValueError, match="z_grid is empty"):
        exact_fold.subband_fold_table(ssp_data_fsps, bands, empty, igm_model="inoue")
    key = _subband_cache.exact_fold_key(ssp_data_fsps, bands, empty, igm_model="inoue")
    assert _subband_cache.memo_get(key) is None
    assert list(tmp_path.iterdir()) == []
