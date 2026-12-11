# SPDX-License-Identifier: BSD-3-Clause
"""The lattice projection skips the instrument-only group when no component publishes it.

A model whose nebular emission is baked into the SSP grid (nebular type "ssp") publishes no
instrument-only light, so the second lattice pass would project an all-zero array. The skip is
decided from which ``state.derived`` keys exist, a trace-time Python fact, never from values.
Synthetic inputs only: no SSP grid is needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.observation import observation, spectrum as spectrum_module

pytestmark = pytest.mark.contract

_RESOLUTION = 500.0  # Gaussian instrument, R
_DL_CM = 1.0e28
_REDSHIFT = 0.5


@pytest.fixture
def grids():
    wave_rest = jnp.asarray(np.geomspace(1000.0, 10000.0, 2000))
    wave_obs = jnp.asarray(np.geomspace(3000.0, 9000.0, 300))
    sed_rest = jnp.asarray(1e20 * np.exp(-(((wave_rest - 4000.0) / 500.0) ** 2)))
    igm_trans = jnp.asarray(np.linspace(0.5, 1.0, wave_rest.size))
    return wave_rest, wave_obs, sed_rest, igm_trans


@pytest.fixture
def counted(monkeypatch):
    """Wrap the lattice function where observation.py looks it up, and count calls."""
    original = spectrum_module.compute_spectrum_lattice_lsf
    calls = []

    def counting(*args, **kwargs):
        calls.append(kwargs.get("sigma_lib_kms"))
        return original(*args, **kwargs)

    monkeypatch.setattr(spectrum_module, "compute_spectrum_lattice_lsf", counting)
    return original, calls


def _project(state, grids):
    wave_rest, wave_obs, sed_rest, igm_trans = grids
    return observation.project_spectrum_kernel_split(
        state,
        sed_rest,
        igm_trans,
        wave_rest,
        wave_obs,
        _REDSHIFT,
        _DL_CM,
        resolution=_RESOLUTION,
        sigma_lib_kms=0.0,
    )


def test_absent_group_projects_stellar_only_once(grids, counted):
    original, calls = counted
    state = SimpleNamespace(derived={})

    flux = _project(state, grids)

    assert len(calls) == 1
    wave_rest, wave_obs, sed_rest, igm_trans = grids
    expected = original(
        sed_rest,
        wave_rest,
        wave_obs,
        _REDSHIFT,
        _DL_CM,
        resolution=_RESOLUTION,
        span=spectrum_module.point_lattice_span(wave_obs, _REDSHIFT, None, None),
        sigma_lib_kms=0.0,
        sigma_v_kms=0.0,
        igm_rest=igm_trans,
        n_bins=16,
        has_lyc_edge=False,
        conserving=False,
    )
    # The zero instrument-only group, projected explicitly, adds nothing to the stellar flux.
    zero_group = original(
        jnp.zeros_like(sed_rest),
        wave_rest,
        wave_obs,
        _REDSHIFT,
        _DL_CM,
        resolution=_RESOLUTION,
        span=spectrum_module.point_lattice_span(wave_obs, _REDSHIFT, None, None),
        sigma_lib_kms=0.0,
        sigma_v_kms=0.0,
        igm_rest=igm_trans,
        n_bins=16,
        has_lyc_edge=False,
        conserving=False,
    )
    np.testing.assert_array_equal(np.asarray(flux), np.asarray(expected + zero_group))


def test_published_group_projects_both_and_differs(grids, counted):
    _original, calls = counted
    wave_rest = grids[0]
    absent = _project(SimpleNamespace(derived={}), grids)
    calls.clear()

    shock = jnp.asarray(5e19 * np.exp(-(((wave_rest - 6000.0) / 300.0) ** 2)))
    present = _project(SimpleNamespace(derived={"sed_nebular": shock}), grids)

    assert len(calls) == 2
    assert not np.array_equal(np.asarray(present), np.asarray(absent))
