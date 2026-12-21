# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the memory-budgeted default posterior draw chunk (#3373)."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fitter, Fixed, Parameters, SEDModel, Uniform

pytestmark = pytest.mark.contract


def _stub(n_age=93, n_wave=5994):
    ssp = SimpleNamespace(
        ssp_lg_age_gyr=jnp.zeros(n_age),
        ssp_wave=jnp.zeros(n_wave),
    )
    return SimpleNamespace(model=SimpleNamespace(ssp_data=ssp))


def test_auto_posterior_chunk_arithmetic():
    """The chunk divides the byte budget by the live-copy grid size."""
    stub = _stub()
    assert Fitter._auto_posterior_chunk(stub, 200) == 28
    assert Fitter._auto_posterior_chunk(stub, 10) == 10


@pytest.fixture(scope="module")
def small_fitter(synthetic_ssp, simple_observation):
    spec = Parameters(
        mean_sfh_type="dpl",
        sfh_dpl_alpha=Uniform(0.5, 3.0),
        sfh_dpl_beta=Uniform(0.5, 3.0),
        sfh_dpl_tau_gyr=Uniform(1.0, 10.0),
        sfh_dpl_log_total_mass=Uniform(7.0, 12.5),
        met_logzsol=Uniform(-1.5, 0.0),
        dust_tau_bc=Fixed(0.3),
        dust_tau_diff=Fixed(0.2),
        dust_slope=Fixed(-0.7),
        redshift=Fixed(0.1),
    )
    model = SEDModel(spec, synthetic_ssp, observation=simple_observation)
    key = jax.random.PRNGKey(42)
    params = spec.sample(key)
    mock = model.mock(params, snr=20.0, key=key)
    return Fitter(model, mock.flux_obs, mock.noise, data_type="photometry")


def test_chunked_and_unchunked_draws_match(small_fitter):
    """A chunk of 3 draws reproduces the unchunked 8 draws parameter for parameter.

    The two calls compile different vmapped batch sizes, so they are not bitwise
    equal: measured max abs difference 6.94e-15 and max relative difference
    2.69e-14 on a draw near zero. The check uses rtol=atol=1e-14.
    """
    fitter = small_fitter
    map_result = fitter.run("map", n_steps=10, verbose=False)
    pos_dict = fitter._unbounded_from_posterior(map_result)
    chunked = fitter._draw_jit_samples(
        pos_dict,
        jax.random.PRNGKey(0),
        8,
        [],
        posterior_chunk_size=3,
        verbose=False,
    )
    unchunked = fitter._draw_jit_samples(
        pos_dict,
        jax.random.PRNGKey(0),
        8,
        [],
        posterior_chunk_size=8,
        verbose=False,
    )
    assert len(chunked) == len(unchunked) == 8
    for got, want in zip(chunked, unchunked, strict=True):
        assert set(got) == set(want)
        for name in want:
            np.testing.assert_allclose(
                np.asarray(got[name]), np.asarray(want[name]), rtol=1e-14, atol=1e-14
            )
