# SPDX-License-Identifier: BSD-3-Clause
"""A ``dense_basis`` history is finite and accurate in float32 over its prior.

The kernel matrix of the interpolation has entries of order 1, so the 1e-8 that
steadies its factorization in float64 is lost in float32, and about a third of
the prior draws came back NaN (#1404).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.stellar.sfh import dense_basis as db

pytestmark = pytest.mark.contract

AGE_YR = np.geomspace(1e6, 1.3e10, 128)
N_DRAWS = 200


def _draws():
    """Prior draws of the ``dense_basis`` parameters, as float64 arrays."""
    u = np.random.default_rng(1404).uniform(0.001, 0.999, (5, N_DRAWS))
    return {
        "log_total_mass": 8.0 + 4.0 * u[0],
        "log_sfr_inst": -2.0 + 5.0 * u[1],
        "tx_z_0": u[2],
        "tx_z_1": u[3],
        "tx_z_2": u[4],
    }


def _sfr_and_grad(dtype, age_universe_yr):
    """SFR [Msun/yr], shape (n_draws, n_age), and the gradients of its scaled mean."""

    def sfr(p):
        return db.dense_basis_latent(
            jnp.asarray(AGE_YR, dtype), age_universe_yr=jnp.asarray(age_universe_yr, dtype), **p
        )

    def scaled_mean(p):
        return jnp.mean(sfr(p) / 10 ** (p["log_total_mass"] - 9.0))

    p = {k: jnp.asarray(v, dtype) for k, v in _draws().items()}
    values = jax.jit(jax.vmap(sfr))(p)
    grads = jax.jit(jax.vmap(jax.grad(scaled_mean)))(p)
    assert values.dtype == dtype
    return np.asarray(values, float), {k: np.asarray(g, float) for k, g in grads.items()}


@pytest.mark.parametrize("age_universe_yr", [1.35e10, 6e9, 1.2e9])
def test_float32_prior_draws_are_finite_and_follow_float64(age_universe_yr):
    reference, _ = _sfr_and_grad(jnp.float64, age_universe_yr)
    with jax.enable_x64(False):
        values, grads = _sfr_and_grad(jnp.float32, age_universe_yr)

    assert np.isfinite(values).all()
    for name, grad in grads.items():
        assert np.isfinite(grad).all(), name
        assert (grad != 0).any(), name
    # Measured median 1.3-1.4 %; a diagonal term of 1e-6 gives 3-5 %.
    deviation = np.abs(values - reference).max(axis=1) / reference.max(axis=1)
    assert np.median(deviation) < 0.025
