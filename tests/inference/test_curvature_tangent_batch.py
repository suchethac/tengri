# SPDX-License-Identifier: BSD-3-Clause
"""``derivatives(..., tangent_batch=k)`` returns the same value, gradient and Hessian as the
full ``jacfwd`` path, and the MAP stationarity certificate (which chunks the tangents) agrees
with a certificate built from the unchunked Hessian (#3884)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.curvature import derivatives
from tengri.inference.map_stationarity import stationarity

pytestmark = pytest.mark.slow

_D = 7


def _fn_and_data():
    rng = np.random.default_rng(0)
    a_mat = rng.normal(size=(_D, _D))  # not symmetric: the Hessian symmetrizes it
    a_vec = rng.normal(size=_D)

    def fn(x, data):
        mat, vec = data
        return jnp.sum(jnp.sin(x * vec)) + 0.5 * x @ mat @ x + jnp.exp(0.1 * jnp.sum(x))

    return fn, (jnp.asarray(a_mat), jnp.asarray(a_vec))


def _point():
    return jax.random.normal(jax.random.PRNGKey(0), (_D,), dtype=jnp.float64)


@pytest.mark.parametrize("batch", [1, 3, 4, 7, 10])
def test_tangent_batch_matches_jacfwd(batch):
    fn, data = _fn_and_data()
    x = _point()
    ref = derivatives(fn, x, data)
    got = derivatives(fn, x, data, tangent_batch=batch)
    for r, g in zip(ref, got, strict=True):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-12, atol=0.0)
    full = jax.hessian(lambda v: fn(v, data))(x)
    np.testing.assert_allclose(np.asarray(got[2]), np.asarray(0.5 * (full + full.T)), rtol=1e-12)


def test_stationarity_matches_unchunked_certificate():
    fn, data = _fn_and_data()
    x = _point()
    _, grad, hess = derivatives(fn, x, data)
    w, v = jnp.linalg.eigh(hess)
    positive = w > 0
    expected = 0.5 * jnp.sum(
        jnp.where(positive, (v.T @ grad) ** 2 / jnp.where(positive, w, 1.0), 0.0)
    )
    got = stationarity(fn, x, data)
    np.testing.assert_allclose(got.decrement, float(expected), rtol=1e-10)
    assert got.positive_definite == bool(jnp.all(positive))
