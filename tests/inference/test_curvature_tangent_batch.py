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


_SIZES = (3, 4, 5, 13, 16)
_TANGENT_BATCH = 4


def _stablehlo_sine_count(applied_fn, x):
    return jax.jit(applied_fn).lower(x).as_text().count("stablehlo.sine")


def test_tangent_batch_compiles_fn_once_for_every_size():
    """The compiled program holds ``fn`` once: the count of its ``sin`` does not depend
    on ``n_dim`` (a remainder batch would add a copy) and is not above that of a single
    forward-over-reverse pass."""

    def f(v):
        return jnp.sum(jnp.sin(v))

    counts = []
    for n_dim in _SIZES:
        x = jnp.ones(n_dim, dtype=jnp.float64)
        counts.append(
            _stablehlo_sine_count(lambda v: derivatives(f, v, tangent_batch=_TANGENT_BATCH), x)
        )
    reference = _stablehlo_sine_count(lambda v: jax.jvp(jax.value_and_grad(f), (x,), (x,)), x)
    assert len(set(counts)) == 1, counts
    assert counts[0] <= reference


@pytest.mark.parametrize("n_dim", _SIZES)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.float32))
def test_tangent_batch_matches_none_in_float32_and_float64(n_dim, dtype):
    # f couples the parameters, so the Hessian has off-diagonal entries.
    def f(v):
        return jnp.sum(jnp.sin(v) * jnp.cumsum(v))

    x = jax.random.normal(jax.random.PRNGKey(3), (n_dim,), dtype=dtype)
    with jax.enable_x64(dtype == jnp.float64):
        ref_value, ref_grad, ref_hess = derivatives(f, x)
        got_value, got_grad, got_hess = derivatives(f, x, tangent_batch=_TANGENT_BATCH)
        for ref, got in ((ref_value, got_value), (ref_grad, got_grad), (ref_hess, got_hess)):
            assert ref.dtype == dtype
            assert got.dtype == dtype
            scale = float(jnp.max(jnp.abs(ref)))
            np.testing.assert_allclose(
                np.asarray(got),
                np.asarray(ref),
                rtol=0.0,
                atol=50 * np.finfo(dtype).eps * scale,
            )


@pytest.mark.parametrize("scale", (0.5, 1.0, 2.5))
def test_tangent_batch_passes_extra_args(scale):
    def f(v, scale):
        return jnp.sum(jnp.sin(v * scale))

    x = jax.random.normal(jax.random.PRNGKey(4), (7,), dtype=jnp.float64)
    ref = derivatives(f, x, scale)
    got = derivatives(f, x, scale, tangent_batch=_TANGENT_BATCH)
    for ref_out, got_out in zip(ref, got, strict=True):
        np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-12, atol=0.0)


def test_tangent_batch_accepts_a_custom_derivative_rule():
    @jax.custom_jvp
    def g(v):
        return jnp.sin(v)

    @g.defjvp
    def _g_jvp(primals, tangents):
        (v,), (t,) = primals, tangents
        return jnp.sin(v), jnp.cos(v) * t

    x = jax.random.normal(jax.random.PRNGKey(5), (5,), dtype=jnp.float64)

    def f(v):
        return jnp.sum(g(v) * jnp.cumsum(v))

    ref = derivatives(f, x)
    got = derivatives(f, x, tangent_batch=_TANGENT_BATCH)
    for ref_out, got_out in zip(ref, got, strict=True):
        np.testing.assert_allclose(
            np.asarray(got_out), np.asarray(ref_out), rtol=1e-12, atol=1e-13
        )
