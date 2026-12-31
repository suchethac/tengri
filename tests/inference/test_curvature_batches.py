# SPDX-License-Identifier: BSD-3-Clause
"""``derivatives`` evaluates the Hessian in batches of columns: the result equals
``jax.hessian``, and the compiled program holds the function once at every size (#3884)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.curvature import (
    HESSIAN_MAX_PASSES,
    HESSIAN_MIN_BATCH,
    _hessian_batch,
    derivatives,
)

# Below, at and above one batch; whole and partial last batches; past the size where the
# batch starts to grow.
_SIZES = (1, 3, 4, 5, 13, 16, 64, 67)


def _coupled(v, scale):
    """Scalar with a dense Hessian."""
    return jnp.sum(jnp.sin(v * scale) * jnp.cumsum(v)) + jnp.exp(0.1 * jnp.mean(v))


def _reference(fn, x, *args):
    value, grad = jax.value_and_grad(fn)(x, *args)
    hess = jax.hessian(fn)(x, *args)
    return value, grad, 0.5 * (hess + hess.T)


def _assert_same(got, ref, dtype):
    for g, r in zip(got, ref, strict=True):
        assert g.dtype == r.dtype == dtype
        assert g.shape == r.shape
        atol = 50 * np.finfo(dtype).eps * float(jnp.max(jnp.abs(r)))
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=0.0, atol=atol)


@pytest.mark.parametrize("n_dim", _SIZES)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.float32))
def test_matches_jax_hessian(n_dim, dtype):
    with jax.enable_x64(dtype == jnp.float64):
        x = jax.random.normal(jax.random.PRNGKey(3), (n_dim,), dtype=dtype)
        scale = jnp.asarray(1.7, dtype=dtype)
        _assert_same(derivatives(_coupled, x, scale), _reference(_coupled, x, scale), dtype)


def test_accepts_a_custom_derivative_rule_and_vmap():
    @jax.custom_jvp
    def g(v):
        return jnp.sin(v)

    @g.defjvp
    def _g_jvp(primals, tangents):
        (v,), (t,) = primals, tangents
        return jnp.sin(v), jnp.cos(v) * t

    def f(v):
        return jnp.sum(g(v) * jnp.cumsum(v))

    points = jax.random.normal(jax.random.PRNGKey(5), (3, 5), dtype=jnp.float64)
    _assert_same(
        jax.vmap(lambda p: derivatives(f, p))(points),
        jax.vmap(lambda p: _reference(f, p))(points),
        jnp.float64,
    )


def _sine_count(applied_fn, x):
    return jax.jit(applied_fn).lower(x).as_text().count("stablehlo.sine")


def test_compiled_program_holds_the_function_once():
    """The count of ``sin`` equals that of one forward-over-reverse pass at every size; a
    separate remainder batch or value-and-gradient would add a copy."""

    def f(v):
        return jnp.sum(jnp.sin(v))

    x = jnp.ones(3, dtype=jnp.float64)
    single = _sine_count(lambda v: jax.jvp(jax.value_and_grad(f), (v,), (v,)), x)
    counts = {
        n: _sine_count(lambda v: derivatives(f, v), jnp.ones(n, dtype=jnp.float64)) for n in _SIZES
    }
    assert set(counts.values()) == {single}, counts


def test_batch_is_small_and_passes_are_bounded():
    """At most four columns at once up to 64 parameters, at most 16 passes beyond."""
    for n_dim in range(1, 1025):
        batch = _hessian_batch(n_dim)
        assert batch <= n_dim
        assert -(-n_dim // batch) <= HESSIAN_MAX_PASSES
        if n_dim <= HESSIAN_MIN_BATCH * HESSIAN_MAX_PASSES:
            assert batch <= HESSIAN_MIN_BATCH
