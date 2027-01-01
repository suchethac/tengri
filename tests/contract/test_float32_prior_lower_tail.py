# SPDX-License-Identifier: BSD-3-Clause
"""Float32 prior CDFs keep the lower tail: a -6 sigma latent stays inside the bound."""

import math

import jax
import jax.numpy as jnp
import pytest

from tengri.parameters.priors import Uniform
from tengri.utils.transforms import _norm_cdf, to_bounded

pytestmark = pytest.mark.contract

PHI_MINUS_6 = 0.5 * math.erfc(6.0 / math.sqrt(2.0))  # 9.866e-10


def test_float32_uniform_lower_tail_is_not_rounded_to_bound():
    with jax.enable_x64(False):
        out = float(Uniform(0.0, 1.0).unstandardize(jnp.float32(-6.0)))
        bounded = float(to_bounded(jnp.float32(-6.0), 0.0, 1.0))
    assert math.isclose(out, PHI_MINUS_6, rel_tol=1e-5)
    assert math.isclose(bounded, PHI_MINUS_6, rel_tol=1e-5)


def test_float32_uniform_lower_tail_gradient_is_finite_and_positive():
    with jax.enable_x64(False):
        grad = jax.grad(lambda xi: Uniform(0.0, 1.0).unstandardize(xi))(jnp.float32(-6.0))
    assert jnp.isfinite(grad)
    assert float(grad) > 0.0


def test_float64_norm_cdf_is_the_erf_form_above_the_tail_and_exact_in_it():
    with jax.enable_x64(True):
        x = jnp.linspace(-4.0, 8.0, 3001)
        # Compiled against compiled: eager code rounds differently in the last digits.
        erf_form = jax.jit(lambda x: 0.5 * (1.0 + jax.scipy.special.erf(x / jnp.sqrt(2.0))))
        assert jnp.array_equal(_norm_cdf(x), erf_form(x))
        for tail in (-4.5, -6.0, -8.0):
            exact = 0.5 * math.erfc(-tail / math.sqrt(2.0))
            assert math.isclose(float(_norm_cdf(tail)), exact, rel_tol=1e-13)
