# SPDX-License-Identifier: BSD-3-Clause
"""The escape-and-dust factor keeps its full slope at the bounds of f_esc + f_dust (#4415)."""

import jax
import jax.numpy as jnp
import pytest

from tengri.components.nebular._recombination_coeffs import lyc_dust_escape_factor

pytestmark = pytest.mark.gradient

STEP = 1e-7


@pytest.mark.parametrize("argnum", [0, 1], ids=["f_esc", "f_dust"])
@pytest.mark.parametrize(
    ("f_esc", "f_dust", "step"), [(0.0, 0.0, STEP), (0.25, 0.25, STEP), (0.5, 0.5, -STEP)]
)
def test_gradient_is_the_slope_inside_the_bounds(f_esc, f_dust, step, argnum):
    args = [f_esc, f_dust]
    moved = list(args)
    moved[argnum] += step
    slope = (lyc_dust_escape_factor(*moved) - lyc_dust_escape_factor(*args)) / step
    grad = jax.grad(lyc_dust_escape_factor, argnums=argnum)(*args)
    assert float(grad) == pytest.approx(float(slope), rel=1e-4)


@pytest.mark.parametrize(("f_esc", "f_dust"), [(-0.1, 0.0), (0.6, 0.5)])
def test_gradient_is_zero_outside_the_bounds(f_esc, f_dust):
    assert jax.grad(lyc_dust_escape_factor, argnums=(0, 1))(f_esc, f_dust) == (0.0, 0.0)


def test_values_do_not_change_when_the_sum_is_clipped_first():
    total = jnp.linspace(-0.5, 1.5, 201)
    clipped = lyc_dust_escape_factor(jnp.clip(total, 0.0, 1.0), 0.0)
    assert (lyc_dust_escape_factor(total, 0.0) == clipped).all()
