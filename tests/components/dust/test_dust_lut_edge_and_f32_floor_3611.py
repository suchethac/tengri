# SPDX-License-Identifier: BSD-3-Clause
r"""Dust LUT edges hold their value, and a zero IR emission stays finite in float32 (#3611).

(a) The energy-balance bracket holds the edge node's value one or more grid
spacings past either end of the optical-depth grid. Returning zero weights
there would send the whole intrinsic luminosity to absorption.

(b) With float32 inputs and an all-zero IR SED, the emergent IR luminosity and
its gradient with respect to the diffuse transmission stay finite.
"""

import jax
import jax.numpy as jnp
import pytest

from tengri.components.dust.emission._component_base import _apply_diffuse_screen
from tengri.components.dust.energy_balance_precompute import _interp_bracket

pytestmark = pytest.mark.regression_bug


def _interp(grid, values, x):
    """``values`` interpolated on ``grid`` through the bracket."""
    i0, w = _interp_bracket(grid, x)
    return jnp.dot(w, jax.lax.dynamic_slice(values, (i0,), w.shape))


@pytest.mark.parametrize("n_nodes", [2, 9])
@pytest.mark.parametrize("k_spacings", [1, 2, 5])
def test_bracket_holds_edge_value_beyond_tau_grid(n_nodes, k_spacings):
    grid = jnp.linspace(0.0, 2.0, n_nodes)
    values = jnp.linspace(0.5, 0.9, n_nodes)
    dx = grid[1] - grid[0]

    top = _interp(grid, values, grid[-1])
    bottom = _interp(grid, values, grid[0])
    assert float(top) == pytest.approx(0.9)
    assert float(_interp(grid, values, grid[-1] + k_spacings * dx)) == pytest.approx(float(top))
    assert float(_interp(grid, values, grid[0] - k_spacings * dx)) == pytest.approx(float(bottom))


@pytest.mark.parametrize("n_nodes", [2, 9])
def test_bracket_edge_derivative_is_zero_outside_and_finite(n_nodes):
    grid = jnp.linspace(0.0, 2.0, n_nodes)
    values = jnp.linspace(0.5, 0.9, n_nodes)
    dx = grid[1] - grid[0]

    def f(x):
        return _interp(grid, values, x)

    for x in (grid[-1] + 2 * dx, grid[0] - 2 * dx):
        g = float(jax.grad(f)(x))
        assert g == 0.0


def test_zero_ir_emission_keeps_log_luminosity_and_gradient_finite_in_float32():
    with jax.enable_x64(False):
        n = 16
        wave = jnp.logspace(2.0, 5.0, n, dtype=jnp.float32)
        sed = jnp.zeros(n, dtype=jnp.float32)
        log_l_ir = jnp.asarray(43.0, dtype=jnp.float32)
        t_diff = jnp.full(n, 0.5, dtype=jnp.float32)

        def log_l_emergent(transmission):
            _, published = _apply_diffuse_screen(
                sed, {"sed_dust_ir": sed}, transmission, wave, log_l_ir
            )
            return published["log_L_ir_emergent"]

        value = log_l_emergent(t_diff)
        grad = jax.grad(log_l_emergent)(t_diff)

    assert bool(jnp.isfinite(value))
    # grad-assert: finite-only — zero IR SED makes the output independent of transmission
    assert bool(jnp.all(jnp.isfinite(grad)))
