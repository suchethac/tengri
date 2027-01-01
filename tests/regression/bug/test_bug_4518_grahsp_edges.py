# SPDX-License-Identifier: BSD-3-Clause
"""Gradient of the GRAHSP covering factor and Netzer spin at the ends of their range (#4518)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.blocks.grahsp_blocks import grahsp_torus_block
from tengri.components.agn.grahsp.disc import netzer_disc_interp
from tengri.components.agn.grahsp.torus import floor_si_feature

pytestmark = pytest.mark.regression_bug


def _torus_light(fcov):
    wave = jnp.geomspace(1e4, 1e6, 200)  # [Angstrom]
    return jnp.sum(grahsp_torus_block(wave, 11.0, 1.0, agn_grahsp_fcov=fcov, agn_grahsp_si=0.3))


def _disc_light(spin):
    # Bundle index = 8 * spin + 4 * mdot + mass, so the two spins get different slopes.
    native = jnp.array([100.0, 510.0, 1000.0])  # [nm]
    lumin = jnp.stack([jnp.array([1.0 + i, 1.0, 0.5]) for i in range(16)])
    names = tuple(str(i) for i in range(16))
    wave = jnp.array([120.0, 300.0])
    return jnp.sum(
        netzer_disc_interp(wave, 1.0, native, lumin, names, names, names, 7.0, spin, -1.0)
    )


@pytest.mark.parametrize(
    ("light", "edge", "inside"),
    [(_torus_light, 0.0, 1e-4), (_disc_light, 0.0, 1e-4), (_disc_light, 0.998, 0.998 - 1e-4)],
    ids=["fcov-0", "spin-0", "spin-0.998"],
)
def test_gradient_at_the_edge_is_the_one_sided_slope(light, edge, inside):
    slope = float((light(inside) - light(edge)) / (inside - edge))
    assert abs(slope) > 1e-6
    np.testing.assert_allclose(float(jax.grad(light)(edge)), slope, rtol=1e-3)


@pytest.mark.parametrize(("spin", "edge"), [(-0.1, 0.0), (1.1, 0.998)])
def test_spin_outside_the_grid_is_held_at_the_edge(spin, edge):
    assert float(_disc_light(spin)) == float(_disc_light(edge))
    assert float(jax.grad(_disc_light)(spin)) == 0.0


def test_the_si_floor_equals_the_maximum():
    si = jnp.array([-2.0, -1.0, 0.0, 0.5, 0.0])
    torus = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(floor_si_feature(si, torus), jnp.maximum(si, -torus))
