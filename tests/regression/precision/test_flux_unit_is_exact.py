# SPDX-License-Identifier: BSD-3-Clause
"""The flux unit of a float32 fit is an exact power of two on the public flux (Refs #1388).

A fit compares its own prediction with data that often come from the public one. Any rounding
difference between the two is common to every pixel and is multiplied by the signal-to-noise
ratio, so the two must agree bit for bit.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.cosmology import luminosity_distance
from tengri.utils.physics_constants import TEN_PC_CM
from tengri.utils.scale import (
    FLUX_UNIT_LOG2_F32,
    SED_UNIT_LOG10_F32,
    apply_flux_scale,
    unit_distance,
)

pytestmark = pytest.mark.regression_bug

_REDSHIFTS = np.concatenate([[0.0], np.geomspace(1e-3, 15.0, 60)])
#: Luminosity densities in the float32 SED unit, over two decades around 1e30 erg/s/Hz.
_LNU = np.linspace(0.05, 5.0, 64)


def _flux(lnu, z, dl_cm, flux_unit_log2):
    distance = unit_distance(dl_cm, SED_UNIT_LOG10_F32, flux_unit_log2)
    return apply_flux_scale(lnu, z, distance)


@pytest.mark.parametrize("compiled", [False, True])
def test_scored_flux_is_the_public_flux_times_a_power_of_two(compiled):
    """Bit for bit in float32, at 61 redshifts and at 10 pc, eager and compiled."""
    with jax.enable_x64(False):
        flux = jax.jit(_flux, static_argnums=3) if compiled else _flux
        lnu = jnp.asarray(_LNU, jnp.float32)
        for z in _REDSHIFTS:
            d = jnp.float32(TEN_PC_CM if z == 0.0 else float(luminosity_distance(z)))
            public = np.asarray(flux(lnu, jnp.float32(z), d, 0), dtype=np.float64)
            scored = np.asarray(flux(lnu, jnp.float32(z), d, FLUX_UNIT_LOG2_F32), dtype=np.float64)
            assert np.all(public > 0.0)
            np.testing.assert_array_equal(scored, public * 2.0**FLUX_UNIT_LOG2_F32)


def test_redshift_gradient_survives_a_large_cotangent():
    """A misfit gradient of 1e10 per scored flux reaches the redshift finite and correct."""
    z = 0.05
    d = float(luminosity_distance(z))

    def total(redshift, lnu):
        return 1e10 * jnp.sum(_flux(lnu, redshift, d, FLUX_UNIT_LOG2_F32))

    with jax.enable_x64(False):
        got = float(jax.grad(total)(jnp.float32(z), jnp.asarray(_LNU, jnp.float32)))
    want = float(jax.grad(total)(jnp.float64(z), jnp.asarray(_LNU, jnp.float64)))
    assert np.isfinite(got) and got != 0.0
    assert got == pytest.approx(want, rel=1e-4)
