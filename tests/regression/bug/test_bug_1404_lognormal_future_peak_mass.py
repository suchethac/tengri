# SPDX-License-Identifier: BSD-3-Clause
"""A log-normal history whose peak lies after the observation epoch forms its declared mass.

Its shape, ``exp(-(ln T - mu)**2 / (2 sigma**2)) / T``, is below 1e-40 at every lookback time
when the peak is far in the future and narrow, and the rescaling to the declared mass then
divided by a floor instead of the integral.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.stellar.sfh.mean_sfh import formed_mass, lognormal

pytestmark = pytest.mark.regression_bug

AGE = 0.94e9  # age of the universe at z = 6 [yr]
T_LOOKBACK = jnp.concatenate([jnp.zeros(1), jnp.geomspace(1e5, AGE, 400)])


def _mass(peak, width, dtype=jnp.float64):
    t = T_LOOKBACK.astype(dtype)
    return formed_mass(lognormal(t, 0.0, peak, width, AGE), t)


@pytest.mark.parametrize("peak", [0.5e9, 5e9, 12e9])
@pytest.mark.parametrize("width", [0.05, 0.3])
def test_the_declared_mass_forms(peak, width):
    assert float(_mass(peak, width)) == pytest.approx(1.0, rel=1e-12)


def test_the_declared_mass_forms_in_float32():
    with jax.enable_x64(False):
        mass = float(_mass(12e9, 0.05, jnp.float32))
    assert mass == pytest.approx(1.0, rel=1e-5)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_a_young_galaxy_inside_the_default_prior(x64):
    """Age 0.5 Gyr, peak 12 Gyr, width 0.1 dex: the mass forms and the gradient is usable.

    The nodes before the galaxy formed lie about 100 above the largest exponent of the
    others, which overflows a single-precision exponential.
    """
    with jax.enable_x64(x64):
        age = 0.5e9
        t = jnp.concatenate([jnp.zeros(1), jnp.geomspace(1e5, 2.0 * age, 400)])
        assert t.dtype == (jnp.float64 if x64 else jnp.float32)

        def mean_age(peak_gyr, width):
            sfr = lognormal(t, 0.0, 1e9 * peak_gyr, width, age)
            return formed_mass(sfr * t / age, t)

        mass = float(formed_mass(lognormal(t, 0.0, 12e9, 0.1, age), t))
        gradient = np.array(jax.grad(mean_age, (0, 1))(12.0, 0.1))
    assert mass == pytest.approx(1.0, rel=1e-12 if x64 else 1e-5)
    assert np.all(np.isfinite(gradient)) and np.all(gradient != 0.0)


@pytest.mark.parametrize("argnum", [0, 1], ids=["peak", "width"])
def test_the_gradient_matches_central_differences(argnum):
    def mean_age(log_peak, log_width):
        sfr = lognormal(T_LOOKBACK, 0.0, jnp.exp(log_peak), jnp.exp(log_width), AGE)
        return formed_mass(sfr * T_LOOKBACK / AGE, T_LOOKBACK)

    at = np.log([12e9, 0.05])
    step = 1e-5 * np.eye(2)[argnum]
    central = (mean_age(*(at + step)) - mean_age(*(at - step))) / 2e-5
    gradient = jax.grad(mean_age, argnum)(*at)
    assert abs(float(central)) > 1e-4  # with no stars formed, both would be about zero
    np.testing.assert_allclose(gradient, central, rtol=1e-5)
