# SPDX-License-Identifier: BSD-3-Clause
"""A Gaussian burst that peaks before the galaxy formed still forms its declared mass.

Its shape, ``exp(-(t - t_peak)**2 / (2 sigma**2))``, underflows to zero at every lookback time
when the peak is narrow and much older than the galaxy. The rescaling to the declared mass then
divides zero by a floor, so the burst forms no mass at all.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.stellar.sfh.mean_sfh import formed_mass, gaussian_burst

pytestmark = pytest.mark.regression_bug

AGE = 5.9e9  # galaxy age [yr]
SIGMA = 1e8  # burst width [yr]
LOG_MASS = 8.0  # log10 of the burst mass [Msun]


def _reference_sfr(t, t_peak, sigma, log_mass):
    """The Gaussian burst written out in numpy, with the trapezoid of ``formed_mass``."""
    shape = np.exp(-0.5 * ((t - t_peak) / sigma) ** 2)
    y = np.concatenate([shape[:1], shape])
    x = np.concatenate([[0.0], t])
    mass = np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return shape * 10.0**log_mass / mass


@pytest.mark.parametrize("t_peak", [9e9, 12e9])
@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_the_declared_mass_forms_when_the_peak_predates_the_galaxy(t_peak, x64):
    with jax.enable_x64(x64):
        t = jnp.logspace(5, np.log10(AGE), 400)
        assert t.dtype == (jnp.float64 if x64 else jnp.float32)
        mass = float(formed_mass(gaussian_burst(t, LOG_MASS, t_peak, SIGMA), t))
    assert mass == pytest.approx(10.0**LOG_MASS, rel=1e-5 if x64 else 1e-3)


@pytest.mark.parametrize("t_peak", [9e9, 12e9])
@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_the_mass_weighted_age_has_finite_gradients_when_the_peak_predates_the_galaxy(t_peak, x64):
    with jax.enable_x64(x64):
        t = jnp.logspace(5, np.log10(AGE), 400)

        def mean_age_sum(peak, sigma):
            return formed_mass(gaussian_burst(t, LOG_MASS, peak, sigma) * t, t)

        gradient = np.array(jax.grad(mean_age_sum, (0, 1))(t_peak, SIGMA))
    # grad-assert: finite-only — the mass sits in the oldest node, so the age cannot move
    assert np.all(np.isfinite(gradient))


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_the_gradient_with_the_peak_inside_the_life_is_finite_and_nonzero(x64):
    with jax.enable_x64(x64):
        t = jnp.logspace(5, np.log10(AGE), 400)

        def mean_age_sum(peak):
            return formed_mass(gaussian_burst(t, LOG_MASS, peak, SIGMA) * t, t)

        gradient = float(jax.grad(mean_age_sum)(1e9))
    assert np.isfinite(gradient) and gradient != 0.0


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_a_burst_inside_the_galaxy_life_matches_a_numpy_reference(x64):
    with jax.enable_x64(x64):
        t = jnp.logspace(5, np.log10(AGE), 400)
        sfr = np.asarray(gaussian_burst(t, LOG_MASS, 1e9, SIGMA), dtype=np.float64)
    # The reference uses the same nodes that the code saw, so only the arithmetic differs.
    reference = _reference_sfr(np.asarray(t, dtype=np.float64), 1e9, SIGMA, LOG_MASS)
    # Values far below the peak are zero in float32, so the tolerance is relative to the peak.
    rtol = 1e-10 if x64 else 1e-4
    np.testing.assert_allclose(sfr, reference, rtol=rtol, atol=rtol * reference.max())
