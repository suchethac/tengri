# SPDX-License-Identifier: BSD-3-Clause
r"""The ``dpl`` age integral has no near-jumps as the onset moves (#4366).

:math:`\mathrm{SFR}(T) \propto [(T/\tau)^{\alpha} + (T/\tau)^{-\beta}]^{-1}`
(Carnall et al. 2018, arXiv:1712.04452, Eq. 10) rises as :math:`T^{\beta}` from the
onset, with infinite slope there for ``beta < 1``. On a fixed age grid the integral
then lurched each time the onset passed a grid node.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from tengri.components.stellar.component import _cic_integrand
from tengri.components.stellar.sfh.mean_sfh import dpl

pytestmark = pytest.mark.regression_bug

SSP_AGES_YR = 10.0 ** jnp.linspace(5.5, 10.15, 94)
T_OBS_GYR = 13.0
ALPHA, TAU_YR = 2.0, 5e9
#: Onsets [yr] across ten nodes of the 16x integrand grid, dense enough to land just past them.
ONSETS_YR = np.linspace(7.6e9, 8.2e9, 1201)


def _mean_age_gyr(age_yr, beta, alpha=ALPHA, tau_yr=TAU_YR):
    """Mass-weighted mean lookback age [Gyr] of the integrand the age weights use."""
    kw = dict(alpha=alpha, beta=beta, tau=tau_yr, age=age_yr, log_total_mass=10.0)
    t, sfr = _cic_integrand(SSP_AGES_YR, dpl, kw, dpl, None, T_OBS_GYR)
    return jnp.trapezoid(sfr * t, t) / jnp.trapezoid(sfr, t) / 1e9


def _exact_mean_age_gyr(age_yr, beta):
    """The same mean by adaptive quadrature, in ``u = T**(1 + beta)`` (no singular slope)."""
    p = 1.0 + beta

    def moment(k):
        def f(u):
            time_yr = u ** (1.0 / p) * TAU_YR
            x = time_yr / TAU_YR
            # SFR dT = x**beta / (1 + x**(alpha + beta)) dT, and x**beta dx = du / p
            return (age_yr - time_yr) ** k / (1.0 + x ** (ALPHA + beta))

        return quad(f, 0.0, (age_yr / TAU_YR) ** p, epsabs=0.0, epsrel=1e-11)[0]

    return moment(1) / moment(0) / 1e9


@pytest.mark.parametrize("beta", [0.1, 0.34, 1.5])
def test_mean_age_matches_quadrature_at_every_onset(beta):
    onsets = ONSETS_YR[::40]
    got = np.asarray(jax.vmap(lambda a: _mean_age_gyr(a, beta))(onsets))
    exact = np.array([_exact_mean_age_gyr(a, beta) for a in onsets])
    np.testing.assert_allclose(got, exact, rtol=2e-4)


@pytest.mark.parametrize("beta", [0.1, 0.34])
def test_onset_gradient_has_no_spike_at_grid_nodes(beta):
    grad = np.abs(jax.vmap(jax.grad(lambda a: _mean_age_gyr(a, beta)))(ONSETS_YR))
    assert np.all(np.isfinite(grad))
    assert np.all(grad != 0.0)
    assert grad.max() < 1.5 * np.median(grad)


def test_gradient_is_finite_with_the_onset_at_the_big_bang():
    grads = jax.grad(_mean_age_gyr, argnums=(0, 1, 2, 3))(T_OBS_GYR * 1e9, 0.3, ALPHA, TAU_YR)
    assert np.all(np.isfinite(np.asarray(grads)))
    assert np.all(np.asarray(grads) != 0.0)
