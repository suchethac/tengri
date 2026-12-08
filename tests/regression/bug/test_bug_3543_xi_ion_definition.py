# SPDX-License-Identifier: BSD-3-Clause
"""Regression for #3543: xi_ion must be Q_H / L_nu [Hz/erg], not Q_H / (nu L_nu).

The helper divided by ``nu_1500 * L_nu``, which has units 1/erg; the published
value was 15.3 dex too small (nu_1500 = c / 1500 A ~ 2.0e15 Hz).
"""

import jax.numpy as jnp
import pytest

from tengri.utils.scale import pow10

pytestmark = pytest.mark.regression_bug


def test_xi_ion_is_q_h_over_l_nu_not_nu_l_nu():
    """xi_ion * L_nu(FUV) must return Q_H exactly (units Hz/erg * erg/s/Hz = photons/s)."""
    from tengri.utils.sed_quantities import compute_fuv_flux, compute_xi_ion_from_log_qh

    wave = jnp.array([500.0, 900.0, 1000.0, 1200.0, 1500.0, 1700.0, 1800.0, 2500.0])
    sed = jnp.array([1e27, 1e27, 3e28, 3e28, 3e28, 3e28, 1e27, 1e27])
    log_q_h = 53.0

    fuv = compute_fuv_flux(sed, wave)
    xi_ion = compute_xi_ion_from_log_qh(jnp.asarray(log_q_h), sed, wave)

    assert float(xi_ion) == pytest.approx(float(pow10(log_q_h) / fuv), rel=1e-6)
    assert float(xi_ion * fuv) == pytest.approx(float(pow10(log_q_h)), rel=1e-6)
