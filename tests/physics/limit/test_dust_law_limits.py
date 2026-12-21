# SPDX-License-Identifier: BSD-3-Clause
"""Physical limits and monotonicity of every registered dust attenuation law.

A screen with zero optical depth transmits everything. More dust never makes a
wavelength brighter, because transmission is exp(-tau_V k(lambda)) with k >= 0.
The derivative of transmission with respect to tau_V is therefore non-positive
at every wavelength, and it matches a finite difference.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.dust.attenuation import single_component_dust
from tengri.forward.sed_model import _law_probe_kwargs
from tests._dust_laws import every_dust_law
from tests._grad_parity import assert_grad_matches_fd


def _wavelengths() -> jnp.ndarray:
    """Rest-frame grid used by the other per-law dust sweeps (Angstrom)."""
    return jnp.linspace(1000.0, 20000.0, 200)


@pytest.mark.limit
@pytest.mark.parametrize("law_name", every_dust_law())
def test_zero_tau_transmits_everything(law_name):
    """At tau_V = 0 the screen is transparent: T(lambda) = 1 exactly.

    Analytic limit: exp(-0 * k(lambda)) = 1 for any finite k.
    """
    trans = single_component_dust(
        _wavelengths(), tau_v=0.0, law=law_name, **_law_probe_kwargs(law_name)
    )
    np.testing.assert_array_equal(np.asarray(trans), 1.0)


@pytest.mark.bounds
@pytest.mark.parametrize("law_name", every_dust_law())
def test_more_dust_never_brightens(law_name):
    """Transmission is non-increasing in tau_V at every wavelength.

    Bound: T = exp(-tau_V k) with k >= 0 falls as tau_V rises, so adding dust
    cannot raise the emergent flux at any wavelength.
    """
    wave = _wavelengths()
    t_small = np.asarray(
        single_component_dust(wave, tau_v=0.3, law=law_name, **_law_probe_kwargs(law_name))
    )
    t_mid = np.asarray(
        single_component_dust(wave, tau_v=1.0, law=law_name, **_law_probe_kwargs(law_name))
    )
    t_large = np.asarray(
        single_component_dust(wave, tau_v=3.0, law=law_name, **_law_probe_kwargs(law_name))
    )
    assert np.all(t_mid <= t_small), f"{law_name}: T rises from tau_V=0.3 to 1"
    assert np.all(t_large <= t_mid), f"{law_name}: T rises from tau_V=1 to 3"


@pytest.mark.gradient
@pytest.mark.parametrize("law_name", every_dust_law())
def test_transmission_gradient_wrt_tau_v_is_nonpositive(law_name):
    """dT/dtau_V matches finite differences and is <= 0 at every wavelength.

    Parameter: tau_V at 1. Expected sign: negative, since dT/dtau = -k T.
    The summed transmission is checked against finite differences; the
    per-wavelength Jacobian is checked for sign and for being non-trivial.
    """
    wave = _wavelengths()

    def transmission(tau):
        return single_component_dust(wave, tau_v=tau, law=law_name, **_law_probe_kwargs(law_name))

    assert_grad_matches_fd(lambda tau: jnp.sum(transmission(tau)), 1.0)
    jac = np.asarray(jax.jacfwd(transmission)(jnp.asarray(1.0)))
    assert np.all(jac <= 0.0), f"{law_name}: dT/dtau_V > 0 at some wavelength"
    assert np.any(jac < 0.0), f"{law_name}: dT/dtau_V vanishes everywhere"
