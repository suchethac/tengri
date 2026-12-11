# SPDX-License-Identifier: BSD-3-Clause
"""Every IGM transmission model is unity at z = 0 and dims with redshift.

With no intervening neutral hydrogen (z = 0) the transmission is exactly 1.
At fixed observed wavelength more redshift means a longer path through more
Lyman-series and continuum absorbers, so T can only fall as z rises.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.igm import IGM_TRANSMISSION_MODELS

_MODELS = sorted(IGM_TRANSMISSION_MODELS)


@pytest.mark.limit
@pytest.mark.parametrize("model", _MODELS)
def test_transmission_is_unity_at_z0(model):
    """T(lambda_obs, z=0) = 1 at every wavelength, including blueward of the Lyman limit."""
    wave_obs = jnp.logspace(2.0, np.log10(3.0e4), 400)
    transmission = np.asarray(IGM_TRANSMISSION_MODELS[model](wave_obs, 0.0))
    np.testing.assert_allclose(transmission, 1.0, rtol=1e-6)


@pytest.mark.bounds
@pytest.mark.parametrize("model", _MODELS)
def test_transmission_nonincreasing_with_redshift(model):
    """At fixed observed wavelength, T(z=1) >= T(z=3) >= T(z=6) on 912-12000 A.

    The window starts at the Lyman limit and stops before the observed-frame
    range where the redshift dependence is undocumented.
    """
    wave_obs = jnp.linspace(912.0, 12000.0, 600)
    func = IGM_TRANSMISSION_MODELS[model]
    t_z1, t_z3, t_z6 = (np.asarray(func(wave_obs, z)) for z in (1.0, 3.0, 6.0))
    # 1e-12 absorbs float noise where both values saturate at exactly 1.
    assert np.all(t_z3 <= t_z1 + 1e-12)
    assert np.all(t_z6 <= t_z3 + 1e-12)
