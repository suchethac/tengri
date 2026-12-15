# SPDX-License-Identifier: BSD-3-Clause
"""A traced redshift with no ``resample_z_ref`` raises instead of deciding at z = 0 (#3701).

The resampling mode (point or flux-conserving) is decided before tracing. With a traced
redshift the decision has no value to read, and ``static_redshift`` used to return 0.0
silently, so ``Observation.observe_spectrum`` and ``Observation.predict`` chose the mode
at z = 0. A reference redshift passed as ``resample_z_ref`` is the explicit decision.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Observation, Spectroscopy
from tengri.config.exceptions import ParameterError
from tengri.protocols.component import ForwardState

pytestmark = pytest.mark.regression_bug

DL = 3.086e27
Z = 0.4


def _observation():
    """Spectroscopy on 20 A pixels, wider than the 1 A model grid, so ``auto`` can integrate."""
    return Observation(
        spectroscopy=Spectroscopy(wave_obs=jnp.arange(5000.0, 6000.0, 20.0), resample="auto")
    )


def _rest_grid():
    return jnp.arange(3000.0, 5000.0, 1.0)


def _sed_result():
    wave = _rest_grid()
    sed = 1e20 * jnp.exp(-0.5 * ((wave - 4000.0) / 3.0) ** 2) + 1e19
    return SimpleNamespace(wavelength=wave * (1.0 + Z), sed=sed)


def _state():
    wave = _rest_grid()
    sed = 1e20 * jnp.exp(-0.5 * ((wave - 4000.0) / 3.0) ** 2) + 1e19
    return ForwardState(wave=wave, sed_intrinsic=sed)


def test_observe_spectrum_traced_z_without_reference_raises():
    obs = _observation()
    result = _sed_result()

    @jax.jit
    def call(z):
        return obs.observe_spectrum(result, z, DL)

    with pytest.raises(ParameterError, match="resample_z_ref"):
        call(Z)


def test_observe_spectrum_traced_z_with_reference_matches_eager():
    obs = _observation()
    result = _sed_result()

    @jax.jit
    def call(z):
        return obs.observe_spectrum(result, z, DL, resample_z_ref=Z)

    eager = obs.observe_spectrum(result, Z, DL)
    np.testing.assert_allclose(call(Z), eager, rtol=1e-6)


def test_observation_predict_traced_z_without_reference_raises():
    obs = _observation()
    state = _state()

    @jax.jit
    def call(z):
        return obs.predict(state, {"redshift": z}, dl_cm=DL)["spec_fnu"]

    with pytest.raises(ParameterError, match="resample_z_ref"):
        call(Z)


def test_observation_predict_traced_z_with_reference_matches_eager():
    obs = _observation()
    state = _state()

    @jax.jit
    def call(z):
        return obs.predict(state, {"redshift": z}, dl_cm=DL, resample_z_ref=Z)["spec_fnu"]

    eager = obs.predict(state, {"redshift": Z}, dl_cm=DL)["spec_fnu"]
    np.testing.assert_allclose(call(Z), eager, rtol=1e-6)
