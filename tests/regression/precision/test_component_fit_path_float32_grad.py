# SPDX-License-Identifier: BSD-3-Clause
r"""The component fit path keeps the float32 SED unit, so its gradient stays finite (#1388).

``SEDModel.predict_state`` runs the chain in physical units, and a float32 reverse pass
started from an observed flux then overflows or underflows on the way back to the
parameters. ``Fitter(use_components=True)`` differentiates the state through
``_photometry_via_state`` and ``_spectrum_via_state``, so both must run the scaled chain.
The objective here is the fit's own negative log posterior, in both precisions.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.inference.context import InferenceContext
from tengri.inference.fitter import Fitter
from tengri.observation.spectroscopy import Spectroscopy

pytestmark = pytest.mark.regression_bug

#: Brings the synthetic fixture's per-Msun flux down to a real grid's regime.
_SSP_FLUX_SCALE = 1.0e-17
_WAVE_OBS = np.linspace(4000.0, 9000.0, 64)
_TRUTH = {"sfh_delayed_log_total_mass": 10.0, "met_logzsol": -0.3, "dust_tau_diff": 0.5}


def _model(ssp, channel):
    observation = (
        Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
        if channel == "photometry"
        else Observation(spectroscopy=Spectroscopy(wave_obs=jnp.asarray(_WAVE_OBS)))
    )
    return SEDModel.build(
        ssp_data=ssp._replace(ssp_flux=ssp.ssp_flux * _SSP_FLUX_SCALE),
        observation=observation,
        met={"logzsol": Uniform(-1.0, 0.2), "all_params": Fixed(DEFAULT)},
        sfh={
            "type": "delayed",
            "log_total_mass": Uniform(9.0, 11.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "tau_diff": Uniform(0.0, 2.0),
            "all_params": Fixed(DEFAULT),
        },
        redshift=Fixed(0.1),
    )


def _objective_gradient(ssp, channel, data, *, x64):
    """Gradient of the fit objective at the prior center, by parameter name."""
    dtype = jnp.float64 if x64 else jnp.float32
    with jax.enable_x64(x64):
        fitter = Fitter(
            _model(ssp, channel),
            jnp.asarray(data, dtype=dtype),
            jnp.asarray(0.05 * np.abs(data), dtype=dtype),
            approx=None,
            use_components=True,
            profile_mass=False,
        )
        context = InferenceContext.from_target(fitter)
        point = {
            name: jnp.asarray(0.3, dtype=dtype)
            for name in sorted(context.initial_params(jax.random.PRNGKey(1)))
        }
        grad = jax.grad(context.neg_log_posterior_fn)(point, context.data_args)
        return {name: np.asarray(value) for name, value in grad.items()}


@pytest.mark.parametrize("channel", ["photometry", "spectroscopy"])
def test_component_fit_objective_gradient_matches_float64(synthetic_ssp_wide, channel):
    """The float32 gradient of the fit objective is finite and equals float64 to 1%."""
    with jax.enable_x64(True):
        model = _model(synthetic_ssp_wide, channel)
        predict = (
            model._photometry_via_state if channel == "photometry" else model._spectrum_via_state
        )
        data = np.asarray(predict(_TRUTH), dtype=np.float64)
    g64 = _objective_gradient(synthetic_ssp_wide, channel, data, x64=True)
    g32 = _objective_gradient(synthetic_ssp_wide, channel, data, x64=False)

    assert len(g64) == len(_TRUTH), sorted(g64)
    for name, reference in g64.items():
        assert reference != 0.0, f"setup: the float64 gradient of {name} is zero"
        assert g32[name].dtype == np.float32, "precondition: genuinely float32"
        assert np.isfinite(g32[name]), f"d(objective)/d({name}) is not finite in float32"
    scale = np.sqrt(sum(float(v) ** 2 for v in g64.values()))
    worst = max(abs(float(g32[n]) - float(g64[n])) for n in g64) / scale
    assert worst < 5e-3, f"float32 gradient departs from float64 by {worst:.2e} of its norm"
