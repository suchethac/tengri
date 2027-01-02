# SPDX-License-Identifier: BSD-3-Clause
"""Fitter refuses overrides for forward parameters baked from the spec (#3619)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.regression_bug

from tengri import FREE, Fixed, ForwardModel, SEDModel
from tengri.inference.fitter import Fitter
from tengri.observation import Observation
from tengri.observation.spectroscopy import Spectroscopy


def _spectroscopic_model(ssp):
    wave_obs = jnp.linspace(4000.0, 9000.0, 24)
    model = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(
            spectroscopy=Spectroscopy(resample="point", wave_obs=wave_obs, resolution=1000.0)
        ),
        sfh={"type": "dpl", "all_params": FREE},
        redshift=Fixed(0.1),
        sigma_v_kms=Fixed(150.0),
    )
    return ForwardModel.build(sed=model)


def test_fitter_refuses_sigma_v_override_that_forward_model_reads_from_spec(synthetic_ssp_wide):
    """A Fixed sigma_v_kms override must not echo a value the spectrum ignores."""
    model = _spectroscopic_model(synthetic_ssp_wide)
    params = model.spec.sample(jax.random.PRNGKey(0))
    flux = np.asarray(model.predict_spectrum(params))
    noise = np.maximum(np.abs(flux) * 0.05, 1e-30)

    with pytest.raises(ValueError, match=r"sigma_v_kms.*rebuild the model"):
        Fitter(
            model,
            flux,
            noise,
            data_type="spectroscopy",
            params_override={"sigma_v_kms": 300.0},
        )


def _nebular_photometry_fitter(ssp, fesc, override):
    from tengri.observation import Photometry

    filters = ("sdss_g", "sdss_r", "sdss_i")
    model = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(filters)),
        sfh={"type": "dpl", "all_params": FREE},
        neb={"type": "cue", "ionizing_combine": "per_age", "fesc": Fixed(fesc)},
        redshift=Fixed(0.1),
    )
    params = model.spec.sample(jax.random.PRNGKey(0))
    flux = np.asarray(model.predict_photometry(params))
    return Fitter(model, flux, np.abs(flux) * 0.05, params_override={"neb_fesc": override})


@pytest.mark.parametrize(("fesc", "override"), [(0.0, 0.3), (1.0, 1.0)])
def test_fesc_override_that_keeps_the_built_lyc_mask_is_accepted(
    synthetic_ssp_wide, fesc, override
):
    """neb_fesc is read from params at run time; only the LyC-mask switch is built in."""
    fitter = _nebular_photometry_fitter(synthetic_ssp_wide, fesc, override)
    assert fitter._fixed_values["neb_fesc"] == override


@pytest.mark.parametrize(("fesc", "override"), [(1.0, 0.3), (0.0, 1.0)])
def test_fesc_override_that_flips_the_built_lyc_mask_is_refused(
    synthetic_ssp_wide, fesc, override
):
    with pytest.raises(ValueError, match=r"neb_fesc.*rebuild the model"):
        _nebular_photometry_fitter(synthetic_ssp_wide, fesc, override)
