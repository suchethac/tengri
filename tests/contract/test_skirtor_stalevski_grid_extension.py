# SPDX-License-Identifier: BSD-3-Clause
"""The model grid of ``agn={'type': 'skirtor_stalevski'}`` covers the SKIRTOR template (#4637)."""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel
from tengri._data_setup import find_data
from tengri.components.agn.unified import skirtor_stalevski_agn
from tengri.forward.wavelength_extension import native_wave_agn_torus
from tengri.utils.physics_constants import C_AA

pytestmark = [
    pytest.mark.contract,
    pytest.mark.skipif(
        find_data("skirtor_templates_v3.h5") is None, reason="needs skirtor_templates_v3.h5"
    ),
]


def _luminosity(wave, l_nu):
    """Integral of ``l_nu`` over frequency [erg/s]."""
    wave, l_nu = np.asarray(wave), np.asarray(l_nu)
    return np.trapezoid(l_nu * C_AA / wave**2, wave)


def test_model_grid_covers_the_template_and_keeps_its_luminosity(synthetic_ssp):
    """The AGN light below and above the stellar grid (3000-10000 A) is in the spectrum."""
    model = SEDModel.build(
        ssp_data=synthetic_ssp,
        sfh={"type": "const", "log_total_mass": Fixed(10.0), "all_params": Fixed(DEFAULT)},
        agn={"type": "skirtor_stalevski", "inc_deg": Fixed(60.0), "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
    )
    native = native_wave_agn_torus("skirtor")
    pred = model.predict({})
    wave = np.asarray(pred.wave_rest)
    assert wave[0] <= native[0]
    assert wave[-1] >= native[-1]

    sed_agn = model.predict_state({}).derived["sed_agn"]
    params = {k: v for k, v in model.spec.get_fixed_values().items() if k.startswith("agn_")}
    params["agn_cos_inc"] = np.cos(np.deg2rad(params["agn_inc_deg"]))
    params["agn_oa_skirtor"] = params["agn_oa_deg"]
    reference = skirtor_stalevski_agn(jnp.asarray(native), **params)
    np.testing.assert_allclose(
        _luminosity(wave, sed_agn), _luminosity(native, reference), rtol=5e-3
    )
