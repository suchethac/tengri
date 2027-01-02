# SPDX-License-Identifier: BSD-3-Clause
"""The AGN's build-time band response is evaluated at the spec's own inclination (#4372).

The table build read the public Fixed values, which hold ``agn_inc_deg`` but not the
``agn_cos_inc`` the kernels read, so every term shape sat at the kernels' default 30 deg and
the WavePrecomp photometry of a fixed-shape AGN was wrong by up to a factor of about 50.
"""

import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, Uniform

pytestmark = pytest.mark.regression_bug

_BANDS = ("sdss_g", "sdss_z", "2mass_ks", "wise_w2")


@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
@pytest.mark.parametrize("inc", [45.0, 70.0, 85.0])
def test_fast_photometry_follows_a_fixed_inclination(ssp_data_wne, torus, inc):
    model = tengri.SEDModel.build(
        ssp_data_wne,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        # A negligible stellar mass, so the bands are the AGN's.
        sfh={"type": "const", "all_params": Fixed(DEFAULT), "log_total_mass": -10.0},
        dust_attenuation={
            "type": "two_component",
            "law": "power_law",
            "all_params": Fixed(DEFAULT),
        },
        agn={
            "type": "composable",
            "all_params": Fixed(DEFAULT),
            "log_lbol": Uniform(9.0, 12.0),
            "ir_frac": 0.0,
            "inc_deg": Fixed(inc),
            "disc": {"type": "schartmann2005"},
            "torus": {"type": torus, "all_params": Fixed(DEFAULT), "torus_frac": 0.4},
            "nlr": {"type": "none"},
            "blr": {"type": "none"},
        },
        redshift=Fixed(0.1),
    )
    fast = model.with_approx(tengri.WavePrecomp())
    assert "term_band_response" in fast._template_data_for_jit()["agn"], "the table is not in use"
    params = {"agn_log_lbol": 11.0}
    np.testing.assert_allclose(
        np.asarray(fast.predict_photometry(params)),
        np.asarray(model.predict_photometry(params)),
        rtol=1e-9,
    )
