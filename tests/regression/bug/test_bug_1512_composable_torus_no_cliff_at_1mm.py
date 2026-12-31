# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for #1512: composable torus SED does not collapse at the 1 mm node.

The composable AGN path with ``cigale_joint`` normalization ties the disc to the SKIRTOR
torus ratio. When the SKIRTOR inclination-attenuation ratio was resampled from the template
grid (136 nodes) to the model grid, the boundary condition was ``right=0.0``, so the disc
collapsed to zero at exactly 1 mm (the last SKIRTOR template node) and the total SED fell off
a cliff while ``sed_agn_torus`` stayed smooth.

The step of the AGN light across the 1 mm node is compared with the step the disc's own shape
gives, not with another tengri model: every AGN preset resolves to the same composable path,
so it would share the fault.

Reference: GitHub issue #1512.
"""

import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel
from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data

pytestmark = pytest.mark.regression_bug

_LAM_1MM = 1.0e7
_LAM_BELOW = 9.908e6


@pytest.fixture(scope="module")
def ssp_data():
    """Load SSP data once for the module."""
    try:
        return load_ssp_data("data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5")
    except FileNotFoundError:
        pytest.skip("SSP data not available")


@pytest.mark.parametrize(
    ("disc", "expected", "rtol"),
    [
        # Flat in nu L_nu at 1 mm, so L_nu is proportional to the wavelength.
        ("powerlaw", _LAM_1MM / _LAM_BELOW, 1e-3),
        # Nearly flat in L_nu.
        ("qsogen", 1.0, 1e-2),
    ],
)
def test_composable_torus_no_collapse_at_1mm(ssp_data, disc, expected, rtol):
    """L_nu steps smoothly onto the 1 mm node (the cliff was ~3e-6 for the power-law disc)."""
    model = SEDModel.build(
        ssp_data=ssp_data,
        observation=Observation(
            photometry=Photometry.from_names(["sdss_r", "wise_w3", "wise_w4"])
        ),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": 10.0,
            "tau_gyr": 1.0,
            "age_gyr": 5.0,
        },
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_diff": 0.3,
            "tau_bc": 0.0,
        },
        redshift=Fixed(0.1),
        agn={
            "type": "composable",
            "disc": {"type": disc},
            "torus": {"type": "skirtor"},
            "norm": "cigale_joint",
            "fracAGN": 0.1,
            "all_params": Fixed(DEFAULT),
        },
    )
    state = model.predict_state({})
    wave = np.asarray(state.wave)
    # The AGN light alone: beside a faint disc the host hides a collapse in the total SED.
    at_node, below = np.interp([_LAM_1MM, _LAM_BELOW], wave, np.asarray(state.derived["sed_agn"]))
    np.testing.assert_allclose(at_node / below, expected, rtol=rtol)

    torus = np.asarray(state.derived["sed_agn_torus"])
    assert np.all(np.isfinite(torus))
    assert np.interp(_LAM_1MM, wave, torus) > 0.0
