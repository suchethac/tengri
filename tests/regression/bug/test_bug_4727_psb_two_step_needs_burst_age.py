# SPDX-License-Identifier: BSD-3-Clause
"""A PSB two-step metallicity history requires a PSB burst age."""

from __future__ import annotations

import numpy as np
import pytest

from tengri import DEFAULT, Fixed, ParameterError, SEDModel

pytestmark = pytest.mark.regression_bug


@pytest.mark.parametrize("sfh_type", ["dpl", "continuity", "psb_suess2022", "psb_flex"])
def test_psb_two_step_refuses_histories_without_burst_age(synthetic_ssp, sfh_type):
    with pytest.raises(ParameterError, match="burst age"):
        SEDModel.build(
            ssp_data=synthetic_ssp,
            sfh={"type": sfh_type, "all_params": Fixed(DEFAULT)},
            met={"type": "psb_two_step", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.05),
        )


@pytest.mark.parametrize("burstage_gyr", [0.3, 1.5])
def test_step_sits_at_the_burst_age(synthetic_ssp, synthetic_tophat_obs, burstage_gyr):
    """Same photometry as ``two_step`` with its step set to the burst age by hand."""

    def photometry(met):
        model = SEDModel.build(
            ssp_data=synthetic_ssp,
            observation=synthetic_tophat_obs,
            sfh={"type": "psb", "burstage_gyr": burstage_gyr, "all_params": Fixed(DEFAULT)},
            met=met,
            redshift=Fixed(0.05),
        )
        return np.asarray(model.predict_photometry({}))

    tied = photometry({"type": "psb_two_step", "logzsol_old": -1.5, "logzsol_burst": -0.5})
    by_hand = {"type": "two_step", "logzsol_old": -1.5, "logzsol_young": -0.5}
    np.testing.assert_allclose(
        tied, photometry({**by_hand, "step_age_gyr": burstage_gyr}), rtol=1e-10
    )
    # Control: a step elsewhere is visible in these bands.
    other = photometry({**by_hand, "step_age_gyr": 0.5})
    assert np.max(np.abs(tied / other - 1.0)) > 1e-4
