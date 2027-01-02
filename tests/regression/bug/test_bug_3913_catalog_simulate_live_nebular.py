# SPDX-License-Identifier: BSD-3-Clause
"""Catalog.simulate must measure lines with live nebular backends (#3913)."""

import warnings

import numpy as np
import pytest

from tengri import DEFAULT, Fixed, ForwardModel, SEDModel

pytestmark = pytest.mark.regression_bug


def test_catalog_simulate_measures_lines_with_live_cue(synthetic_ssp_wide, synthetic_tophat_obs):
    """Catalog.simulate uses the exact measurement path for additive nebular emission (#3913)."""
    from tengri import Catalog

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sed = SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=synthetic_tophat_obs,
            sfh={"type": "table"},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            neb={"type": "cue", "ionizing_combine": "per_age"},
            redshift=Fixed(0.05),
        )
    fwd = ForwardModel.build(sed=sed, observation=synthetic_tophat_obs)
    t_gyr = np.concatenate(([0.0], np.linspace(1.0, 13.0, 39)))
    sfr = np.ones((1, t_gyr.size))
    sfr[:, 0] = 0.0
    catalog = Catalog.from_histories(fwd, t_gyr=t_gyr, sfr=sfr)

    mock = catalog.simulate(lines=("Halpha",), chunk_size=1)

    assert mock.lines["Halpha"].shape == (1,)
    assert np.all(np.isfinite(mock.lines["Halpha"]))
    assert mock.lines["Halpha"][0] > 0.0
