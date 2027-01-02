# SPDX-License-Identifier: BSD-3-Clause
"""The IGM reaches the nebular light once when a dust screen is applied (#4255).

With a dust screen the nebular grid serves its band flux as screened sub-band chunks, and the
projector weights those chunk by chunk and line by line. Listing the same band flux among the
spectrum-weighted parts applied the IGM to it a second time, 3% of the whole band redward of
Lyman alpha at z = 8.
"""

from __future__ import annotations

import numpy as np
import pytest

from tengri import DEFAULT, FeaturePrecomp, Fixed, SEDModel, WavePrecomp
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.regression_bug


@pytest.mark.parametrize("dust", ["two_component", "single_component"])
def test_nebular_grid_takes_the_igm_once(ssp_data_fsps, dust):
    observation = Observation(photometry=Photometry.from_names(["jwst_f115w"]))

    def flux(approx):
        model = SEDModel.build(
            ssp_data=ssp_data_fsps,
            observation=observation,
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
            neb={"type": "cue", "ionizing_combine": "composite", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": dust,
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            igm={"type": "inoue14"},
            redshift=Fixed(8.0),
            approx=approx,
        )
        return np.asarray(model.predict_photometry({}), dtype=np.float64)

    ratio = flux((WavePrecomp(), FeaturePrecomp(n_grid=4))) / flux(None)
    print(f"grid/exact in jwst_f115w: {ratio}")
    np.testing.assert_allclose(ratio, 1.0, rtol=3e-3, err_msg=f"grid/exact: {ratio}")
