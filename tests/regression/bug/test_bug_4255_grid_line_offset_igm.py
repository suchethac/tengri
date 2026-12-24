"""The IGM reads a grid-served line where the line is drawn, offset included (#4255).

``eline_delta_v_kms`` moves every line off the systemic redshift. The per-Q_H nebular grid
integrates its line bands at the moved centers, so the IGM transmission it applies must be
averaged around the same centers: Lyman alpha sits on the step of the mean-IGM curve, where
a few hundred km/s decide whether the line is absorbed at all.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, FeaturePrecomp, Fixed, SEDModel, WavePrecomp
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.regression_bug

#: Lyman alpha is observed at 8510 A, inside all three bands.
_Z = 6.0
_BANDS = ("hsc_i", "sdss_z", "hsc_z")
_PARAMS = {"sfh_delayed_log_total_mass": jnp.asarray(10.0)}


def _flux(ssp, delta_v, igm, grid):
    model = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(list(_BANDS))),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT), "log_total_mass": FREE},
        neb={"type": "cue", "ionizing_combine": "composite", "all_params": Fixed(DEFAULT)},
        dust_attenuation={"type": "none"},
        igm={"type": igm},
        redshift=Fixed(_Z),
        eline_delta_v_kms=Fixed(delta_v),
        approx=(WavePrecomp(), FeaturePrecomp(n_grid=4)) if grid else None,
    )
    return np.asarray(model.predict_photometry(_PARAMS), dtype=np.float64)


@pytest.mark.parametrize(
    ("delta_v", "igm"),
    [(0.0, "inoue14"), (500.0, "none"), (-500.0, "none"), (500.0, "inoue14"), (-500.0, "inoue14")],
)
def test_grid_matches_the_exact_path(ssp_data_fsps, delta_v, igm):
    ratio = _flux(ssp_data_fsps, delta_v, igm, True) / _flux(ssp_data_fsps, delta_v, igm, False)
    np.testing.assert_allclose(
        ratio, 1.0, rtol=4.2e-3, err_msg=f"grid/exact in {_BANDS}: {ratio}"
    )
