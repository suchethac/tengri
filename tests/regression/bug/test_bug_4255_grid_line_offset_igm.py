"""The IGM reads grid-served nebular light at its own wavelengths, offset included (#4255).

``eline_delta_v_kms`` moves every line off the systemic redshift, and Lyman alpha sits on
the step of the mean-IGM curve, where a few hundred km/s decide whether the line is absorbed
at all.

On the composite grid the fast path still reads the line *flux* as node spikes, which do not
resolve a filter edge and do not respond to the offset. That difference from the exact path
exists without any IGM, so the composite case asks that the IGM adds nothing to it: a
transmission averaged at the drawn centers is at most 1 and scales the difference down. A
per-age grid (the default) integrates its lines analytically and is held to the exact path.
"""

from __future__ import annotations

from functools import cache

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
#: Continuum quadrature of the fast path next to the break: the composite grid with its
#: lines forced analytic agrees with the exact path to 2.3e-3 in these bands.
_QUADRATURE = 4e-3


@cache
def _flux(ssp, combine, delta_v, igm, grid):
    neb = {"type": "cue", "all_params": Fixed(DEFAULT)}
    if combine == "composite":
        neb["ionizing_combine"] = "composite"
    model = SEDModel.build(
        ssp_data=ssp.value,
        observation=Observation(photometry=Photometry.from_names(list(_BANDS))),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT), "log_total_mass": FREE},
        neb=neb,
        dust_attenuation={"type": "none"},
        igm={"type": igm},
        redshift=Fixed(_Z),
        eline_delta_v_kms=Fixed(delta_v),
        approx=(WavePrecomp(), FeaturePrecomp(n_grid=4)) if grid else None,
    )
    return np.asarray(model.predict_photometry(_PARAMS), dtype=np.float64)


class _Hashable:
    """The session SSP fixture as a cache key."""

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return self.value is other.value

    def __hash__(self):
        return id(self.value)


@pytest.mark.parametrize("delta_v", [0.0, 500.0, -500.0])
def test_igm_adds_nothing_to_the_composite_grid_difference(ssp_data_fsps, delta_v):
    ssp = _Hashable(ssp_data_fsps)
    exact = _flux(ssp, "composite", delta_v, "inoue14", False)
    with_igm = np.abs(_flux(ssp, "composite", delta_v, "inoue14", True) - exact)
    without = np.abs(
        _flux(ssp, "composite", delta_v, "none", True)
        - _flux(ssp, "composite", delta_v, "none", False)
    )
    excess = (with_igm - without) / exact
    print(f"excess over the IGM-off difference in {_BANDS}: {excess}")
    assert np.all(excess <= _QUADRATURE), excess


@pytest.mark.parametrize("delta_v", [0.0, 500.0, -500.0])
def test_dust_free_per_age_grid_matches_the_exact_path(ssp_data_fsps, delta_v):
    ssp = _Hashable(ssp_data_fsps)
    ratio = _flux(ssp, "per_age", delta_v, "inoue14", True) / _flux(
        ssp, "per_age", delta_v, "inoue14", False
    )
    print(f"grid/exact in {_BANDS}: {ratio}")
    np.testing.assert_allclose(ratio, 1.0, rtol=_QUADRATURE, err_msg=f"grid/exact: {ratio}")
