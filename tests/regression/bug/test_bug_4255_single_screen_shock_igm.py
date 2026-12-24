"""Behind one dust screen the fast path weights the IGM over the shock lines' profiles (#4255)."""

from functools import cache

import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, WavePrecomp
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.regression_bug


@cache
def _flux(ssp, shock_on, igm, approx_on):
    shock = {"norm": "lhalpha", "log_lhalpha": Fixed(43.0)} if shock_on else {"type": "none"}
    model = SEDModel.build(
        ssp_data=ssp.value,
        observation=Observation(photometry=Photometry.from_names(["sdss_g"])),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        shock=shock,
        dust_attenuation={
            "type": "single_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        igm={"type": igm},
        redshift=Fixed(3.0),
        approx=WavePrecomp() if approx_on else None,
    )
    return np.asarray(model.predict_photometry({}), dtype=np.float64)


class _Hashable:
    """The session SSP fixture as a cache key."""

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return self.value is other.value

    def __hash__(self):
        return id(self.value)


def test_shock_lines_take_their_profile_average(ssp_data_fsps):
    """Shock light in g (Lyman alpha at 4862 A): fast/exact is the same with and without IGM."""
    ssp = _Hashable(ssp_data_fsps)

    def ratio(igm):
        fast, exact = (_flux(ssp, True, igm, a) - _flux(ssp, False, igm, a) for a in (True, False))
        return fast / exact

    with_igm, without = ratio("inoue14"), ratio("none")
    print(f"shock fast/exact: IGM {with_igm}, no IGM {without}")
    np.testing.assert_allclose(with_igm / without, 1.0, rtol=2e-3)
