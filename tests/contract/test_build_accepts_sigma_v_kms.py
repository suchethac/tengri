# SPDX-License-Identifier: BSD-3-Clause
"""#3738: ``SEDModel.build`` accepts ``sigma_v_kms`` and routes it through
``Parameters.merge_observation_params``, the one implementation of that route.

``sigma_v`` (the short spelling) stays refused as an unknown group key.
"""

from __future__ import annotations

import pytest

import tengri
from tengri import DEFAULT, Fixed, Uniform, parse_groups

pytestmark = pytest.mark.contract

_SFH = {
    "type": "const",
    "all_params": Fixed(DEFAULT),
    "start_gyr": Fixed(1.0),
    "end_gyr": Fixed(0.0),
}


@pytest.fixture(scope="module")
def ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier", download=False)


def _reference_spec(sigma_v_kms):
    spec = parse_groups(redshift=Fixed(0.2), sfh=_SFH)
    return spec.merge_observation_params(sigma_v_kms=sigma_v_kms)


@pytest.mark.parametrize("prior", [Fixed(150.0), Uniform(0.0, 2000.0)])
def test_build_sigma_v_kms_matches_merge_route(ssp, prior):
    built = tengri.SEDModel.build(ssp_data=ssp, redshift=Fixed(0.2), sfh=_SFH, sigma_v_kms=prior)
    ref = _reference_spec(prior)
    assert built.spec.get_distribution("sigma_v_kms") == ref.get_distribution("sigma_v_kms")
    assert set(built.spec.free_params) == set(ref.free_params)


def test_build_sigma_v_kms_uniform_is_free(ssp):
    built = tengri.SEDModel.build(
        ssp_data=ssp, redshift=Fixed(0.2), sfh=_SFH, sigma_v_kms=Uniform(0.0, 2000.0)
    )
    assert "sigma_v_kms" in built.spec.free_params


def test_build_refuses_short_sigma_v_spelling(ssp):
    with pytest.raises(ValueError, match="Unknown group key 'sigma_v'"):
        tengri.SEDModel.build(ssp_data=ssp, redshift=Fixed(0.2), sfh=_SFH, sigma_v=Fixed(150.0))
