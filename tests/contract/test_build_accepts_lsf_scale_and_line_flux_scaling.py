# SPDX-License-Identifier: BSD-3-Clause
"""U2: ``SEDModel.build`` accepts ``lsf_scale`` and ``line_flux_scaling``.

Both are routed through ``Parameters.merge_observation_params`` exactly as ``sigma_v_kms``
is (#3738), so a pinned value reaches the spec and a prior is free.
"""

from __future__ import annotations

import pytest

import tengri
from tengri import DEFAULT, Fixed, LogNormal, Uniform, parse_groups

pytestmark = pytest.mark.contract

_SFH = {
    "type": "const",
    "all_params": Fixed(DEFAULT),
    "start_gyr": Fixed(1.0),
    "end_gyr": Fixed(0.0),
}
KEYS = ["lsf_scale", "line_flux_scaling"]


@pytest.fixture(scope="module")
def ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier", download=False)


def _build(ssp, **kw):
    return tengri.SEDModel.build(ssp_data=ssp, redshift=Fixed(0.2), sfh=_SFH, **kw)


@pytest.mark.parametrize("key", KEYS)
def test_default_is_fixed_one_and_not_free(ssp, key):
    built = _build(ssp)
    assert key not in built.spec.free_params
    assert built.spec.get_distribution(key) == Fixed(1.0)


@pytest.mark.parametrize("key", KEYS)
def test_a_pinned_value_reaches_the_spec(ssp, key):
    built = _build(ssp, **{key: Fixed(1.1)})
    assert built.spec.get_distribution(key) == Fixed(1.1)
    assert key not in built.spec.free_params


@pytest.mark.parametrize(
    ("key", "prior"),
    [("lsf_scale", Uniform(0.8, 1.2)), ("line_flux_scaling", LogNormal(0.0, 0.1))],
)
def test_a_prior_frees_the_parameter_and_matches_the_merge_route(ssp, key, prior):
    built = _build(ssp, **{key: prior})
    ref = parse_groups(redshift=Fixed(0.2), sfh=_SFH).merge_observation_params(**{key: prior})
    assert key in built.spec.free_params
    assert built.spec.get_distribution(key) == ref.get_distribution(key)
    assert set(built.spec.free_params) == set(ref.free_params)


def test_the_two_keys_do_not_leak_into_each_other(ssp):
    built = _build(ssp, lsf_scale=Fixed(1.05))
    assert built.spec.get_distribution("line_flux_scaling") == Fixed(1.0)


def test_a_pinned_lsf_scale_is_what_the_runtime_reads(ssp):
    built = _build(ssp, lsf_scale=Fixed(1.25))
    assert float(built._get_lsf_scale({})) == 1.25
    assert float(_build(ssp)._get_lsf_scale({})) == 1.0
