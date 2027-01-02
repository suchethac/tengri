# SPDX-License-Identifier: BSD-3-Clause
"""``sigma_v_kms``, ``lsf_scale`` and ``line_flux_scaling`` are ordinary build keys (#3547).

``parse_groups(**parameters_to_groups(spec))`` used to return a model with these three
at their defaults, whatever the spec held.
"""

from __future__ import annotations

import pytest

from tengri import DEFAULT, FREE, Fixed, SEDModel, Uniform
from tengri.parameters.groups import parameters_to_groups, parse_groups

pytestmark = pytest.mark.contract

CASES = [
    ("sigma_v_kms", Fixed(150.0)),
    ("sigma_v_kms", Uniform(50.0, 400.0)),
    ("lsf_scale", Fixed(1.2)),
    ("lsf_scale", Uniform(0.8, 1.2)),
    ("line_flux_scaling", Fixed(0.95)),
    ("line_flux_scaling", Uniform(0.5, 2.0)),
]
NAMES = ("sigma_v_kms", "lsf_scale", "line_flux_scaling")


@pytest.mark.parametrize(("name", "value"), CASES)
def test_setting_is_parsed_and_survives_the_round_trip(name, value):
    spec = parse_groups(
        redshift=Fixed(0.1), **{"sfh": {"type": ["dpl", "field"], "all_params": FREE}, name: value}
    )
    again = parse_groups(**parameters_to_groups(spec))
    for parsed in (spec, again):
        got = parsed.get_distribution(name)
        assert (type(got), got.bounds) == (type(value), value.bounds)
        assert (name in parsed.free_params) is (not value.is_fixed)


def test_defaults_are_not_emitted():
    groups = parameters_to_groups(
        parse_groups(redshift=Fixed(0.1), sfh={"type": ["dpl", "field"], "all_params": FREE})
    )
    assert not set(NAMES) & set(groups)


@pytest.mark.parametrize(
    ("name", "bad", "match"),
    [("sigma_v_kms", -5.0, r"\[0, 2000\]"), ("lsf_scale", 0.0, "strictly positive")],
)
def test_range_is_checked(name, bad, match):
    with pytest.raises(ValueError, match=match):
        parse_groups(**{"sfh": {"type": ["dpl", "field"], "all_params": FREE}, name: Fixed(bad)})


def test_sigma_v_is_not_an_alias():
    with pytest.raises(ValueError, match="sigma_v"):
        parse_groups(sfh={"type": "dpl"}, sigma_v=Fixed(150.0))


def test_build_takes_all_three(synthetic_ssp_wide):
    given = {
        "sigma_v_kms": Uniform(50.0, 400.0),
        "lsf_scale": Fixed(1.2),
        "line_flux_scaling": Uniform(0.5, 2.0),
    }
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
        **given,
    )
    for name, value in given.items():
        assert model.spec.get_distribution(name).bounds == value.bounds
        assert (name in model.spec.free_params) is (not value.is_fixed)
