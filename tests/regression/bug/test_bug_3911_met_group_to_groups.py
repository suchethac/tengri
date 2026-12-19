# SPDX-License-Identifier: BSD-3-Clause
"""Regression: metallicity parameters round-trip through their own group (#3911)."""

import warnings

import pytest

import tengri

pytestmark = pytest.mark.regression_bug


_RECIPE_NAMES = (
    "star_forming_photometry",
    "quiescent_z0",
    "high_z",
    "photoz",
    "agn_panchromatic",
    "composable_agn",
    "stochastic_sfh_jwst",
    "mock_recovery_minimal",
    "dust_demo",
    "unified_agn",
)


@pytest.mark.parametrize("recipe_name", _RECIPE_NAMES)
def test_recipe_metallicity_round_trip_preserves_parameters_and_priors(recipe_name):
    """Every emitted ``met`` block has a type and preserves its free set and priors."""
    recipe = getattr(tengri.recipes, recipe_name)()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        original = tengri.parse_groups(**recipe)
    groups = original.to_groups()

    assert "met" in groups
    assert "type" in groups["met"]
    assert not ({"logzsol", "alpha_fe"} & set(groups["sfh"]))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rebuilt = tengri.parse_groups(**groups)
    assert not [warning for warning in caught if "group 'sfh'" in str(warning.message)]
    assert not [warning for warning in caught if "group 'met'" in str(warning.message)]
    assert rebuilt.free_params == original.free_params
    for name in original.all_params:
        assert rebuilt.get_distribution(name) == original.get_distribution(name), name
