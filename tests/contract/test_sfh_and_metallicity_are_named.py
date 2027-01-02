# SPDX-License-Identifier: BSD-3-Clause
"""A model names its star formation history and metallicity mode; none is assumed (#4720)."""

from __future__ import annotations

import pytest

from tengri import FREE, Parameters
from tengri.config.exceptions import ParameterError
from tengri.parameters.groups import parse_groups

pytestmark = pytest.mark.contract

DPL = {"type": "dpl"}


@pytest.mark.parametrize(
    "groups",
    [
        {},
        {"sfh": None},
        {"sfh": {}},
        {"sfh": {"all_params": FREE}},
        {"sfh": {"alpha": 1.0}},
        {"sfh": {"alpha": 1.0, "field": True}},
    ],
    ids=["omitted", "none", "empty", "wildcard", "parameter", "field"],
)
def test_unnamed_star_formation_history_raises(groups):
    with pytest.raises(ParameterError, match=r"star formation history.*'dpl'.*list_sfh_models"):
        parse_groups(redshift=0.1, **groups)


@pytest.mark.parametrize("met", [{}, {"logzsol": -0.5}, {"all_params": FREE}])
def test_metallicity_group_without_a_mode_raises(met):
    with pytest.raises(ParameterError, match=r"metallicity.*'delta'.*list_metallicity_modes"):
        parse_groups(redshift=0.1, sfh=DPL, met=met)


@pytest.mark.parametrize("extra", [{}, {"stochastic": True}, {"stochastic": False}])
def test_flat_form_without_a_star_formation_history_raises(extra):
    with pytest.raises(ParameterError, match=r"star formation history.*mean_sfh_type"):
        Parameters(redshift=0.1, **extra)


def test_flat_form_reads_the_model_from_the_parameter_names():
    assert Parameters(redshift=0.1, sfh_dpl_alpha=1.0).mean_sfh_type == ["dpl"]


def test_round_trip_names_both():
    spec = parse_groups(redshift=0.1, sfh=DPL, met={"type": "delta", "logzsol": FREE})
    groups = spec.to_groups()
    assert groups["met"]["type"] == "delta"
    assert parse_groups(**groups).free_params == spec.free_params
