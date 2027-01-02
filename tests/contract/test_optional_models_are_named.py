# SPDX-License-Identifier: BSD-3-Clause
"""Switching a component on without naming its model raises and lists the choices (#4720)."""

import ast
import re

import pytest

from tengri import Fixed, Parameters
from tengri.config.exceptions import ParameterError
from tengri.parameters.groups import parse_groups

pytestmark = pytest.mark.contract

Z = Fixed(0.1)

# id -> (call arguments, a model the message must offer, the key it must ask for)
GROUPS = {
    "dust_attenuation": ({"dust_attenuation": {"law": "calzetti"}}, "two_component", "'type'"),
    "shock": ({"shock": {"frac": 0.1}}, "mappings", "'type'"),
    "agn": ({"agn": {"disc": {"type": "kubota_done"}}}, "composable", "'type'"),
    "radio without sf": ({"radio": {"agn": {"type": "dpl"}}}, "bell2003", "'sf'"),
    "radio without agn": ({"radio": {"sf": {"type": "bell2003"}}}, "powerlaw", "'agn'"),
    "radio sf without type": (
        {"radio": {"sf": {"q_ir": 2.5}, "agn": {"type": "none"}}},
        "delvecchio2021",
        "'sf'",
    ),
    "radio agn without type": (
        {"radio": {"sf": {"type": "none"}, "agn": {"loudness": 1.0}}},
        "powerlaw",
        "'agn'",
    ),
    "molecular h2": ({"molecular": {"h2": {"rates": "wan2018"}}}, "powerlaw", "'h2'"),
    "foreground": ({"foreground": {"ebmv_mw": 0.1}}, "fitzpatrick99", "'law'"),
    "cue": ({"neb": {"type": "cue"}}, "per_age", "'ionizing_combine'"),
}
FLAT = {
    "radio sf": ({"radio": True, "radio_agn_model": "none"}, "bell2003", "radio_sfr_mode"),
    "radio agn": ({"radio": True, "radio_sfr_mode": "none"}, "powerlaw", "radio_agn_model"),
    "xray": ({"xray": True}, "yang20", "xray_model"),
    "shock": ({"shock": True}, "mappings", "shock_model"),
    "foreground": ({"foreground_ebmv_mw": 0.1}, "fitzpatrick99", "foreground_law"),
    "cue": ({"nebular_cue": True}, "per_age", "cue_ionizing_combine"),
}


@pytest.mark.parametrize(("kwargs", "choice", "key"), GROUPS.values(), ids=GROUPS)
def test_a_group_without_its_model_raises(kwargs, choice, key):
    with pytest.raises(ParameterError, match="not named") as error:
        parse_groups(sfh={"type": "delayed"}, redshift=Z, **kwargs)
    assert repr(choice) in str(error.value)
    assert key in str(error.value)


@pytest.mark.parametrize(("kwargs", "choice", "key"), FLAT.values(), ids=FLAT)
def test_flat_keywords_without_the_model_raise(kwargs, choice, key):
    with pytest.raises(ParameterError, match="not named") as error:
        Parameters(mean_sfh_type="delayed", redshift=Z, **kwargs)
    assert repr(choice) in str(error.value)
    assert key in str(error.value)


def test_a_component_left_out_is_not_in_the_model():
    spec = Parameters(mean_sfh_type="delayed", redshift=Z)
    assert (spec.radio_sfr_mode, spec.radio_agn_model) == ("none", "none")
    assert (spec.xray_model, spec.shock_model) == ("none", "none")
    assert spec.foreground_law is None


@pytest.mark.parametrize(
    "group",
    [
        {"neb": {"type": "cue", "ionizing_combine": "young_old"}},
        {"foreground": {"ebmv_mw": 0.1, "law": "cardelli"}},
        {"radio": {"sf": {"type": "bell2003"}, "agn": {"type": "none"}}},
        {"shock": {"type": "mappings", "frac": Fixed(0.1)}},
    ],
    ids=lambda group: next(iter(group)),
)
def test_the_named_model_survives_a_round_trip(group):
    """``to_groups`` writes the model names, so its output builds again."""
    spec = parse_groups(sfh={"type": "delayed"}, redshift=Z, **group)
    written = spec.to_groups()
    name = next(iter(group))
    for key in ("type", "law", "ionizing_combine"):
        if key in group[name]:
            assert written[name][key] == group[name][key]
    parse_groups(**written)


def test_the_unnamed_dust_error_offers_the_off_switch():
    with pytest.raises(ParameterError, match=r"not named.*'none'"):
        parse_groups(redshift=Z, dust_attenuation={"law": "calzetti"})


@pytest.mark.parametrize(
    "old, model",
    [
        ({"law": "calzetti"}, "two_component"),
        ({"law_diff": "calzetti"}, "two_component"),
        ({"tau_bc": 0.5, "tau_diff": 0.3}, "two_component"),
        ({"type": "single_component", "law_bc": "smc"}, "single_component"),
    ],
)
def test_the_advice_for_the_retired_dust_group_parses(old, model):
    """The replacement printed for ``dust={...}`` is itself accepted."""
    with pytest.raises(ValueError, match="retired") as excinfo:
        parse_groups(redshift=Z, dust=old)
    advice = re.search(r"^ +dust_attenuation=(\{.*\})", str(excinfo.value), re.MULTILINE)
    assert advice, str(excinfo.value)
    spec = parse_groups(
        redshift=Z, sfh={"type": "dpl"}, dust_attenuation=ast.literal_eval(advice.group(1))
    )
    assert spec.dust_model == model
