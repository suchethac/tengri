# SPDX-License-Identifier: BSD-3-Clause
"""A string given to a numeric parameter in a build group is refused by name (#4384)."""

from __future__ import annotations

import pytest

from tengri import DEFAULT, Fixed, Parameters, Uniform
from tengri.config.exceptions import ParameterError
from tengri.parameters import parse_groups

pytestmark = pytest.mark.contract

_SFH = {"type": "const", "all_params": Fixed(DEFAULT)}
_DUST = {"type": "two_component", "law": "power_law", "all_params": Fixed(DEFAULT)}
_CUE = {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)}

_CASES = {
    "dust": ("dust_tau_diff", lambda v: {"dust_attenuation": {**_DUST, "tau_diff": v}}),
    "sfh": ("sfh_const_log_total_mass", lambda v: {"sfh": {**_SFH, "log_total_mass": v}}),
    "neb": ("neb_logU", lambda v: {"neb": {**_CUE, "logU": v}}),
    "cue_optional": ("gas_logn", lambda v: {"neb": {**_CUE, "gas_logn": v}}),
    "agn": (
        "agn_inc_deg",
        lambda v: {"agn": {"type": "composable", "disc": {"type": "powerlaw"}, "inc_deg": v}},
    ),
}


def _parse(**groups):
    return parse_groups(**{"sfh": _SFH, "redshift": Fixed(0.1), **groups})


@pytest.mark.parametrize("wrap", [str, Fixed], ids=["bare", "fixed"])
@pytest.mark.parametrize("case", _CASES)
def test_a_string_for_a_numeric_parameter_is_refused_by_name(case, wrap):
    name, group = _CASES[case]
    with pytest.raises(ParameterError, match=rf"'{name}' takes a number .* 'dust_tau_bc'"):
        _parse(**group(wrap("dust_tau_bc")))


def test_a_structural_key_still_takes_its_string():
    spec = _parse(shock={"type": "mappings", "norm": "frac", "abundance": "lmc"})
    assert spec.shock_abundance == "lmc"


def test_the_flat_form_still_ties():
    spec = Parameters(
        mean_sfh_type="tsnorm", dust_tau_bc=Uniform(0.0, 2.0), dust_tau_diff="dust_tau_bc"
    )
    assert spec.mirrors == {"dust_tau_diff": "dust_tau_bc"}
