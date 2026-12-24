# SPDX-License-Identifier: BSD-3-Clause
"""Contract tests: ``all_params`` is the only wildcard spelling (#3547).

``other_params``, once an exact synonym, must raise wherever a wildcard is
read. A silently ignored wildcard would leave every parameter of the group at
its default while the caller believes it is free.
"""

from __future__ import annotations

import functools

import pytest

from tengri import DEFAULT, FREE, Fixed, builders
from tengri.parameters.groups import parse_groups

pytestmark = pytest.mark.contract

_SFH = {"type": "dpl", "all_params": Fixed(DEFAULT)}

_REMOVED_KEY = {
    "sfh": {"sfh": {"type": "dpl", "other_params": FREE}},
    "met": {"met": {"type": "delta", "other_params": FREE}},
    "dust_attenuation": {
        "dust_attenuation": {"type": "two_component", "law": "calzetti", "other_params": FREE}
    },
    "dust_attenuation age_binned": {
        "dust_attenuation": {
            "type": "age_binned",
            "screens": [
                {"law": "calzetti", "window_log_yr": (None, 7.0)},
                {"law": "cardelli", "window_log_yr": (None, None)},
            ],
            "other_params": FREE,
        }
    },
    "dust_emission": {"dust_emission": {"type": "astrodust", "other_params": FREE}},
    "neb": {"neb": {"type": "cue", "other_params": FREE}},
    "shock": {"shock": {"other_params": FREE}},
    "igm": {"igm": {"type": "inoue14", "patchy": True, "other_params": FREE}},
    "igm.dla": {"igm": {"type": "inoue14", "dla": {"other_params": FREE}}},
    "radio": {"radio": {"other_params": FREE}},
    "radio.sf": {"radio": {"sf": {"type": "bell2003", "other_params": Fixed(DEFAULT)}}},
    "xray": {"xray": {"type": "simple", "other_params": FREE}},
    "agn": {"agn": {"type": "composable", "other_params": FREE}},
    "agn.torus": {
        "agn": {"type": "composable", "torus": {"type": "skirtor", "other_params": FREE}}
    },
    "agn.disc": {"agn": {"disc": {"type": "skirtor", "other_params": FREE}}},
    "agn.nlr": {"agn": {"nlr": {"type": "cue", "other_params": FREE}}},
    "agn.atten": {"agn": {"atten": {"type": "polar_dust", "other_params": FREE}}},
    "radio.agn": {
        "radio": {"sf": {"type": "bell2003"}, "agn": {"type": "powerlaw", "other_params": FREE}}
    },
    "molecular.h2": {"molecular": {"h2": {"type": "powerlaw", "other_params": FREE}}},
    "one screen": {
        "dust_attenuation": {
            "type": "age_binned",
            "screens": [{"law": "calzetti", "other_params": FREE}],
        }
    },
}


@pytest.mark.parametrize("groups", _REMOVED_KEY.values(), ids=_REMOVED_KEY)
def test_the_removed_key_raises_in_every_group(groups):
    """The refusal names the key, at the top level and in nested sub-blocks."""
    with pytest.raises(ValueError, match="other_params"):
        parse_groups(**{"redshift": Fixed(2.0), "sfh": _SFH, **groups})


_FACTORIES = {
    "neb.cue": builders.neb.cue,
    "sfh.dpl": builders.sfh.dpl,
    "dust.two_component": functools.partial(builders.dust.two_component, law="calzetti"),
    "agn.composable": builders.agn.composable,
}


@pytest.mark.parametrize("factory", _FACTORIES.values(), ids=_FACTORIES)
def test_the_removed_keyword_raises_in_every_builder(factory):
    """One factory per builder implementation."""
    with pytest.raises((TypeError, ValueError), match="other_params"):
        factory(other_params=FREE)


@pytest.mark.parametrize("extra", [{}, {"all_params": Fixed(DEFAULT)}], ids=["alone", "with"])
def test_a_user_written_star_raises(extra):
    """``'*'`` is the internal key and is refused beside ``all_params`` too."""
    with pytest.raises(ValueError, match="retired"):
        parse_groups(redshift=Fixed(0.1), sfh={"type": "dpl", "*": FREE, **extra})
