# SPDX-License-Identifier: BSD-3-Clause
"""A group dict given without ``'type'`` never builds with that physics silently off (#3919).

``neb``, ``agb_dust``, ``xray`` and ``dust_emission`` used to resolve a type-less dict
to ``'none'``: a user who wrote a block and forgot its ``type`` got a model without that
physics and no message. Every other group either fills in a stated default type
(``igm`` -> ``inoue14``, ``shock`` -> ``mappings``, ``radio`` -> ``bell2003``/``powerlaw``)
or raises. This pins the rule for every group in ``_GROUP_STRUCTURAL_KEYS``.
"""

import pytest

from tengri import DEFAULT, Fixed
from tengri.config.exceptions import ParameterError
from tengri.parameters.groups import _GROUP_STRUCTURAL_KEYS, parameters_to_groups, parse_groups

pytestmark = pytest.mark.contract

_SFH = {"type": "dpl", "all_params": Fixed(DEFAULT)}

#: Groups whose type-less dict now raises instead of resolving to 'none'.
_MUST_RAISE = ("neb", "agb_dust", "xray", "dust_emission")

#: Groups that are not top-level build keywords (sub-blocks addressed inside a parent).
_SUB_BLOCKS = {g for g in _GROUP_STRUCTURAL_KEYS if "." in g}


@pytest.mark.parametrize("group", _MUST_RAISE)
def test_typeless_dict_raises(group):
    with pytest.raises(ParameterError, match="'type' is missing"):
        parse_groups(sfh=_SFH, redshift=Fixed(0.1), **{group: {"all_params": Fixed(DEFAULT)}})


@pytest.mark.parametrize("group", _MUST_RAISE)
def test_explicit_none_still_turns_it_off(group):
    spec = parse_groups(sfh=_SFH, redshift=Fixed(0.1), **{group: {"type": "none"}})
    assert parameters_to_groups(spec).get(group, {}).get("type", "none") == "none"


@pytest.mark.parametrize(
    "group", sorted(set(_GROUP_STRUCTURAL_KEYS) - _SUB_BLOCKS - {"sfh", "met", "dust"})
)
def test_no_group_builds_silently_off(group):
    """Every top-level group: a type-less block raises or builds with physics on."""
    try:
        spec = parse_groups(
            sfh=_SFH, redshift=Fixed(0.1), **{group: {"all_params": Fixed(DEFAULT)}}
        )
    except (ParameterError, ValueError):
        return
    block = parameters_to_groups(spec).get(group, {})
    if group == "radio":
        # radio has no top-level type; its physics lives on the sf / agn sub-blocks.
        resolved = [block.get(k, {}).get("type") for k in ("sf", "agn")]
        assert any(t not in (None, "none") for t in resolved), f"radio built off: {resolved}"
        return
    # An off group drops out of the round-trip, so absent counts as off too.
    resolved = block.get("type")
    assert resolved not in (None, "none"), f"{group}: a type-less block built with it off"
