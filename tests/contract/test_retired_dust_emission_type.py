# SPDX-License-Identifier: BSD-3-Clause
"""Contract: retired dust emission spellings raise, they are not aliases.

``dl07_tabulated`` was removed (write ``draine_li2007``). It must raise
``ValueError`` through both the group grammar (``parse_groups``) and the
flat ``Parameters`` surface. No alias, shim or warning remains.
"""

import pytest

from tengri import DEFAULT, Fixed, Parameters
from tengri.parameters.groups import parse_groups

pytestmark = pytest.mark.contract


def test_retired_dust_emission_type_raises_through_parse_groups():
    with pytest.raises(ValueError, match="write 'draine_li2007'"):
        parse_groups(
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "dl07_tabulated"},
            redshift=Fixed(0.1),
        )


def test_retired_dust_emission_type_raises_through_parameters():
    with pytest.raises(ValueError, match="write 'draine_li2007'"):
        Parameters(dust_emission="dl07_tabulated")
