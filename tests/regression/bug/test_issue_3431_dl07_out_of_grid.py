# SPDX-License-Identifier: BSD-3-Clause
"""Regression (#3431): out-of-grid DL07 inputs are refused at build, not clipped.

The DL07 template clips ``dust_umin`` and ``dust_qpah`` onto their grid edges, so a
fixed ``q_PAH`` outside the grid would return a silently wrong SED. The build path
refuses explicit out-of-grid values (``grid_support``) and out-of-range
``dust_gamma_dl`` (the declared ``bound_check``). These tests pin that build-time
refusal. A direct call to the template kernel with a concrete out-of-grid value still
clips; that is left for the owner.
"""

from __future__ import annotations

import pytest

from tengri import DEFAULT
from tengri.parameters import parse_groups
from tengri.parameters.priors import Fixed

pytestmark = pytest.mark.regression_bug


def _build_dl07(**fixed):
    return parse_groups(
        sfh={"type": "dpl"},
        redshift=0.1,
        dust_emission={"type": "dl07", **fixed, "all_params": Fixed(DEFAULT)},
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [("umin", 50.0), ("umin", 0.01), ("qpah", 6.0), ("qpah", -1.0)],
)
def test_build_refuses_fixed_out_of_grid_value(key, value):
    with pytest.raises(ValueError, match=f"dust_{key}"):
        _build_dl07(**{key: Fixed(value)})


@pytest.mark.parametrize("gamma", [-0.1, 1.5])
def test_build_refuses_gamma_outside_unit_interval(gamma):
    with pytest.raises(ValueError, match="dust_gamma_dl"):
        _build_dl07(gamma_dl=Fixed(gamma))
