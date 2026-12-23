# SPDX-License-Identifier: BSD-3-Clause
"""Monolithic AGN wildcards cover their declared, freeable parameters."""

from __future__ import annotations

import warnings

import pytest

pytestmark = pytest.mark.regression_bug

from tengri import DEFAULT, FREE, Fixed, SEDModel
from tengri.components.agn.blocks._consumes import monolithic_agn_declared_params
from tengri.components.agn.unified import monolithic_agn_model_names
from tests.contract.test_agn_subblock_wildcard_scoping import _make_obs, _make_ssp


@pytest.mark.parametrize("model_type", sorted(monolithic_agn_model_names()))
def test_monolithic_agn_free_set_matches_declared_free_params(model_type):
    """A top-level wildcard frees only live declarations and reaches flat knobs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = SEDModel.build(
                ssp_data=_make_ssp(),
                observation=_make_obs(),
                sfh={
                    "type": "const",
                    "all_params": Fixed(DEFAULT),
                    "log_total_mass": 10.0,
                    "start_gyr": 1.0,
                },
                dust_attenuation={
                    "type": "two_component",
                    "law": "calzetti",
                    "all_params": Fixed(DEFAULT),
                },
                redshift=Fixed(1.0),
                agn={"type": model_type, "all_params": FREE, "agn_ir_frac": Fixed(0.0)},
            )
        except FileNotFoundError as exc:
            pytest.skip(f"missing data ({type(exc).__name__})")

    declared = monolithic_agn_declared_params(model_type)
    free_agn = {name for name in model.spec.free_params if name.startswith("agn_")}
    expected = {name for name in declared if not model.spec.get_distribution(name).is_fixed}
    assert free_agn == expected
    if model_type == "skirtor_stalevski":
        assert "agn_tau_skirtor" in free_agn
        assert not any(name.startswith("agn_grahsp_") for name in free_agn)
