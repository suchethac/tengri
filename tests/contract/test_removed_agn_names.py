# SPDX-License-Identifier: BSD-3-Clause
"""Removed AGN spellings raise and name what to write instead."""

import jax.numpy as jnp
import pytest

from tengri import Fixed, Parameters
from tengri.components.agn.blocks.registry import composable
from tengri.components.agn.skirtor import skirtor_components
from tengri.parameters.groups import parse_groups

pytestmark = pytest.mark.contract

_WAVE = jnp.geomspace(1.0e3, 1.0e7, 64)


@pytest.mark.parametrize("model_type", ["composable", None, "skirtor"])
@pytest.mark.parametrize("block", [{"type": "nlr_blr"}, {"type": "none"}, "nlr", None])
def test_the_combined_lines_block_is_refused(model_type, block):
    agn = {"lines": block, **({"type": model_type} if model_type else {})}
    with pytest.raises(ValueError, match=r"'lines'(.|\n)*'nlr' and 'blr'"):
        parse_groups(agn=agn, redshift=Fixed(0.1))


@pytest.mark.parametrize("value", ["nlr_blr", "none", None])
def test_the_flat_lines_selector_is_refused(value):
    with pytest.raises(ValueError, match="write 'agn_nlr_block' and 'agn_blr_block'"):
        Parameters(agn_model="composable", agn_lines_block=value)


def test_skirtor_components_refuses_the_torus_fraction_spelling():
    with pytest.raises(TypeError, match="write 'frac_agn'"):
        skirtor_components(_WAVE, agn_torus_frac=0.5)


def test_the_runner_refuses_the_torus_only_inclination():
    with pytest.raises(ValueError, match="'agn_incl_skirtor' is removed: write 'agn_cos_inc'"):
        composable(
            _WAVE,
            11.0,
            agn_disc_block="multicolor",
            agn_torus_block="skirtor_agnfitter_1p",
            agn_incl_skirtor=40.0,
        )
