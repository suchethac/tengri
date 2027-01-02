# SPDX-License-Identifier: BSD-3-Clause
"""An AGN model survives ``to_groups()`` and the rebuild, and its groups hold no inert key (#3787).

``to_groups()`` wrote every parameter of an AGN sub-block whose selected type was ``'none'``
(or absent). Those keys read nothing, so the grammar, once it refuses such keys, would reject
the emitted dict. The emitter now writes, under each sub-block, only the names its selected
type declares, and the rebuild reproduces the model: the same free and fixed parameters and
the same photometry at a sampled point.

Tier: regression_bug.
"""

import warnings

import jax
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, recipes
from tengri.components.agn.blocks._protocol import AGN_BLOCKS
from tengri.config.exceptions import ConfigError, TengriIOError
from tengri.parameters.agn_ownership import (
    _AGN_CONSUMES_CATEGORY,
    _AGN_PARTITION,
    _agn_param_group,
)
from tengri.parameters.groups import (
    _AGN_SELECTABLE_CATEGORIES,
    _agn_block_selection,
    _reject_inert_agn_subblock_keys,
)

pytestmark = pytest.mark.regression_bug

PARTITION = {name: _agn_param_group(name) for name in _AGN_PARTITION}
_CATEGORY_OF_CONSUMES = {v: k for k, v in _AGN_CONSUMES_CATEGORY.items()}
_STRUCTURAL = frozenset({"type", "law", "all_params", "other_params"})


def _registry_cases():
    """Every (grammar category, block type) the composable registry exposes, 'none' excluded."""
    return [
        (_CATEGORY_OF_CONSUMES[consumes], block_type)
        for consumes, types in AGN_BLOCKS.items()
        if consumes in _CATEGORY_OF_CONSUMES
        for block_type in sorted(types)
        if block_type != "none"
    ]


def _build(ssp, obs, **groups):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            **{"sfh": {"type": ["dpl", "field"], "all_params": tengri.FREE}, **groups},
        )


def _assert_roundtrip(model, ssp, obs):
    """The rebuilt model has the same free and fixed parameters and the same photometry."""
    groups = model.spec.to_groups()
    rebuilt = _build(ssp, obs, **groups)
    assert sorted(rebuilt.spec.free_params) == sorted(model.spec.free_params)
    assert rebuilt.spec.get_fixed_values() == model.spec.get_fixed_values()
    params = dict(model.spec.sample(jax.random.PRNGKey(0)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        original = np.asarray(model.predict_photometry(params))
        again = np.asarray(rebuilt.predict_photometry(params))
    assert np.array_equal(original, again)
    return groups


def _assert_no_inert_key(groups: dict) -> None:
    """Every emitted sub-block names a registered type and carries only keys that type reads."""
    agn = groups.get("agn", {})
    selection = _agn_block_selection(agn)
    for category in _AGN_SELECTABLE_CATEGORIES:
        sub = agn.get(category)
        if not isinstance(sub, dict):
            continue
        assert isinstance(sub.get("type", sub.get("law")), str), (category, sub)
        _reject_inert_agn_subblock_keys(category, sub, selection, PARTITION)


@pytest.fixture(scope="module")
def ssp():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tengri.load_ssp("fsps_prsc_miles_chabrier")


@pytest.fixture(scope="module")
def obs():
    return Observation(photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r"]))


@pytest.mark.parametrize(("category", "block_type"), _registry_cases(), ids=lambda v: str(v))
def test_registry_entry_roundtrips_with_no_inert_key(ssp, obs, category, block_type):
    """Every (category, type) rebuilds from to_groups() with identical parameters and flux."""
    try:
        model = _build(
            ssp,
            obs,
            redshift=Fixed(0.1),
            agn={
                "type": "composable",
                "all_params": Fixed(DEFAULT),
                category: {"type": block_type, "all_params": Fixed(DEFAULT)}
                if not (category == "atten" and block_type == "smc_prevot")
                else {"law": "prevot_smc", "all_params": Fixed(DEFAULT)},
            },
        )
    except (TengriIOError, FileNotFoundError) as exc:
        # The Synthesizer grids are not in the checkout; the build names the missing file.
        assert "grid" in str(exc).lower(), str(exc)
        pytest.skip(f"{category} {block_type}: data file not in this checkout")
    groups = _assert_roundtrip(model, ssp, obs)
    _assert_no_inert_key(groups)


# The unified recipe still emits the incompatible torus/fracAGN pair. The composable
# recipe's emitter now removes the inert torus fraction and must round-trip successfully.
_TORUS_FRAC_CONFLICT = {"unified_agn"}


@pytest.mark.parametrize("recipe", ["composable_agn", "agn_panchromatic", "unified_agn"])
def test_agn_recipe_roundtrips_with_no_inert_key(ssp, recipe):
    """The composable AGN recipes rebuild from to_groups() with identical free and fixed values."""
    try:
        model = SEDModel.build(ssp_data=ssp, **getattr(recipes, recipe)())
    except (TengriIOError, FileNotFoundError) as exc:
        # The recipe needs a Synthesizer grid that is not in this checkout; the build names it.
        assert "grid" in str(exc).lower(), str(exc)
        pytest.skip(f"{recipe}: data file not in this checkout")
    groups = model.spec.to_groups()
    if recipe in _TORUS_FRAC_CONFLICT:
        with pytest.raises(ConfigError, match="agn_torus_frac and fracAGN"):
            SEDModel.build(ssp_data=ssp, **groups)
        return
    rebuilt = SEDModel.build(ssp_data=ssp, **groups)
    assert sorted(rebuilt.spec.free_params) == sorted(model.spec.free_params)
    assert rebuilt.spec.get_fixed_values() == model.spec.get_fixed_values()
    assert all(
        rebuilt.spec.get_distribution(name) == model.spec.get_distribution(name)
        for name in model.spec.all_params
    )
    assert tuple(
        getattr(rebuilt, name)
        for name in (
            "_agn_model",
            "_agn_disc_block",
            "_agn_nlr_block",
            "_agn_blr_block",
            "_agn_feii_block",
            "_agn_torus_block",
            "_agn_attenuation_block",
            "_agn_norm",
            "_agn_polar_law",
        )
    ) == tuple(
        getattr(model, name)
        for name in (
            "_agn_model",
            "_agn_disc_block",
            "_agn_nlr_block",
            "_agn_blr_block",
            "_agn_feii_block",
            "_agn_torus_block",
            "_agn_attenuation_block",
            "_agn_norm",
            "_agn_polar_law",
        )
    )
    _assert_no_inert_key(groups)
