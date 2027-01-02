# SPDX-License-Identifier: BSD-3-Clause
"""The AGN attenuation law form refuses the keys its block does not read (#3787).

``agn={'atten': {'law': 'prevot_smc', <key>: prior}}`` lowers to the ``smc_prevot`` block,
which reads only ``agn_ebv``. The type form refuses every other attenuation block's key by
name. The law form has no ``'type'``, so the refusal was skipped and the six keys of #3787
(the polar-dust and GRAHSP parameters) were accepted and then dropped without effect.
"""

import jax
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, SEDModel, Uniform
from tengri.components.agn.blocks._consumes import AGN_BLOCK_CONSUMES
from tengri.config.exceptions import ParameterError
from tengri.parameters.agn_ownership import _AGN_PARTITION, _agn_param_group
from tengri.parameters.groups import _VALID_AGN_ATTEN_LAWS, parse_groups

pytestmark = pytest.mark.regression_bug

_LAW_BLOCK_KEYS = AGN_BLOCK_CONSUMES[("attenuation", "smc_prevot")]
# Keys another attenuation block reads that the law's block does not. Shared ``agn_*``
# names (``agn_cos_inc``) are read by the top level for every block and are never inert,
# so only names the atten group owns are checked.
_UNREAD_ATTEN_KEYS = sorted(
    name
    for (category, block), names in AGN_BLOCK_CONSUMES.items()
    if category == "attenuation" and block != "smc_prevot"
    for name in names
    if name not in _LAW_BLOCK_KEYS and _agn_param_group(name) == "agn.atten"
)


def test_the_check_has_keys_to_refuse():
    """Guards the parametrization: an empty list would pass the refusal test vacuously."""
    assert {"agn_polar_T", "agn_grahsp_ebv"} <= set(_UNREAD_ATTEN_KEYS)


@pytest.mark.parametrize("law", sorted(_VALID_AGN_ATTEN_LAWS))
@pytest.mark.parametrize("key", _UNREAD_ATTEN_KEYS)
def test_law_form_refuses_a_key_its_block_does_not_read(law, key):
    """The law form raises the same 'does not read' refusal as the type form."""
    with pytest.raises(ParameterError, match="does not read") as info:
        parse_groups(
            agn={"type": "composable", "atten": {"law": law, key: 0.1}},
            redshift=Fixed(0.1),
            sfh={"type": ["dpl", "field"], "all_params": FREE},
        )
    assert repr(key) in str(info.value)


def _first_owned_short_key(category: str) -> str:
    """A short key the category owns (its own parameter, so the refusal, not a typo, fires)."""
    return sorted(
        name.removeprefix("agn_")
        for name, owner in _AGN_PARTITION.items()
        if owner == f"agn.{category}"
    )[0]


@pytest.mark.parametrize("category", ["disc", "torus", "nlr", "blr", "feii"])
def test_typeless_sub_block_refuses_an_explicit_key(category):
    """A sub-block naming no type is 'none' (docs: "Omitting one deactivates it")."""
    key = _first_owned_short_key(category)
    with pytest.raises(ParameterError, match="does not read") as info:
        parse_groups(
            agn={"type": "composable", category: {key: 0.1}},
            redshift=Fixed(0.1),
            sfh={"type": ["dpl", "field"], "all_params": FREE},
        )
    assert "type 'none'" in str(info.value)
    assert repr(key) in str(info.value)


def test_law_form_accepts_the_key_it_reads():
    """agn_ebv is read by the law's block, so the same grammar accepts it."""
    parse_groups(
        agn={"type": "composable", "atten": {"law": "prevot_smc", "agn_ebv": 0.1}},
        redshift=Fixed(0.1),
        sfh={"type": ["dpl", "field"], "all_params": FREE},
    )


def test_the_read_key_moves_the_photometry(synthetic_ssp_wide, simple_observation):
    """The accepted agn_ebv is live: photometry changes between two values."""
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=simple_observation,
        agn={
            "type": "composable",
            "all_params": Fixed(DEFAULT),
            "disc": {"type": "powerlaw", "all_params": Fixed(DEFAULT)},
            "atten": {"law": "prevot_smc", "agn_ebv": Uniform(0.0, 0.5)},
        },
        redshift=Fixed(0.1),
        sfh={"type": ["dpl", "field"], "all_params": FREE},
    )
    base = dict(model.spec.sample(jax.random.PRNGKey(0)))
    low = np.asarray(model.predict({**base, "agn_ebv": 0.0}).rest_sed())
    high = np.asarray(model.predict({**base, "agn_ebv": 0.4}).rest_sed())
    assert not np.array_equal(low, high)
