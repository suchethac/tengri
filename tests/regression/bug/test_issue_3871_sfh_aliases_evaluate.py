#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Every SFH registry spelling of an age-anchored family is anchored and evaluates (#3871).

``db`` and ``dbp`` raised ``TypeError: ... missing 1 required keyword-only argument:
'age_universe_yr'`` once the registered functions were renamed ``dense_basis_latent`` /
``dense_basis_pure_latent``, because the age-anchoring rule matched ``entry.fn.__name__``
instead of the entry's canonical ``name``. The rule is by canonical name now; this test
enumerates the registry rather than listing aliases by hand.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tengri.components.stellar.component import (
    _AGE_FAMILIES,
    _is_age_anchored,
    age_universe_kwargs,
)
from tengri.components.stellar.sfh._prior_sampling import sample_sfh_prior
from tengri.components.stellar.sfh.registry import SFH_REGISTRY

pytestmark = pytest.mark.regression_bug

_ANCHORED_SPELLINGS = sorted(k for k, v in SFH_REGISTRY.items() if v.name in _AGE_FAMILIES)
_ALIASES = sorted(k for k, v in SFH_REGISTRY.items() if k != v.name)


def test_the_walk_covers_the_aliases_that_broke():
    assert {"db", "dbp"} <= set(_ANCHORED_SPELLINGS)
    assert {"db", "dbp"} <= set(_ALIASES)


@pytest.mark.parametrize("name", sorted(SFH_REGISTRY))
def test_a_spelling_is_anchored_exactly_when_its_canonical_family_is(name):
    anchored = SFH_REGISTRY[name].name in _AGE_FAMILIES
    assert _is_age_anchored(name) == anchored
    assert ("age_universe_yr" in age_universe_kwargs(name, 0.1)) == anchored


@pytest.mark.parametrize("name", _ANCHORED_SPELLINGS)
@pytest.mark.parametrize("with_field", [False, True])
def test_every_anchored_spelling_evaluates_a_prior_draw(name, with_field):
    family = [name, "field"] if with_field else name
    _age_yr, curves = sample_sfh_prior(family, jax.random.PRNGKey(0), n=3, redshift=0.1)
    assert bool(jnp.all(jnp.isfinite(curves)))
    assert float(jnp.max(curves)) > 0.0
