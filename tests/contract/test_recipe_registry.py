# SPDX-License-Identifier: BSD-3-Clause
"""Contract: the recipe registry holds the public recipe functions themselves (D13 S1, #3547)."""

from __future__ import annotations

import pytest

from tengri import recipes

pytestmark = pytest.mark.contract


def test_registry_lists_exactly_the_public_recipes():
    assert set(recipes.RECIPES) == set(recipes.__all__)


@pytest.mark.parametrize("name", recipes.__all__)
def test_registry_entry_is_the_public_function(name):
    """Same object, not a copy or a wrapper, so the two routes cannot drift apart."""
    assert recipes.RECIPES[name] is getattr(recipes, name)


@pytest.mark.parametrize("name", recipes.__all__)
def test_recipe_returns_a_fresh_dict_each_call(name):
    first, second = recipes.recipe(name), recipes.recipe(name)
    assert first.keys() == getattr(recipes, name)().keys()
    assert first is not second


def test_unknown_recipe_name_raises_and_lists_the_known_ones():
    with pytest.raises(KeyError, match=r"no_such_recipe.*star_forming_photometry"):
        recipes.recipe("no_such_recipe")
