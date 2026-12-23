# SPDX-License-Identifier: BSD-3-Clause
"""Looking up a recipe, a parameter or a filter by a reasonable name finds it (#3547)."""

from __future__ import annotations

import numpy as np
import pytest

import tengri
import tengri.observation.filters as filters
from tengri import recipes

pytestmark = pytest.mark.contract


@pytest.fixture
def fetched(monkeypatch):
    """Record the SVO id each load asks for, without a download."""
    ids = []

    def fake_download(svo_id, cache_dir=None, short_name=None):
        ids.append(svo_id)
        return np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 0.0])

    monkeypatch.setattr(filters, "download_filter", fake_download)
    return ids


def test_recipe_is_public():
    assert "recipe" in recipes.__all__


def test_registering_a_recipe_name_twice_is_refused(monkeypatch):
    first = recipes.RECIPES["photoz"]
    monkeypatch.setattr(recipes, "RECIPES", dict(recipes.RECIPES))
    with pytest.raises(ValueError, match="'photoz' is already registered"):
        recipes._register("photoz")(dict)
    assert recipes.RECIPES["photoz"] is first


@pytest.mark.parametrize("query", ["lya escape", "escape LYA", "neutral fraction"])
def test_search_needs_every_word_in_any_order(query):
    hits = tengri.search(query)
    assert len(hits) > 0
    for word in query.lower().split():
        assert all(word in " ".join(map(str, hit.values())).lower() for hit in hits)


@pytest.mark.parametrize(
    "name", ["hst_acs_wfc_f814w", "HST/ACS_WFC.F814W", "HST_F814W", "hst_f814w"]
)
def test_filter_loads_under_any_spelling_of_its_name(fetched, name):
    assert filters.load_filter(name).name == "hst_f814w"
    assert fetched == ["HST/ACS_WFC.F814W"]


def test_ambiguous_filter_spelling_lists_the_matches(fetched, monkeypatch):
    registry = {"cam_r": "X/Cam.r", "cam.r": "Y/Cam.r"}
    monkeypatch.setattr(filters, "FILTER_REGISTRY", registry)
    monkeypatch.setattr(filters, "_SVO_NAME_TO_KEY_CACHE", None)
    with pytest.raises(KeyError, match=r"cam\.r.*cam_r"):
        filters.load_filter("CAM_R")
    assert fetched == []


def test_two_keys_for_one_filter_are_not_ambiguous(fetched, monkeypatch):
    monkeypatch.setattr(filters, "FILTER_REGISTRY", {"cam_r": "X/Cam.r", "cam.r": "X/Cam.r"})
    monkeypatch.setattr(filters, "_SVO_NAME_TO_KEY_CACHE", None)
    assert filters.load_filter("CAM_R").name == "cam_r"


def test_unknown_filter_still_suggests_close_names():
    with pytest.raises(KeyError, match=r"Did you mean.*hst_f814w"):
        filters.load_filter("hst_f814wx")
