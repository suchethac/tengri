# SPDX-License-Identifier: BSD-3-Clause
"""The line grids loaded at float64 do not depend on what ran before them (#4474).

A cache keyed on the path alone keeps the arrays of its first caller, so a float32 load
handed rounded tables to every later float64 run in the same process: the Feltre axes and
line luminosities came back as float32, about 6e-8 off, with nothing said.
"""

import dataclasses

import jax
import numpy as np
import pytest

import tengri.components.agn.nlr_cloudy as nlr_cloudy
import tengri.components.nebular.shock as shock
from tengri._data_setup import find_data

pytestmark = pytest.mark.contract


def _feltre():
    return nlr_cloudy.get_feltre_backend()


def _cue():
    return nlr_cloudy.get_cue_agn_backend().weights


def _mappings():
    return shock._load_mappings_grids()


_LOADERS = {
    "feltre": (_feltre, "feltre_grid.h5"),
    "cue": (_cue, "cue_weights.npz"),
    "mappings": (_mappings, "mappings_templates.h5"),
}


def _arrays(node, path=""):
    """``{path: array}`` for every array reachable through containers and plain objects."""
    if hasattr(node, "dtype") and hasattr(node, "shape"):
        return {path: np.asarray(node)}
    if isinstance(node, dict):
        items = node.items()
    elif isinstance(node, (tuple, list)):
        items = enumerate(node)
    elif dataclasses.is_dataclass(node):
        items = [(f.name, getattr(node, f.name)) for f in dataclasses.fields(node)]
    elif hasattr(node, "__dict__") and not callable(node):
        items = vars(node).items()
    else:
        return {}
    return {k: v for key, value in items for k, v in _arrays(value, f"{path}/{key}").items()}


@pytest.fixture
def empty_caches(monkeypatch):
    """Call the returned function to forget every loaded grid; state is restored after."""

    def clear():
        nlr_cloudy.get_feltre_backend.cache_clear()
        monkeypatch.setattr(nlr_cloudy, "_CUE_AGN_BACKEND", None)
        shock._load_mappings_grids.cache_clear()

    clear()
    yield clear
    clear()


@pytest.mark.parametrize("name", sorted(_LOADERS))
def test_a_float32_load_does_not_change_a_later_float64_load(empty_caches, name):
    load, filename = _LOADERS[name]
    if find_data(filename) is None:
        pytest.skip(f"{filename} not installed")
    alone = _arrays(load())
    assert any(v.dtype.kind == "f" and v.size > 1 for v in alone.values())

    empty_caches()
    with jax.enable_x64(False):
        load()
    after = _arrays(load())

    assert after.keys() == alone.keys()
    for key, value in alone.items():
        assert after[key].dtype == value.dtype, key
        np.testing.assert_array_equal(after[key], value, err_msg=key)


@pytest.mark.skipif(find_data("feltre_grid.h5") is None, reason="feltre_grid.h5 not installed")
def test_a_custom_feltre_grid_does_not_replace_the_default(empty_caches, tmp_path):
    copy = tmp_path / "other.h5"
    copy.write_bytes(find_data("feltre_grid.h5").read_bytes())
    default = nlr_cloudy.get_feltre_backend()
    assert nlr_cloudy.get_feltre_backend(str(copy)) is not default
    assert nlr_cloudy.get_feltre_backend() is default
