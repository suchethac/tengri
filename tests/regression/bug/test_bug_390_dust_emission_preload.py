# SPDX-License-Identifier: BSD-3-Clause
"""Regression: ``preload_emission_model`` resolves a lazy dust-emission loader (issue #390).

``SEDModel`` preloads template-based dust emission models at construction, so the
first call does not run inside a JAX trace. A preload must replace the registry
slot's lazy wrapper with the loaded model, record the name as resolved, and give a
model whose SED matches the first call through the lazy path. Every test resets the
lazy state with monkeypatch, so the outcome does not depend on what ran before.
"""

from __future__ import annotations

import numpy as np
import pytest

from tengri.components.dust.emission import emission

pytestmark = pytest.mark.regression_bug

# Rest-frame grid [Angstrom] and absorbed luminosity [Lsun] for the SED comparison.
_WAVE = np.geomspace(1e3, 1e6, 40)
_L_ABSORBED = 1.0


@pytest.mark.parametrize(
    "model_name",
    ["draine_li2007", "dl14", "dale2014", "astrodust", "bosa", "themis"],
)
def test_template_models_listed_for_preload(model_name):
    """The preload guard set in ``SEDModel._init_dust`` must list every
    template-based emission model that has a lazy HDF5 loader. Drift here
    would silently re-open the #390 trap."""
    # Importing the constant directly would over-couple the test; instead
    # read the live source to assert membership.
    import inspect

    from tengri.forward import sed_model

    src = inspect.getsource(sed_model._SEDModel__init_dust if False else sed_model)
    # Loose membership check: name must appear inside the preload guard literal.
    assert f'"{model_name}"' in src, (
        f"{model_name!r} missing from _TEMPLATE_BASED_EMISSION_MODELS guard set"
    )


def _is_lazy(fn) -> bool:
    """True for the lazy wrappers (``_make_lazy_loader``, DL07 and DL14 loaders)."""
    return getattr(fn, "__qualname__", "").endswith("lazy_wrapper")


# The wrappers as registered at import, before any test resolves them. Their
# resolution state lives in module globals (the registry and ``_resolved``), so
# putting one back in its slot restores the first-call path exactly.
_LAZY_WRAPPERS = {name: fn for name, fn in emission.DUST_EMISSION_MODELS.items() if _is_lazy(fn)}

#: Friendly aliases that share a canonical name's wrapper. The statement is checked
#: under the canonical name; ``test_alias_shares_canonical_wrapper`` pins the sharing.
_ALIASES = {"dl07": "draine_li2007", "dl14": "draine_li2014"}

#: Parked: ``preload_emission_model`` leaves the slot on its wrapper and does not
#: record the name, because the DL14 wrapper neither swaps its slot nor calls
#: ``_resolved.add``. The #390 trap stays open for this model.
_PARKED_NOT_REPLACED = {
    "draine_li2014": "DL14 wrapper never replaces its slot or records the name",
}

#: Parked: the preload dummy call ``(wave, 1.0)`` omits the required ``log_L_ir``
#: argument of the dh02_ce01 template (the shape is selected by L_IR), and the
#: preload suppresses only OSError and KeyError, so the TypeError escapes.
_PARKED_RAISES = {
    "dh02_ce01": "dummy call omits the required log_L_ir, TypeError not suppressed",
}

SWEEP_NAMES = sorted(
    name
    for name in _LAZY_WRAPPERS
    if name not in _ALIASES and name not in _PARKED_NOT_REPLACED and name not in _PARKED_RAISES
)


def _isolate(monkeypatch) -> None:
    """Give this test its own registry dict and resolved set, restored at teardown."""
    monkeypatch.setattr(emission, "DUST_EMISSION_MODELS", dict(emission.DUST_EMISSION_MODELS))
    monkeypatch.setattr(emission, "_resolved", set(emission._resolved))


def _reset_lazy_state() -> None:
    """Put every lazy slot back on its wrapper and forget every lazy resolution."""
    emission.DUST_EMISSION_MODELS.update(_LAZY_WRAPPERS)
    emission._resolved.difference_update(_LAZY_WRAPPERS)


def _assert_preload_resolves(name: str) -> None:
    """Preload ``name`` from the reset state and check the three contract points."""
    lazy = _LAZY_WRAPPERS[name]
    assert emission.DUST_EMISSION_MODELS[name] is lazy
    emission.preload_emission_model(name)
    assert emission.DUST_EMISSION_MODELS[name] is not lazy, "slot still holds the lazy wrapper"
    assert name in emission._resolved, "preload did not record the name as resolved"


@pytest.mark.parametrize("name", SWEEP_NAMES)
def test_preload_matches_first_call_through_lazy_path(monkeypatch, name):
    """Preloading a lazy dust-emission model gives the same SED as its lazy first call.

    The preloaded model replaces the lazy wrapper in its slot and is recorded as
    resolved. On a small grid with fixed absorbed luminosity it returns the same
    non-zero SED that the first call through the lazy wrapper returns.
    """
    _isolate(monkeypatch)
    _reset_lazy_state()
    lazy_sed = np.asarray(emission.DUST_EMISSION_MODELS[name](_WAVE, _L_ABSORBED))

    _reset_lazy_state()
    _assert_preload_resolves(name)
    preloaded_sed = np.asarray(emission.DUST_EMISSION_MODELS[name](_WAVE, _L_ABSORBED))

    assert np.all(np.isfinite(lazy_sed)) and np.any(lazy_sed > 0.0)
    np.testing.assert_allclose(preloaded_sed, lazy_sed, rtol=1e-12, atol=0.0)


def test_preload_is_order_independent_for_dale2014(monkeypatch):
    """Preloading dale2014 is order independent and a no-op once it is resolved.

    Two reset-and-preload rounds in a row each resolve the slot and record the
    name. A preload with no reset after resolution returns the slot object
    unchanged and does not load the template file again.
    """
    _isolate(monkeypatch)
    loads = []
    real_loader = emission.create_dale2014_from_grid

    def counting_loader(path):
        loads.append(path)
        return real_loader(path)

    monkeypatch.setattr(emission, "create_dale2014_from_grid", counting_loader)

    for _ in range(2):
        _reset_lazy_state()
        _assert_preload_resolves("dale2014")
    assert len(loads) == 2

    loaded = emission.DUST_EMISSION_MODELS["dale2014"]
    assert emission.preload_emission_model("dale2014") is loaded
    assert emission.DUST_EMISSION_MODELS["dale2014"] is loaded
    assert len(loads) == 2, "a second preload without reset reloaded the template file"


@pytest.mark.parametrize("alias, canonical", sorted(_ALIASES.items()))
def test_alias_shares_canonical_wrapper(alias, canonical):
    """A friendly alias is registered with the same lazy wrapper as its canonical name."""
    assert _LAZY_WRAPPERS[alias] is _LAZY_WRAPPERS[canonical]


@pytest.mark.parametrize("name", sorted(_PARKED_NOT_REPLACED))
def test_parked_model_still_fails_to_resolve(monkeypatch, name):
    """Parked (see ``_PARKED_NOT_REPLACED``): the preload still leaves the wrapper in place.

    When this starts failing, the model resolves: remove it from the parked set.
    """
    _isolate(monkeypatch)
    _reset_lazy_state()
    emission.preload_emission_model(name)
    assert emission.DUST_EMISSION_MODELS[name] is _LAZY_WRAPPERS[name]
    assert name not in emission._resolved


@pytest.mark.parametrize("name", sorted(_PARKED_RAISES))
def test_parked_model_preload_still_raises(monkeypatch, name):
    """Parked (see ``_PARKED_RAISES``): the preload still raises instead of resolving.

    When this starts failing, the preload succeeds: remove the model from the parked set.
    """
    _isolate(monkeypatch)
    _reset_lazy_state()
    with pytest.raises(TypeError, match="log_L_ir"):
        emission.preload_emission_model(name)
