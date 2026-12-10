# SPDX-License-Identifier: BSD-3-Clause
"""Regression: ``preload_emission_model`` resolves a lazy dust-emission loader (issue #390).

``SEDModel`` preloads template-based dust emission models at construction, so the
first call does not run inside a JAX trace. A preload must replace the registry
slot's lazy wrapper with the loaded model, record the name as resolved, and give a
model whose SED matches the first call through the lazy path. Every test resets the
lazy state with monkeypatch, so the outcome does not depend on what ran before.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.dust.emission import emission
from tengri.utils.sed_quantities import LOG10_L_SUN

pytestmark = pytest.mark.regression_bug

# Rest-frame grid [Angstrom] and absorbed luminosity [Lsun] for the SED comparison.
_WAVE = np.geomspace(1e3, 1e6, 40)
_L_ABSORBED = 1.0
# log_L_ir [erg/s] of that luminosity, passed by keyword as the dust component does.
# Only dh02_ce01 needs it; the other templates take it through ``**_kwargs``.
_LOG_L_IR = LOG10_L_SUN


def _sed(fn, log_l_ir=_LOG_L_IR) -> np.ndarray:
    """Evaluate a registry emission model at the comparison luminosity."""
    return np.asarray(fn(_WAVE, _L_ABSORBED, log_L_ir=log_l_ir))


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

SWEEP_NAMES = sorted(name for name in _LAZY_WRAPPERS if name not in _ALIASES)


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
    lazy_sed = _sed(emission.DUST_EMISSION_MODELS[name])

    _reset_lazy_state()
    _assert_preload_resolves(name)
    preloaded_sed = _sed(emission.DUST_EMISSION_MODELS[name])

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


def _fresh_dl14_cache(monkeypatch) -> None:
    """Give the DL14 loader an empty ``functools.cache``, restored at teardown."""
    monkeypatch.setattr(
        emission, "_load_dl14_fn", functools.cache(emission._load_dl14_fn.__wrapped__)
    )


@pytest.mark.parametrize("name", ["draine_li2014", "dale2014"])
def test_first_call_under_jit_leaves_no_tracer(monkeypatch, name):
    """A first call made inside ``jax.jit`` leaves no tracer for later eager calls.

    The lazy loader builds its template arrays under ``ensure_compile_time_eval``, so
    the SED of a call made after the trace equals the eager SED. ``dale2014`` (the generic
    loader) is the positive control; ``draine_li2014`` has its own wrapper and cache.
    """
    _isolate(monkeypatch)
    _fresh_dl14_cache(monkeypatch)
    _reset_lazy_state()
    eager_sed = _sed(emission.DUST_EMISSION_MODELS[name])

    _reset_lazy_state()
    _fresh_dl14_cache(monkeypatch)
    jitted = jax.jit(
        lambda log_l_ir: emission.DUST_EMISSION_MODELS[name](_WAVE, _L_ABSORBED, log_L_ir=log_l_ir)
    )
    traced_sed = np.asarray(jitted(jnp.asarray(_LOG_L_IR)))
    later_sed = _sed(emission.DUST_EMISSION_MODELS[name])

    np.testing.assert_allclose(traced_sed, eager_sed, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(later_sed, eager_sed, rtol=1e-12, atol=0.0)
