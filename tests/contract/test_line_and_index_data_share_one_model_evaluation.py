# SPDX-License-Identifier: BSD-3-Clause
"""Contract: line fluxes and spectral indices read the state the observables kernel returns.

With line fluxes off the fast table path, or with spectral indices, the prediction needs the
forward state beside the photometry. The old route built it with a second ``predict_state``
call, so the component chain ran twice per prediction. The observables kernel now takes a
static ``with_state`` flag that returns the state with the observables, so the chain runs once.

Three claims, on the synthetic SSP:

1. The chain is traced once per prediction on the new route and twice on the old one.
2. Predictions equal the old route's values: the flag-off kernel's observables plus the feature
   quantities from a separately computed ``predict_state``.
3. A photometry-only prediction does not use the flag: its kernel is the same compiled program,
   with one cache entry, and its value equals the flag-off result.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, Observation, SEDModel, Uniform
from tengri.inference._model_cache import _default_owner
from tengri.inference._prediction import _build_prediction, _resolve_measured_line_defs
from tengri.observation.line_flux_data import LineFluxData
from tengri.observation.spectral_indices import STANDARD_INDICES

pytestmark = pytest.mark.contract

_LINES = ("Halpha", "Hbeta", "OIII_5007")
_WAVES = jnp.array([6564.61, 4862.71, 5008.24])
_INDEX_DEFS = [STANDARD_INDICES["D4000"]]
_KEY = jax.random.PRNGKey(0)
# Max relative difference from the old route, measured on the synthetic SSP: photometry 0 (exact),
# line fluxes 1.19e-11 (continuum-subtracted values, so cancellation amplifies round-off),
# indices 1.23e-16. The old route's feature state is eager here, and the cause of the line-flux
# gap is not isolated. 2e-11 is the tightest bound that passes.
_RTOL = 2e-11


def _model(ssp, obs):
    """Exact-path SED (``approx=None``): the line channel does not take the FeaturePrecomp LUT."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={"type": "dpl", "all_params": FREE},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_diff": Uniform(0.0, 2.0),
            },
            neb={"type": "none"},
            redshift=Fixed(0.1),
            approx=None,
        )


def _line_obs(phot_obs):
    lf = LineFluxData(
        names=_LINES,
        fluxes=jnp.full(3, 1e-15),
        errors=jnp.full(3, 1e-16),
        wavelengths=_WAVES,
    )
    return Observation(photometry=phot_obs.photometry, line_fluxes=lf)


def _setup(kind, ssp, phot_obs):
    """The model and the ``_build_prediction`` channel keyword arguments for one data kind."""
    if kind == "lines":
        model = _model(ssp, _line_obs(phot_obs))
        measured = _resolve_measured_line_defs(model, has_line_fluxes=True)
        assert measured is not None, "the fixture must take the measured (non-catalog) line route"
        return model, {
            "has_line_fluxes": True,
            "has_indices": False,
            "index_defs": None,
            "measured_line_defs": measured,
            "data_args": {"line_flux_waves": _WAVES},
        }
    model = _model(ssp, phot_obs)
    return model, {
        "has_line_fluxes": False,
        "has_indices": True,
        "index_defs": _INDEX_DEFS,
        "measured_line_defs": None,
        "data_args": {},
    }


def _jit_inputs(model):
    """The threaded inputs ``data_term._add_jit_inputs`` builds, for a direct call."""
    return {
        "fixed_values": dict(model.spec.get_fixed_values()),
        "ssp_data": model.ssp_data,
        "template_data": model._template_data_for_jit(),
        "ztable_data": model._ztable_data_for_jit(),
    }


def _fresh_kernel(model):
    """The observables kernel with an empty cache, so the next call traces the chain."""
    _default_owner.clear()
    return model._get_or_build_predict_observables_jit()


def _count_predict_state(monkeypatch, model):
    """Patch ``predict_state`` on the instance; the returned list gets one entry per call."""
    calls = []
    real = model.predict_state

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(model, "predict_state", counting)
    return calls


def _old_route(model, params, kind, setup, kernel, jit_inputs):
    """Two evaluations: the flag-off kernel for the observables, then a separate predict_state."""
    fv, ssp, tmpl = jit_inputs["fixed_values"], jit_inputs["ssp_data"], jit_inputs["template_data"]
    obs = kernel(params, fv, ssp, tmpl, jit_inputs["ztable_data"])
    # The old feature call omitted ztable_data (it was not threaded there).
    state = model.predict_state(params, fixed_values=fv, ssp_data=ssp, template_data=tmpl)
    out = {"phot_fnu": np.asarray(obs.phot_fnu)}
    if kind == "lines":
        out["line_fluxes"] = np.asarray(
            model.measure_line_fluxes(
                params, setup["measured_line_defs"], approx=False, state=state, fixed_values={}
            )
        )
    else:
        out["indices"] = np.asarray(
            model.predict_spectral_indices(params, _INDEX_DEFS, state=state, fixed_values={})
        )
    return out


def _new_route(model, params, setup, kernel, jit_inputs):
    """One evaluation: ``_build_prediction`` on the threaded path."""
    prediction, *_ = _build_prediction(
        model,
        params,
        "photometry",
        has_line_ratios=False,
        jit_inputs=jit_inputs,
        threaded_impl=kernel,
        **setup,
    )
    return {k: np.asarray(v) for k, v in prediction.items()}


def _max_rel(new, old):
    scale = np.maximum(np.abs(old), np.finfo(float).tiny)
    return float(np.max(np.abs(new - old) / scale))


@pytest.mark.parametrize("kind", ["lines", "indices"])
def test_chain_is_traced_once_per_prediction(
    kind, monkeypatch, synthetic_ssp_wide, synthetic_tophat_obs
):
    model, setup = _setup(kind, synthetic_ssp_wide, synthetic_tophat_obs)
    params = model.spec.sample(_KEY)
    jit_inputs = _jit_inputs(model)

    calls = _count_predict_state(monkeypatch, model)
    kernel = _fresh_kernel(model)
    _old_route(model, params, kind, setup, kernel, jit_inputs)
    assert len(calls) == 2, "the old route should trace the chain twice (kernel and feature state)"

    calls.clear()
    kernel = _fresh_kernel(model)
    _new_route(model, params, setup, kernel, jit_inputs)
    assert len(calls) == 1, "the new route should trace the chain once"


@pytest.mark.parametrize("kind", ["lines", "indices"])
def test_predictions_equal_the_old_route(kind, synthetic_ssp_wide, synthetic_tophat_obs):
    model, setup = _setup(kind, synthetic_ssp_wide, synthetic_tophat_obs)
    params = model.spec.sample(_KEY)
    jit_inputs = _jit_inputs(model)

    old = _old_route(model, params, kind, setup, _fresh_kernel(model), jit_inputs)
    new = _new_route(model, params, setup, _fresh_kernel(model), jit_inputs)

    assert set(old) <= set(new)
    for key in old:
        assert _max_rel(new[key], old[key]) <= _RTOL, f"{key}: max rel diff above {_RTOL}"


def test_photometry_only_kernel_is_unchanged(synthetic_ssp_wide, synthetic_tophat_obs):
    model = _model(synthetic_ssp_wide, synthetic_tophat_obs)
    params = model.spec.sample(_KEY)
    jit_inputs = _jit_inputs(model)
    kernel = _fresh_kernel(model)

    ref = kernel(
        params,
        jit_inputs["fixed_values"],
        jit_inputs["ssp_data"],
        jit_inputs["template_data"],
        jit_inputs["ztable_data"],
    )
    prediction, *_ = _build_prediction(
        model,
        params,
        "photometry",
        has_line_fluxes=False,
        has_indices=False,
        index_defs=None,
        data_args={},
        jit_inputs=jit_inputs,
        threaded_impl=kernel,
    )

    assert np.array_equal(np.asarray(prediction["phot_fnu"]), np.asarray(ref.phot_fnu))
    assert model._get_or_build_predict_observables_jit() is kernel
    assert kernel._cache_size() == 1
