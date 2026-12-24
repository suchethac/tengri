# SPDX-License-Identifier: BSD-3-Clause
"""The auto per-age table is built only when a fit makes enough likelihood evaluations (#3573).

The table's build cost scales with its cells and channels, and the lines in it. Two measured
points calibrate it: the quickstart's ugriz photometry table (about 6 s) and the 138-line table
(374.8 s). A fit repays the build after build seconds / 8.5 ms evaluations. Under
``approx='auto'`` the fitter defers the table from construction to ``run``, which counts the
method's evaluations: below the break-even the exact path serves the fit and the decline records
its count and the break-even.

Data-gated on the bare FSPS SSP (skips where absent).
"""

from __future__ import annotations

import math
from pathlib import Path

import jax
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fitter,
    Fixed,
    ForwardModel,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri.forward.population import Population
from tengri.inference import fitter as fitter_module
from tengri.observation.line_flux_data import LineFluxData

pytestmark = pytest.mark.regression_bug

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_CUE = "data/cue_weights.npz"
_UGRIZ = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]
_BANDS6 = ["galex_nuv", "des_g", "des_r", "des_i", "des_z", "wise_w1"]


@pytest.fixture(scope="module")
def ssp():
    if not Path(_BARE).is_file():
        pytest.skip(f"missing {_BARE}")
    return load_ssp_data(_BARE)


def _line_fluxes():
    if not Path(_CUE).is_file():
        pytest.skip(f"missing {_CUE}")
    w = np.load(_CUE, allow_pickle=True)
    wl = np.asarray(w["sorted_line_wavelength"], dtype=np.float64)
    names = tuple(str(x) for x in w["sorted_line_name"])
    return LineFluxData(
        names=names, wavelengths=wl, fluxes=np.ones(wl.size), errors=np.ones(wl.size)
    )


def _per_age_model(ssp, bands, line_fluxes=None):
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(bands), line_fluxes=line_fluxes),
        approx=WavePrecomp(n_subbands=5),
        redshift=Fixed(0.05),
        sfh={"type": "delayed_bq", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        met={"logzsol": Uniform(-1.0, 0.2)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": Uniform(0.0, 2.0),
            "tau_diff": Uniform(0.0, 2.0),
        },
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
            "neb_logZ_gas": Uniform(-1.0, 0.2),
        },
    )


def test_evaluation_counts_by_method():
    kw = {"n_chains": 4, "n_warmup": 1000, "n_samples": 1000}
    assert fitter_module._per_age_evaluations("mcmc_nuts", kw) == 4 * 2000 * 8
    assert fitter_module._per_age_evaluations("map", {"n_steps": 500}) == 1000
    assert fitter_module._per_age_evaluations("laplace", {"n_steps": 500}) == 0


def test_build_cost_reproduces_both_measured_points(ssp):
    photometry_only = _per_age_model(ssp, _UGRIZ)
    lines = _per_age_model(ssp, _BANDS6, line_fluxes=_line_fluxes())
    assert fitter_module._per_age_build_seconds(photometry_only) == pytest.approx(6.0, rel=1e-9)
    assert fitter_module._per_age_build_seconds(lines) == pytest.approx(374.8, rel=1e-9)


def test_map_repays_the_photometry_table_but_not_the_line_table(ssp):
    photometry_only = _per_age_model(ssp, _UGRIZ)
    lines = _per_age_model(ssp, _BANDS6, line_fluxes=_line_fluxes())
    map_evals = fitter_module._per_age_evaluations("map", {"n_steps": 500})
    assert map_evals >= fitter_module._per_age_break_even(photometry_only)
    assert map_evals < fitter_module._per_age_break_even(lines)


def test_gate_pays_at_the_break_even_and_declines_one_step_below(ssp):
    need = fitter_module._per_age_break_even(_per_age_model(ssp, _UGRIZ))
    steps_pay = math.ceil(need / fitter_module._MAP_EVALS_PER_STEP)
    assert fitter_module._per_age_evaluations("map", {"n_steps": steps_pay}) >= need
    assert fitter_module._per_age_evaluations("map", {"n_steps": steps_pay - 1}) < need


def test_auto_table_is_deferred_at_construction_and_declined_below_break_even(ssp):
    model = _per_age_model(ssp, _UGRIZ)
    ref = dict(model.spec.sample(jax.random.PRNGKey(0)))
    pred = np.asarray(model.predict_photometry(ref))
    fitter = Fitter(model, pred * 1.1, np.abs(pred) * 0.1, data_type="photometry")
    assert fitter._per_age_deferred
    # The stored model, not the property: the first read of fitter.model settles the table.
    assert getattr(fitter._model_store, "_nebular_grid_table", None) is None
    fitter.run("mcmc_nuts", n_warmup=2, n_samples=2)
    assert fitter._per_age_deferred  # still open: a later run with more draws may build it
    assert getattr(fitter.model, "_nebular_grid_table", None) is None
    reasons = [str(getattr(d, "reason", "")) for d in fitter.model._band_tables["approx"].values()]
    assert any("below the" in r and "break-even" in r for r in reasons), reasons


@pytest.fixture(scope="module")
def ugriz_fit_input(ssp):
    """Share the approximation cache key, not the fitters or their gate state."""
    model = _per_age_model(ssp, _UGRIZ)
    ref = dict(model.spec.sample(jax.random.PRNGKey(0)))
    pred = np.asarray(model.predict_photometry(ref))
    return model, pred * 1.1, np.abs(pred) * 0.1


@pytest.fixture
def small_table(monkeypatch):
    """Pay for a small real table; its node values are not the gate's oracle."""
    from tengri.components.nebular import nebular_grid_precompute

    build_grid = nebular_grid_precompute.precompute_nebular_grid

    def small_grid(*args, **kwargs):
        return build_grid(*args, **{**kwargs, "n_grid": 2})

    monkeypatch.setattr(nebular_grid_precompute, "precompute_nebular_grid", small_grid)


@pytest.fixture
def ugriz_fitter(ugriz_fit_input, small_table):
    """A deferred fitter on the ``SEDModel``."""
    fitter = Fitter(*ugriz_fit_input, data_type="photometry")
    assert fitter._per_age_deferred
    assert getattr(fitter._model_store, "_nebular_grid_table", None) is None
    return fitter


def test_plain_map_run_builds_the_ugriz_table(ugriz_fitter, monkeypatch):
    """fitter.run("map") with no settings: the quickstart's call builds the photometry table."""
    fitter = ugriz_fitter
    decide = fitter._decide_per_age_table
    decisions = []

    def record_decision(method, kwargs):
        paid = decide(method, kwargs)
        table = getattr(fitter._model_store, "_nebular_grid_table", None)
        decisions.append((method, paid, table is not None))
        return paid

    monkeypatch.setattr(fitter, "_decide_per_age_table", record_decision)
    fitter.run("map")
    assert decisions == [("map", True, True)]
    assert not fitter._per_age_deferred
    assert getattr(fitter.model, "_nebular_grid_table", None) is not None


def test_plain_mcmc_defaults_are_the_sampler_defaults_and_build_the_photometry_table(ugriz_fitter):
    """The gate counts a plain mcmc_nuts fit from the layered defaults Fitter.run merges.

    Fitter.run hands the gate ``{**get_inference_defaults(method), **kwargs}``; with no caller
    kwargs that is the defaults.toml layer alone, so the chain, warmup and sample counts the
    gate needs must all be in it. At those defaults the ugriz photometry table pays for itself.
    """
    from tengri.parameters.defaults import get_inference_defaults

    fitter = ugriz_fitter
    merged = {**get_inference_defaults("mcmc_nuts")}
    assert {"n_chains", "n_warmup", "n_samples"} <= merged.keys()
    draws = merged["n_warmup"] + merged["n_samples"]
    assert fitter_module._per_age_evaluations("mcmc_nuts", merged) == (
        merged["n_chains"] * draws * fitter_module._NUTS_EVALS_PER_DRAW
    )
    assert fitter._decide_per_age_table("mcmc_nuts", merged)
    assert not fitter._per_age_deferred
    assert getattr(fitter.model, "_nebular_grid_table", None) is not None


def test_first_model_read_before_run_settles_the_deferred_table(ugriz_fitter):
    """A deferred fitter's first model read attaches the table; no re-entry, no RecursionError."""
    fitter = ugriz_fitter
    assert fitter._per_age_deferred
    assert getattr(fitter.model, "_nebular_grid_table", None) is not None
    assert not fitter._per_age_deferred


def test_run_that_raises_before_the_gate_stays_exact_until_the_next_run(ssp):
    """Behavior chosen: an unknown method raises before the gate; the fitter stays exact (no
    table built, no silent attach) and stays deferred, so the next run decides."""
    from tengri.config.exceptions import ParameterError

    model = _per_age_model(ssp, _UGRIZ)
    ref = dict(model.spec.sample(jax.random.PRNGKey(0)))
    pred = np.asarray(model.predict_photometry(ref))
    fitter = Fitter(model, pred * 1.1, np.abs(pred) * 0.1, data_type="photometry")
    with pytest.raises(ParameterError):
        fitter.run("bogus")
    assert fitter._per_age_deferred
    assert fitter._per_age_declined
    assert getattr(fitter.model, "_nebular_grid_table", None) is None


def test_feature_precomp_that_cannot_pay_records_its_decline(ssp, monkeypatch):
    """No silent exact path: when the table cannot pay, the decline is recorded with a reason."""
    from tengri.inference import fitter as fitter_mod

    model = _per_age_model(ssp, _UGRIZ)
    ref = dict(model.spec.sample(jax.random.PRNGKey(0)))
    pred = np.asarray(model.predict_photometry(ref))
    fitter = Fitter(model, pred * 1.1, np.abs(pred) * 0.1, data_type="photometry")
    monkeypatch.setattr(fitter_mod, "_feature_precomp_can_pay", lambda *a, **k: False)
    out = fitter._add_feature_precomp(model)
    assert out is model
    reasons = [str(getattr(d, "reason", "")) for d in model._band_tables["approx"].values()]
    assert any("cannot pay" in r for r in reasons), reasons


def test_auto_keeps_a_nebular_grid_the_user_attached(ssp):
    """``approx='auto'`` keeps the user's grid, not a default-size one (#3573)."""
    from tests.components.nebular.test_nebular_grid_per_age_read import _HISTORIES, _model
    from tests.contract.test_feature_precomp_api import BANDS, _line_data, _line_waves

    m = _model(ssp, _HISTORIES["constant"], bands=BANDS, line_fluxes=_line_data())
    m.enable_fast_nebular(_line_waves(), n_grid=3)
    fitter = Fitter(m, np.ones(len(BANDS)), np.ones(len(BANDS)), approx="auto")
    assert [len(a) for a in fitter.model._nebular_grid_table.axes] == [10, 3, 3]


def test_forward_model_answers_the_per_age_question_like_its_sed_model(ssp):
    """The gate's lookup reads the chain through a ``ForwardModel`` (#4395)."""
    model = _per_age_model(ssp, _UGRIZ)
    forward = ForwardModel.build(sed=model)
    assert fitter_module._is_per_age_cue(model) is True
    assert fitter_module._is_per_age_cue(forward) is True


def test_forward_model_with_two_populations_is_not_a_per_age_cue_model(ssp):
    """No single nebular component to answer for: False, and no raise."""
    model = _per_age_model(ssp, _UGRIZ)
    forward = ForwardModel.build(
        populations=[Population(name="a", sed=model), Population(name="b", sed=model)],
        observation=model.observation,
    )
    assert len(forward.populations) == 2
    assert fitter_module._is_per_age_cue(forward) is False


def test_short_fit_through_forward_model_declines_the_table_with_a_reason(ssp, small_table):
    """``Fitter(ForwardModel)`` defers like ``Fitter(SEDModel)`` instead of paying up front."""
    model = _per_age_model(ssp, _UGRIZ)
    ref = dict(model.spec.sample(jax.random.PRNGKey(0)))
    pred = np.asarray(model.predict_photometry(ref))
    forward = ForwardModel.build(sed=model)
    fitter = Fitter(forward, pred * 1.1, np.abs(pred) * 0.1, data_type="photometry")
    assert fitter._per_age_deferred
    assert (
        getattr(fitter._model_store._inner_sed_for_delegation(), "_nebular_grid_table", None)
        is None
    )
    fitter.run("map", n_steps=1)
    assert fitter._per_age_deferred
    assert getattr(fitter.model._inner_sed_for_delegation(), "_nebular_grid_table", None) is None
    reasons = [str(getattr(d, "reason", "")) for d in fitter.model._band_tables["approx"].values()]
    assert any("below the" in r and "break-even" in r for r in reasons), reasons


def test_long_fit_through_forward_model_builds_the_table(ugriz_fit_input, small_table):
    """At the break-even, ``run`` attaches the deferred table to the wrapped ``SEDModel``."""
    model, data, noise = ugriz_fit_input
    fitter = Fitter(ForwardModel.build(sed=model), data, noise, data_type="photometry")
    assert fitter._per_age_deferred
    need = fitter_module._per_age_break_even(model)
    fitter.run("map", n_steps=math.ceil(need / fitter_module._MAP_EVALS_PER_STEP))
    # The stored model, not the property: reading fitter.model would settle an open deferral.
    inner = fitter._model_store._inner_sed_for_delegation()
    assert getattr(inner, "_nebular_grid_table", None) is not None
    assert not fitter._per_age_deferred
