# SPDX-License-Identifier: BSD-3-Clause
"""The auto per-age table is built only when a fit makes enough likelihood evaluations (#3573).

The table's build cost scales with its nodes, one per combination of the model's free ionization
parameters, and is stated in likelihood evaluations: build time / time saved per evaluation. Under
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
    FeaturePrecomp,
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
from tengri.inference._backend_registry import _BACKENDS
from tengri.inference._hierarchical_flat import run_flat_sampler
from tengri.inference.catalog_fitter import CatalogFitter, _vmapped_mcmc_tags
from tengri.inference.evaluation_count import (
    ADAPTED_STEPS_PER_DRAW,
    BATCHED_VALUE_WEIGHT,
    LBFGS_TYPICAL_STEPS,
    MAP_EVALS_PER_STEP,
    likelihood_evaluations,
    signature_defaults,
)
from tengri.inference.hierarchical import PopulationFitter
from tengri.inference.sampling.driver import (
    DEFAULTS as FLAT_DEFAULTS,
    method_map as flat_method_map,
)

pytestmark = pytest.mark.regression_bug

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_UGRIZ = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]


@pytest.fixture(scope="module")
def ssp():
    if not Path(_BARE).is_file():
        pytest.skip(f"missing {_BARE}")
    return load_ssp_data(_BARE)


def _per_age_model(ssp, bands):
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(bands)),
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


def _count(method, *, n_dim=6, engine_defaults=None, **kwargs):
    return likelihood_evaluations(method, kwargs, n_dim=n_dim, engine_defaults=engine_defaults)


def test_evaluation_counts_by_method():
    kw = {"n_chains": 4, "n_warmup": 1000, "n_burnin": 0, "n_samples": 1000}
    assert _count("mcmc_nuts", **kw) == 4 * 2000 * ADAPTED_STEPS_PER_DRAW
    assert _count("mcmc_hmc", **kw, n_leapfrog_steps=20) == 4 * 2000 * 20
    assert _count("map", n_steps=500) == LBFGS_TYPICAL_STEPS * MAP_EVALS_PER_STEP
    assert _count("map", n_steps=20) == 20 * MAP_EVALS_PER_STEP
    assert _count("map", n_steps=500, n_restarts=3) == 3 * _count("map", n_steps=500)
    assert _count("map", n_steps=500, optimizer="adam") == 500
    assert _count("laplace", n_map_steps=1000) == LBFGS_TYPICAL_STEPS * MAP_EVALS_PER_STEP


def _one_axis_model(ssp):
    """The test model with its gas parameters fixed: metallicity is the only grid axis."""
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_UGRIZ)),
        approx=WavePrecomp(n_subbands=5),
        redshift=Fixed(0.05),
        sfh={"type": "delayed_bq", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        met={"logzsol": Uniform(-1.0, 0.2)},
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
    )


def test_break_even_follows_the_tables_own_nodes(ssp):
    """Measured: 415 to 1,000 evaluations at 21 nodes, about 21,000 at 5,632."""
    assert 415 < fitter_module._per_age_break_even(_one_axis_model(ssp)) < 1000
    assert 20_000 < fitter_module._per_age_break_even(_per_age_model(ssp, _UGRIZ)) < 23_000


def test_grid_axes_are_the_axes_of_the_built_table(ssp):
    from tengri.components.nebular.nebular_grid_precompute import nebular_grid_axes

    model = _one_axis_model(ssp)
    names, axes, _ = nebular_grid_axes(model)
    table = model.with_approx((WavePrecomp(n_subbands=5), FeaturePrecomp()))._nebular_grid_table
    assert names == table.axis_names == ("met_logzsol",)
    assert [len(a) for a in axes] == [len(a) for a in table.axes]


def test_a_default_map_repays_neither_table(ssp):
    """A MAP converges in 7 to 244 evaluations; hmc_multiband's took 74 and ran slower
    with the build (190 s) than without (133 s)."""
    map_evals = _count("map")
    assert map_evals < fitter_module._per_age_break_even(_one_axis_model(ssp))
    assert map_evals < fitter_module._per_age_break_even(_per_age_model(ssp, _UGRIZ))


def test_nested_sampling_counts_the_live_points_of_its_preset():
    assert _count("nss") == _count("nss", preset="accurate") == 5 * _count("nss", preset="fast")
    assert _count("nss", n_live=500) == _count("nss")


def test_gate_pays_at_the_break_even_and_declines_one_step_below(ssp):
    need = fitter_module._per_age_break_even(_per_age_model(ssp, _UGRIZ))
    steps_pay = math.ceil(need)
    assert _count("map", n_steps=steps_pay, optimizer="adam") >= need
    assert _count("map", n_steps=steps_pay - 1, optimizer="adam") < need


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


def test_plain_map_run_leaves_a_one_axis_table_unbuilt(ssp, small_table, monkeypatch):
    """fitter.run("map") with no settings, on a model with fixed gas parameters."""
    model = _one_axis_model(ssp)
    pred = np.asarray(model.predict_photometry(dict(model.spec.sample(jax.random.PRNGKey(0)))))
    fitter = Fitter(model, pred * 1.1, np.abs(pred) * 0.1, data_type="photometry")
    decide = fitter._decide_per_age_table
    decisions = []

    def record_decision(method, kwargs):
        paid = decide(method, kwargs)
        table = getattr(fitter._model_store, "_nebular_grid_table", None)
        decisions.append((method, paid, table is not None))
        return paid

    monkeypatch.setattr(fitter, "_decide_per_age_table", record_decision)
    fitter.run("map")
    assert decisions == [("map", False, False)]
    assert fitter._per_age_deferred
    assert getattr(fitter._model_store, "_nebular_grid_table", None) is None


def test_plain_mcmc_defaults_are_the_sampler_defaults_and_build_the_photometry_table(ugriz_fitter):
    """The gate counts a plain mcmc_nuts fit from the layered defaults Fitter.run merges.

    Fitter.run hands the gate ``{**get_inference_defaults(method), **kwargs}``; with no caller
    kwargs that is the defaults.toml layer alone, so the chain, warmup, burn-in and sample counts
    the gate needs must all be in it. At those defaults the ugriz photometry table pays for itself.
    """
    from tengri.parameters.defaults import get_inference_defaults

    fitter = ugriz_fitter
    merged = {**get_inference_defaults("mcmc_nuts")}
    assert {"n_chains", "n_warmup", "n_burnin", "n_samples"} <= merged.keys()
    draws = merged["n_warmup"] + merged["n_burnin"] + merged["n_samples"]
    assert _count("mcmc_nuts") == merged["n_chains"] * draws * ADAPTED_STEPS_PER_DRAW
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


def test_long_fit_through_forward_model_builds_the_table(ssp, small_table):
    """At the break-even, ``run`` attaches the deferred table to the wrapped ``SEDModel``."""
    model = _one_axis_model(ssp)
    pred = np.asarray(model.predict_photometry(dict(model.spec.sample(jax.random.PRNGKey(0)))))
    forward = ForwardModel.build(sed=model)
    fitter = Fitter(forward, pred * 1.1, np.abs(pred) * 0.1, data_type="photometry")
    assert fitter._per_age_deferred
    need = fitter_module._per_age_break_even(model)
    fitter.run("map", n_steps=math.ceil(need), optimizer="adam")
    # The stored model, not the property: reading fitter.model would settle an open deferral.
    inner = fitter._model_store._inner_sed_for_delegation()
    assert getattr(inner, "_nebular_grid_table", None) is not None
    assert not fitter._per_age_deferred


# --- Every method is counted from the settings its own engine runs with (#4519) ---


@pytest.mark.parametrize("method", sorted(_BACKENDS))
def test_every_registered_method_has_a_count_at_its_defaults(method):
    """A new backend needs a rule: without one its count is unknown, and this names it."""
    assert (_count(method) or 0) > 0


@pytest.mark.parametrize("method", sorted(_vmapped_mcmc_tags()))
def test_every_batched_catalog_method_has_a_count(method):
    defaults = signature_defaults(CatalogFitter._run_native_mcmc)
    assert (_count(method, engine_defaults=defaults) or 0) > 0


@pytest.mark.parametrize("method", sorted(flat_method_map()))
def test_every_population_method_has_a_count(method):
    defaults = {**FLAT_DEFAULTS, **signature_defaults(run_flat_sampler)}
    assert (_count(method, engine_defaults=defaults) or 0) > 0


def test_unknown_method_is_unknown_not_zero_and_builds_the_table():
    assert _count("a_method_registered_by_a_user") is None
    assert fitter_module._per_age_gate(None, None) == (True, "")


def test_laplace_importance_draws_count_as_batched_values():
    plain = _count("laplace")
    assert _count("laplace", importance_draws=8000) == plain + 8000 * BATCHED_VALUE_WEIGHT
    # A given start skips the MAP search, so only the draws are left.
    assert _count("laplace", importance_draws=8000, init_from={}) == 8000 * BATCHED_VALUE_WEIGHT


def test_mcmc_dispatch_counts_the_sampler_it_picks():
    from tengri.parameters.defaults import get_mcmc_auto_d

    draws = {"n_burnin": 0, "n_samples": 100, "n_warmup": 100}
    assert _count("mcmc", n_dim=get_mcmc_auto_d(), **draws) == _count("mcmc_nuts", **draws)
    assert _count("mcmc", n_dim=get_mcmc_auto_d() + 1, n_steps=100, n_burnin=0) == 100 * 10


def test_auto_dispatch_counts_the_method_it_picks():
    from tengri.parameters.defaults import get_mcmc_auto_d

    low, high = get_mcmc_auto_d(), get_mcmc_auto_d() + 1
    for n_dim, picked in ((low, "mcmc_nuts"), (high, "vi_nonlinear_fast")):
        count = _count("auto", n_dim=n_dim)
        assert count is not None
        assert count == _count(picked, n_dim=n_dim)


def _decision_input(fitter, monkeypatch, method, **settings):
    """The count ``run`` hands the gate, stopping before any sampling."""

    class Stop(Exception):
        pass

    seen = []

    def stop_at_gate(model, evaluations):
        seen.append(evaluations)
        raise Stop

    monkeypatch.setattr(fitter_module, "_per_age_gate", stop_at_gate)
    with pytest.raises(Stop):
        fitter.run(method, **settings)
    return seen[0]


def test_plain_hmc_run_repays_the_table(ugriz_fitter, ugriz_fit_input, monkeypatch):
    """``run("mcmc_hmc")`` takes 62,000 gradients; counted as 0, it ran without the table."""
    from tengri.inference.backends.mcmc.hmc import run_hmc

    d = signature_defaults(run_hmc)
    need = fitter_module._per_age_break_even(ugriz_fit_input[0])
    count = _decision_input(ugriz_fitter, monkeypatch, "mcmc_hmc")
    draws = d["n_warmup"] + d["n_burnin"] + d["n_samples"]
    assert count == draws * d["n_leapfrog_steps"]
    assert count > need


def test_laplace_run_from_a_given_start_does_not_count_a_map_search(ugriz_fitter, monkeypatch):
    assert _decision_input(ugriz_fitter, monkeypatch, "laplace", init_from={}) == 0


def test_laplace_importance_draws_from_a_given_start_repay_a_one_axis_table(
    ssp, ugriz_fitter, monkeypatch
):
    """8000 importance draws after a finished MAP, on a model whose table has 21 nodes.

    Such a fit of a continuity history took 2362 CPU s without the table and 717 s with it.
    """
    need = fitter_module._per_age_break_even(_one_axis_model(ssp))
    count = _decision_input(
        ugriz_fitter, monkeypatch, "laplace", init_from={}, importance_draws=8000
    )
    assert count > need


@pytest.fixture
def two_galaxies(ugriz_fit_input):
    model, data, noise = ugriz_fit_input
    return model, [{"flux_obs": data, "noise": noise} for _ in range(2)]


@pytest.mark.parametrize(
    ("surface", "engine"),
    [(CatalogFitter, CatalogFitter._run_native_mcmc), (PopulationFitter, run_flat_sampler)],
    ids=["catalog", "population"],
)
def test_batch_count_follows_the_engine_default(two_galaxies, monkeypatch, surface, engine):
    """Change an engine's own default and the count moves with it."""
    model, galaxies = two_galaxies

    def count():
        if surface is CatalogFitter:
            fitter = CatalogFitter(model, galaxies)
        else:  # the count reads only these; a full build needs a stochastic history
            fitter = object.__new__(PopulationFitter)
            fitter._template, fitter.n_galaxies = model, len(galaxies)
            fitter._per_age_defer = fitter._units_checked = True
        return _decision_input(fitter, monkeypatch, "mcmc_nuts", key=jax.random.PRNGKey(0))

    d = signature_defaults(engine)
    draws = d["n_warmup"] + d["n_burnin"] + d["n_samples"]
    assert count() == 2 * d["n_chains"] * draws * ADAPTED_STEPS_PER_DRAW
    monkeypatch.setitem(engine.__kwdefaults__, "n_samples", d["n_samples"] + 100)
    assert count() == 2 * d["n_chains"] * (draws + 100) * ADAPTED_STEPS_PER_DRAW


def test_catalog_auto_fit_is_counted(two_galaxies, monkeypatch):
    """An ``"auto"`` catalog runs one ``Fitter`` per galaxy, so it counts as those fits do."""
    model, galaxies = two_galaxies
    key = jax.random.PRNGKey(0)
    seen = _decision_input(CatalogFitter(model, galaxies), monkeypatch, "auto", key=key)
    assert seen == 2 * _count("auto", n_dim=int(model.spec.n_latent))


@pytest.mark.parametrize("method", ["mcmc_hmc", "laplace", "nss", "vi_fullrank"])
def test_single_fit_count_follows_the_runner_default(monkeypatch, method):
    from tengri.inference.backends import evidence
    from tengri.inference.backends.mcmc import hmc
    from tengri.inference.backends.vi import gaussian

    runner, name, old, new = {
        "mcmc_hmc": (hmc.run_hmc, "n_leapfrog_steps", 10, 40),
        "laplace": (_BACKENDS["laplace"].runner, "n_map_steps", 10, 20),
        "nss": (evidence.run_nss, "n_live", 100, 1000),
        "vi_fullrank": (gaussian.run_gaussian_vi, "n_steps", 1000, 4000),
    }[method]
    monkeypatch.setitem(runner.__kwdefaults__, name, old)
    before = _count(method)
    monkeypatch.setitem(runner.__kwdefaults__, name, new)
    assert _count(method) > before
