# SPDX-License-Identifier: BSD-3-Clause
"""Batch fitters gate the per-age Cue table on the same break-even policy as Fitter (#3868 item 4).

Construction defers the per-age table; ``run()`` builds it only when the total
likelihood evaluations (per-galaxy evaluations times the number of galaxies)
repay the table's build cost. Below break-even the exact path serves the fit
and the decline is recorded with both counts.

Uses the synthetic SSP (CI-runnable) and monkeypatches the per-age detectors so
no real per-age table is ever built.
"""

from __future__ import annotations

import sys
import types
import warnings

import jax
import jax.numpy as jnp
import pytest

from tengri import Fixed, Parameters, SEDModel, Uniform
from tengri.forward.sed_model import FeaturePrecomp
from tengri.inference import fitter as fitter_module
from tengri.inference.catalog_fitter import _CatalogFitterOriginal as CatalogFitter

pytestmark = pytest.mark.regression_bug


def _has_feature_precomp(model) -> bool:
    """Whether the model's approx config carries FeaturePrecomp (stub or real)."""
    cfg = getattr(model, "received_cfg", None)
    if cfg is None:
        approx = getattr(model, "approx", None)
        if approx is None:
            return False
        cfgs = approx if isinstance(approx, tuple) else (approx,)
        return any(isinstance(c, FeaturePrecomp) for c in cfgs)
    cfgs = cfg if isinstance(cfg, tuple) else (cfg,)
    return any(isinstance(c, FeaturePrecomp) for c in cfgs)


def _build_model(ssp, observation):
    """Small dpl-SFH photometry model, stellar mass as the one free param."""

    spec = Parameters(
        sfh_dpl_log_total_mass=Uniform(7.0, 12.5),
        sfh_dpl_alpha=Fixed(2.0),
        sfh_dpl_age_gyr=Fixed(5.0),
        sfh_dpl_beta=Fixed(2.0),
        sfh_dpl_tau_gyr=Fixed(3.0),
        met_logzsol=Fixed(0.0),
        dust_tau_bc=Fixed(0.3),
        dust_tau_diff=Fixed(0.2),
        redshift=Fixed(0.1),
        mean_sfh_type="dpl",
    )
    return SEDModel(spec, ssp, observation=observation)


def _galaxies(model, n=2, key=0):
    """``n`` galaxies with fractional noise around the model's photometry."""
    k = jax.random.PRNGKey(key)
    galaxies = []
    for i in range(n):
        k = jax.random.fold_in(k, i)
        true_params = dict(model.spec.sample(k))
        flux = jnp.asarray(model.predict_photometry(true_params))
        noise = jnp.abs(flux) * 0.02
        flux_obs = flux + noise * jax.random.normal(k, shape=flux.shape)
        galaxies.append(
            {"flux_obs": jnp.asarray(flux_obs), "noise": jnp.asarray(noise), "redshift": 0.1}
        )
    return galaxies


def _make_catalog_fitter(model, galaxies):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return CatalogFitter(model, galaxies, data_type="photometry", approx="auto")


# ------------------------------------------------------------------
# CatalogFitter


def test_catalog_construction_defers_per_age_table(synthetic_ssp, simple_observation, monkeypatch):
    """After construction, a per-age Cue model carries no FeaturePrecomp (deferred)."""
    monkeypatch.setattr(fitter_module, "_is_per_age_cue", lambda m: True)
    model = _build_model(synthetic_ssp, simple_observation)
    galaxies = _galaxies(model, n=2)
    fitter = _make_catalog_fitter(model, galaxies)
    # The source is the original model; the stored model may be promoted (a clone),
    # but no FeaturePrecomp top-up is attached at construction.
    assert fitter._per_age_source is model
    assert not _has_feature_precomp(fitter.model)


def test_catalog_below_break_even_records_decline(synthetic_ssp, simple_observation, monkeypatch):
    """Below break-even: decline recorded, no table, message names both counts."""
    monkeypatch.setattr(fitter_module, "_is_per_age_cue", lambda m: True)
    # Build is expensive: 1000 s => break-even ~117647 evaluations.
    monkeypatch.setattr(fitter_module, "_per_age_build_seconds", lambda m: 1000.0)
    model = _build_model(synthetic_ssp, simple_observation)
    galaxies = _galaxies(model, n=2)
    fitter = _make_catalog_fitter(model, galaxies)

    # Capture the declines recorded on the stored model: the per-galaxy Fitters
    # also record their own (uncounted) declines on it during the run.
    recorded = []
    stored = fitter.model
    real_record = stored.record_decline

    def spy_record(name, slot, reason):
        recorded.append((name, slot, str(reason)))
        return real_record(name, slot, reason)

    monkeypatch.setattr(stored, "record_decline", spy_record)
    # map with n_steps=1: 1 restart * 1 step * 2 evals/step = 2 evals/galaxy,
    # 4 galaxy-evaluations total, far below break-even.
    fitter.run("map", key=jax.random.PRNGKey(0), n_steps=1, verbose=False)

    assert fitter._per_age_source is model
    assert not _has_feature_precomp(fitter.model)
    counted = [
        r for n, s, r in recorded if n == "approx" and s == "feature_precomp" and "galaxy" in r
    ]
    assert counted, recorded
    reason = counted[0]
    assert "below the" in reason and "break-even" in reason, reason
    # Message names the total galaxy-evaluation count and the galaxy count.
    assert "4" in reason and "galaxy" in reason.lower(), reason


def test_catalog_above_break_even_resolves_with_table_policy(
    synthetic_ssp, simple_observation, monkeypatch
):
    """Above break-even: run() re-resolves with approx='auto' and no deferral."""
    monkeypatch.setattr(fitter_module, "_is_per_age_cue", lambda m: True)
    # Build is cheap: 0.001 s => break-even < 1 evaluation, anything pays.
    monkeypatch.setattr(fitter_module, "_per_age_build_seconds", lambda m: 0.001)
    calls = []
    real = fitter_module._resolve_batch_fit_approx

    def spy(model, approx, data_type, defer_per_age=False):
        calls.append((approx, defer_per_age))
        return real(model, approx, data_type, defer_per_age=defer_per_age)

    model = _build_model(synthetic_ssp, simple_observation)
    galaxies = _galaxies(model, n=2)
    fitter = _make_catalog_fitter(model, galaxies)
    monkeypatch.setattr(fitter_module, "_resolve_batch_fit_approx", spy)

    fitter.run("map", key=jax.random.PRNGKey(0), n_steps=1, verbose=False)

    assert calls == [("auto", False)], calls
    assert fitter._per_age_source is model  # source unchanged


def test_catalog_without_redshifts_builds_after_a_declined_run(
    synthetic_ssp, simple_observation, monkeypatch
):
    """No galaxy redshifts: the build path runs, and drops what the declined run memoized."""
    monkeypatch.setattr(fitter_module, "_is_per_age_cue", lambda m: True)
    monkeypatch.setattr(fitter_module, "_per_age_build_seconds", lambda m: 1000.0)
    model = _build_model(synthetic_ssp, simple_observation)
    galaxies = [{k: v for k, v in g.items() if k != "redshift"} for g in _galaxies(model, n=2)]
    fitter = _make_catalog_fitter(model, galaxies)
    fitter.run("map", key=jax.random.PRNGKey(0), n_steps=1, verbose=False)
    assert fitter._per_age_deferred is True
    exact_model = fitter.model
    fitter._dummy_fitters[False] = object()

    monkeypatch.setattr(fitter_module, "_per_age_build_seconds", lambda m: 0.001)
    fitter.run("map", key=jax.random.PRNGKey(1), n_steps=1, verbose=False)

    assert fitter._per_age_deferred is False
    assert fitter.model is not exact_model
    assert fitter._dummy_fitters == {}


def test_catalog_approx_none_never_gates(synthetic_ssp, simple_observation, monkeypatch):
    """approx=None: the construction deferral is off, run() never re-resolves."""
    monkeypatch.setattr(fitter_module, "_is_per_age_cue", lambda m: True)
    # Thresholds say "build", but approx=None means no deferral, so no gate.
    monkeypatch.setattr(fitter_module, "_per_age_build_seconds", lambda m: 0.001)
    calls = []
    real = fitter_module._resolve_batch_fit_approx

    def spy(model, approx, data_type, defer_per_age=False):
        calls.append((approx, defer_per_age))
        return real(model, approx, data_type, defer_per_age=defer_per_age)

    model = _build_model(synthetic_ssp, simple_observation)
    galaxies = _galaxies(model, n=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fitter = CatalogFitter(model, galaxies, data_type="photometry", approx=None)
    assert fitter._per_age_deferred is False
    monkeypatch.setattr(fitter_module, "_resolve_batch_fit_approx", spy)

    fitter.run("map", key=jax.random.PRNGKey(0), n_steps=1, verbose=False)

    assert calls == [], calls
    assert fitter._per_age_source is model
    assert not _has_feature_precomp(fitter.model)


def test_catalog_second_run_does_not_rebuild(synthetic_ssp, simple_observation, monkeypatch):
    """Once a run builds, later runs do not re-resolve the model."""
    monkeypatch.setattr(fitter_module, "_is_per_age_cue", lambda m: True)
    monkeypatch.setattr(fitter_module, "_per_age_build_seconds", lambda m: 0.001)
    calls = []
    real = fitter_module._resolve_batch_fit_approx

    def spy(model, approx, data_type, defer_per_age=False):
        calls.append((approx, defer_per_age))
        return real(model, approx, data_type, defer_per_age=defer_per_age)

    model = _build_model(synthetic_ssp, simple_observation)
    galaxies = _galaxies(model, n=2)
    fitter = _make_catalog_fitter(model, galaxies)
    monkeypatch.setattr(fitter_module, "_resolve_batch_fit_approx", spy)

    fitter.run("map", key=jax.random.PRNGKey(0), n_steps=1, verbose=False)
    assert calls == [("auto", False)], calls
    assert fitter._per_age_deferred is False
    fitter.run("map", key=jax.random.PRNGKey(1), n_steps=1, verbose=False)
    assert calls == [("auto", False)], calls


# ------------------------------------------------------------------
# PopulationFitter: deferral at construction, factory passes it through.
# (No cheap end-to-end fixture exists; the CatalogFitter e2e tests cover the
# factory gate. This tests the decision plumbing at unit level.)


def test_population_defers_at_construction(monkeypatch):
    """PopulationFitter starts with per-age deferral on; _fit_factory passes it through."""
    monkeypatch.setattr(fitter_module, "_is_per_age_cue", lambda m: True)

    from tengri.inference.hierarchical import PopulationFitter

    class _StubSpec:
        free_params = ("sfh_field_psd_sigma", "sfh_field_psd_tau_myr")

    class _StubModel:
        def __init__(self):
            self.spec = _StubSpec()
            self.approx = None
            self.observation = None
            self.approx_configs = ()
            self.received_cfg = None
            self._nebular_grid_table = None

        def record_decline(self, name, slot, reason):
            self.declines[(name, slot)] = reason

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fitter = PopulationFitter(
            lambda psd_sigma, psd_tau_myr: _StubModel(),
            [{"flux_obs": [1.0], "noise": [0.1]}] * 3,
            data_type="photometry",
            approx="auto",
        )

    assert fitter._per_age_defer is True
    # The factory passes defer_per_age=self._per_age_defer at call time.
    captured = {}

    def spy(model, approx, data_type, defer_per_age=False):
        captured["defer_per_age"] = defer_per_age
        return fitter_module._resolve_batch_fit_approx(
            model, approx, data_type, defer_per_age=defer_per_age
        )

    monkeypatch.setattr(
        sys.modules["tengri.inference.hierarchical"], "_resolve_batch_fit_approx", spy
    )
    fitter.model_factory(psd_sigma=1.0, psd_tau_myr=50.0)
    assert captured["defer_per_age"] is True, captured


# ------------------------------------------------------------------
# Inner Fitters built after a decline stay on the exact path


class _StopAtInnerFitter(Exception):
    """Raised by the inner Fitter spy after it records the ``approx`` keyword."""


def test_catalog_inner_fitter_stays_exact_after_a_decline(
    synthetic_ssp, simple_observation, monkeypatch
):
    """After a declined run, ``_get_dummy_fitter`` passes ``approx=None``."""
    monkeypatch.setattr(fitter_module, "_is_per_age_cue", lambda m: True)
    monkeypatch.setattr(fitter_module, "_per_age_build_seconds", lambda m: 1000.0)
    model = _build_model(synthetic_ssp, simple_observation)
    galaxies = _galaxies(model, n=2)
    fitter = _make_catalog_fitter(model, galaxies)
    fitter.run("map", key=jax.random.PRNGKey(0), n_steps=1, verbose=False)
    assert fitter._per_age_deferred is True

    recorded = []

    def spy(*args, **kwargs):
        recorded.append(kwargs.get("approx"))
        raise _StopAtInnerFitter

    monkeypatch.setattr(fitter_module, "Fitter", spy)
    fitter._dummy_fitters.clear()
    with pytest.raises(_StopAtInnerFitter):
        fitter._get_dummy_fitter()
    assert recorded == [None], recorded


def test_catalog_inner_fitter_follows_a_building_gate(
    synthetic_ssp, simple_observation, monkeypatch
):
    """After a building run, ``_get_dummy_fitter`` passes the fitter's ``"auto"``."""
    monkeypatch.setattr(fitter_module, "_is_per_age_cue", lambda m: True)
    monkeypatch.setattr(fitter_module, "_per_age_build_seconds", lambda m: 0.001)
    model = _build_model(synthetic_ssp, simple_observation)
    galaxies = _galaxies(model, n=2)
    fitter = _make_catalog_fitter(model, galaxies)
    fitter.run("map", key=jax.random.PRNGKey(0), n_steps=1, verbose=False)
    assert fitter._per_age_deferred is False

    recorded = []

    def spy(*args, **kwargs):
        recorded.append(kwargs.get("approx"))
        raise _StopAtInnerFitter

    monkeypatch.setattr(fitter_module, "Fitter", spy)
    fitter._dummy_fitters.clear()
    with pytest.raises(_StopAtInnerFitter):
        fitter._get_dummy_fitter()
    assert recorded == ["auto"], recorded


def test_catalog_bias_advisory_runs_after_the_gate_builds(
    synthetic_ssp, simple_observation, monkeypatch
):
    """The LUT-bias advisory gets the post-gate model with deferral already cleared."""
    monkeypatch.setattr(fitter_module, "_is_per_age_cue", lambda m: True)
    monkeypatch.setattr(fitter_module, "_per_age_build_seconds", lambda m: 0.001)
    model = _build_model(synthetic_ssp, simple_observation)
    galaxies = _galaxies(model, n=2)
    fitter = _make_catalog_fitter(model, galaxies)
    fitter._pre_approx_model = model

    seen = []

    def spy(reference, resolved, *args, **kwargs):
        seen.append((reference, resolved, fitter._per_age_deferred, fitter.model))

    monkeypatch.setattr(fitter_module, "_warn_if_lut_bias_amplified", spy, raising=False)
    fitter.run("map", key=jax.random.PRNGKey(0), n_steps=1, verbose=False)

    assert len(seen) == 1, seen
    reference, resolved, deferred_at_call, model_at_call = seen[0]
    assert reference is model
    assert resolved is fitter.model
    assert resolved is not model
    assert deferred_at_call is False
    assert model_at_call is resolved


# ------------------------------------------------------------------
# PopulationFitter template Fitters follow the per-age gate


class _StopAtTemplateFitter(Exception):
    """Raised by the Fitter spy after it records the ``approx`` keyword."""


class _StubDistribution:
    """Minimal declared-prior stand-in for ``_physical_map``."""

    def __init__(self, lo, hi):
        self.bounds = (lo, hi)

    def unstandardize(self, u):
        return u


class _StubSpec:
    """Minimal spec read by ``build_flat_problem`` and the VI setup."""

    stochastic = False
    n_grid = 8
    mean_sfh_type = "dpl"
    bin_edges_gyr = None

    def get_distribution(self, name):
        if name == "sfh_field_psd_sigma":
            return _StubDistribution(0.1, 3.0)
        return _StubDistribution(10.0, 500.0)

    def resolve_mirrors(self, params):
        return params


def _population_stub(deferred):
    """A PopulationFitter built without construction, only the fields the setup reads."""
    from tengri.inference.hierarchical import PopulationFitter

    spec = _StubSpec()
    galaxies = [
        {
            "flux_obs": jnp.ones(2, dtype=jnp.float32),
            "noise": jnp.ones(2, dtype=jnp.float32),
        }
        for _ in range(2)
    ]
    model = types.SimpleNamespace(
        spec=spec,
        has_fixedz_photometry_precompute=False,
        predict_photometry=lambda params: jnp.zeros(4),
    )
    fitter = object.__new__(PopulationFitter)
    fitter.n_galaxies = len(galaxies)
    fitter.galaxies = galaxies
    fitter._spec = spec
    fitter._free_names = ("sfh_field_psd_sigma", "sfh_field_psd_tau_myr")
    fitter.psd_sigma_bounds = (0.1, 3.0)
    fitter.psd_tau_bounds = (10.0, 500.0)
    fitter.data_type = "photometry"
    fitter.model_factory = lambda **kwargs: model
    fitter._per_age_defer = deferred
    fitter.approx = "auto"
    return fitter


@pytest.mark.parametrize("deferred", [True, False])
def test_population_flat_template_fitter_follows_the_gate(monkeypatch, deferred):
    """``build_flat_problem`` passes ``approx=None`` while deferred, else ``auto``."""
    import tengri
    import tengri.inference._hierarchical_flat as hf

    stub = _population_stub(deferred)
    recorded = []

    def spy(*args, **kwargs):
        recorded.append(kwargs.get("approx"))
        raise _StopAtTemplateFitter

    monkeypatch.setattr(tengri, "Fitter", spy)
    with pytest.raises(_StopAtTemplateFitter):
        hf.build_flat_problem(stub, key=jax.random.PRNGKey(0), verbose=False)

    expected = None if deferred else "auto"
    assert recorded == [expected], recorded


@pytest.mark.parametrize(
    "runner",
    ["_run_native_vi_linear", "_run_native_vi_nonlinear", "_run_geovi_cfm"],
)
@pytest.mark.parametrize("deferred", [True, False])
def test_population_vi_runners_template_fitter_follows_the_gate(monkeypatch, runner, deferred):
    """The three VI runners pass ``approx=None`` while deferred, else ``auto``."""
    import tengri
    import tengri.inference.backends.vi.native as native

    if runner == "_run_geovi_cfm":
        pytest.importorskip("nifty8.re")

    stub = _population_stub(deferred)
    recorded = []

    def spy(*args, **kwargs):
        recorded.append(kwargs.get("approx"))
        raise _StopAtTemplateFitter

    def _engine(*args, **kwargs):
        return (None, None, None)

    monkeypatch.setattr(tengri, "Fitter", spy)
    monkeypatch.setattr(native, "build_native_vi_linear_engine", _engine)
    monkeypatch.setattr(native, "build_native_vi_nonlinear_engine", _engine)

    with pytest.raises(_StopAtTemplateFitter):
        getattr(stub, runner)(key=jax.random.PRNGKey(0), verbose=False)

    expected = None if deferred else "auto"
    assert recorded == [expected], recorded
