# SPDX-License-Identifier: BSD-3-Clause
"""A population photometry fit reads the photometry table, like a single-galaxy fit (#4345)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, ForwardModel, SEDModel, WavePrecomp
from tengri.forward.population_sed_model import PopulationSEDModel
from tengri.inference.context import InferenceContext
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.contract

_N_GAL = 3
_MASS = "sfh_declining_exp_log_total_mass"


def _template(ssp, obs, approx=None):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        approx=approx,
        sfh={"type": "declining_exp", "all_params": FREE},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.05),
    )


def _draws(template):
    """One free-parameter dict per galaxy."""
    keys = jax.random.split(jax.random.PRNGKey(3), _N_GAL)
    free = template.spec.free_params
    return [{name: template.spec.sample(key)[name] for name in free} for key in keys]


def _stack(draws):
    return {name: jnp.stack([jnp.asarray(d[name]) for d in draws]) for name in draws[0]}


def _forward(template, obs, shared=()):
    """A population forward whose data are 5% mocks of ``_draws``."""
    fluxes = [np.asarray(template.predict_photometry(d)) for d in _draws(template)]
    galaxies = [{"flux_obs": jnp.asarray(f), "noise": jnp.asarray(0.05 * f)} for f in fluxes]
    population = PopulationSEDModel(sed=template, galaxies=galaxies, shared=shared)
    return ForwardModel.build(population=population, observation=obs)


def _objective(forward, **kwargs):
    """The fit's own objective, its gradient function and a starting point."""
    context = InferenceContext.from_target(Fitter(forward, **kwargs))
    start = context.initial_params(jax.random.PRNGKey(1))
    return jax.jit(jax.value_and_grad(context.neg_log_posterior_fn)), start, context.data_args


def test_the_default_fit_attaches_the_table(synthetic_ssp_wide, synthetic_tophat_obs):
    forward = _forward(_template(synthetic_ssp_wide, synthetic_tophat_obs), synthetic_tophat_obs)
    assert Fitter(forward).model.approx.wave_precomp
    assert not Fitter(forward, approx=None).model.approx.wave_precomp
    assert not forward.approx.wave_precomp


def test_the_fit_objective_gets_cheaper(synthetic_ssp_wide, synthetic_tophat_obs):
    forward = _forward(_template(synthetic_ssp_wide, synthetic_tophat_obs), synthetic_tophat_obs)
    flops = {}
    for approx in ("auto", None):
        jax.clear_caches()
        grad, start, data = _objective(forward, approx=approx)
        flops[approx] = grad.lower(start, data).compile().cost_analysis()["flops"]
    print(f"gradient FLOPs: table {flops['auto']:.4g}, exact {flops[None]:.4g}")
    assert 0 < 3 * flops["auto"] < flops[None]


def test_the_fit_objective_and_gradient_match_the_exact_path(
    synthetic_ssp_wide, synthetic_tophat_obs
):
    forward = _forward(_template(synthetic_ssp_wide, synthetic_tophat_obs), synthetic_tophat_obs)
    grad, start, data = _objective(forward)
    value, slopes = grad(start, data)
    exact_grad, _, exact_data = _objective(forward, approx=None)
    exact_value, exact_slopes = exact_grad(start, exact_data)
    assert float(value) == pytest.approx(float(exact_value), rel=5e-3)
    assert set(slopes) == set(exact_slopes)
    for name, slope in slopes.items():
        slope, exact = np.asarray(slope), np.asarray(exact_slopes[name])
        assert np.all(np.isfinite(slope)) and np.all(slope != 0.0), name
        np.testing.assert_allclose(slope, exact, atol=5e-3 * np.abs(exact).max(), err_msg=name)


@pytest.mark.parametrize("shared", [(), (_MASS,)], ids=["per_galaxy", "one_shared"])
def test_photometry_equals_galaxies_evaluated_one_at_a_time(
    synthetic_ssp_wide, synthetic_tophat_obs, shared
):
    obs = synthetic_tophat_obs
    template = _template(synthetic_ssp_wide, obs, WavePrecomp())
    draws = _draws(template)
    draws = [{**d, **{name: draws[0][name] for name in shared}} for d in draws]
    params = {**_stack(draws), **{name: draws[0][name] for name in shared}}
    table = _forward(template, obs, shared).predict_observables(params)
    exact = _forward(_template(synthetic_ssp_wide, obs), obs, shared).predict_observables(params)
    single = np.stack([np.asarray(template.predict_photometry(d)) for d in draws])
    key = next(name for name in exact if np.shape(exact[name]) == single.shape)
    np.testing.assert_allclose(table[key], single, rtol=1e-10)
    np.testing.assert_allclose(table[key], exact[key], rtol=5e-3)


def test_names_with_the_population_prefix_reach_the_table(
    synthetic_ssp_wide, synthetic_tophat_obs
):
    template = _template(synthetic_ssp_wide, synthetic_tophat_obs, WavePrecomp())
    forward = _forward(template, synthetic_tophat_obs)
    params = _stack(_draws(template))
    prefix = forward.populations[0].name
    plain = forward.predict_observables(params)
    prefixed = forward.predict_observables({f"{prefix}.{k}": v for k, v in params.items()})
    for name, value in plain.items():
        if value is not None:
            np.testing.assert_array_equal(value, prefixed[name], err_msg=name)


def test_a_default_population_fit_runs_and_its_bias_note_reads_one_galaxy(
    synthetic_ssp_wide, synthetic_tophat_obs, monkeypatch
):
    """The table's bias is that of the shared template, priced against every galaxy's S/N."""
    from tengri.inference import fitter as fitter_module

    template = _template(synthetic_ssp_wide, synthetic_tophat_obs)
    forward = _forward(template, synthetic_tophat_obs)
    seen = []
    original = fitter_module._lut_forward_bias

    def spy(*args, **kwargs):
        seen.append(original(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(fitter_module, "_lut_forward_bias", spy)
    Fitter(forward).run("map", key=jax.random.PRNGKey(0), n_steps=2)
    table = template.with_approx(WavePrecomp())
    central = fitter_module._central_params(template.spec)
    exact = np.asarray(template.predict_photometry(central))
    expected = np.abs(np.asarray(table.predict_photometry(central)) / exact - 1.0)
    (bias,) = seen
    np.testing.assert_allclose(bias, expected, rtol=1e-6)
