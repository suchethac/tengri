# SPDX-License-Identifier: BSD-3-Clause
"""Population prior overrides reach the fit without changing default draws (#3643)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fitter, Fixed, ForwardModel, LogUniform, PopulationSEDModel, SEDModel
from tengri.config.exceptions import ParameterError
from tengri.parameters.priors import Uniform

pytestmark = pytest.mark.regression_bug

_SIGMA = "sfh_field_psd_sigma"
_TAU = "sfh_field_psd_tau_myr"
_MASS = "sfh_dpl_log_total_mass"
_ALPHA = "sfh_dpl_alpha"
_BOUNDS = (0.5, 1.0)


@pytest.fixture(scope="module")
def template(synthetic_ssp, simple_observation):
    return SEDModel.build(
        ssp_data=synthetic_ssp,
        observation=simple_observation,
        sfh={
            "type": ["dpl", "field"],
            "all_params": Fixed(DEFAULT),
            "psd_sigma": LogUniform(0.1, 0.4),
            "psd_tau_myr": Uniform(10.0, 30.0),
            "log_total_mass": Uniform(8.0, 10.0),
        },
        neb={"type": "none"},
        redshift=0.05,
        n_grid=12,
    )


@pytest.fixture(scope="module")
def parametric_template(synthetic_ssp, simple_observation):
    """No GP field: the physical-space log-prior refuses a stochastic SFH (#3162)."""
    return SEDModel.build(
        ssp_data=synthetic_ssp,
        observation=simple_observation,
        sfh={
            "type": "dpl",
            "all_params": Fixed(DEFAULT),
            "alpha": LogUniform(0.1, 0.4),
            "log_total_mass": Uniform(8.0, 10.0),
        },
        neb={"type": "none"},
        redshift=0.05,
        n_grid=12,
    )


@pytest.fixture
def galaxies():
    return [{"flux_obs": jnp.full(3, 1e-18), "noise": jnp.full(3, 1e-19)} for _ in range(2)]


def test_population_draws_without_overrides_are_bit_identical(template, galaxies):
    """Pin the original split and template draw for shared, galaxy and field latents."""
    pop = PopulationSEDModel(template, galaxies, priors=None)
    key = jax.random.PRNGKey(19)
    gal_key, shared_key = jax.random.split(key)
    expected = jax.vmap(template.spec.sample)(jax.random.split(gal_key, len(galaxies)))
    shared_draw = template.spec.sample(shared_key)
    for name in (_SIGMA, _TAU):
        expected[name] = shared_draw[name]
        assert pop.spec.get_distribution(name) is template.spec.get_distribution(name)
    actual = pop.spec.sample(key)
    assert actual.keys() == expected.keys()
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])


def test_override_changes_population_sampling(template, galaxies):
    """Shared draws use the override; other draws and the scalar template are unchanged."""
    shared = (_SIGMA, _TAU)
    original = PopulationSEDModel(template, galaxies, shared=shared)
    pop = PopulationSEDModel(
        template, galaxies, shared=shared, priors={_SIGMA: _BOUNDS, _TAU: (40, 80)}
    )
    forward = ForwardModel.build(population=pop, observation=template.observation)
    spec = forward.with_fixed_redshift(0.1).spec
    prior = spec.get_distribution(_SIGMA)
    assert isinstance(prior, Uniform)
    assert prior.bounds == _BOUNDS
    key = jax.random.PRNGKey(19)
    draw = jax.jit(spec.sample)(key)
    assert draw[_SIGMA].shape == ()
    assert _BOUNDS[0] <= float(draw[_SIGMA]) < _BOUNDS[1]
    assert 40 <= float(draw[_TAU]) < 80
    draws = spec.sample_batch(key, 16)
    assert draws[_SIGMA].shape == (16,)
    assert jnp.all((draws[_SIGMA] >= _BOUNDS[0]) & (draws[_SIGMA] < _BOUNDS[1]))
    assert jnp.ptp(draws[_SIGMA]) > 0
    assert template.spec.get_distribution(_SIGMA).bounds == (0.1, 0.4)
    np.testing.assert_array_equal(draw[_MASS], original.spec.sample(key)[_MASS])


def test_override_changes_fit_bounds_and_transform(template, galaxies):
    """A shared field prior's override sets the fit's bounds and its latent transform."""
    pop = PopulationSEDModel(template, galaxies, shared=(_SIGMA,), priors={_SIGMA: _BOUNDS})
    fitter = Fitter(ForwardModel.build(population=pop, observation=template.observation))
    assert fitter._bounds[_SIGMA] == _BOUNDS
    latents = fitter._initialize_unbounded(jax.random.PRNGKey(0))
    physical = fitter._to_physical(jax.tree.map(jnp.zeros_like, latents))
    assert physical[_SIGMA] == 0.75
    np.testing.assert_array_equal(physical[_TAU], [20.0, 20.0])


def test_override_changes_fit_prior(parametric_template, galaxies):
    """A fit counts a shared prior once and each galaxy's prior separately."""
    pop = PopulationSEDModel(
        parametric_template, galaxies, shared=(_ALPHA,), priors={_ALPHA: _BOUNDS}
    )
    fitter = Fitter(
        ForwardModel.build(population=pop, observation=parametric_template.observation)
    )
    assert fitter._bounds[_ALPHA] == _BOUNDS
    latents = fitter._initialize_unbounded(jax.random.PRNGKey(0))
    physical = fitter._to_physical(jax.tree.map(jnp.zeros_like, latents))
    assert physical[_ALPHA] == 0.75
    np.testing.assert_array_equal(physical[_MASS], [9.0, 9.0])
    log_prior = jax.jit(fitter._build_logprior_fn())
    assert float(log_prior(physical)) == pytest.approx(-math.log(0.5) - 2 * math.log(2))
    assert float(log_prior({**physical, _ALPHA: 0.3})) == -math.inf


@pytest.mark.parametrize(
    ("shared", "priors", "message"),
    [
        (("typo",), {"typo": _BOUNDS}, "unknown parameter.*typo"),
        ((_SIGMA,), {_SIGMA: _BOUNDS, _TAU: (40, 80)}, "psd_tau_myr.*not in shared"),
        ((_SIGMA,), {_SIGMA: (1, 0.5)}, "psd_sigma.*low < high"),
        ((_SIGMA,), {_SIGMA: (1, 1)}, "psd_sigma.*low < high"),
        (("redshift",), {"redshift": (0.05, 0.1)}, "redshift.*Fixed"),
    ],
)
def test_invalid_population_prior_raises(template, galaxies, shared, priors, message):
    """Reject invalid overrides without changing which template parameters are free."""
    with pytest.raises(ParameterError, match=message):
        PopulationSEDModel(template, galaxies, shared=shared, priors=priors)
