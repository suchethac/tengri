# SPDX-License-Identifier: BSD-3-Clause
"""Predictions from a population fit's posterior carry one entry per galaxy (#4465).

``observables()`` and ``properties`` raised ``TypeError`` on the posterior of a
population fit, so the fitted galaxies had no model photometry or stellar masses.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import ForwardModel
from tengri.inference.posterior import Posterior

from .test_bug_4345_population_fit_uses_photometry_table import _MASS, _N_GAL, _forward, _template

pytestmark = pytest.mark.contract

_N_DRAW = 4
_N_BAND = 5


def _samples(template, shared=()):
    """Different values for every draw and galaxy; one value per draw if shared."""
    keys = jax.random.split(jax.random.PRNGKey(5), _N_DRAW * _N_GAL)
    draws = [template.spec.sample(key) for key in keys]
    grids = {
        name: jnp.asarray([d[name] for d in draws]).reshape(_N_DRAW, _N_GAL)
        for name in template.spec.free_params
    }
    return {name: grid[:, 0] if name in shared else grid for name, grid in grids.items()}


def _posterior(model, samples, params=None):
    return Posterior(
        samples=samples,
        params=params or {name: value[0] for name, value in samples.items()},
        method="NUTS",
        wall_time_s=1.0,
        diagnostics={},
        _model=model,
    )


@pytest.fixture(params=[(), (_MASS,)], ids=["per_galaxy", "one_shared"])
def population(request, synthetic_ssp_wide, synthetic_tophat_obs):
    """Template, posterior, and each galaxy's own parameters at each draw."""
    shared = request.param
    template = _template(synthetic_ssp_wide, synthetic_tophat_obs)
    samples = _samples(template, shared)
    own = [
        [
            {name: v[d] if name in shared else v[d, g] for name, v in samples.items()}
            for g in range(_N_GAL)
        ]
        for d in range(_N_DRAW)
    ]
    return template, _posterior(_forward(template, synthetic_tophat_obs, shared), samples), own


def test_photometry_is_each_galaxys_own(population):
    template, posterior, own = population
    expected = np.array([[template.predict_photometry(p) for p in row] for row in own])
    assert expected.shape == (_N_DRAW, _N_GAL, _N_BAND)
    np.testing.assert_allclose(posterior.observables(), expected, rtol=1e-10)


def test_stellar_mass_and_its_interval_are_each_galaxys_own(population):
    template, posterior, own = population
    names = ("stellar_mass",)
    expected = np.array(
        [
            [template.predict_properties(p, properties=names)["stellar_mass"] for p in row]
            for row in own
        ]
    )
    np.testing.assert_allclose(posterior.properties["stellar_mass"], expected, rtol=1e-10)
    interval = posterior.properties.ci("stellar_mass", level=0.68)
    np.testing.assert_allclose(interval, np.percentile(expected, [16, 50, 84], axis=0), rtol=1e-10)


def test_a_point_estimate_has_the_galaxy_axis(population):
    template, posterior, own = population
    point = _posterior(posterior._model, None, posterior.params)
    expected = np.array([[template.predict_photometry(p) for p in own[0]]])
    np.testing.assert_allclose(point.observables(), expected, rtol=1e-10)
    assert np.shape(point.properties["stellar_mass"]) == (_N_GAL,)


def test_one_draw_keeps_every_axis(population):
    _, posterior, _ = population
    assert posterior.observables(n_draws=1).shape == (1, _N_GAL, _N_BAND)


def test_the_summary_says_how_many_galaxies(population):
    _, posterior, _ = population
    assert "3 galaxies" in posterior.summary_table()


def test_a_single_galaxy_has_no_galaxy_axis(synthetic_ssp_wide, synthetic_tophat_obs):
    template = _template(synthetic_ssp_wide, synthetic_tophat_obs)
    samples = {name: value[:, 0] for name, value in _samples(template).items()}
    model = ForwardModel.build(sed=template, observation=synthetic_tophat_obs)
    posterior = _posterior(model, samples)
    assert posterior.observables().shape == (_N_DRAW, _N_BAND)
    assert posterior.observables(n_draws=1).shape == (1, _N_BAND)
    assert np.shape(posterior.properties["stellar_mass"]) == (_N_DRAW,)
