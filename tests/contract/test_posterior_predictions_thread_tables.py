# SPDX-License-Identifier: BSD-3-Clause
"""Posterior predictions pass the model tables as jit arguments (#3153).

``SEDModel.predict_photometry`` and ``predict_properties`` called without their
table arguments close over ``self.ssp_data`` and the template and z-table
arrays. JAX bakes those into the compiled program as constants. On the AGN recipe
that is 224 MB (photometry) and 251 MB (properties) of constants, which the
persistent compile cache then stores. The posterior's own prediction calls
(``properties``, ``observables``, ``posterior_predictive``) take the tables as
``shared`` arguments, as the fit objective already does. These tests pin the seam:

1. The traced program of each prediction callable the posterior builds holds no
   constant as large as the SSP flux grid.
2. The values agree with calling the model directly, at rtol 1e-12.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.contract

_N_DRAWS = 4


def _build_model(synthetic_ssp, simple_observation):
    from tengri import Fixed, Parameters, SEDModel, Uniform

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
    return SEDModel(spec, synthetic_ssp, observation=simple_observation)


@pytest.fixture
def posteriors(synthetic_ssp, simple_observation):
    """A sampled posterior, its MAP twin and the model they both carry."""
    from tengri.inference.posterior import Posterior

    model = _build_model(synthetic_ssp, simple_observation)
    free = tuple(model.spec.free_params)
    draws = [model.spec.sample(k) for k in jax.random.split(jax.random.PRNGKey(11), _N_DRAWS)]
    samples = {k: jnp.stack([jnp.asarray(d[k]) for d in draws]) for k in free}
    params = {k: samples[k][0] for k in free}
    sampled = Posterior(
        samples=samples,
        params=params,
        method="mcmc_nuts",
        wall_time_s=1.0,
        diagnostics={},
        _model=model,
    )
    point = Posterior(
        samples=None,
        params=params,
        method="map",
        wall_time_s=1.0,
        diagnostics={},
        _model=model,
    )
    return model, sampled, point


def _all_consts(closed) -> list:
    """Every constant of ``closed`` and of the jaxprs nested in its equations."""
    found = list(closed.consts)
    for eqn in closed.jaxpr.eqns:
        for value in eqn.params.values():
            for item in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(item, "jaxpr") and hasattr(item, "consts"):
                    found.extend(_all_consts(item))
                elif hasattr(item, "eqns"):
                    found.extend(_all_consts(jax.core.ClosedJaxpr(item, ())))
    return found


def _record_vmap_chunked(monkeypatch):
    """Record the ``(fn, shared)`` pairs the posterior hands to ``vmap_chunked``."""
    from tengri.utils import batching

    real = batching.vmap_chunked
    seen = []

    def spy(fn, chunk_size=16, *, shared=None):
        seen.append((fn, shared))
        return real(fn, chunk_size=chunk_size, shared=shared)

    monkeypatch.setattr(batching, "vmap_chunked", spy)
    return seen


def _entry_points(post, model):
    """The three posterior prediction entry points that reach the model."""
    n_bands = int(np.asarray(model.predict_photometry(post.params)).shape[-1])
    return {
        "property": lambda: post.properties["stellar_mass"],
        "observables": lambda: post.observables(approx=True),
        "posterior_predictive": lambda: post.posterior_predictive(
            jnp.ones(n_bands), jnp.ones(n_bands)
        ),
    }


@pytest.mark.parametrize("entry", ["property", "observables", "posterior_predictive"])
def test_traced_program_holds_no_ssp_sized_constant(posteriors, monkeypatch, entry):
    """No constant in a traced posterior prediction is as large as the SSP flux cube.

    The callable is taken from what the posterior actually hands to
    ``vmap_chunked``, then traced under ``jax.vmap`` with the same ``shared``
    argument. A callable that closes over the tables keeps them as constants.
    """
    model, sampled, _point = posteriors
    seen = _record_vmap_chunked(monkeypatch)
    _entry_points(sampled, model)[entry]()
    assert seen, f"{entry} did not evaluate through vmap_chunked"
    fn, shared = seen[-1]
    batch = sampled.samples

    if shared is None:
        jaxpr = jax.make_jaxpr(lambda b: jax.vmap(fn)(b))(batch)
    else:
        jaxpr = jax.make_jaxpr(lambda b, sh: jax.vmap(fn, in_axes=(0, None))(b, sh))(batch, shared)
    ssp_nbytes = np.asarray(model.ssp_data.ssp_flux).nbytes
    sizes = [int(np.asarray(c).nbytes) for c in _all_consts(jaxpr)]
    largest = max(sizes, default=0)
    # The largest constant that remains is reported, so a later regression shows its size.
    print(f"largest remaining constant ({entry}): {largest} B; SSP cube {ssp_nbytes} B")
    big = [n for n in sizes if n >= ssp_nbytes]
    assert big == [], (
        f"constants at or above the SSP cube size ({ssp_nbytes} B): {big}; largest {largest} B"
    )


def test_property_values_match_direct_model_call(posteriors):
    model, sampled, point = posteriors
    free = tuple(model.spec.free_params)
    ref = jnp.stack(
        [
            model.predict_properties(
                {k: sampled.samples[k][i] for k in free}, properties=("stellar_mass",)
            )["stellar_mass"]
            for i in range(_N_DRAWS)
        ]
    )
    np.testing.assert_allclose(
        np.asarray(sampled.properties["stellar_mass"]), np.asarray(ref), rtol=1e-12
    )
    ref_map = model.predict_properties(point.params, properties=("stellar_mass",))["stellar_mass"]
    np.testing.assert_allclose(
        np.asarray(point.properties["stellar_mass"]), np.asarray(ref_map), rtol=1e-12
    )


def test_photometry_values_match_direct_model_call(posteriors):
    model, sampled, _point = posteriors
    free = tuple(model.spec.free_params)
    ref = jnp.stack(
        [
            model.predict_photometry({k: sampled.samples[k][i] for k in free})
            for i in range(_N_DRAWS)
        ]
    )
    observed = sampled.observables(approx=True)
    np.testing.assert_allclose(np.asarray(observed), np.asarray(ref), rtol=1e-12)
