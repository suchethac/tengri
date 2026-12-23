# SPDX-License-Identifier: BSD-3-Clause
"""The Fitter NUTS path starts its chains overdispersed, like the shared driver.

Issue #3616: ``run_nuts`` (the path ``Fitter.run("mcmc_nuts"|"mcmc_nuts_fast")``
reaches) handed ``_vmap_chains`` its 1e-3 decorrelation default, while every
sampler on the shared driver starts its chains by ``chains.start_scale``
(``OVERDISPERSION`` posterior widths plus the prior-scale cap). Two start
policies for the same sampler. ``run_nuts_fast``'s split R-hat is only a
stationarity check while it is built on 1e-3-spaced chains: a missed mode
inside the prior is invisible to it.

After the fix, ``run_nuts`` passes ``_vmap_chains`` the same scale:
``start_scale(inv_mass, PRIOR_SCALE)`` -- ``OVERDISPERSION^2 Sigma_adapted``
plus, per coordinate, ``min(PRIOR_SCALE, START_CAP sd)^2`` -- so a multi-chain
fit reports a scale in raw standardized coordinates that is at least two
posterior widths on every coordinate and cannot be smaller than the 1e-3
decorrelation constant it replaced.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.sampling.chains import PRIOR_SCALE, start_scale

pytestmark = pytest.mark.contract

_MASS_LO, _MASS_HI = 7.0, 12.5


def _forward_and_data(synthetic_ssp, simple_observation):
    """One-free-parameter dpl model (mass only), high-SNR mock: one tight mode."""
    from tengri import Fixed, ForwardModel, Parameters, SEDModel, Uniform

    spec = Parameters(
        sfh_dpl_log_total_mass=Uniform(_MASS_LO, _MASS_HI),
        sfh_dpl_alpha=Fixed(2.0),
        sfh_dpl_age_gyr=Fixed(5.0),
        sfh_dpl_beta=Fixed(2.0),
        sfh_dpl_tau_gyr=Fixed(3.0),
        met_logzsol=Fixed(1.0),
        dust_tau_bc=Fixed(0.3),
        dust_tau_diff=Fixed(0.2),
        redshift=Fixed(0.1),
        mean_sfh_type="dpl",
    )
    model = SEDModel(spec, synthetic_ssp, observation=simple_observation)
    key = jax.random.PRNGKey(0)
    truth = dict(model.spec.sample(key))
    truth["sfh_dpl_log_total_mass"] = jnp.array(10.0)
    flux = model.predict_photometry(truth)
    noise = jnp.abs(flux) * 0.01
    flux_obs = flux + noise * jax.random.normal(jax.random.fold_in(key, 1), shape=flux.shape)
    return ForwardModel.build(sed=model), flux_obs, noise


def _fit(forward, flux_obs, noise, **overrides):
    kwargs = dict(
        method="mcmc_nuts",
        key=jax.random.PRNGKey(11),
        n_warmup=60,
        n_burnin=0,
        n_samples=50,
        n_chains=4,
        verbose=False,
    )
    kwargs.update(overrides)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return forward.fit(flux_obs, noise, **kwargs)


def _spy_starts(forward, monkeypatch):
    """Record the base position and jitter ``run_nuts`` handed ``_vmap_chains``.

    Returns ``(starts, mass)``: one ``(init_flat, jitter_scale)`` entry per
    multi-chain sampling call, in the sampled (standardized, or whitened)
    coordinates, and the adapted inverse mass matrix of the same fit. The
    jitter ``_vmap_chains`` draws its per-chain starts with must be the shared
    driver's start policy applied to that adapted metric, so the assertion is
    an identity on the passed scale plus the posterior-width lower bound it
    implies.
    """
    import tengri.inference.backends.mcmc.nuts as nuts_backend

    starts, mass = [], []

    def spy_vmap_chains(_init, _scan, **kwargs):
        real = spy_vmap_chains.real
        out = real(_init, _scan, **kwargs)
        starts.append((kwargs["init_flat"].copy(), kwargs.get("jitter_scale", 1e-3)))
        # block_args is (data_args, (step_size, inverse_mass_matrix)).
        mass.append(kwargs["block_args"][1][1])
        return out

    spy_vmap_chains.real = nuts_backend._vmap_chains
    monkeypatch.setattr(nuts_backend, "_vmap_chains", spy_vmap_chains)
    return starts, mass


def test_the_fitter_nuts_chains_start_overdispersed_by_the_adapted_posterior(
    synthetic_ssp, simple_observation, monkeypatch
):
    """The chain jitter is the shared start policy, not the 1e-3 decorrelation.

    With the old 1e-3 constant the spread around the MAP is 1e-3 in raw units
    against a posterior width of ~0.05-0.2, a factor of 50-200 inside the
    bound. Fails on the 1e-3 code; passes on ``start_scale(inv_mass, PRIOR_SCALE)``.
    """
    from tengri.inference.sampling.chains import OVERDISPERSION

    forward, flux_obs, noise = _forward_and_data(synthetic_ssp, simple_observation)
    starts, mass = _spy_starts(forward, monkeypatch)
    _fit(forward, flux_obs, noise)

    assert starts, "the multi-chain path did not run"
    assert mass, "no adaptation was available at the sampling phase"
    _init_flat, jitter_scale = starts[-1]
    inv_mass = np.asarray(mass[-1]).diagonal()

    # The policy: the same scale the shared driver hands its extra chains --
    # OVERDISPERSION adapted posterior widths plus the prior-scale cap. The
    # scale can come back as a vector or as the lower factor of its covariance,
    # so compare the per-coordinate sd (the diagonal) in both forms.
    def _sd(x):
        x = np.asarray(x)
        return np.diag(x) if x.ndim == 2 else x

    expected = _sd(start_scale(jnp.asarray(mass[-1]), PRIOR_SCALE))
    actual = _sd(jitter_scale)
    assert actual.shape == expected.shape, (
        f"jitter_scale {jitter_scale!r} is not the per-coordinate start scale {expected!r}"
    )
    assert np.allclose(actual, expected, rtol=1e-5, atol=0.0), (
        f"run_nuts passed _vmap_chains jitter {actual!r}, "
        f"expected start_scale(inv_mass, PRIOR_SCALE) = {expected!r}"
    )
    # The scale must dominate the adapted posterior width on every coordinate,
    # which the 1e-3 decorrelation constant cannot.
    assert np.all(actual >= OVERDISPERSION * np.sqrt(inv_mass) - 1e-12)
    assert np.all(actual > 1e-3)
