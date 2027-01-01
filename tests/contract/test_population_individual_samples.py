# SPDX-License-Identifier: BSD-3-Clause
"""A population posterior keeps every galaxy's draws, in physical units (#4601)."""

from __future__ import annotations

import jax
import numpy as np
import pytest
from scipy.stats import norm, truncnorm

from tengri import DEFAULT, Fixed, Gaussian, PopulationFitter, SEDModel, Uniform
from tengri.inference import _hierarchical_flat, hierarchical
from tengri.inference.sampling.driver import SamplerResult

pytestmark = pytest.mark.contract

_MASS = "sfh_dpl_log_total_mass"
_MU, _SIGMA, _LO, _HI = 10.0, 0.3, 9.0, 11.5
_N_GAL = 2


@pytest.fixture
def fitter(synthetic_ssp_wide, synthetic_tophat_obs):
    def factory(psd_sigma, psd_tau_myr):
        return SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=synthetic_tophat_obs,
            sfh={
                "type": ["dpl", "field"],
                "log_total_mass": Gaussian(_MU, _SIGMA, _LO, _HI),
                "psd_sigma": Uniform(0.1, 4.0, default=float(psd_sigma)),
                "psd_tau_myr": Uniform(1.0, 300.0, default=float(psd_tau_myr)),
                "all_params": Fixed(DEFAULT),
            },
            dust_attenuation={"type": "none"},
            neb={"type": "none"},
            redshift=Fixed(0.05),
        )

    template = factory(1.0, 50.0)
    flux = np.asarray(template.predict_photometry(template.spec.sample(jax.random.PRNGKey(1))))
    galaxies = [
        {"flux_obs": flux * (1.0 + 0.02 * i), "noise": np.abs(flux) * 0.05} for i in range(_N_GAL)
    ]
    return PopulationFitter(factory, galaxies)


def test_flat_sampler_draws_are_the_declared_priors_pushforward(fitter, monkeypatch):
    """Known latent draws from two chains land on the truncated-normal quantiles."""
    problems, results = [], []
    build = _hierarchical_flat.build_flat_problem

    def keep_problem(*args, **kwargs):
        problems.append(build(*args, **kwargs))
        return problems[-1]

    def known_draws(method, target, **kwargs):
        shape = (2, 3, problems[-1].n_dim)
        results.append(np.random.default_rng(0).normal(size=shape))
        return SamplerResult(draws=jax.numpy.asarray(results[-1]))

    monkeypatch.setattr(_hierarchical_flat, "build_flat_problem", keep_problem)
    monkeypatch.setattr(_hierarchical_flat, "run_sampler", known_draws)
    posterior = fitter.run("mcmc_hmc", key=jax.random.PRNGKey(0), map_steps=2, verbose=False)

    prior = truncnorm((_LO - _MU) / _SIGMA, (_HI - _MU) / _SIGMA, loc=_MU, scale=_SIGMA)
    rows = [problems[0].unravel(row) for row in results[0].reshape(6, -1)]
    assert len(posterior.individual_samples) == _N_GAL
    for g, samples in enumerate(posterior.individual_samples):
        want = prior.ppf(norm.cdf([row["gal"][_MASS][g] for row in rows]))
        np.testing.assert_allclose(samples[_MASS], want, rtol=1e-10)
        np.testing.assert_array_equal(samples["psd_xi"], [row["gal_xi"][g] for row in rows])

    got = posterior.properties["sfr_100myr"]
    model = fitter._template
    for g, samples in enumerate(posterior.individual_samples):
        for i in range(6):
            params = {
                _MASS: samples[_MASS][i],
                "sfh_field_xi": samples["psd_xi"][i],
                "sfh_field_psd_sigma": np.ravel(posterior.shared_samples["psd_sigma"])[i],
                "sfh_field_psd_tau_myr": np.ravel(posterior.shared_samples["psd_tau_myr"])[i],
            }
            want = model.predict_properties(params, names=("sfr_100myr",))["sfr_100myr"]
            np.testing.assert_allclose(got[g, i], want, rtol=1e-8)


@pytest.mark.vi
def test_geovi_draws_use_the_map_of_its_own_likelihood(fitter, monkeypatch):
    """geoVI evaluates its likelihood on the bounded normal-CDF map; so are the draws."""
    kept = []
    collect = hierarchical._collect_linear_draws

    def keep_draws(*args, **kwargs):
        kept.append(collect(*args, **kwargs))
        return kept[-1]

    monkeypatch.setattr(hierarchical, "_collect_linear_draws", keep_draws)
    posterior = fitter._run_geovi(
        key=jax.random.PRNGKey(0),
        n_iterations=1,
        n_samples=1,
        n_posterior_samples=4,
        verbose=False,
    )
    draws = kept[0][0]
    assert draws
    for g, samples in enumerate(posterior.individual_samples):
        assert len(samples[_MASS]) == len(posterior.shared_samples["psd_sigma"])
        want = [_LO + (_HI - _LO) * norm.cdf(d[f"gal_{_MASS}"][g]) for d in draws]
        np.testing.assert_allclose(samples[_MASS][-len(draws) :], want, rtol=1e-10)
        want_xi = [d["gal_psd_xi"][g] for d in draws]
        np.testing.assert_array_equal(samples["psd_xi"][-len(draws) :], want_xi)


def test_raytrace_draws_are_the_flat_seam_publication_of_the_same_rows(fitter, monkeypatch):
    """Ray Tracing publishes each galaxy's draws from the rows that make shared_samples."""
    from tengri.inference.backends.mcmc import raytrace

    problems, known = [], []
    build = _hierarchical_flat.build_flat_problem

    def keep_problem(*args, **kwargs):
        problems.append(build(*args, **kwargs))
        return problems[-1]

    def known_chain(**kwargs):
        n_total = kwargs["n_steps"]
        rows = np.random.default_rng(1).normal(size=(n_total, problems[-1].n_dim))
        known.append(rows)
        return jax.numpy.asarray(rows), None, jax.numpy.ones(n_total), 0

    monkeypatch.setattr(_hierarchical_flat, "build_flat_problem", keep_problem)
    monkeypatch.setattr(raytrace, "sample_raytrace", known_chain)
    posterior = fitter._run_raytrace(
        key=jax.random.PRNGKey(0), n_burnin=2, n_steps=6, verbose=False
    )

    # The first two rows are burn-in and must not appear in any published array.
    rows = [problems[0].unravel(row) for row in known[0][2:]]
    prior = truncnorm((_LO - _MU) / _SIGMA, (_HI - _MU) / _SIGMA, loc=_MU, scale=_SIGMA)
    assert posterior._model is fitter._template
    assert len(posterior.individual_samples) == _N_GAL

    sigma_lo, sigma_hi = fitter.psd_sigma_bounds
    want_sigma = sigma_lo + (sigma_hi - sigma_lo) * norm.cdf([r["psd_sigma_u"] for r in rows])
    np.testing.assert_allclose(posterior.shared_samples["psd_sigma"], want_sigma, rtol=1e-10)

    for g, samples in enumerate(posterior.individual_samples):
        want = prior.ppf(norm.cdf([row["gal"][_MASS][g] for row in rows]))
        np.testing.assert_allclose(samples[_MASS], want, rtol=1e-10)
        np.testing.assert_array_equal(samples["psd_xi"], [row["gal_xi"][g] for row in rows])
