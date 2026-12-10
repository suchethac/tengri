# SPDX-License-Identifier: BSD-3-Clause
"""Whole-fit invariants on one small dpl photometry model.

Three statements about a sampled fit, not about one component:

1. With a flat likelihood (every band carries no information) the posterior is the prior.
2. The same PRNG key reproduces every draw bit for bit, and a different key samples the
   same posterior.
3. An upper-limit band is pulled below its limit, and removing that band from the
   likelihood moves its prediction back above the limit.

Sampler budget: NUTS, 4 chains of 500 post-warmup draws, 300 warmup, shared by every fit.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

from tengri import Data, Fixed, ForwardModel, Parameters, SEDModel, Uniform
from tengri.analysis.diagnostics.autocorrelation import chain_matrix
from tengri.inference.sampling.health import summed_chain_ess
from tengri.observation.noise import DETECTED, UPPER_LIMIT

N_CHAINS = 4
FIT = dict(
    method="mcmc_nuts",
    n_chains=N_CHAINS,
    n_warmup=300,
    n_samples=500,
    n_burnin=0,
    dense_mass_matrix=False,
)
#: Absent-band convention of catalog ingest: a noise this large makes a band carry no
#: information, so the likelihood is flat in that band.
NO_INFORMATION = 1e30
#: Number of standard errors a statistic may sit from its expectation.
K = 4.0
#: Relative photometric noise of the mock detections.
DETECTION_FRAC = 0.03
TRUTH = {"sfh_dpl_log_total_mass": 10.0, "sfh_dpl_alpha": 1.5, "sfh_dpl_tau_gyr": 3.0}


def _build(synthetic_ssp, simple_observation):
    spec = Parameters(
        sfh_dpl_log_total_mass=Uniform(7.0, 12.5),
        sfh_dpl_alpha=Uniform(0.5, 3.0),
        sfh_dpl_tau_gyr=Uniform(0.5, 10.0),
        sfh_dpl_beta=Fixed(1.0),
        sfh_dpl_age_gyr=Fixed(10.0),
        met_logzsol=Fixed(-0.5),
        dust_tau_bc=Fixed(0.3),
        dust_tau_diff=Fixed(0.2),
        redshift=Fixed(0.1),
        mean_sfh_type="dpl",
    )
    return SEDModel(spec, synthetic_ssp, observation=simple_observation)


@pytest.fixture(scope="module")
def model(synthetic_ssp, simple_observation):
    return _build(synthetic_ssp, simple_observation)


@pytest.fixture(scope="module")
def forward(model):
    return ForwardModel.build(sed=model)


@pytest.fixture(scope="module")
def truth_flux(model):
    return np.asarray(model.predict_photometry({k: float(v) for k, v in TRUTH.items()}))


@pytest.fixture(scope="module")
def mock_flux(truth_flux):
    """Detections: the truth flux with 3 percent Gaussian noise, fixed seed."""
    rng = np.random.default_rng(0)
    return truth_flux * (1.0 + DETECTION_FRAC * rng.standard_normal(truth_flux.shape))


def _chains(samples, name):
    return chain_matrix(np.asarray(samples[name]), N_CHAINS)


def _ess(samples, name):
    return summed_chain_ess(_chains(samples, name), name)


# ── Test 1: a flat likelihood returns the prior ───────────────────────────────


def prior_discrepancies(chains, lo, hi, *, ess, k=K):
    """Return the statements about a Uniform(lo, hi) prior that the draws violate.

    The checks are a mean within ``k`` Monte Carlo errors of the prior mean, a sample
    standard deviation within ``k`` standard errors of the prior one, and the share of
    draws below the prior median within ``k`` binomial standard errors. For a uniform
    prior the fourth central moment is 9/5 sd**4, so the variance of the sample standard
    deviation is 0.2 sd**2 / n. ``ess`` is the bulk ESS of ``chains``.

    Parameters
    ----------
    chains : ndarray, shape (n_chains, n_draw)
        Draws of one parameter.
    lo, hi : float
        Support of the prior [parameter units].
    ess : float
        Bulk effective sample size of ``chains`` [dimensionless].
    k : float
        Tolerance in standard errors [dimensionless].

    Returns
    -------
    list of str
        One message per violated statement; empty when every statement holds.
    """
    x = np.ravel(chains)
    mu, sd = 0.5 * (lo + hi), (hi - lo) / np.sqrt(12.0)
    problems = []
    mcse = sd / np.sqrt(ess)
    if abs(x.mean() - mu) >= k * mcse:
        problems.append(f"mean {x.mean():.4f} vs prior {mu:.4f} (MCSE {mcse:.4f})")
    se_sd = sd * np.sqrt(0.2 / ess)
    if abs(x.std(ddof=1) - sd) >= k * se_sd:
        problems.append(f"sd {x.std(ddof=1):.4f} vs prior {sd:.4f} (SE {se_sd:.4f})")
    frac = float(np.mean(x < mu))
    se_frac = np.sqrt(0.25 / ess)
    if abs(frac - 0.5) >= k * se_frac:
        problems.append(f"fraction below prior median {frac:.4f} vs 0.5 (SE {se_frac:.4f})")
    return problems


@pytest.fixture(scope="module")
def prior_fit(forward, mock_flux):
    no_info = np.full_like(mock_flux, NO_INFORMATION)
    return forward.fit(mock_flux, no_info, key=jax.random.PRNGKey(0), **FIT)


def test_flat_likelihood_fit_returns_prior(model, prior_fit):
    """With no information in any band, every free parameter's draws follow its prior."""
    for name in model.spec.free_params:
        dist = model.spec.get_distribution(name)
        assert isinstance(dist, Uniform), f"{name}: prior is {type(dist).__name__}"
        lo, hi = dist.bounds
        chains = _chains(prior_fit.samples, name)
        ess = _ess(prior_fit.samples, name)
        problems = prior_discrepancies(chains, lo, hi, ess=ess)
        assert not problems, f"{name} (ESS {ess:.0f}): " + "; ".join(problems)


def test_prior_check_rejects_shifted_draws(model, prior_fit):
    """Control: the same comparison rejects the draws shifted by half a prior sd."""
    name = "sfh_dpl_alpha"
    lo, hi = model.spec.get_distribution(name).bounds
    sd = (hi - lo) / np.sqrt(12.0)
    chains = _chains(prior_fit.samples, name)
    ess = _ess(prior_fit.samples, name)
    assert not prior_discrepancies(chains, lo, hi, ess=ess)
    shifted = prior_discrepancies(chains + 0.5 * sd, lo, hi, ess=ess)
    assert shifted, "a 0.5 prior-sd shift passed the prior check, so the check cannot fail"
    assert any(p.startswith("mean") for p in shifted)
    assert any(p.startswith("fraction") for p in shifted)


# ── Test 2: PRNG key reproducibility ──────────────────────────────────────────


@pytest.fixture(scope="module")
def informative_noise(truth_flux):
    return DETECTION_FRAC * truth_flux


@pytest.fixture(scope="module")
def key_fits(forward, mock_flux, informative_noise):
    """Two fits with key 11 on the same model object, and one with key 12."""
    same_a = forward.fit(mock_flux, informative_noise, key=jax.random.PRNGKey(11), **FIT)
    same_b = forward.fit(mock_flux, informative_noise, key=jax.random.PRNGKey(11), **FIT)
    other = forward.fit(mock_flux, informative_noise, key=jax.random.PRNGKey(12), **FIT)
    return same_a, same_b, other


def test_same_key_gives_identical_draws(model, key_fits):
    """Two fits with one key return the same arrays, element for element."""
    first, second, _ = key_fits
    for name in model.spec.free_params:
        assert np.array_equal(first.samples[name], second.samples[name]), (
            f"{name}: same key, different draws"
        )


def test_other_key_gives_other_draws_same_posterior(model, key_fits):
    """A different key changes every draw and leaves the posterior mean unchanged."""
    first, _, other = key_fits
    for name in model.spec.free_params:
        a, c = np.asarray(first.samples[name]), np.asarray(other.samples[name])
        assert not np.array_equal(a, c), f"{name}: a different key gave identical draws"
        mcse_a = a.std(ddof=1) / np.sqrt(_ess(first.samples, name))
        mcse_c = c.std(ddof=1) / np.sqrt(_ess(other.samples, name))
        bound = K * np.hypot(mcse_a, mcse_c)
        gap = abs(a.mean() - c.mean())
        assert gap < bound, (
            f"{name}: posterior means {a.mean():.5f} and {c.mean():.5f} differ by "
            f"{gap:.5f}, bound {bound:.5f}"
        )


# ── Test 5: an upper limit is respected ───────────────────────────────────────

#: Band that carries the upper limit, and the limit as a fraction of its true flux.
LIMIT_BAND = 2
LIMIT_FRAC = 0.3


@pytest.fixture(scope="module")
def limit_data(truth_flux, mock_flux, informative_noise):
    """Two detections and one upper limit at 0.3 of the true flux (3-sigma convention)."""
    limit = LIMIT_FRAC * truth_flux[LIMIT_BAND]
    flux = np.array(mock_flux)
    noise = np.array(informative_noise)
    flux[LIMIT_BAND] = limit
    noise[LIMIT_BAND] = limit / 3.0
    censor = np.full(flux.shape, DETECTED, dtype=np.int32)
    censor[LIMIT_BAND] = UPPER_LIMIT
    return limit, flux, noise, censor


def _predicted_band(model, samples, band):
    """Posterior predictive photometry in one band, one value per draw (lean path, vmapped)."""
    batch = {name: np.ravel(np.asarray(samples[name])) for name in model.spec.free_params}
    predict = jax.vmap(model.predict_photometry)
    return np.asarray(predict(batch))[:, band]


@pytest.fixture(scope="module")
def limit_fits(model, forward, limit_data):
    """The limit fit, and the control in which the limit band carries no information."""
    _, flux, noise, censor = limit_data
    limited = forward.fit(
        Data(photometry=(flux, noise), censor=censor), key=jax.random.PRNGKey(5), **FIT
    )
    no_band = noise.copy()
    no_band[LIMIT_BAND] = NO_INFORMATION
    removed = forward.fit(
        Data(
            photometry=(flux, no_band),
            censor=np.full(flux.shape, DETECTED, dtype=np.int32),
        ),
        key=jax.random.PRNGKey(5),
        **FIT,
    )
    return limited, removed


def test_upper_limit_pulls_prediction_below_limit(model, limit_data, limit_fits):
    """With the limit in the likelihood, the predicted band flux sits below the limit.

    The censored likelihood gives the Gaussian CDF of (limit - model) / sigma, which
    fixes no exact posterior mass above the limit, so this is a judgment: the median
    is below the limit and at least 90 percent of draws are below 1.5 times it.
    """
    limit = limit_data[0]
    limited, _ = limit_fits
    pred = _predicted_band(model, limited.samples, LIMIT_BAND)
    below = float(np.mean(pred < 1.5 * limit))
    assert np.median(pred) < limit, (
        f"median predicted flux {np.median(pred):.4g} is not below the limit {limit:.4g}"
    )
    assert below >= 0.9, f"only {below:.3f} of draws lie below 1.5 x the limit"


def test_removing_the_limit_releases_the_prediction(model, limit_data, limit_fits):
    """Control: the same data without the limit band predicts flux above that limit."""
    limit = limit_data[0]
    _, removed = limit_fits
    pred = _predicted_band(model, removed.samples, LIMIT_BAND)
    assert np.median(pred) > limit, (
        f"without the limit the median prediction {np.median(pred):.4g} does not "
        f"exceed the limit {limit:.4g}, so the limit is not what pulls the model down"
    )
