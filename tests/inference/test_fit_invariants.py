# SPDX-License-Identifier: BSD-3-Clause
"""Whole-fit invariants on one small dpl photometry model.

Three statements about a sampled fit, not about one component:

1. With a flat likelihood (every band carries no information) the posterior is the prior.
2. The same PRNG key reproduces every draw bit for bit, and a different key samples the
   same posterior.
3. A fit with a censored band equals the fit in which that band carries no information,
   reweighted by the censored-likelihood factor of that band.

Sampler budget: NUTS, 4 chains, 300 warmup. The identity fits draw 1500 per chain, the
key-reproducibility fits 500.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Data, Fixed, ForwardModel, Parameters, SEDModel, Uniform
from tengri.analysis.diagnostics.autocorrelation import chain_matrix
from tengri.inference.sampling.health import summed_chain_ess
from tengri.observation.noise import DETECTED, UPPER_LIMIT, censored_neg_log_likelihood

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
    return forward.fit(mock_flux, no_info, key=jax.random.PRNGKey(0), **LONG)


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


# ── Test 5: a censored band is an importance reweighting ─────────────────────

#: Band declared an upper limit. Its detections-free control fit is the reference.
LIMIT_BAND = 2
#: Relative errors on the two detected bands, loose so the band-2 predictive is broad.
LOOSE_FRAC = 0.3
#: Kish effective sample size below which the reweighted comparison has no power.
MIN_KISH = 100.0
#: Draws per chain for the fits behind the identity, so every ESS is large enough.
LONG = dict(FIT, n_samples=1500)


def _predicted_band(model, samples, band):
    """Posterior predictive photometry in one band, one value per draw (lean path, vmapped)."""
    batch = {name: np.ravel(np.asarray(samples[name])) for name in model.spec.free_params}
    predict = jax.vmap(model.predict_photometry)
    return np.asarray(predict(batch))[:, band]


def _censor_log_factor(f, limit, sigma):
    """Log of the production censored-likelihood factor of one upper-limit band, per draw.

    Calls :func:`censored_neg_log_likelihood`, the function the fitter uses for a censored
    band, on a one-band vector per draw. The factor is ``Phi((limit - f) / sigma)``.
    """

    def one(fi):
        return -censored_neg_log_likelihood(
            jnp.array([limit]),
            jnp.array([sigma]),
            jnp.array([fi]),
            jnp.array([UPPER_LIMIT], dtype=jnp.int32),
        )

    return np.asarray(jax.vmap(one)(jnp.asarray(f)))


def _normalized(logw):
    w = np.exp(logw - logw.max())
    return w / w.sum()


def _kish(w):
    """Kish effective sample size of normalized weights: (sum w)^2 / sum w^2, with sum w = 1."""
    return 1.0 / np.sum(w**2)


def _weighted_sd(x, w):
    mean = np.sum(w * x)
    return np.sqrt(np.sum(w * (x - mean) ** 2))


def _reweighted_z(x_c, ess_c, x_u, ess_u, w):
    """Standardized gap between the weighted control mean and the limited-fit mean.

    The weighted control has Kish ESS ``k``. Its ESS is scaled by the ESS fraction of the
    control draws, ``ess_w = k * ess_c / N_c``, so the standard error of its weighted mean is
    ``sd_w / sqrt(ess_w)``. The limited fit has standard error ``sd_u / sqrt(ess_u)``. The
    returned value is the gap divided by the quadrature sum of the two errors.
    """
    n_c = np.size(x_c)
    ess_w = _kish(w) * ess_c / n_c
    mean_w = np.sum(w * x_c)
    se_c = _weighted_sd(x_c, w) / np.sqrt(ess_w)
    se_u = np.std(x_u, ddof=1) / np.sqrt(ess_u)
    return abs(mean_w - np.mean(x_u)) / np.hypot(se_c, se_u)


def _ess_of(x, name):
    return summed_chain_ess(chain_matrix(np.asarray(x), N_CHAINS), name)


@pytest.fixture(scope="module")
def loose_detections(truth_flux):
    """Two loose detections (30 percent errors) and the band-2 slot, which is replaced."""
    rng = np.random.default_rng(1)
    noise = LOOSE_FRAC * truth_flux
    flux = truth_flux * (1.0 + LOOSE_FRAC * rng.standard_normal(truth_flux.shape))
    return flux, noise


@pytest.fixture(scope="module")
def control_fit(forward, loose_detections, truth_flux):
    """Control C: band 2 carries no information (noise 1e30), the two detections do."""
    flux, noise = loose_detections
    flux = np.array(flux)
    noise = np.array(noise)
    flux[LIMIT_BAND] = truth_flux[LIMIT_BAND]
    noise[LIMIT_BAND] = NO_INFORMATION
    data = Data(photometry=(flux, noise), censor=np.full(flux.shape, DETECTED, dtype=np.int32))
    return forward.fit(data, key=jax.random.PRNGKey(5), **LONG)


@pytest.fixture(scope="module")
def limit_setup(model, control_fit, loose_detections):
    """The limit L is the median of C's band-2 predictive, with sigma = L / 3."""
    limit = float(np.median(_predicted_band(model, control_fit.samples, LIMIT_BAND)))
    flux, noise = loose_detections
    flux = np.array(flux)
    noise = np.array(noise)
    flux[LIMIT_BAND] = limit
    noise[LIMIT_BAND] = limit / 3.0
    censor = np.full(flux.shape, DETECTED, dtype=np.int32)
    censor[LIMIT_BAND] = UPPER_LIMIT
    return limit, limit / 3.0, flux, noise, censor


@pytest.fixture(scope="module")
def limited_fit(forward, limit_setup):
    """Fit U: the same detections, with band 2 declared an upper limit at L."""
    _, _, flux, noise, censor = limit_setup
    data = Data(photometry=(flux, noise), censor=censor)
    return forward.fit(data, key=jax.random.PRNGKey(5), **LONG)


@pytest.fixture(scope="module")
def control_predictive(model, control_fit):
    return _predicted_band(model, control_fit.samples, LIMIT_BAND)


@pytest.fixture(scope="module")
def weights(control_predictive, limit_setup):
    limit, sigma = limit_setup[0], limit_setup[1]
    return _normalized(_censor_log_factor(control_predictive, limit, sigma))


def _quantities(model, fit, predictive):
    """Free parameters and the band-2 flux, one array per quantity, for one fit."""
    out = {name: np.ravel(np.asarray(fit.samples[name])) for name in model.spec.free_params}
    out["band2_flux"] = predictive
    return out


def test_censored_fit_is_the_reweighted_control(
    model, control_fit, control_predictive, limited_fit, limit_setup, weights
):
    """U's posterior equals C's reweighted by the censored factor, for every quantity.

    The Kish ESS of the weights must be at least ``MIN_KISH``, or the comparison has no
    power and the test fails rather than passing trivially.
    """
    kish = _kish(weights)
    assert kish >= MIN_KISH, f"Kish ESS {kish:.1f} below {MIN_KISH:.0f}: no power"
    u_pred = _predicted_band(model, limited_fit.samples, LIMIT_BAND)
    c_q = _quantities(model, control_fit, control_predictive)
    u_q = _quantities(model, limited_fit, u_pred)
    for name in c_q:
        ess_c = _ess_of(c_q[name], name)
        ess_u = _ess_of(u_q[name], name)
        z = _reweighted_z(c_q[name], ess_c, u_q[name], ess_u, weights)
        assert z < K, (
            f"{name}: reweighted control vs limited fit differ by {z:.2f} combined SE "
            f"(Kish ESS {kish:.1f}, ESS_C {ess_c:.0f}, ESS_U {ess_u:.0f})"
        )


def test_limit_moves_the_predictive_fraction(
    model, control_predictive, limited_fit, limit_setup, weights
):
    """The fraction of U's band-2 draws above L is the reweighted control fraction.

    The control has about half its predictive above L by construction. U must sit below
    that by more than K binomial standard errors, and match the weighted fraction.
    """
    limit = limit_setup[0]
    u_pred = _predicted_band(model, limited_fit.samples, LIMIT_BAND)
    ess_c = _ess_of(control_predictive, "band2_flux")
    ess_u = _ess_of(u_pred, "band2_flux")
    n_c = control_predictive.size
    above_c = control_predictive > limit
    p_c = float(np.mean(above_c))
    p_u = float(np.mean(u_pred > limit))
    p_w = float(np.sum(weights * above_c))
    se_c = np.sqrt(p_c * (1 - p_c) / ess_c)
    se_u = np.sqrt(p_u * (1 - p_u) / ess_u)
    assert p_c - p_u > K * np.hypot(se_c, se_u), (
        f"fraction above L: control {p_c:.3f}, limited {p_u:.3f}: not lower by {K} SE"
    )
    ess_w = _kish(weights) * ess_c / n_c
    se_w = np.sqrt(p_w * (1 - p_w) / ess_w)
    assert abs(p_u - p_w) < K * np.hypot(se_w, se_u), (
        f"limited fraction {p_u:.3f} vs weighted control {p_w:.3f}: differ beyond {K} SE"
    )


def test_wrong_limit_reweighting_disagrees(
    model, control_fit, control_predictive, limited_fit, limit_setup
):
    """Control: reweighting with a limit at 2 L (and sigma 2 L / 3) must disagree with U.

    This shows the identity checker can fail. The same draws, pure numpy on existing
    arrays, no fit.
    """
    limit, sigma = limit_setup[0], limit_setup[1]
    wrong = _normalized(_censor_log_factor(control_predictive, 2.0 * limit, 2.0 * sigma))
    u_pred = _predicted_band(model, limited_fit.samples, LIMIT_BAND)
    c_q = _quantities(model, control_fit, control_predictive)
    u_q = _quantities(model, limited_fit, u_pred)
    zs = {
        name: _reweighted_z(
            c_q[name],
            _ess_of(c_q[name], name),
            u_q[name],
            _ess_of(u_q[name], name),
            wrong,
        )
        for name in c_q
    }
    assert any(z > K for z in zs.values()), f"wrong limit still agrees everywhere: {zs}"
