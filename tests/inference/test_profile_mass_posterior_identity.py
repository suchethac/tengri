# SPDX-License-Identifier: BSD-3-Clause
"""End-to-end posterior identity test for profile_mass: PIT uniformity check.

This test verifies that the profiled mass posterior (analytically marginalized
amplitude, reinserted via inverse-CDF per sample in finalize_profile_mass) is
statistically equivalent to the unprofiled mass posterior (sampled jointly).

The PRIMARY TEST uses a Probability Integral Transform (PIT) approach:
1. Run ONE unprofiled fit (profile_mass=False) to get posterior samples.
2. For each sample i with mass ell_i and parameters theta_i:
   - Evaluate the profiled arm's exact conditional CDF at theta_i.
   - Compute F(ell_i | theta_i, d) using the same quadrature as _sample_log_mass.
3. If the conditional p(ell | theta, d) is correct, the u_i = F(ell_i|...) are
   Uniform(0, 1).
4. Test with one-sample KS against scipy.stats.uniform.

This directly validates the mechanism that finalize_profile_mass uses for
reinsertion. It requires only one fit (no Monte Carlo error in the CDF),
exercises the exact conditional, and is fast.

The SECONDARY (SMOKE) TEST compares profiled vs unprofiled arms on the same
data with matched seeds and budgets, using two-sample KS and percentile
agreement. This is weaker (smoother result) but catches plumbing errors.

NOTE: MCMC draws are autocorrelated. Before KS testing, draws are thinned to
approximate independence using effective sample size (ESS). Both the raw draw
count and the thinned count are reported.

Reference: Talts et al. (2018) "Validating Bayesian inference algorithms with
simulation-based calibration"; Cook-Gelman-Rubin (2006) "Validation of software
for Bayesian models using posterior quantiles".

See tests/inference/test_profile_mass.py::TestMarginalLikelihoodCorrectness
for validation that the ell-MARGINAL likelihood is correct. This test validates
the ell-CONDITIONAL. Together they establish the joint posterior is correct.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.diagnostics import effective_sample_size
from scipy import stats

from tengri import (
    ForwardModel,
    SEDModel,
    recipes,
)
from tengri.inference.mass_profile import (
    _REINSERT_QUAD_NODES,
    _log_quadrature_terms,
    _profile_stats,
)
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.contract

_FILTERS_MINIMAL = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z", "des_g", "des_r", "des_i"]
_FILTERS_SPARSE = ["sdss_g", "sdss_r", "des_i"]
_MASS_NAME = "sfh_tsnorm_log_total_mass"


def _minimal_model(ssp_data):
    """Photometry-only model over 8 filters (high S/N, weak mass constraint)."""
    obs = Observation(photometry=Photometry.from_names(_FILTERS_MINIMAL))
    return SEDModel.build(ssp_data=ssp_data, observation=obs, **recipes.mock_recovery_minimal())


def _sparse_model(ssp_data):
    """Photometry-only model over 3 filters (low S/N, skewed mass posterior)."""
    obs = Observation(photometry=Photometry.from_names(_FILTERS_SPARSE))
    return SEDModel.build(ssp_data=ssp_data, observation=obs, **recipes.mock_recovery_minimal())


def _mock(model, *, seed: int, snr: float = 30.0):
    """Generate mock data and ground truth at a given seed and SNR."""
    from tengri import generate_mock

    key_truth, key_mock = jax.random.split(jax.random.PRNGKey(seed))
    truth = model.spec.sample(key_truth)
    mock = generate_mock(model, truth, key=key_mock, snr=snr)
    return truth, jnp.asarray(mock["flux_obs"]), jnp.asarray(mock["noise"])


def _thinning(samples, max_thinned_count=500):
    """Thinning step and ESS-per-draw ratio of one chain of draws.

    Parameters
    ----------
    samples : array_like, shape (n_draws,)
        MCMC samples of one chain, potentially autocorrelated.
    max_thinned_count : int, optional
        Maximum number of independent samples to keep.

    Returns
    -------
    step : int
        Keep every ``step``-th draw. Ceiling division, so a chain with ESS 150 out of
        200 draws gives step 2 and 100 kept draws.
    ess_per_draw : float
        ESS / n_draws ratio (autocorrelation penalty).
    """
    n = np.asarray(samples).reshape(-1).shape[0]
    ess = float(effective_sample_size(jnp.asarray(np.asarray(samples).reshape(1, -1))))
    target_count = min(ess, max_thinned_count)
    return max(1, -(-int(float(n)) // int(target_count))), ess / float(n)


def _thin_by_ess(samples, max_thinned_count=500):
    """Thin MCMC samples to approximate independence using ESS.

    Parameters
    ----------
    samples : ndarray, shape (n_draws,)
        MCMC samples, potentially autocorrelated.
    max_thinned_count : int, optional
        Maximum number of independent samples to keep.

    Returns
    -------
    thinned : ndarray
        Approximately independent samples, thinned to roughly min(ess,
        max_thinned_count) samples.
    n_kept : int
        Number of samples kept.
    ess_per_draw : float
        ESS / n_draws ratio (autocorrelation penalty).

    Notes
    -----
    The step size is computed as ceil(n / min(ess, max_thinned_count)) to
    ensure that the thinned array contains approximately the effective
    sample size worth of independent samples (capped at max_thinned_count).
    """
    # samples are shape (n_chains * n_samples,) = (n,)
    # Reshape for ESS computation if needed (ESS expects (n_chains, n_per_chain))
    n = samples.shape[0]
    if n < 10:
        return samples, n, 1.0

    # Try to reshape: assume roughly equal-sized chains
    # If not possible, treat as a single chain
    try:
        # Try 1 chain
        samples_2d = np.asarray(samples).reshape(1, -1)
    except ValueError:
        samples_2d = np.asarray(samples).reshape(1, -1)

    # Thin to roughly min(ess, max_thinned_count) independent samples.
    step, ess_per_draw = _thinning(samples_2d, max_thinned_count)
    thinned = samples[::step]
    return thinned, len(thinned), ess_per_draw


#: Seeds pooled into one PIT statistic per model. Each seed draws its own truth
#: and mock, so under the null the thinned PIT values of different seeds are
#: independent Uniform(0, 1) draws and their pool is one Uniform(0, 1) sample.
#: One KS test on the pool has a false-alarm rate of ``_PIT_ALPHA`` by
#: construction, whatever the seed count. Single-seed tests at the same bar
#: would each fail at that rate (#2424). Six seeds pool to about 900 to 1,100
#: thinned PIT values per model (measured: minimal n=900, sparse n=1100; thinning
#: keeps about 150 per seed), for which the KS bar at ``_PIT_ALPHA`` is 0.049 to
#: 0.054; a shift of the conditional by s posterior widths moves the PIT CDF by
#: about 0.40 s, so a shift of about 0.13 widths or more is detected.
#: On Linux CI the chains differ by runner CPU model (#3688), so the pooled
#: verdict depends less on any one chain; the false-alarm rate stays
#: ``_PIT_ALPHA`` per evaluation.
_PIT_SEEDS = (0, 1, 2, 3, 4, 5)
#: The planted conditional shift in the power test (0.24 sigma) was measured at three seeds
#: (KS 0.096, p = 0.0002); the six-seed value is in the run log of that test.
_PIT_ALPHA = 0.01
#: Lower bound on the 16-84 width of the mass posterior of an adapted run [dex]. The
#: stalled run pinned the mass at 9.79-9.80 dex (about 0.01 dex wide); the adapted seed-3
#: run is 0.119 dex wide (measured, shared env). 0.05 dex is 5x the stalled width.
_STUCK_MASS_WIDTH_DEX = 0.05


def _fit_one_seed(model, forward, *, seed, snr, key_offset):
    """Run one unprofiled NUTS fit on the mock of ``seed``.

    Returns
    -------
    post : Posterior
        Unprofiled posterior; its draws are the PIT inputs.
    flux, noise : jax.Array
        The mock the fit was run on.
    """
    _truth, flux, noise = _mock(model, seed=seed, snr=snr)
    post = forward.fit(
        flux,
        noise,
        profile_mass=False,
        key=jax.random.PRNGKey(seed + key_offset),
        method="mcmc_nuts",
        dense_mass_matrix=False,
        # The default recipe's warmup. 100 left the unprofiled chain under-adapted on
        # the sparse model (pooled KS 0.049 at 100 vs 0.026 at 150, same draws).
        n_warmup=150,
        # Fixed, not the default: at 200 draws the p-value moves a lot with the random draws.
        n_burnin=0,
        n_samples=200,
        n_chains=1,
    )
    return post, flux, noise


def _conditional_tables(model, fit):
    """Per-draw CDF of the profiled conditional p(ell | theta, d), its sigma, and the draws.

    Each unprofiled draw's theta goes through the same profiled quadrature as the
    reinsertion (:func:`_profile_stats` then :func:`_log_quadrature_terms`). The
    loop over draws is deliberate: a ``jax.vmap`` of the same computation moved the
    PIT values by up to 6.4e-12 relative (5.4e-13 absolute) on the minimal model,
    outside the 1e-12 identity bar, so the per-draw form stays. The sigma is the
    Gaussian width of the conditional in log10 mass, ``1 / (sqrt(A_ref) * a_star *
    ln 10)`` [dex], as documented on :func:`_profile_stats`.

    Returns
    -------
    dict
        ``ell_nodes`` : ndarray, shape (n_draws, n_nodes), absolute log10 mass of the
        quadrature nodes, ascending per draw [dex]; ``cdf`` : ndarray, shape
        (n_draws, n_nodes), normalized conditional CDF at ``ell_nodes``; ``sigma`` :
        ndarray, shape (n_draws,), conditional sigma [dex]; ``masses`` : ndarray,
        shape (n_draws,), the unprofiled log10 mass draws [dex].
    """
    post, flux, noise = fit
    mass_prior = model.spec.get_distribution(_MASS_NAME)
    ell_lo, ell_hi = mass_prior.bounds
    fixed = {
        name: float(val) if hasattr(val, "__float__") else val
        for name, val in model.spec.get_fixed_values().items()
    }
    masses = np.asarray(post.samples[_MASS_NAME]).reshape(-1)
    ell_nodes, cdfs, sigmas = [], [], []
    for i in range(masses.shape[0]):
        theta = {
            name: float(np.asarray(post.samples[name]).reshape(-1)[i])
            for name in post.samples
            if name != _MASS_NAME
        }
        # The mass is a required placeholder for model.predict; _profile_stats does not use it.
        phys = {**theta, **fixed, _MASS_NAME: 0.0}
        A_ref, a_star, _chi2_min, ell_ref = _profile_stats(
            model, _MASS_NAME, phys, flux, noise, data_type="photometry"
        )
        u_nodes, log_terms = _log_quadrature_terms(
            A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref, quad_nodes=_REINSERT_QUAD_NODES
        )
        cdf = jnp.cumsum(jax.nn.softmax(log_terms))
        ell_nodes.append(np.asarray(u_nodes + ell_ref))
        cdfs.append(np.asarray(cdf / cdf[-1]))
        sigmas.append(float(1.0 / (jnp.sqrt(A_ref) * a_star * jnp.log(10.0))))
    return {
        "ell_nodes": np.stack(ell_nodes),
        "cdf": np.stack(cdfs),
        "sigma": np.asarray(sigmas),
        "masses": masses,
    }


def _pit_values(tables, *, shift_sigma=0.0):
    """Conditional-CDF values u_i at each draw's own mass, optionally shifted.

    ``shift_sigma`` moves each draw's mass by that many conditional sigmas before
    the CDF is read, which plants a known miscalibration. Zero in the shipped tests.

    Returns
    -------
    u : ndarray, shape (n_draws,)
        PIT values; Uniform(0, 1) under the null.
    """
    shifted = tables["masses"] + shift_sigma * tables["sigma"]
    return np.asarray(
        [
            float(jnp.interp(x, ell, cdf))
            for x, ell, cdf in zip(shifted, tables["ell_nodes"], tables["cdf"], strict=True)
        ]
    )


def _pit_thinned_for_seed(tables, *, seed, shift_sigma=0.0):
    """ESS-thinned PIT values of one seed, with the thinning step fixed by the unshifted draws.

    Parameters
    ----------
    tables : dict
        Output of :func:`_conditional_tables` for the seed's fit.
    seed : int
        Seed, for the printed report only.
    shift_sigma : float, optional
        Planted shift in conditional sigmas, see :func:`_pit_values`.

    Returns
    -------
    ndarray, shape (n_thinned,)
        Uniform(0, 1) PIT values under the null.
    """
    u_null = _pit_values(tables)
    step, ess_ratio = _thinning(u_null, max_thinned_count=500)
    u = _pit_values(tables, shift_sigma=shift_sigma)[::step]
    print(
        f"\nSeed {seed}: raw draws {len(u_null)}, ESS ratio {ess_ratio:.3f}, "
        f"thinned {len(u)} (shift {shift_sigma} sigma)."
    )
    return u


def _pooled_pit_ks(tables_by_seed, *, label, shift_sigma=0.0):
    """Pool the PIT values of ``_PIT_SEEDS``, run one KS test, and return its p-value.

    Parameters
    ----------
    tables_by_seed : dict
        ``{seed: tables}`` for every seed in ``_PIT_SEEDS``, from :func:`_conditional_tables`.
    label : str
        Model description for the printed report.
    shift_sigma : float, optional
        Planted shift in conditional sigmas, forwarded to every seed. Zero in the tests.

    Returns
    -------
    float
        KS p-value of the pooled PIT values against Uniform(0, 1).
    """
    pooled = np.concatenate(
        [
            _pit_thinned_for_seed(tables_by_seed[seed], seed=seed, shift_sigma=shift_sigma)
            for seed in _PIT_SEEDS
        ]
    )
    ks_stat, ks_pvalue = stats.kstest(pooled, stats.uniform(0, 1).cdf)
    print(
        f"\nPooled PIT over seeds {_PIT_SEEDS}, {label}, shift {shift_sigma} sigma: "
        f"n={len(pooled)}, KS stat={ks_stat:.4f}, p-value={ks_pvalue:.4f} (alpha={_PIT_ALPHA})."
    )
    return ks_pvalue


@pytest.fixture(scope="module")
def minimal_fits(ssp_data_fsps):
    """Conditional tables of one unprofiled NUTS fit per ``_PIT_SEEDS`` seed (minimal model)."""
    model = _minimal_model(ssp_data_fsps)
    forward = ForwardModel.build(sed=model)
    return {
        seed: _conditional_tables(
            model,
            _fit_one_seed(model, forward, seed=seed, snr=30.0, key_offset=10000),
        )
        for seed in _PIT_SEEDS
    }


class TestProfileMassPosteriorIdentityPIT:
    """PIT uniformity test: the profiled conditional CDF is correct."""

    def test_pit_uniformity_minimal_model(self, minimal_fits):
        """PIT test on the minimal (8-filter) photometry model.

        Procedure, per seed in ``_PIT_SEEDS``:
        1. Run ONE unprofiled fit to get posterior samples.
        2. For each sample, evaluate the profiled conditional CDF at that sample's mass.
        3. Thin by ESS. If the conditional is correct, the u_i are Uniform(0, 1).
        Then pool the thinned u_i over seeds and test once with a one-sample KS.

        The model has many photometry bands so the mass amplitude is well
        determined (A is large). This tests that the quadrature is accurate
        in the well-determined regime.
        """
        ks_pvalue = _pooled_pit_ks(minimal_fits, label="minimal (8 filters, SNR=30)")
        assert ks_pvalue >= _PIT_ALPHA, (
            f"Pooled PIT over seeds {_PIT_SEEDS} on the minimal model: KS p-value "
            f"{ks_pvalue:.4f} < {_PIT_ALPHA}. PIT u samples are not uniform; the "
            f"conditional may be incorrect."
        )

    def test_pit_uniformity_sparse_model(self, ssp_data_fsps):
        """PIT test on the sparse (3-filter) model with low SNR.

        This fixture has a skewed, poorly-constrained mass posterior (few bands,
        low SNR = low A). Tests that the quadrature is accurate even when the
        posterior is broad and non-Gaussian. Seeds are pooled as in the minimal
        test.
        """
        model = _sparse_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        tables = {
            seed: _conditional_tables(
                model,
                _fit_one_seed(model, forward, seed=seed, snr=10.0, key_offset=20000),
            )
            for seed in _PIT_SEEDS
        }
        ks_pvalue = _pooled_pit_ks(tables, label="sparse (3 filters, SNR=10)")
        assert ks_pvalue >= _PIT_ALPHA, (
            f"Pooled PIT over seeds {_PIT_SEEDS} on the sparse model: KS p-value "
            f"{ks_pvalue:.4f} < {_PIT_ALPHA}. PIT u samples are not uniform."
        )


class TestProfileMassPosteriorIdentityPower:
    """The PIT test rejects a planted miscalibration of the conditional."""

    def test_pit_rejects_planted_conditional_shift(self, minimal_fits):
        """A conditional shifted by 0.24 conditional sigmas fails the KS test.

        Reuses the primary test's fits: only the CDF read-out moves. Measured
        p = 0.0002 (KS 0.096) at 0.24 sigma; 0.24 is the smallest shift the
        power check needs to reject, and 0.5 and 1.0 sigma are rejected too.
        """
        ks_pvalue = _pooled_pit_ks(
            minimal_fits, label="minimal (8 filters, SNR=30)", shift_sigma=0.24
        )
        assert ks_pvalue < _PIT_ALPHA, (
            f"planted shift of 0.24 conditional sigmas was not rejected: "
            f"KS p-value {ks_pvalue:.4f} >= {_PIT_ALPHA}"
        )


class TestProfileMassPosteriorIdentitySmoke:
    """Smoke test: profiled vs unprofiled mass posteriors agree."""

    def test_profiled_unprofiled_agreement(self, ssp_data_fsps):
        """Profiled and unprofiled mass posteriors agree on percentiles.

        Procedure:
        1. Generate one mock dataset.
        2. Fit twice: once with profile_mass=False, once with True.
        3. Use matched seeds and sampler budgets.
        4. Compare mass posteriors: two-sample KS test + percentile agreement.

        This is a smoke test with looser tolerance than the PIT: it exercises
        the code path and catches gross plumbing errors, but is not as stringent.
        """
        seed = 0
        model = _minimal_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _truth, flux, noise = _mock(model, seed=seed, snr=30.0)

        # 400 warmup steps, not 100, so the unprofiled chain adapts (#2683). This
        # seed-0 smoke covers profiled-versus-unprofiled agreement; the seed-3
        # warmup regression is covered by ``test_unprofiled_warmup_adapts_seed3``.
        fit_kw = dict(
            method="mcmc_nuts",
            dense_mass_matrix=False,
            n_warmup=400,
            n_samples=200,
            n_chains=1,
        )

        key_base = jax.random.PRNGKey(seed + 30000)
        t0 = time.time()
        post_off = forward.fit(flux, noise, profile_mass=False, key=key_base, **fit_kw)
        post_on = forward.fit(flux, noise, profile_mass=True, key=key_base, **fit_kw)
        elapsed = time.time() - t0

        mass_off = np.asarray(post_off.samples[_MASS_NAME]).flatten()
        mass_on = np.asarray(post_on.samples[_MASS_NAME]).flatten()

        # Thin by ESS to approximate independence. MCMC draws are autocorrelated;
        # the two-sample KS test assumes independent samples. Thinning to roughly
        # the effective sample size validates the statistic.
        mass_off_thinned, n_off_thinned, ess_off_ratio = _thin_by_ess(
            mass_off, max_thinned_count=500
        )
        mass_on_thinned, n_on_thinned, ess_on_ratio = _thin_by_ess(mass_on, max_thinned_count=500)

        # Two-sample KS test
        _ks_stat, ks_pvalue = stats.ks_2samp(mass_off_thinned, mass_on_thinned)

        # Percentile agreement (16, 50, 84)
        perc_off = np.percentile(mass_off, [16, 50, 84])
        perc_on = np.percentile(mass_on, [16, 50, 84])
        perc_diff = np.abs(perc_off - perc_on)

        print(
            f"\nSeed {seed}: Smoke test, both fits in {elapsed:.1f}s.\n"
            f"  Unprofiled: raw={len(mass_off)}, "
            f"ESS ratio={ess_off_ratio:.3f}, thinned={n_off_thinned}.\n"
            f"  Profiled:   raw={len(mass_on)}, "
            f"ESS ratio={ess_on_ratio:.3f}, thinned={n_on_thinned}.\n"
            f"  Unprofiled percentiles [16, 50, 84]: {perc_off}.\n"
            f"  Profiled percentiles:                {perc_on}.\n"
            f"  Difference:                          {perc_diff}.\n"
            f"  Two-sample KS p-value: {ks_pvalue:.4f}.\n"
            f"  Divergences: unprofiled {post_off.diagnostics.get('n_divergent')}, "
            f"profiled {post_on.diagnostics.get('n_divergent')}.\n"
        )

        # Loose smoke-test thresholds
        assert np.all(perc_diff < 0.5), (
            f"Seed {seed}: percentile diff {perc_diff} exceeds 0.5 dex. "
            f"Mass posteriors may differ significantly."
        )
        assert ks_pvalue >= 0.001, (
            f"Seed {seed}: KS p-value {ks_pvalue:.4f} suggests distributions differ."
        )

    def test_unprofiled_warmup_adapts_seed3(self, ssp_data_fsps):
        """The unprofiled chain of seed 3 leaves warmup adapted (#2683).

        At 100 warmup steps this fit was stuck (28 divergences, mass percentiles
        pinned at 9.79-9.80 dex); at 400 it has no divergence. Which seeds hit
        the stall depended on the MAP start point.
        """
        model = _minimal_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _truth, flux, noise = _mock(model, seed=3, snr=30.0)
        post = forward.fit(
            flux,
            noise,
            profile_mass=False,
            key=jax.random.PRNGKey(3 + 30000),
            method="mcmc_nuts",
            dense_mass_matrix=False,
            n_warmup=400,
            n_samples=200,
            n_chains=1,
        )
        assert post.diagnostics.get("n_divergent") == 0, post.diagnostics.get("n_divergent")
        # The stall signature is the mass posterior pinned near one value, so the
        # 16-84 percentile width is the check that warmup adapted the mass scale.
        mass = np.asarray(post.samples[_MASS_NAME]).reshape(-1)
        p16, p84 = np.percentile(mass, [16, 84])
        print(f"\nSeed 3 mass 16-84 width: {p84 - p16:.4f} dex")
        assert p84 - p16 > _STUCK_MASS_WIDTH_DEX, (p16, p84)
