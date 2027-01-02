# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``profile_mass``: analytic marginalization of the mass amplitude.

See ``tengri.inference.mass_profile`` for the math and
``docs/dev/inference_methods.md`` ("Profiling the Mass") for the measured
effect. ``tests/inference/`` is auto-marked ``slow`` (see ``tests/conftest.py``);
run with ``-m slow``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from scipy.stats import kstest

from tengri import (
    DEFAULT,
    FREE,
    Fixed,
    ForwardModel,
    LineTreatment,
    SEDModel,
    Spectroscopy,
    builders,
    generate_mock,
    recipes,
)
from tengri.inference.context import InferenceContext
from tengri.inference.fitter import Fitter
from tengri.inference.mass_profile import _log_mass_integral, _profile_stats
from tengri.observation import Observation, Photometry
from tengri.observation.polynomial_calibration import PolynomialCalibration

pytestmark = pytest.mark.contract

_FILTERS = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z", "des_g", "des_r", "des_i"]
_MASS_NAME = "sfh_tsnorm_log_total_mass"

#: Profiled-vs-unprofiled MAP parameter difference, as a fraction of that
#: parameter's own posterior sigma (Laplace, from the unprofiled Hessian). The
#: bar is scale-aware: sigma runs from 0.046 (met_logzsol) to 3.7
#: (sfh_tsnorm_trunc) on this fit, so no absolute number fits all of them.
#: Measured on the test's draw (seed 5, snr 300) on jax 0.11.1 and 0.12.0: the
#: worst parameter is 0.0041 sigma, and the two builds agree to 4 figures. The
#: bar is 0.02 sigma, 5x that. A fit that is wrong in the way #2841 was wrong
#: (scipy's relative-decrease rule stopping early, 0.19 off on
#: sfh_tsnorm_trunc = 0.05 sigma, 1.4e-3 nats above the minimum) fails it, and
#: 0.02 sigma costs 2e-4 nats in the loss (0.5 * 0.02**2), a shift nobody would
#: read off a posterior.
_MAP_PARITY_SIGMA_FRACTION = 0.02
#: Newton decrement 0.5 g^T H^-1 g [nats] at the reported MAP: the loss drop a
#: quadratic model predicts between that point and the minimum. Unlike |g| it is
#: invariant under reparameterization, and unlike |g| it does not read the
#: gradient's round-off floor: where f has stopped changing at float64
#: round-off, |g| is 2e-5 to 4e-4 depending on the XLA build (#3083), while the
#: decrement is 5e-14 on both. Measured 5e-14 (unprofiled) and 1e-14 to 5e-14
#: (profiled); the #2841 early stop sat 1.4e-3 above the minimum. 1e-8 lies
#: five decades from each, and is an offset of 1.4e-4 sigma.
_NEWTON_DECREMENT_BAR = 1e-8
#: float32 vs float64 Laplace posterior-mean bar, in float64 posterior sigma. Measured on
#: the shared env (jax 0.11.1): worst 0.039 sigma (sfh_tsnorm_width_gyr) over seven
#: parameters with one key, so 0.1 is 2.5x that worst case.
_LAPLACE_F32_MEAN_BAR_SIGMA = 0.1
_SPEC_WAVE = jnp.linspace(4000.0, 7000.0, 40)


def _newton_decrement_and_sigma_xi(fitter, post):
    """Newton decrement [nats] and Laplace sigma per free parameter at a MAP.

    Both are read from the Hessian of the fitter's own negative log posterior
    at the posterior's unbounded point. ``sigma`` is in the unbounded
    (standardized) coordinate; see :func:`_physical_sigma`.
    """
    ctx = InferenceContext.from_target(fitter)
    flat, unravel = ravel_pytree(ctx.unbounded_from_posterior(post))

    def loss(vec):
        return ctx.neg_log_posterior_fn(unravel(vec), ctx.data_args)

    grad = jax.grad(loss)(flat)
    hessian = jax.hessian(loss)(flat)
    eigenvalues, eigenvectors = jnp.linalg.eigh(hessian)
    assert bool(jnp.all(eigenvalues > 0)), "Hessian at the MAP is not positive definite"
    decrement = 0.5 * float(jnp.sum((eigenvectors.T @ grad) ** 2 / eigenvalues))
    sigma = np.sqrt(np.diag(np.linalg.inv(np.asarray(hessian))))
    return decrement, dict(zip(unravel(flat).keys(), (float(x) for x in sigma), strict=True))


def _physical_sigma(fitter, name, post, sigma_unbounded):
    """Convert a sigma in the unbounded coordinate to the parameter's own units."""
    ctx = InferenceContext.from_target(fitter)
    x = float(ctx.unbounded_from_posterior(post)[name])
    dist = fitter.spec.get_distribution(name)
    slope = jax.grad(lambda v: dist.unstandardize(v))(jnp.asarray(x))
    return abs(float(slope)) * sigma_unbounded


def _minimal_model(ssp_data):
    """``recipes.mock_recovery_minimal()`` over ``_FILTERS`` (photometry only)."""
    obs = Observation(photometry=Photometry.from_names(_FILTERS))
    return SEDModel.build(ssp_data=ssp_data, observation=obs, **recipes.mock_recovery_minimal())


def _spectroscopy_model(ssp_data, calibration=None):
    """``recipes.mock_recovery_minimal()`` over ``_SPEC_WAVE`` (spectroscopy only)."""
    obs = Observation(spectroscopy=Spectroscopy(wave_obs=_SPEC_WAVE, calibration=calibration))
    return SEDModel.build(ssp_data=ssp_data, observation=obs, **recipes.mock_recovery_minimal())


def _joint_model(ssp_data):
    """``recipes.mock_recovery_minimal()`` over ``_FILTERS`` + ``_SPEC_WAVE`` (joint)."""
    obs = Observation(
        photometry=Photometry.from_names(_FILTERS),
        spectroscopy=Spectroscopy(wave_obs=_SPEC_WAVE),
    )
    return SEDModel.build(ssp_data=ssp_data, observation=obs, **recipes.mock_recovery_minimal())


def _mock(model, *, seed: int, snr: float = 30.0):
    key_truth, key_mock = jax.random.split(jax.random.PRNGKey(seed))
    truth = model.spec.sample(key_truth)
    mock = generate_mock(model, truth, key=key_mock, snr=snr)
    return truth, jnp.asarray(mock["flux_obs"]), jnp.asarray(mock["noise"])


def _spectroscopy_mock(model, *, seed: int, snr: float = 30.0):
    """``generate_mock`` is photometry-only; build a noisy spectrum by hand."""
    key_truth, key_noise = jax.random.split(jax.random.PRNGKey(seed))
    truth = model.spec.sample(key_truth)
    flux_true = model.predict_spectrum(truth)
    noise = jnp.abs(flux_true) / snr
    flux = flux_true + noise * jax.random.normal(key_noise, flux_true.shape)
    return truth, flux, noise


def _joint_mock(model, *, seed: int, snr_phot: float = 30.0, snr_spec: float = 20.0):
    """Noisy photometry+spectrum mock, concatenated photometry-then-spectrum.

    Matches the ``Fitter(data_type="joint")`` contract pinned in
    ``tests/regression/bug/test_bug_1366_joint_data_record.py``.
    """
    key_truth, key_p, key_s = jax.random.split(jax.random.PRNGKey(seed), 3)
    truth = model.spec.sample(key_truth)
    flux_p = model.predict_photometry(truth)
    flux_s = model.predict_spectrum(truth)
    noise_p = jnp.abs(flux_p) / snr_phot
    noise_s = jnp.abs(flux_s) / snr_spec
    data_p = flux_p + noise_p * jax.random.normal(key_p, flux_p.shape)
    data_s = flux_s + noise_s * jax.random.normal(key_s, flux_s.shape)
    return truth, jnp.concatenate([data_p, data_s]), jnp.concatenate([noise_p, noise_s])


def _agn_model(ssp_data):
    """A model whose photometry is NOT linear in the mass (AGN continuum)."""
    obs = Observation(photometry=Photometry.from_names(_FILTERS))
    return SEDModel.build(
        ssp_data=ssp_data,
        observation=obs,
        sfh=builders.sfh.dpl(all_params=FREE),
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb=builders.neb.none(),
        agn={
            "type": "composable",
            "disc": {"type": "multicolor", "all_params": Fixed(DEFAULT)},
            "all_params": Fixed(DEFAULT),
        },
        redshift=Fixed(0.05),
    )


def _assert_profiled_matches_brute_force(
    model, forward, data_type, flux, noise, *, seeds=(10, 11, 12)
):
    """Profiled log-likelihood vs. a 2000-node numerical integral over mass, 1e-6 rel."""
    fitter_off = Fitter(forward, data=flux, noise=noise, data_type=data_type, profile_mass=False)
    ctx = InferenceContext.from_target(fitter_off)
    nlp = ctx.neg_log_posterior_fn
    log_prior = ctx.log_prior_fn
    data_args = ctx.data_args
    fitter_on = Fitter(forward, data=flux, noise=noise, data_type=data_type, profile_mass=True)
    ctx_on = InferenceContext.from_target(fitter_on)
    nlp_on = ctx_on.neg_log_posterior_fn
    log_prior_on = ctx_on.log_prior_fn
    other_names = [n for n in fitter_off._free_names if n != _MASS_NAME]

    mass_prior = fitter_off.spec.get_distribution(_MASS_NAME)
    ell_lo, ell_hi = mass_prior.bounds
    ell_grid = np.linspace(ell_lo, ell_hi, 2000)
    p_ell = np.asarray([float(mass_prior.log_prob(jnp.asarray(e))) for e in ell_grid])
    p_ell = np.exp(p_ell)

    for seed in seeds:
        key = jax.random.PRNGKey(seed)
        other_xi = {
            name: jax.random.normal(jax.random.fold_in(key, j))
            for j, name in enumerate(other_names)
        }

        loglik_vals = np.empty(ell_grid.shape)
        for k, ell in enumerate(ell_grid):
            xi_mass = mass_prior.standardize(jnp.asarray(ell))
            xi_full = {**other_xi, _MASS_NAME: xi_mass}
            loglik_vals[k] = float(-nlp(xi_full, data_args) - log_prior(xi_full))

        integrand = np.exp(loglik_vals - loglik_vals.max()) * p_ell
        brute_force_log_z = float(np.log(np.trapezoid(integrand, ell_grid))) + loglik_vals.max()

        # Profiled quantity, evaluated at the SAME theta (other_xi) via the
        # physical params the unprofiled context would compute for them.
        phys = {
            name: fitter_off.spec.get_distribution(name).unstandardize(other_xi[name])
            for name in other_names
        }
        for name, val in fitter_off._fixed_values.items():
            phys[name] = jnp.asarray(val)
        phys[_MASS_NAME] = jnp.asarray(0.0)
        A_ref, a_star, chi2_min, ell_ref = _profile_stats(
            model, _MASS_NAME, phys, flux, noise, data_type=data_type
        )
        profiled_log_z = float(
            -0.5 * chi2_min
            + _log_mass_integral(A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref)
        )

        rel_diff = abs(profiled_log_z - brute_force_log_z) / abs(brute_force_log_z)
        assert rel_diff < 1e-6, (
            f"seed {seed}: profiled={profiled_log_z:.10f} "
            f"brute_force={brute_force_log_z:.10f} rel_diff={rel_diff:.3e}"
        )
        # The same number from the objective the sampler calls.
        sampled_log_z = float(-nlp_on(other_xi, ctx_on.data_args) - log_prior_on(other_xi))
        assert abs(sampled_log_z - brute_force_log_z) / abs(brute_force_log_z) < 1e-6, (
            f"seed {seed}: sampled objective={sampled_log_z:.10f} "
            f"brute_force={brute_force_log_z:.10f}"
        )


def _conditional_mass_cdf(fitter_off, post, *, half_width=0.04, n_nodes=161):
    """CDF of ``p(log10 M | other parameters, data)`` at each posterior mass draw.

    ``fitter_off`` must not profile the mass. The conditional is integrated on a grid of
    ``half_width`` dex around each draw; a conditional that does not fit inside fails.
    """
    ctx = InferenceContext.from_target(fitter_off)
    mass_prior = fitter_off.spec.get_distribution(_MASS_NAME)
    names = fitter_off._free_names
    draws = {name: jnp.asarray(post.samples[name]).reshape(-1) for name in names}
    offsets = jnp.linspace(-half_width, half_width, n_nodes)
    # Built here, not in the traced code below: the first build runs checks on concrete data.
    nlp, log_prior = ctx.neg_log_posterior_fn, ctx.log_prior_fn

    def log_density(ell, xi):
        xi = {**xi, _MASS_NAME: mass_prior.standardize(ell)}
        loglik = -nlp(xi, ctx.data_args) - log_prior(xi)
        return loglik + mass_prior.log_prob(ell)

    def one_draw(draw):
        xi = {n: fitter_off.spec.get_distribution(n).standardize(draw[n]) for n in names}
        return jax.lax.map(lambda d: log_density(draw[_MASS_NAME] + d, xi), offsets)

    log_p = np.asarray(jax.jit(lambda d: jax.lax.map(one_draw, d))(draws))
    p = np.exp(log_p - log_p.max(axis=1, keepdims=True))
    assert np.all(p[:, [0, -1]] < 1e-6), "the conditional is wider than the grid around a draw"
    cells = 0.5 * (p[:, 1:] + p[:, :-1])
    middle = (n_nodes - 1) // 2  # the node that holds the draw itself
    return cells[:, :middle].sum(axis=1) / cells.sum(axis=1)


class TestMarginalLikelihoodCorrectness:
    """Profiled log-likelihood vs. a brute-force numerical integral over mass."""

    def test_agrees_with_brute_force_integral(self, ssp_data_fsps):
        model = _minimal_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)
        _assert_profiled_matches_brute_force(model, forward, "photometry", flux, noise)

    def test_agrees_with_brute_force_integral_spectroscopy(self, ssp_data_fsps):
        model = _spectroscopy_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _spectroscopy_mock(model, seed=0)
        _assert_profiled_matches_brute_force(model, forward, "spectroscopy", flux, noise)

    def test_agrees_with_brute_force_integral_joint(self, ssp_data_fsps):
        model = _joint_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, data, noise = _joint_mock(model, seed=0)
        _assert_profiled_matches_brute_force(model, forward, "joint", data, noise)


class TestGuards:
    """profile_mass=True raises ValueError when a precondition fails."""

    def test_nonlinear_agn_component_raises(self, ssp_data_fsps):
        model = _agn_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)

        with pytest.raises(ValueError, match="linear"):
            Fitter(forward, data=flux, noise=noise, profile_mass=True)

        # "auto" must not raise; it silently falls back to unprofiled inference.
        fitter = Fitter(forward, data=flux, noise=noise, profile_mass="auto")
        assert fitter._profile_mass is False

    def test_calibration_marginalize_raises(self, ssp_data_fsps):
        """Calibration marginalization is its own linear block, not this module's math.

        Spectroscopy is otherwise fair game for profiling (the guard relaxed in
        this change) -- this pins that a marginalized calibration still
        refuses it, on a spectroscopy fixture that would engage profiling
        without it (see ``TestAutoDefault.test_auto_resolves_true_on_spectroscopy``).
        """
        calibration = PolynomialCalibration(order=3, prior_sigma=1.0, marginalize=True)
        model = _spectroscopy_model(ssp_data_fsps, calibration)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _spectroscopy_mock(model, seed=0)

        with pytest.raises(ValueError, match="the spectrum calibration is marginalized"):
            Fitter(
                forward,
                data=flux,
                noise=noise,
                data_type="spectroscopy",
                profile_mass=True,
            )

        fitter = Fitter(
            forward,
            data=flux,
            noise=noise,
            data_type="spectroscopy",
            profile_mass="auto",
        )
        assert fitter._profile_mass is False
        assert "the spectrum calibration is marginalized" in fitter._profile_mass_reason

    def test_eline_channel_raises(self, ssp_data_fsps):
        """A marginalized emission-line channel refuses profiling (own likelihood plumbing).

        Same point as ``test_calibration_marginalize_raises``: this fixture's
        spectroscopy would otherwise engage profiling, so this isolates the
        eline guard rather than merely re-confirming the relaxed data_type one.
        """
        from tengri.observation.line_list import LineList

        wave = jnp.linspace(4000.0, 7500.0, 200)
        obs = Observation(
            spectroscopy=Spectroscopy(wave_obs=wave, resolution=2000.0),
            line_treatment=LineTreatment(mode="marginalized", catalog=LineList.default_13()),
        )
        model = SEDModel.build(
            ssp_data=ssp_data_fsps, observation=obs, **recipes.mock_recovery_minimal()
        )
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _spectroscopy_mock(model, seed=0)

        with pytest.raises(ValueError, match="emission-line"):
            Fitter(forward, data=flux, noise=noise, data_type="spectroscopy", profile_mass=True)

        fitter = Fitter(
            forward, data=flux, noise=noise, data_type="spectroscopy", profile_mass="auto"
        )
        assert fitter._profile_mass is False
        assert "emission-line" in fitter._profile_mass_reason

    def test_linearity_refusal_names_the_data_type_and_does_not_assert_an_agn_cause(
        self, ssp_data_fsps
    ):
        """Linearity refusal message names data_type and presents both candidate causes.

        Issue #2359: the refusal message previously hardcoded 'photometry' regardless
        of fitter.data_type (spectroscopy or joint fits were misdiagnosed), and always
        blamed an AGN continuum even when the stochastic SFH was the real cause.

        It also used to offer the coarse histogram age kernel (age_kernel="dsps") as the
        alternative cause, measured then at roughly 1e-5 of mass-linearity. Since #2683
        both kernel names select one cloud-in-cell integration whose normalized weights are
        scaled by the formed mass, so the age integral is proportional to round-off
        (1e-13 measured, either name): the message must rule the age integration out
        rather than send the reader to a kernel that no longer differs.
        """
        model = _agn_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)

        # The fitter refuses profiling because of linearity, not because of an AGN
        # in the recipe (this fixture HAS an AGN, but we're testing that the message
        # itself is properly qualified). Use profile_mass="auto" to get the reason
        # without raising, so we can inspect it.
        fitter = Fitter(forward, data=flux, noise=noise, profile_mass="auto")
        assert fitter._profile_mass is False
        reason = fitter._profile_mass_reason

        # 1. The reason must contain the fitter's actual data_type string.
        assert fitter.data_type in reason, (
            f"reason does not mention data_type '{fitter.data_type}': {reason}"
        )

        # 2. The reason must NOT contain the old hardcoded assertion.
        assert "likely a mass-independent component" not in reason, (
            f"reason contains old hardcoded blame phrase: {reason}"
        )

        # 3. The reason names the additive component this model carries, and rules the
        #    age integration out as a cause instead of blaming a kernel choice (#2683).
        assert "AGN continuum" in reason, f"reason does not mention AGN continuum: {reason}"
        assert "age integration is not a candidate cause" in reason, (
            f"reason does not rule out the age integration: {reason}"
        )
        assert "dsps" not in reason and "coarse age kernel" not in reason, (
            f"reason still blames an age-kernel choice, which no longer differs: {reason}"
        )

        # 4. The reason must still report the measured number and tolerance.
        assert "max|ratio(+1 dex) - 10|" in reason, (
            f"reason does not report the measurement: {reason}"
        )
        assert "need <" in reason, f"reason does not report the tolerance: {reason}"


class TestMapParity:
    """method='map' with and without profile_mass agree on theta and mass."""

    def test_map_matches_unprofiled(self, ssp_data_fsps):
        model = _minimal_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        # Seed/SNR chosen so the (small, expected) Occam-factor difference
        # between the joint MAP and the profiled-marginal MAP -- see
        # tests/inference/test_profile_mass.py's module docstring and the
        # task report -- stays under the 1e-3 tolerance; it does not for
        # every truth draw (worst observed here ~0.5 for a weakly-identified
        # SFH shape parameter).
        _, flux, noise = _mock(model, seed=5, snr=300.0)

        key = jax.random.PRNGKey(42)
        post_off = forward.fit(flux, noise, method="map", profile_mass=False, key=key)
        post_on = forward.fit(flux, noise, method="map", profile_mass=True, key=key)

        assert post_on.diagnostics["profile_mass_resolved"] is True
        assert post_off.diagnostics["profile_mass_resolved"] is False

        # Both optimizers reached a stationary point: the remaining improvement
        # a Newton step predicts is negligible. (The raw gradient norm is not the
        # measure: at the minimum it is round-off noise that depends on the XLA
        # build, #3083.) scipy's default relative-decrease test once stopped the
        # unprofiled fit 1.4e-3 nats above the joint minimum, which was the whole
        # of the parity gap it left.
        fitter_off = Fitter(forward, data=flux, noise=noise, profile_mass=False)
        fitter_on = Fitter(forward, data=flux, noise=noise, profile_mass=True)
        for label, fitter, post in (
            ("unprofiled", fitter_off, post_off),
            ("profiled", fitter_on, post_on),
        ):
            decrement, _ = _newton_decrement_and_sigma_xi(fitter, post)
            assert np.isfinite(decrement) and decrement < _NEWTON_DECREMENT_BAR, (
                f"{label} MAP is not at a minimum: a Newton step would lower the loss "
                f"by {decrement:.3g} nats (bar {_NEWTON_DECREMENT_BAR:g})"
            )

        # Parity on the parameters, in units of each one's own posterior sigma.
        _, sigma_xi = _newton_decrement_and_sigma_xi(fitter_off, post_off)
        for name, sigma_unbounded in sigma_xi.items():
            sigma = _physical_sigma(fitter_off, name, post_off, sigma_unbounded)
            diff = abs(float(post_off.params[name]) - float(post_on.params[name]))
            assert diff < _MAP_PARITY_SIGMA_FRACTION * sigma, (
                f"{name} MAP differs by {diff:.3e} = {diff / sigma:.3g} sigma "
                f"(bar {_MAP_PARITY_SIGMA_FRACTION} sigma, sigma = {sigma:.3g})"
            )

    # Deliberately no joint/spectroscopy-mock counterpart, in any tolerance:
    # the profiled (marginal) MAP and the joint (theta, mass) MAP are
    # different estimators by construction -- the marginal adds an
    # A(theta)-dependent normalization term the joint chi^2 does not carry,
    # so their argmax need not coincide. Measured on this recipe, the
    # disagreement ranges 5e-4 to 0.56 dex depending on the truth draw, so no
    # cross-estimator MAP tolerance is the right assertion here; correctness
    # for these data types is covered by ``TestMarginalLikelihoodCorrectness``
    # (the brute-force integral, an exact target) and
    # ``TestSamplerParity.test_nuts_joint_mass_draws_follow_the_exact_conditional``
    # (the mass draws of a joint fit).


class TestSamplerParity:
    """method='mcmc_nuts' with profile_mass samples the same posterior as without it."""

    def test_nuts_posterior_means_agree(self, ssp_data_fsps):
        model = _minimal_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)

        kw = dict(
            method="mcmc_nuts",
            dense_mass_matrix=True,
            n_warmup=200,
            n_samples=200,
            n_chains=2,
            key=jax.random.PRNGKey(7),
        )
        post_off = forward.fit(flux, noise, profile_mass=False, **kw)
        post_on = forward.fit(flux, noise, profile_mass=True, **kw)

        assert post_on.diagnostics["profile_mass_resolved"] is True
        assert post_on.samples[_MASS_NAME].shape == post_on.samples["dust_tau_bc"].shape

        # Standard errors use the effective sample size (autocorrelation-aware),
        # not the raw draw count: a short, dense-mass-matrix NUTS run mixes
        # slowly enough that the naive std/sqrt(n) badly understates the
        # Monte Carlo error and manufactures spurious disagreement.
        from tengri.inference.sampling.health import summed_chain_ess

        n_chains = int(post_off.diagnostics["n_chains"])
        for name in post_off.samples:
            a = np.asarray(post_off.samples[name]).reshape(n_chains, -1)
            b = np.asarray(post_on.samples[name]).reshape(n_chains, -1)
            if a.std() == 0.0 and b.std() == 0.0:
                continue  # Fixed parameter, both sides constant.
            ess_a = summed_chain_ess(a, name)
            ess_b = summed_chain_ess(b, name)
            # Production flags a run this short as under 10% effective draws, so this
            # checks agreement of the two arms, not convergence.
            assert np.isfinite(ess_a) and ess_a > n_chains, f"{name}: off ESS {ess_a:.3g}"
            assert np.isfinite(ess_b) and ess_b > n_chains, f"{name}: on ESS {ess_b:.3g}"
            se = float(np.sqrt(a.std() ** 2 / ess_a + b.std() ** 2 / ess_b))
            z = abs(a.mean() - b.mean()) / se if se > 0 else 0.0
            assert z < 3.0, f"{name}: off_mean={a.mean():.4g} on_mean={b.mean():.4g} z={z:.2f}"

    # The spectrum stays on the exact pixel-integral path by design, which makes a joint
    # NUTS run too slow for the nightly legs, so this carries `weekly` and runs only in
    # the `slow-weekly` job (`-m weekly`, --timeout=4500).
    @pytest.mark.weekly
    @pytest.mark.timeout(4500)
    def test_nuts_joint_mass_draws_follow_the_exact_conditional(self, ssp_data_fsps):
        """Each mass a joint profiled NUTS fit returns is a draw from ``p(M | rest, d)``.

        Profiling samples the other parameters from the mass-integrated posterior, then
        draws one mass per sample. ``TestMarginalLikelihoodCorrectness`` checks the first
        part without sampling; this checks the second on the result of a fit. The
        conditional is built from the objective that still holds the mass, so nothing of
        the profiling code enters it.

        The position of a draw in its own conditional is uniform on [0, 1], and
        independent of the other draws because each has its own key. That holds however
        slowly the chains move, which matters here: on this model 300 draws carry an
        effective sample size near 5, too few to compare the means of two runs (#4778).
        """
        model = _joint_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, data, noise = _joint_mock(model, seed=0)

        fitter_on = Fitter(forward, data=data, noise=noise, data_type="joint", profile_mass=True)
        post = fitter_on.run(
            method="mcmc_nuts",
            dense_mass_matrix=True,
            n_warmup=100,
            n_samples=150,
            n_chains=2,
            key=jax.random.PRNGKey(7),
        )
        assert post.diagnostics["profile_mass_resolved"] is True
        assert post.samples[_MASS_NAME].shape == post.samples["dust_tau_bc"].shape

        fitter_off = Fitter(forward, data=data, noise=noise, data_type="joint", profile_mass=False)
        u = _conditional_mass_cdf(fitter_off, post)
        # An offset of the draws shows in u; a wrong scatter shows in the folded value.
        for what, value in (("offset", u), ("scatter", np.abs(2.0 * u - 1.0))):
            ks = kstest(value, "uniform")
            assert ks.pvalue > 1e-3, f"{what}: KS D={ks.statistic:.3f} p={ks.pvalue:.2g}"


class TestFreeNamesLength:
    """InferenceContext.free_names has length D-1 under profiling."""

    def test_free_names_drop_the_mass(self, ssp_data_fsps):
        model = _minimal_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)

        d_full = model.spec.n_free
        fitter = Fitter(forward, data=flux, noise=noise, profile_mass=True)
        ctx = InferenceContext.from_target(fitter)

        assert len(ctx.free_names) == d_full - 1
        assert _MASS_NAME not in ctx.free_names


class TestAutoDefault:
    """profile_mass="auto" is the default and resolves per-fit."""

    def test_default_is_auto(self, ssp_data_fsps):
        model = _minimal_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)
        fitter = Fitter(forward, data=flux, noise=noise)
        assert fitter._profile_mass is True  # every guard passes on this fixture

    def test_auto_resolves_true_on_photometry(self, ssp_data_fsps):
        model = _minimal_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)
        fitter = Fitter(forward, data=flux, noise=noise, profile_mass="auto")
        assert fitter._profile_mass is True
        assert fitter._profile_mass_resolved is True

    def test_auto_resolves_true_on_spectroscopy(self, ssp_data_fsps):
        model = _spectroscopy_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _spectroscopy_mock(model, seed=0)
        fitter = Fitter(
            forward, data=flux, noise=noise, data_type="spectroscopy", profile_mass="auto"
        )
        assert fitter._profile_mass is True
        assert fitter._profile_mass_resolved is True

    def test_auto_resolves_true_on_joint(self, ssp_data_fsps):
        model = _joint_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, data, noise = _joint_mock(model, seed=0)
        fitter = Fitter(forward, data=data, noise=noise, data_type="joint", profile_mass="auto")
        assert fitter._profile_mass is True
        assert fitter._profile_mass_resolved is True


class TestReferenceInvariance:
    """Marginal log-likelihood is invariant to the mass reference frame.

    The dimensionless formulation of _profile_stats cancels mass factors
    algebraically, so the returned marginal integral must not depend on
    the reference point ``phys[mass_name]`` at which the prediction is
    evaluated. This test sweeps the reference over the prior bounds plus
    ±1 dex outside and verifies the marginal log-likelihood is unchanged.
    """

    def test_reference_invariance_photometry(self, ssp_data_fsps):
        """Profiled marginal is the same at different reference masses."""
        model = _minimal_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)

        fitter_off = Fitter(forward, data=flux, noise=noise, profile_mass=False)
        mass_prior = fitter_off.spec.get_distribution(_MASS_NAME)
        ell_lo, ell_hi = mass_prior.bounds

        # Reference points: lo, midpoint, hi, and ±1 dex outside
        ell_refs = [
            ell_lo - 1.0,
            ell_lo,
            0.5 * (ell_lo + ell_hi),
            ell_hi,
            ell_hi + 1.0,
        ]

        # Compute profiled marginal at each reference
        other_names = [n for n in fitter_off._free_names if n != _MASS_NAME]
        phys_base = {
            name: fitter_off.spec.get_distribution(name).unstandardize(0.0) for name in other_names
        }
        for name, val in fitter_off._fixed_values.items():
            phys_base[name] = jnp.asarray(val)

        log_z_vals = []
        for ell_ref in ell_refs:
            phys = {**phys_base, _MASS_NAME: jnp.asarray(ell_ref)}
            A_ref, a_star, chi2_min, ell_ref_out = _profile_stats(
                model, _MASS_NAME, phys, flux, noise, data_type="photometry"
            )
            log_z = float(
                -0.5 * chi2_min
                + _log_mass_integral(A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref_out)
            )
            log_z_vals.append(log_z)

        # All values should be identical (within numerical precision)
        log_z_vals = np.array(log_z_vals)
        rel_error = np.abs(np.diff(log_z_vals)) / np.abs(log_z_vals[:-1] + 1e-10)
        assert np.all(rel_error < 1e-5), f"Relative errors: {rel_error}"

    def test_reference_invariance_spectroscopy(self, ssp_data_fsps):
        """Profiled marginal is the same at different reference masses (spectroscopy)."""
        model = _spectroscopy_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _spectroscopy_mock(model, seed=1)

        fitter_off = Fitter(
            forward, data=flux, noise=noise, data_type="spectroscopy", profile_mass=False
        )
        mass_prior = fitter_off.spec.get_distribution(_MASS_NAME)
        ell_lo, ell_hi = mass_prior.bounds

        # Reference points: lo, midpoint, hi
        ell_refs = [
            ell_lo,
            0.5 * (ell_lo + ell_hi),
            ell_hi,
        ]

        other_names = [n for n in fitter_off._free_names if n != _MASS_NAME]
        phys_base = {
            name: fitter_off.spec.get_distribution(name).unstandardize(0.0) for name in other_names
        }
        for name, val in fitter_off._fixed_values.items():
            phys_base[name] = jnp.asarray(val)

        log_z_vals = []
        for ell_ref in ell_refs:
            phys = {**phys_base, _MASS_NAME: jnp.asarray(ell_ref)}
            A_ref, a_star, chi2_min, ell_ref_out = _profile_stats(
                model, _MASS_NAME, phys, flux, noise, data_type="spectroscopy"
            )
            log_z = float(
                -0.5 * chi2_min
                + _log_mass_integral(A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref_out)
            )
            log_z_vals.append(log_z)

        log_z_vals = np.array(log_z_vals)
        rel_error = np.abs(np.diff(log_z_vals)) / np.abs(log_z_vals[:-1] + 1e-10)
        assert np.all(rel_error < 1e-5), f"Relative errors: {rel_error}"


def test_profiling_steps_aside_for_backends_that_build_their_own_objective():
    """A NIFTy VI fit must sample the mass itself: it never sees the profiled loss.

    Measured 2026-09-12 (ctl-dpl seed 7): with the mass frozen at the placeholder
    geoVI returned mass 10.24 against the NUTS reference 11.96. The run-time
    resolution restores the original spec for such backends under ``"auto"`` and
    refuses an explicit ``True``.
    """
    from tengri.inference.mass_profile import (
        PROFILE_MASS_BACKENDS,
        resolve_profile_mass_for_method,
    )

    assert "mcmc_nuts" in PROFILE_MASS_BACKENDS
    assert "mcmc_nuts_fast" not in PROFILE_MASS_BACKENDS
    assert "vi" not in PROFILE_MASS_BACKENDS
    # NSS scores live points with ``Fitter._get_or_build_loglikelihood_fn()``,
    # the seam ``build_profiled_loglikelihood_fn`` was written for; it was
    # missing from the list, so the resolver refused it before the profiled
    # likelihood could be reached.
    assert "nss" in PROFILE_MASS_BACKENDS

    class _Spec:
        free_params = ("a", "m_log_total_mass")

        def get_fixed_values(self):
            return {}

        def get_distribution(self, name):
            class _D:
                bounds = (0.0, 1.0)

            return _D()

    class _Fitter:
        _profile_mass = True
        _profile_mass_resolved = True
        _profile_mass_reason = "auto-enabled"
        _profile_mass_original_spec = _Spec()
        spec = object()
        _free_names = ("a",)

    f = _Fitter()
    resolve_profile_mass_for_method(f, "mcmc_nuts", "auto")
    assert f._profile_mass is True  # a consumer keeps it

    resolve_profile_mass_for_method(f, "vi", "auto")
    assert f._profile_mass is False
    assert tuple(f._free_names) == ("a", "m_log_total_mass")
    assert "auto-disabled" in f._profile_mass_reason

    g = _Fitter()
    with pytest.raises(ValueError, match="profile_mass=True"):
        resolve_profile_mass_for_method(g, "vi", True)
    h = _Fitter()
    resolve_profile_mass_for_method(h, "nss", True)
    assert h._profile_mass is True


@pytest.mark.contract
def test_profile_mass_float32_end_to_end(ssp_data_fsps):
    """Verify float32 support end-to-end: construction, inference, finite gradients.

    Regression test for float32 support: the dimensionless rewrite of
    profile_mass allows float32 at construction time. This test verifies the
    entire pipeline works and produces finite values and gradients in float32.
    """
    with jax.enable_x64(False):
        # Verify we're in float32
        assert jnp.result_type(float) == jnp.float32

        # Build the model INSIDE the context, matching the shape in the task
        model = _minimal_model(ssp_data_fsps)
        obs = Observation(photometry=Photometry.from_names(_FILTERS))

        key_t, key_m = jax.random.split(jax.random.PRNGKey(42))
        truth = model.spec.sample(key_t)
        mock = generate_mock(model, truth, key=key_m, snr=30.0)
        flux = jnp.asarray(mock["flux_obs"])
        noise = jnp.asarray(mock["noise"])

        forward = ForwardModel.build(sed=model, observation=obs)
        fitter = Fitter(forward, flux, noise, profile_mass="auto")

        # Assert float32 no longer refused at construction
        assert fitter._profile_mass is True

        # Build context and test inference
        ctx = InferenceContext.from_target(fitter)
        xi = {n: jnp.asarray(0.1) for n in fitter._free_names}

        # Forward pass
        val = ctx.neg_log_posterior_fn(xi, ctx.data_args)

        # Check dtype and finiteness of value
        assert val.dtype == jnp.float32, f"Expected float32, got {val.dtype}"
        assert jnp.isfinite(val), f"Value is not finite: {val}"

        # Gradient pass
        grads = jax.grad(lambda p: ctx.neg_log_posterior_fn(p, ctx.data_args))(xi)

        # Check every gradient leaf is float32 and finite
        for name, grad_leaf in grads.items():
            assert grad_leaf.dtype == jnp.float32, (
                f"Gradient {name} is {grad_leaf.dtype}, expected float32"
            )
            assert jnp.isfinite(grad_leaf).all(), (
                f"Gradient {name} contains non-finite values; float32 marginal NaN not fixed"
            )
            assert jnp.any(grad_leaf != 0.0), (
                f"Gradient {name} is identically zero; marginal became inert in float32"
            )


def test_profile_mass_laplace_serves_float32(ssp_data_fsps):
    """Laplace resolves in float32 and keeps profiling on: the Hessian is finite there.

    The same mock is fitted in float64 and, after a cast, in float32. The float32
    Hessian must stay positive definite with no eigenvalue clipped, and the float32
    posterior mean must sit within Monte Carlo error of the float64 mean.
    """
    from tengri.inference.mass_profile import resolve_profile_mass_for_method

    model64 = _minimal_model(ssp_data_fsps)
    key_t, key_m = jax.random.split(jax.random.PRNGKey(42))
    truth = model64.spec.sample(key_t)
    mock = generate_mock(model64, truth, key=key_m, snr=30.0)
    flux64 = jnp.asarray(mock["flux_obs"])
    noise64 = jnp.asarray(mock["noise"])
    fit_key = jax.random.PRNGKey(5)
    fitter64 = Fitter(ForwardModel.build(sed=model64), flux64, noise64)
    post64 = fitter64.run("laplace", key=fit_key, n_samples=2000, verbose=False)

    with jax.enable_x64(False):
        model = _minimal_model(ssp_data_fsps)
        flux = flux64.astype(jnp.float32)
        noise = noise64.astype(jnp.float32)

        forward = ForwardModel.build(sed=model)
        fitter = Fitter(forward, flux, noise, profile_mass="auto")
        assert fitter._profile_mass is True

        resolve_profile_mass_for_method(fitter, "laplace", "auto")
        assert fitter._profile_mass is True

        post = fitter.run("laplace", key=fit_key, n_samples=2000, verbose=False)

    eigenvalues = np.asarray(post.diagnostics["eigenvalues"], dtype=float)
    assert post.diagnostics["n_clipped_eigenvalues"] == 0, "float32 Hessian needed clipping"
    # The float32 expansion must be the one that ran, not the float64 fallback.
    assert post.diagnostics["curvature_dtype"] == "float32", post.diagnostics["curvature_dtype"]
    assert "float32_curvature_decline" not in post.diagnostics
    assert np.all(np.isfinite(eigenvalues)) and np.all(eigenvalues > 0.0), eigenvalues

    # Mean agreement in units of the float64 posterior sigma. Both arms draw from
    # the same key, so the residual is float32 round-off in the expansion, not
    # sampling noise.
    for name in post64.params:
        sigma = float(np.std(np.asarray(post64.samples[name], dtype=float)))
        shift = abs(float(post.params[name]) - float(post64.params[name]))
        assert shift < _LAPLACE_F32_MEAN_BAR_SIGMA * sigma, (
            f"{name}: float32 mean off by {shift / sigma:.3g} sigma"
        )


def test_reinsertion_scratch_is_bounded_by_chunk_size(ssp_data_fsps, monkeypatch):
    """Chunking must bound reinsertion scratch: 4x the draws is not 4x the memory.

    The ratchet for #2356. It measures the compiled program's scratch at two
    draw counts twice over -- once with the chunk width pinned small, and once
    with the width above ``n_draws`` so the map degenerates to a single vmap,
    which is what ``main`` does. The unchunked arm is *measured, not assumed*,
    so the test cannot pass vacuously on a model whose constant overhead
    happens to dominate: it requires the unchunked arm to really grow before
    it asserts the chunked arm does not. Replacing ``jax.lax.map`` with a
    plain ``jax.vmap`` turns it red.
    """
    from tengri.inference import mass_profile
    from tengri.inference._model_cache import _default_owner

    model = _minimal_model(ssp_data_fsps)
    obs = Observation(photometry=Photometry.from_names(_FILTERS))
    _, flux, noise = _mock(model, seed=42)
    fitter = Fitter(
        ForwardModel.build(sed=model, observation=obs), flux, noise, profile_mass="auto"
    )
    assert fitter._profile_mass is True
    names = [n for n in fitter._free_names if n != fitter._profile_mass_name]

    def scratch_bytes(n_draws, width):
        monkeypatch.setattr(mass_profile, "_compute_reinsertion_chunk_size", lambda _fitter: width)
        _default_owner.get_or_compile_model(fitter.model).pop("profile_mass_reinsert", None)
        fn = mass_profile._reinsert_mass_fn(fitter)
        samples = {name: jnp.zeros((n_draws,)) for name in names}
        keys = jax.random.split(jax.random.PRNGKey(0), n_draws)
        # No line channel on this fitter: the two trailing None args say so.
        compiled = fn.lower(
            samples,
            keys,
            flux,
            noise,
            None,
            None,
            None,
            None,
            mass_profile._finalize_jit_inputs(fitter),
        ).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    unchunked = scratch_bytes(256, 257) / scratch_bytes(64, 65)
    chunked = scratch_bytes(256, 16) / scratch_bytes(64, 16)

    assert unchunked > 3.0, (
        f"unchunked scratch grew only {unchunked:.2f}x over 64->256 draws; the test "
        "model no longer exercises the linear path, so the chunked assertion below "
        "would be vacuous"
    )
    assert chunked < 1.25, (
        f"chunked scratch grew {chunked:.2f}x over 64->256 draws (unchunked grew "
        f"{unchunked:.2f}x); peak must be set by chunk width, not draw count"
    )


def test_reinsertion_lock_is_opt_in_and_exclusive(tmp_path, monkeypatch):
    """Unset, the lock is a no-op; set, it is an exclusive flock on that file."""
    import fcntl

    from tengri.inference import mass_profile

    monkeypatch.delenv(mass_profile.REINSERT_LOCK_ENV, raising=False)
    with mass_profile._reinsertion_lock():
        pass  # nothing to acquire, nothing raised

    lock = tmp_path / "reinsert.lock"
    monkeypatch.setenv(mass_profile.REINSERT_LOCK_ENV, str(lock))
    with mass_profile._reinsertion_lock():
        assert lock.exists()
        with open(lock, "a") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(lock, "a") as other:  # released on exit
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(other, fcntl.LOCK_UN)


def test_reinsertion_chunk_size_never_exceeds_ceiling(ssp_data_fsps):
    """The derived chunk size is capped at ``_REINSERT_CHUNK_MAX`` draws.

    XLA's ``temp_size_in_bytes`` under-reports the realized peak of the
    per-chunk program by an order of magnitude on the paper-1 CANDELS models
    (756 derived draws per chunk allocated past 18 GB; 64 peaked 1 GB above
    baseline), so the analysis alone cannot be trusted to bound memory. The
    ceiling is the bound; this pins that the derivation honors it.
    """
    from tengri.inference import mass_profile

    model = _minimal_model(ssp_data_fsps)
    obs = Observation(photometry=Photometry.from_names(_FILTERS))
    _, flux, noise = _mock(model, seed=42)
    fitter = Fitter(
        ForwardModel.build(sed=model, observation=obs), flux, noise, profile_mass="auto"
    )
    assert fitter._profile_mass is True
    chunk = mass_profile._compute_reinsertion_chunk_size(fitter)
    assert 1 <= chunk <= mass_profile._REINSERT_CHUNK_MAX


def test_chunking_changes_reinserted_draws_by_reduction_noise_only(ssp_data_fsps, monkeypatch):
    """Chunk width must not change the answer beyond reduction-reordering noise.

    Two claims, both measured. With the width at or above ``n_draws`` the map
    degenerates to a single vmap and the draws are *bit-identical*, so a model
    that does not need chunking pays nothing at all. With the width biting, the
    draws agree to a few ulp -- the chunk boundary reorders reductions but the
    per-draw PRNG keys are untouched. Measured worst case over widths 16 / 7 / 1:
    0.9 / 0.9 / 1.7 ulp before the young-sliver integral (#2635) and up to
    4.7 ulp with it: the sliver adds its log-spaced samples to the summed
    history, and each chunk width fuses those reductions differently. The bound
    is sized to that measurement (the zero-SFH guard that once contributed is
    gone since #2841).
    """
    from tengri.inference import mass_profile
    from tengri.inference._model_cache import _default_owner

    model = _minimal_model(ssp_data_fsps)
    obs = Observation(photometry=Photometry.from_names(_FILTERS))
    _, flux, noise = _mock(model, seed=42)
    fitter = Fitter(
        ForwardModel.build(sed=model, observation=obs), flux, noise, profile_mass="auto"
    )
    assert fitter._profile_mass is True
    names = [n for n in fitter._free_names if n != fitter._profile_mass_name]

    n_draws = 64
    rng = np.random.default_rng(3)
    samples = {
        name: model.spec.get_distribution(name).unstandardize(
            jnp.asarray(rng.normal(size=n_draws))
        )
        for name in names
    }
    keys = jax.random.split(jax.random.PRNGKey(11), n_draws)

    def draws_at(width):
        monkeypatch.setattr(mass_profile, "_compute_reinsertion_chunk_size", lambda _fitter: width)
        _default_owner.get_or_compile_model(fitter.model).pop("profile_mass_reinsert", None)
        return np.asarray(
            mass_profile._reinsert_mass_fn(fitter)(
                samples,
                keys,
                flux,
                noise,
                None,
                None,
                None,
                None,
                mass_profile._finalize_jit_inputs(fitter),
            )
        )

    reference = draws_at(n_draws + 1)
    assert np.all(np.isfinite(reference))

    assert np.array_equal(draws_at(n_draws), reference), (
        "width == n_draws must degenerate to a single vmap and be bit-identical"
    )

    for width in (16, 7, 1):
        chunked = draws_at(width)
        rel = np.max(np.abs((chunked - reference) / reference))
        assert rel < 8 * np.finfo(float).eps, (
            f"chunk width {width} moved draws by {rel:.3e} relative"
        )


def test_reinsertion_logs_the_chunk_width_and_whether_chunking_engaged(
    ssp_data_fsps, monkeypatch, caplog
):
    """Verify chunking log messages report width and whether chunking engaged.

    The mechanism silently degenerates to an unchunked vmap when chunk_size >= n_draws,
    so the reporter of #2356 could not tell from a failed run whether chunking had
    engaged or not. This test ensures the log messages clearly report the chunk width
    and whether chunking is active (fewer chunks) or degenerated (single vmap).
    """
    import logging

    from tengri.inference import mass_profile
    from tengri.inference._model_cache import _default_owner

    model = _minimal_model(ssp_data_fsps)
    forward = ForwardModel.build(sed=model)
    _, flux, noise = _mock(model, seed=42)

    fitter = Fitter(forward, flux, noise, profile_mass="auto")
    assert fitter._profile_mass is True

    # Get the module's logger name
    logger_name = "tengri.inference.mass_profile"
    caplog.set_level(logging.INFO, logger=logger_name)

    # Helper to get the free parameter names (excluding the mass)
    free_names = [n for n in fitter._free_names if n != fitter._profile_mass_name]
    n_draws = 64

    def run_arm(width):
        """Run reinsertion with a patched chunk width and return captured logs."""
        # Patch the chunk size computation to return the test width
        monkeypatch.setattr(mass_profile, "_compute_reinsertion_chunk_size", lambda _f: width)
        # Clear the cached program so it recompiles with the new width
        _default_owner.get_or_compile_model(fitter.model).pop("profile_mass_reinsert", None)

        # Clear captured records for this arm
        caplog.clear()

        # Build test data: n_draws draws, placeholder data
        samples = {name: jnp.zeros((n_draws,)) for name in free_names}
        keys = jax.random.split(jax.random.PRNGKey(0), n_draws)

        # Call the reinsertion function; this triggers _reinsert which logs the message
        _fn = mass_profile._reinsert_mass_fn(fitter)
        _fn(
            samples, keys, flux, noise, None, None, None, None,
            mass_profile._finalize_jit_inputs(fitter),
        )  # fmt: skip

        return caplog.text

    # Arm A: width 16, which is less than 64 draws, so chunking engages (4 chunks)
    width_a = 16
    text_a = run_arm(width_a)
    n_chunks_a = -(-n_draws // width_a)
    expected_a = f"profile_mass reinsertion: {n_draws} draws in {n_chunks_a} chunks of {width_a}"
    assert expected_a in text_a, text_a

    # Arm B: width 128, which exceeds 64 draws, so no chunking (single vmap)
    width_b = 128
    text_b = run_arm(width_b)
    expected_b = (
        f"profile_mass reinsertion: {n_draws} draws in a single vmap "
        f"(chunk width {width_b} >= n_draws"
    )
    assert expected_b in text_b, text_b


class TestLinearityProbeMultiTheta:
    """Tests for the multi-theta linearity probe (issue #2359)."""

    def test_linearity_probe_evaluates_more_than_the_prior_median_theta(self, ssp_data_fsps):
        """Worst-of-nine must exceed the prior-median-only deviation (#2359).

        The prior median of the shape parameters is the smoothest SFH the prior
        allows, so a coarse age integrand costs least exactly there. That is a
        structural bias in the probe, not seed luck, and it is why one theta is
        the wrong instrument. This test computes the single-theta value itself
        rather than trusting the function, so reverting to one theta turns it red.
        """
        from tengri.inference.mass_profile import (
            _linearity_max_deviation,
            _mass_prior_bounds,
            _predict_full_vector,
        )

        obs = Observation(photometry=Photometry.from_names(_FILTERS))
        model = SEDModel.build(
            ssp_data=ssp_data_fsps,
            observation=obs,
            sfh={"type": ["dpl", "field"], "all_params": FREE, "age_kernel": "dsps"},
            dust_attenuation=builders.dust.two_component(all_params=FREE, law="calzetti"),
            neb=builders.neb.none(),
            redshift=Fixed(0.05),
        )
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)

        # profile_mass=False keeps the mass free in the working spec, so the
        # probe sees exactly what the guard sees before pinning.
        fitter = Fitter(forward, data=flux, noise=noise, profile_mass=False)
        spec = fitter.spec
        mass_name = next(n for n in spec.free_params if n.endswith("log_total_mass"))
        bounds = _mass_prior_bounds(spec.get_distribution(mass_name))

        # The probe's own i=0 point, reconstructed here independently.
        phys = {
            n: spec.get_distribution(n).unstandardize(0.0)
            for n in spec.free_params
            if n != mass_name
        }
        phys.update(
            {n: jnp.asarray(v) for n, v in spec.get_fixed_values().items() if n != mass_name}
        )
        if getattr(spec, "stochastic", False):
            phys["sfh_field_xi"] = jnp.zeros(spec.n_grid)

        mid = 0.5 * (bounds[0] + bounds[1])
        pred_a = _predict_full_vector(
            fitter.model, fitter.data_type, {**phys, mass_name: jnp.asarray(mid)}
        )
        pred_b = _predict_full_vector(
            fitter.model, fitter.data_type, {**phys, mass_name: jnp.asarray(mid + 1.0)}
        )
        valid = jnp.isfinite(pred_a) & (pred_a > 0.0)
        assert bool(jnp.any(valid))
        ratio = jnp.where(valid, pred_b / pred_a, 10.0)
        single_theta_dev = float(jnp.max(jnp.abs(ratio - 10.0)))

        probe_dev, _tol, _kind = _linearity_max_deviation(fitter, mass_name, bounds)

        assert probe_dev > single_theta_dev, (
            f"worst-of-nine ({probe_dev:.3e}) did not exceed the prior-median-only "
            f"deviation ({single_theta_dev:.3e}); the probe is not sampling more "
            "than one theta"
        )

    def test_coarse_age_kernel_no_longer_refuses_profiling(self, ssp_data_fsps):
        """A dsps model engages profiling after the tolerance relaxes to 1e-2.

        Issue #2359: ``stochastic_sfh_jwst`` recipe was refused at 2.853e-08
        with tolerance 1e-8, losing profiling (measured 4.1x wall-clock on
        real fits). With tolerance 1e-2 and worst-of-9-thetas, it should
        engage. This is measured as a recipe-level integration test.
        """
        # stochastic_sfh_jwst is mock_recovery_minimal + stochastic field.
        obs = Observation(photometry=Photometry.from_names(_FILTERS))
        model = SEDModel.build(
            ssp_data=ssp_data_fsps,
            observation=obs,
            sfh={"type": ["dpl", "field"], "all_params": FREE},
            dust_attenuation=builders.dust.two_component(all_params=FREE, law="calzetti"),
            neb=builders.neb.none(),
            redshift=Fixed(0.05),
        )
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)

        fitter = Fitter(forward, data=flux, noise=noise, profile_mass="auto")
        assert fitter._profile_mass is True, (
            f"expected profiling to engage; reason: {fitter._profile_mass_reason}"
        )

    def test_engage_reason_reports_the_measured_deviation(self, ssp_data_fsps):
        """Engagement reason includes the measured linearity deviation and tolerance.

        Issue #2359: on engagement, the reason should report the measured
        deviation and tolerance so a user can tell whether they engaged at
        1e-13 (very tight margin) or at 1e-04 (worse but still safe).
        """
        model = _minimal_model(ssp_data_fsps)
        forward = ForwardModel.build(sed=model)
        _, flux, noise = _mock(model, seed=0)

        fitter = Fitter(forward, data=flux, noise=noise, profile_mass="auto")
        assert fitter._profile_mass is True, (
            f"fixture should engage profiling; reason: {fitter._profile_mass_reason}"
        )

        reason = fitter._profile_mass_reason
        assert "linearity" in reason.lower(), (
            f"engagement reason should mention linearity: {reason}"
        )
        assert "<" in reason, f"engagement reason should include comparison: {reason}"

        # Extract and parse the deviation number from the reason string.
        # Format: "auto-enabled: every guard passed (linearity X.XXeYY < Z.XXeYY)"
        import re

        match = re.search(r"linearity\s+([\d.e+-]+)\s*<\s*([\d.e+-]+)", reason)
        assert match is not None, f"could not parse linearity values from reason: {reason}"
        measured_dev = float(match.group(1))
        tolerance = float(match.group(2))

        assert measured_dev < tolerance, (
            f"measured deviation {measured_dev:.3e} should be below tolerance {tolerance:.3e}"
        )

        # The printed numbers must be the probe's own values, in the precision the
        # string carries (``.3e`` deviation, ``.0e`` tolerance). The probe is re-run
        # on a fitter that keeps the mass free, the view the guard evaluates.
        from tengri.inference.mass_profile import (
            _linearity_max_deviation,
            _mass_prior_bounds,
        )

        probe = Fitter(forward, data=flux, noise=noise, profile_mass=False)
        mass_name = next(n for n in probe.spec.free_params if n.endswith("log_total_mass"))
        bounds = _mass_prior_bounds(probe.spec.get_distribution(mass_name))
        probe_dev, probe_tol, _kind = _linearity_max_deviation(probe, mass_name, bounds)
        assert match.group(1) == f"{probe_dev:.3e}", (match.group(1), probe_dev)
        assert match.group(2) == f"{probe_tol:.0e}", (match.group(2), probe_tol)
