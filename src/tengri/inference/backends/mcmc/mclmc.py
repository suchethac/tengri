# SPDX-License-Identifier: BSD-3-Clause
"""MCLMC and Adjusted MCLMC via BlackJAX.

Extracted from mcmc/common.py. Import via ``tengri.inference.backends.mcmc``.

**Requires blackjax >= 1.6.** Earlier versions have fundamentally incompatible
APIs. In 1.5, build_kernel requires logdensity_fn and inverse_mass_matrix but
mclmc_find_L_and_step_size does not. In 1.6+, build_kernel takes only the
integrator and mclmc_find_L_and_step_size takes logdensity_fn as an optional
parameter.
"""

from __future__ import annotations

import functools
import logging
import time

import jax
import jax.numpy as jnp

from tengri.inference._sample_utils import _maybe_map_init, _mean_params, _vmap_samples_to_physical
from tengri.inference.backends.mcmc._shared import (
    _adjusted_mclmc_sample_scan,
    _get_cached_adaptation,
    _get_flat_logdensity,
    _keyed_start_fn,
    _set_cached_adaptation,
    _start_fn,
    _vmap_chains,
    adaptation_method_key,
)
from tengri.inference.owned_programs import jit_owned, memo_owned

logger = logging.getLogger(__name__)

#: Fraction of ``n_warmup`` handed to each of BlackJAX's three MCLMC tuning
#: stages (step size, diagonal preconditioner, momentum-decoherence length L).
#:
#: BlackJAX defaults these to ``0.1 / 0.1 / 0.1``, i.e. it spends **30%** of
#: ``num_steps`` on tuning because its ``num_steps`` means "the number of MCMC
#: steps that will subsequently be run", not "the warmup budget". Passing
#: ``n_warmup`` there — which is what a sampler wrapper naturally does — turned
#: a 500-step warmup into 166 integrator steps of tuning, one or two momentum
#: decoherence times. The preconditioner is estimated from a streaming variance
#: over the *second* stage's draws, so a chain that has barely moved reports a
#: posterior 5-20x narrower than it is, and the tuner then sizes the step for
#: that collapsed scale. Measured on ``01_why_jax`` (D=7): 166 tuning steps gave
#: sqrt(diag) = [0.13, 0.07, 0.01, 0.05, 0.14, 0.08, 0.07] and a step size of
#: 0.645 (11x NUTS's own adapted step on the same posterior); 5000 tuning steps
#: gave [0.71, 0.12, 0.05, 0.51, 0.38, 0.87, 1.06] and 0.090.
#:
#: Summing to 1.0 makes ``n_warmup`` mean what it says: the number of integrator
#: steps spent in warmup. (BlackJAX adds ``num_steps2 // 3`` more steps to
#: re-fit the step size after the preconditioner changes, so the true total is
#: ~1.1x ``n_warmup``.)
_MCLMC_TUNE_FRACS = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

#: Fraction of ``n_warmup`` per stage for the **adjusted** tuner. Each of its
#: adaptation steps runs a whole trajectory (``L / step_size`` integrator steps,
#: pinned to 2 by BlackJAX's ``target_num_integration_steps``), so 0.25 + 0.25
#: of ``n_warmup`` kernel calls is ~``n_warmup`` integrator steps. Its third
#: stage is off by default upstream and stays off here.
_ADJUSTED_MCLMC_TUNE_FRACS = (0.25, 0.25)

#: How far above its target the achieved EEVPD may sit before the run warns.
#:
#: Measured on ``05_fitting_photometry`` (D=8, 14 bands, six seeds): four seeds
#: land at 3.6-6.6x the target and are ordinary, while two land at 292x and
#: 168,809x — and **every one of those six seeds reports max split-R-hat below
#: 1.01**. One order of magnitude separates the two populations cleanly.
_ENERGY_VAR_WARN_RATIO = 10.0

#: How many times the target RMS energy error a single step may reach before it
#: counts as a tail event, in units of ``sqrt(D * desired_energy_var)``.
#:
#: EEVPD is a *variance*, so it sums two different pathologies into one number
#: and cannot tell them apart. Measured on the same six seeds, both of the bad
#: ones report a large EEVPD for opposite reasons:
#:
#: * seed 8, EEVPD 1.5e-01 (292x): max single-step ``|dE|`` 37.6 over 80000
#:   steps, i.e. RMS ``|dE|`` ~1.1. The step size is **systematically** too
#:   large. Lower ``desired_energy_var`` or raise ``n_warmup``.
#: * seed 12, EEVPD 8.4e+01 (168,809x): max single-step ``|dE|`` 2.0e+03. A
#:   handful of steps went somewhere the integrator could not follow while the
#:   bulk were fine. That is a **tail** event, and tightening the step size for
#:   the bulk is the wrong response to it.
#:
#: Reporting one number for two failure modes is the exact defect this module
#: found in reading R-hat alone, so the guard reports both.
_ENERGY_TAIL_WARN_RATIO = 100.0

#: Default target energy-error variance per dimension (EEVPD).
#:
#: **This is MCLMC's tuning target and it is not an acceptance rate.** MCLMC is
#: unadjusted — the dynamics carry no Metropolis accept/reject step at all — so
#: there is no acceptance probability to aim at. What the step-size adaptation
#: controls instead is ``Var[dE] / D``, exploiting ``Var[E] = O(eps^6)`` for the
#: integrator. Reusing an HMC ``target_accept_rate`` here would be meaningless.
#: 5e-4 is the value from Robnik et al. and BlackJAX's own default.
_DEFAULT_ENERGY_VAR = 5e-4


@jit_owned(5, static_argnums=(2,))
def _mclmc_sample_scan_with_energy(
    state, keys, kernel, L, step_size, logdensity_fn, inverse_mass_matrix
):
    """MCLMC sampling scan that also returns the per-step energy error.

    The sibling in ``_shared.py`` keeps positions only. An unadjusted sampler
    has no divergence count to report — there is no accept step that could
    reject — so the energy error *is* the diagnostic, and it has to leave the
    scan to be reportable. Returns ``(positions, energy_change, nonans)`` so
    both the multi-chain (``_vmap_chains``) and single-chain callers get the
    same three leaves with iterations on the leading axis.
    """

    def _step(s, k):
        """Advance MCLMC by one step, returning position, energy error and the finite flag."""
        s, info = kernel(
            rng_key=k,
            state=s,
            logdensity_fn=logdensity_fn,
            inverse_mass_matrix=inverse_mass_matrix,
            L=L,
            step_size=step_size,
        )
        return s, (s.position, info.energy_change, info.nonans)

    return jax.lax.scan(_step, state, keys)


@functools.cache
def _kernel(family):
    """BlackJAX kernel of ``"mclmc"`` or ``"adjusted_mclmc"``, one object for every fit."""
    import blackjax

    return getattr(blackjax.mcmc, family).build_kernel(
        integrator=blackjax.mcmc.integrators.isokinetic_mclachlan,
    )


@jit_owned(0, static_argnums=(1, 2))
def _tune_mclmc(log_posterior_2arg, n_warmup, desired_energy_var, state, key, data_args):
    """Tune L, step size and metric; return ``(state, params, n_integrator_steps)``."""
    import blackjax

    frac1, frac2, frac3 = _MCLMC_TUNE_FRACS
    return blackjax.mclmc_find_L_and_step_size(
        mclmc_kernel=_kernel("mclmc"),
        logdensity_fn=lambda p: log_posterior_2arg(p, data_args),
        num_steps=n_warmup,
        state=state,
        rng_key=key,
        frac_tune1=frac1,
        frac_tune2=frac2,
        frac_tune3=frac3,
        desired_energy_var=desired_energy_var,
        diagonal_preconditioning=True,
    )


@jit_owned(0, static_argnums=(1, 2))
def _tune_adjusted_mclmc(log_posterior_2arg, n_warmup, target, state, key, data_args):
    """Tune L, step size and metric of the adjusted sampler; return ``(state, params)``."""
    import blackjax

    frac1, frac2 = _ADJUSTED_MCLMC_TUNE_FRACS
    state, params, _ = blackjax.adjusted_mclmc_find_L_and_step_size(
        mclmc_kernel=_kernel("adjusted_mclmc"),
        logdensity_fn=lambda p: log_posterior_2arg(p, data_args),
        num_steps=n_warmup,
        state=state,
        rng_key=key,
        target=target,
        frac_tune1=frac1,
        frac_tune2=frac2,
        diagonal_preconditioning=True,
    )
    return state, params


@memo_owned()
def _mclmc_scan_fn(log_posterior_2arg):
    """Per-chain scan ``(state, keys, data_args, params)``, memoized so every fit reuses it."""

    def scan(state, keys, data_args, params):
        _, out = _mclmc_sample_scan_with_energy(
            state,
            keys,
            _kernel("mclmc"),
            params.L,
            params.step_size,
            lambda p: log_posterior_2arg(p, data_args),
            params.inverse_mass_matrix,
        )
        return out

    return scan


@memo_owned()
def _adjusted_mclmc_scan_fn(log_posterior_2arg):
    """Per-chain scan of the adjusted sampler, memoized like :func:`_mclmc_scan_fn`."""

    def scan(state, keys, data_args, params):
        _, out = _adjusted_mclmc_sample_scan(
            state,
            keys,
            _kernel("adjusted_mclmc"),
            params.step_size,
            jnp.ceil(params.L / params.step_size).astype(int),
            lambda p: log_posterior_2arg(p, data_args),
            params.inverse_mass_matrix,
        )
        return out

    return scan


@jit_owned(0)
def _run_scan(scan_fn, state, keys, data_args, params):
    """Run one chain with a memoized scan function."""
    return scan_fn(state, keys, data_args, params)


class MCLMCEnergyErrorWarning(UserWarning):
    """An unadjusted MCLMC run finished far above the energy error it tuned for.

    **R-hat cannot see this, and that is the entire point.** MCLMC has no
    Metropolis correction, so a step size above the integrator's stability scale
    does not get rejected — it displaces the stationary distribution instead. The
    chains then mix perfectly well *to the wrong target*, and split-R-hat, which
    only asks whether the chains agree with each other, reports success.

    Measured on ``05_fitting_photometry`` (D=8, 14 bands, 2 chains, 40000 draws,
    six seeds, 2026-08-30): every seed returned max split-R-hat < 1.01, and two of
    them returned an energy-error variance per dimension of 1.5e-01 and 8.4e+01
    against a 5e-4 target — 300x and 170,000x high — with R-hat reading 1.0084 and
    1.0007 respectively. On the seed at 8.4e+01 the largest single-step energy
    change was 2.0e+03.

    This is the unadjusted analog of the warning in
    ``bench/reports/2026-08-17_nb01_nb05_nuts_vs_hmc.md``, that zero divergences
    is not evidence of convergence for a fixed-trajectory sampler — and it is
    sharper here, because a fixed-trajectory HMC at least *has* an accept step
    that could have rejected. This sampler has none, so nothing in the run
    catches it except this number.

    What to do, in the order measured:

    * Raise ``n_warmup``. The step size is tuned from a streaming variance over
      warmup draws, and a short warmup sizes it for a posterior the chain has not
      seen yet.
    * Lower ``desired_energy_var``. It is the knob this warning is about.
    * Do **not** reach for BlackJAX's ``desired_energy_var_max_ratio`` cutoff on
      the kernel. It looks like the fix and inverts the failure: the cutoff
      reverts high-energy steps, the step-size adaptation then observes only the
      small energy changes that survived, concludes the step is far too
      conservative, and runs it up. Measured on the same seed: step size 674
      (against 0.14 without the cutoff), EEVPD 7.0e-08, and R-hat 1.3316 at ESS
      0.8. Feeding a diagnostic back into the adaptation that is supposed to be
      diagnosed by it is a loop, not a guard.
    * Treat the posterior as unusable until the number comes down. A confident
      wrong answer is the failure mode this warning exists to prevent.
    """


def _warn_if_energy_error_high(energy):
    """Emit :class:`MCLMCEnergyErrorWarning`, naming which pathology fired.

    Two independent triggers, because EEVPD is a variance and a variance cannot
    distinguish a step size that is systematically too large from a handful of
    steps that left the manifold. The message says which one it is, because the
    responses differ and are nearly opposite: tighten the step for the first,
    look at where the trajectory went for the second.

    Deliberately unconditional on ``verbose``: this is a correctness signal about
    the posterior that was just produced, not progress chatter, and a caller who
    silenced logging still needs it.
    """
    achieved = energy["energy_var_per_dim"]
    target = energy["energy_var_per_dim_target"]
    bulk_high = achieved > _ENERGY_VAR_WARN_RATIO * target
    tail_high = energy["n_energy_tail_steps"] > 0
    if not (bulk_high or tail_high):
        return

    import warnings

    if bulk_high and tail_high:
        pathology = (
            f"BOTH: the bulk of steps is over-sized (EEVPD {achieved:.3g}, "
            f"{achieved / target:.0f}x the {target:.1e} target) AND "
            f"{energy['n_energy_tail_steps']} step(s) left the manifold "
            f"entirely (largest |dE| {energy['max_abs_energy_change']:.3g}, "
            f"p99 {energy['p99_abs_energy_change']:.3g}, against a target RMS "
            f"of {energy['energy_target_rms']:.3g})"
        )
        advice = (
            "Treat the tail first -- a few unfollowable steps are not fixed by "
            "resizing the bulk -- then lower desired_energy_var."
        )
    elif bulk_high:
        pathology = (
            f"SYSTEMATIC: the step size is too large across the run "
            f"(EEVPD {achieved:.3g}, {achieved / target:.0f}x the "
            f"{target:.1e} target; p99 |dE| "
            f"{energy['p99_abs_energy_change']:.3g} against a target RMS of "
            f"{energy['energy_target_rms']:.3g})"
        )
        advice = (
            "Raise n_warmup, so the step size is tuned from a chain that has "
            "actually explored, or lower desired_energy_var directly."
        )
    else:
        pathology = (
            f"TAIL: the bulk is within target but "
            f"{energy['n_energy_tail_steps']} step(s) left the manifold "
            f"(largest |dE| {energy['max_abs_energy_change']:.3g}, p99 "
            f"{energy['p99_abs_energy_change']:.3g}, against a target RMS of "
            f"{energy['energy_target_rms']:.3g})"
        )
        advice = (
            "Check where those steps went -- a boundary, or a region the "
            "integrator cannot follow -- rather than shrinking the step size "
            "for the whole run."
        )

    warnings.warn(
        f"MCLMC energy error out of tolerance -- {pathology}. MCLMC is "
        f"unadjusted: there is no accept step to reject an over-large step, so "
        f"this displaces the distribution being sampled rather than showing up "
        f"as a rejection. split-R-hat cannot detect it -- chains mix perfectly "
        f"well to a wrong target, and on the measured cases R-hat read 1.0084 "
        f"and 1.0007 -- so do not read a good R-hat here as convergence. "
        f"{advice} Do NOT arm BlackJAX's desired_energy_var_max_ratio cutoff: "
        f"it feeds the diagnostic back into the adaptation and drives the step "
        f"size up instead of down (measured: step size 674, R-hat 1.33, "
        f"ESS 0.8).",
        MCLMCEnergyErrorWarning,
        stacklevel=3,
    )


def _energy_diagnostics(energy_change, nonans, n_dim, desired_energy_var):
    """Summarize an MCLMC run's energy error — the unadjusted analog of divergences.

    ``n_nonfinite_steps`` counts steps the kernel had to revert because the
    proposal was not finite; it is the closest thing MCLMC has to a divergence,
    and it is deliberately *not* named ``n_divergent``, because a reader who
    sees that key expects a Metropolis rejection count.
    """
    de = jnp.asarray(energy_change)
    abs_de = jnp.abs(de)
    # The scale the tuner aimed at: RMS energy error over the whole state.
    target_rms = float(jnp.sqrt(n_dim * desired_energy_var))
    tail_cut = _ENERGY_TAIL_WARN_RATIO * target_rms
    return {
        "energy_var_per_dim": float(jnp.var(de) / n_dim),
        "energy_var_per_dim_target": float(desired_energy_var),
        # p99 rather than the max alone: a variance is dominated by its tail, so
        # the bulk needs a statistic the tail cannot move. The two together say
        # whether the step size is systematically large (both high) or whether a
        # few steps left the manifold (max high, p99 near the bulk).
        "p99_abs_energy_change": float(jnp.percentile(abs_de, 99.0)),
        "max_abs_energy_change": float(jnp.max(abs_de)),
        "energy_target_rms": target_rms,
        "n_energy_tail_steps": int(jnp.sum(abs_de > tail_cut)),
        "n_nonfinite_steps": int(jnp.sum(~jnp.asarray(nonans))),
    }


def _refuse_one_dimensional(context) -> None:
    """Refuse a one-dimensional target before any MAP, compile or sampling (#3456).

    MCLMC's BlackJAX kernel needs more than one flattened dimension. Without this
    check the run starts, compiles, and then fails inside the dependency with an
    error that does not name the cause.
    """
    n_latent = context.spec.n_latent
    if n_latent < 2:
        raise ValueError(
            "MCLMC needs ≥ 2 free parameters; use mcmc_nuts for 1-D models "
            f"(this model has {n_latent})."
        )


def run_mclmc(
    context,
    *,
    key,
    init_from=None,
    n_warmup=5000,
    n_samples=20000,
    n_chains=1,
    desired_energy_var=_DEFAULT_ENERGY_VAR,
    verbose=True,
):
    """Microcanonical Langevin Monte Carlo (MCLMC) via BlackJAX.

    Gradient-based sampler on the microcanonical manifold. One integrator
    step per draw, **no accept/reject step at all**, so the cost per draw is
    constant — no ragged control flow to break lock-step across vmapped
    chains, unlike NUTS.

    Because there is no Metropolis correction, MCLMC is **biased**
    for finite step sizes. Use ``adjusted_mclmc`` for exact sampling.

    Parameters
    ----------
    n_warmup : int, default 5000
        Integrator steps spent tuning the step size, the diagonal
        preconditioner and the momentum-decoherence length ``L``. Split
        equally across BlackJAX's three tuning stages (see
        ``_MCLMC_TUNE_FRACS``), so this is the actual warmup cost rather
        than 30% of it.
    n_samples : int, default 20000
        Draws to collect. **One draw is one integrator step** (two gradient
        evaluations under the McLachlan integrator), not a whole trajectory,
        so this number is *not* comparable to ``n_samples`` for NUTS — a NUTS
        draw on a D=7 photometry posterior costs ~50 gradient evaluations.
        Setting it to a NUTS-like 2000 buys ~4000 gradient evaluations and
        returns a chain whose autocorrelation time exceeds its own length;
        that, not the tuner, is why this backend read as "ESS ~ 1" for a year.
        Successive draws are ~``L / step_size`` apart (measured 40-50 steps on
        the D=7/D=8 photometry mocks), so budget accordingly.
    n_chains : int
        Chains to run under ``jax.vmap``. All start from the same point
        (MAP + jitter), so split-R-hat here is a mixing check, not an
        overdispersed-start check.
    desired_energy_var : float, default 5e-4
        Target **energy-error variance per dimension** (EEVPD). This is the
        unadjusted sampler's tuning target and it replaces, rather than
        renames, HMC's ``target_accept_rate``: there is no accept step whose
        rate could be targeted. Lower values buy a smaller step size.
    verbose : bool
        Print progress.

    Returns
    -------
    Posterior
        ``diagnostics`` carries ``L``, ``step_size`` and — in place of the
        divergence count an adjusted sampler would report —
        ``energy_var_per_dim`` (the achieved EEVPD, to be read against
        ``energy_var_per_dim_target``), ``max_abs_energy_change`` and
        ``n_nonfinite_steps``. There is deliberately no ``n_divergent`` key:
        a zero there would be a statement about a mechanism this sampler does
        not have.

    Notes
    -----
    Tuning is BlackJAX's :func:`blackjax.mclmc_find_L_and_step_size`, the
    tuner written for the *unadjusted* kernel.
    :func:`blackjax.adjusted_mclmc_find_L_and_step_size` is a different
    function targeting an acceptance rate and belongs to
    :func:`run_adjusted_mclmc`; the two are not interchangeable.

    References
    ----------
    .. [1] Robnik, J., De Luca, G. B., Silverstein, E., & Seljak, U. (2023).
       "Microcanonical Hamiltonian Monte Carlo". Journal of Machine Learning
       Research, 24(311), 1-34. arXiv:2212.08549.
    .. [2] Robnik, J., & Seljak, U. (2024). "Fluctuation without dissipation:
       Microcanonical Langevin Monte Carlo". Proceedings of the 6th Symposium
       on Advances in Approximate Bayesian Inference. arXiv:2303.18221.
    """
    try:
        import blackjax
    except ImportError:
        raise ImportError("blackjax required: pip install blackjax") from None

    from tengri.inference.context import InferenceContext
    from tengri.inference.posterior import Posterior

    # ``_shared.py`` helpers still take a Fitter; reach through
    # the context until they migrate.
    context = InferenceContext.from_target(context)
    _refuse_one_dimensional(context)
    fitter = context.fitter

    init_params, key = _maybe_map_init(fitter, key, init_from, verbose)

    log_posterior_flat_2arg, unravel_fn, init_flat, data_args = _get_flat_logdensity(
        fitter,
        init_params,
    )

    def ld_1arg(pos):
        """Closure binding log-posterior with data arguments."""
        return log_posterior_flat_2arg(pos, data_args)

    n_dim = len(init_flat)

    if verbose:
        logger.info("MCLMC: %d parameters, %d warmup, %d samples", n_dim, n_warmup, n_samples)

    t0 = time.time()

    # adaptation_method_key binds every real run_mclmc parameter that produces
    # the adaptation (n_warmup, desired_energy_var); leaving one out is what
    # makes a knob silently inert on a model that already holds an entry.
    adapt_key = (
        "mclmc",
        adaptation_method_key(
            "mclmc",
            run_mclmc,
            dict(
                n_warmup=n_warmup,
                n_samples=n_samples,
                n_chains=n_chains,
                desired_energy_var=desired_energy_var,
                verbose=verbose,
            ),
        ),
    )
    cached = _get_cached_adaptation(fitter, adapt_key)

    # Both branches must advance the key identically, cache presence is
    # invisible to the caller and must not steer the RNG stream, or two
    # identical ``fit`` calls with one ``key`` return different chains.
    # ``tune_key`` is unused when the adaptation is reused.
    key, init_key = jax.random.split(key)
    key, tune_key = jax.random.split(key)
    state = blackjax.mcmc.mclmc.init(init_flat, ld_1arg, init_key)

    if cached is not None:
        params = cached
        if verbose:
            logger.info(
                "  Reusing cached warmup (%.1fs). L=%.4f, step_size=%.4f",
                time.time() - t0,
                float(params.L),
                float(params.step_size),
            )
    else:
        state, params, n_tuning_steps = _tune_mclmc(
            log_posterior_flat_2arg, n_warmup, desired_energy_var, state, tune_key, data_args
        )

        _set_cached_adaptation(fitter, adapt_key, params)

        if verbose:
            logger.info(
                "  Warmup complete (%.1fs, %d integrator steps). "
                "L=%.4f, step_size=%.4f (%.0f steps per decoherence)",
                time.time() - t0,
                int(n_tuning_steps),
                float(params.L),
                float(params.step_size),
                float(params.L) / float(params.step_size),
            )

    key, sample_key = jax.random.split(key)
    if n_chains > 1:
        positions, energy_change, nonans = _vmap_chains(
            _keyed_start_fn(blackjax.mcmc.mclmc.init, log_posterior_flat_2arg),
            _mclmc_scan_fn(log_posterior_flat_2arg),
            init_flat=init_flat,
            chain_key=sample_key,
            n_chains=n_chains,
            n_iter=n_samples,
            n_burnin=0,
            block_args=(data_args, params),
            start_data=data_args,
        )
    else:
        sample_keys = jax.random.split(sample_key, n_samples)
        positions, energy_change, nonans = _run_scan(
            _mclmc_scan_fn(log_posterior_flat_2arg), state, sample_keys, data_args, params
        )

    energy = _energy_diagnostics(energy_change, nonans, n_dim, desired_energy_var)
    _warn_if_energy_error_high(energy)

    wall_time = time.time() - t0

    samples_phys = _vmap_samples_to_physical(positions, unravel_fn, context.to_physical)
    best_params = _mean_params(samples_phys)

    if verbose:
        logger.info(
            "  MCLMC complete in %.1fs (%d steps/chain). "
            "EEVPD %.2e (target %.2e), %d non-finite steps",
            wall_time,
            n_samples,
            energy["energy_var_per_dim"],
            energy["energy_var_per_dim_target"],
            energy["n_nonfinite_steps"],
        )

    return Posterior(
        samples=samples_phys,
        params=best_params,
        method="MCLMC (BlackJAX)",
        wall_time_s=wall_time,
        diagnostics={
            "n_warmup": n_warmup,
            "n_samples": n_samples,
            "n_chains": n_chains,
            "L": float(params.L),
            "step_size": float(params.step_size),
            "steps_per_decoherence": float(params.L) / float(params.step_size),
            **energy,
        },
        loss_history=None,
        _model=context.model,
    )


def run_adjusted_mclmc(
    context,
    *,
    key,
    init_from=None,
    n_warmup=500,
    n_samples=2000,
    n_chains=1,
    target_accept_rate=0.65,
    verbose=True,
):
    """Adjusted MCLMC (Metropolis-corrected) via BlackJAX.

    Exact (unbiased) version of MCLMC. Adds a Metropolis correction
    step that guarantees detailed balance, making the chain converge
    to the exact target distribution regardless of step size.

    Slightly less efficient than vanilla MCLMC per step (due to the
    accept/reject overhead), but eliminates the step-size-dependent
    bias.

    Parameters
    ----------
    n_warmup : int
        Integrator steps spent tuning the step size, the diagonal
        preconditioner and ``L`` (see ``_ADJUSTED_MCLMC_TUNE_FRACS``).
    n_samples : int
        Posterior samples to collect. BlackJAX's tuner pins
        ``L = 2 * step_size``, so a draw here is a ~2-step trajectory —
        cheaper than a NUTS draw by roughly the same factor
        :func:`run_mclmc` is, and this count is likewise not comparable to
        ``n_samples`` for NUTS.
    target_accept_rate : float
        Target Metropolis acceptance rate. Default 0.65 balances
        bias correction with mixing efficiency. Meaningful **here and not in**
        :func:`run_mclmc`: this variant does carry a Metropolis correction,
        so :func:`blackjax.adjusted_mclmc_find_L_and_step_size` — a different
        tuner from the unadjusted one — takes an acceptance target.
    verbose : bool
        Print progress.
    """
    try:
        import blackjax
    except ImportError:
        raise ImportError("blackjax required: pip install blackjax") from None

    from tengri.inference.context import InferenceContext
    from tengri.inference.posterior import Posterior

    context = InferenceContext.from_target(context)
    _refuse_one_dimensional(context)
    fitter = context.fitter
    init_params, key = _maybe_map_init(fitter, key, init_from, verbose)

    log_posterior_flat_2arg, unravel_fn, init_flat, data_args = _get_flat_logdensity(
        fitter,
        init_params,
    )

    def ld_1arg(pos):
        """Closure binding log-posterior with data arguments."""
        return log_posterior_flat_2arg(pos, data_args)

    n_dim = len(init_flat)

    if verbose:
        logger.info(
            "Adjusted MCLMC: %d parameters, %d warmup, %d samples, target_accept=%.2f",
            n_dim,
            n_warmup,
            n_samples,
            target_accept_rate,
        )

    t0 = time.time()

    # See run_mclmc: the settings that produce the adaptation must be in the key.
    adapt_key = (
        "adjusted_mclmc",
        adaptation_method_key(
            "adjusted_mclmc",
            run_adjusted_mclmc,
            dict(
                n_warmup=n_warmup,
                n_samples=n_samples,
                n_chains=n_chains,
                target_accept_rate=target_accept_rate,
                verbose=verbose,
            ),
        ),
    )
    cached = _get_cached_adaptation(fitter, adapt_key)

    # Both branches must advance the key identically, see run_mclmc above.
    # ``tune_key`` is unused when the adaptation is reused.
    key, tune_key = jax.random.split(key)
    state = blackjax.mcmc.adjusted_mclmc.init(init_flat, ld_1arg)

    if cached is not None:
        params = cached
        if verbose:
            logger.info(
                "  Reusing cached warmup (%.1fs). L=%.4f, step_size=%.4f",
                time.time() - t0,
                float(params.L),
                float(params.step_size),
            )
    else:
        state, params = _tune_adjusted_mclmc(
            log_posterior_flat_2arg, n_warmup, target_accept_rate, state, tune_key, data_args
        )

        _set_cached_adaptation(fitter, adapt_key, params)

        if verbose:
            logger.info(
                "  Warmup complete (%.1fs). L=%.4f, step_size=%.4f",
                time.time() - t0,
                float(params.L),
                float(params.step_size),
            )

    L = params.L
    step_size = params.step_size
    n_integration_steps = jnp.ceil(L / step_size).astype(int)

    key, sample_key = jax.random.split(key)
    if n_chains > 1:
        positions, divergent = _vmap_chains(
            _start_fn(blackjax.mcmc.adjusted_mclmc.init, log_posterior_flat_2arg),
            _adjusted_mclmc_scan_fn(log_posterior_flat_2arg),
            init_flat=init_flat,
            chain_key=sample_key,
            n_chains=n_chains,
            n_iter=n_samples,
            n_burnin=0,
            block_args=(data_args, params),
            start_data=data_args,
        )
    else:
        sample_keys = jax.random.split(sample_key, n_samples)
        positions, divergent = _run_scan(
            _adjusted_mclmc_scan_fn(log_posterior_flat_2arg), state, sample_keys, data_args, params
        )
    n_divergent = int(jnp.sum(divergent))

    wall_time = time.time() - t0

    samples_phys = _vmap_samples_to_physical(positions, unravel_fn, context.to_physical)
    best_params = _mean_params(samples_phys)

    if verbose:
        logger.info(
            "  Adjusted MCLMC complete in %.1fs. Divergences: %d/%d",
            wall_time,
            n_divergent,
            n_samples * n_chains,
        )

    return Posterior(
        samples=samples_phys,
        params=best_params,
        method="Adjusted MCLMC (BlackJAX)",
        wall_time_s=wall_time,
        diagnostics={
            "n_warmup": n_warmup,
            "n_samples": n_samples,
            "n_chains": n_chains,
            "n_divergent": n_divergent,
            "L": float(params.L),
            "step_size": float(params.step_size),
            "n_integration_steps": int(n_integration_steps),
        },
        loss_history=None,
        _model=context.model,
    )


# ── Elliptical Slice Sampling ─────────────────────────────────────
