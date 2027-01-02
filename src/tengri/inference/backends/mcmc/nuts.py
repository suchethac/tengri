# SPDX-License-Identifier: BSD-3-Clause
"""NUTS (No-U-Turn Sampler) via BlackJAX.

Extracted from mcmc/common.py. Import via ``tengri.inference.backends.mcmc``.
"""

from __future__ import annotations

import logging
import time
import warnings

import jax
import jax.numpy as jnp

from tengri.config.exceptions import NUTSTreeDepthWarning, warn_measured
from tengri.inference._sample_utils import _maybe_map_init, _mean_params, _vmap_samples_to_physical
from tengri.inference.backends.mcmc._shared import (
    DEFAULT_MAX_NUM_DOUBLINGS,
    _get_cached_adaptation,
    _get_flat_logdensity,
    _get_nuts_kernel,
    _resolve_chain_parallel,
    _set_cached_adaptation,
    _stabilize_dense_mass_step,
    _start_fn,
    _vmap_chains,
    adaptation_method_key,
    final_window_divergence_frac,
    refuse_dead_sampling,
    refuse_dead_warmup,
    sampling_diagnostics,
)
from tengri.inference.backends.mcmc.chain_program import (
    NUTS,
    NUTSConfig,
    NUTSSamplerConfig,
    adapt_chain,
    divergence_record,
    nuts_adaptation,
    sample_block,
    sample_block_full,
    sample_chain,
)
from tengri.inference.owned_programs import memo_owned
from tengri.inference.preconditioning import prepare_preconditioning
from tengri.inference.sampler_health import TREE_DEPTH_SATURATION_WARN
from tengri.inference.sampling.chains import PRIOR_SCALE, settle_starts, start_scale
from tengri.utils.compile_log import compile_timer

logger = logging.getLogger(__name__)

#: Post-burnin fraction of iterations at the tree-depth cap above which a
#: deep cap triggers NUTSTreeDepthWarning. 0.25 keeps the warning out of
#: healthy runs (a well-adapted chain touches its cap on a few percent of
#: iterations) while catching the pathological regime: the measured
#: continuity fit saturated 46% of iterations at cap 10.
_SATURATION_WARN_FRAC = 0.25

#: Caps below this stay silent when saturated: at cap <= 6 a truncated tree
#: costs at most 63 gradient evaluations, and a low cap is typically a
#: deliberate wall-time bound (taken knowingly, at a measured ESS cost).
#: At cap >= 7 each saturated iteration burns >= 127 gradients on a
#: trajectory the U-turn criterion never terminated, the signature of
#: heavy-tailed or strongly-correlated geometry worth surfacing.
_SATURATION_WARN_MIN_CAP = 7


def _ebfmi_per_chain(energy, n_chains, n_samples):
    r"""E-BFMI per chain, or ``None`` when the draw axis is not what we assume.

    .. math::
        \mathrm{E\text{-}BFMI} = \frac{\sum_n (E_n - E_{n-1})^2}
                                       {\sum_n (E_n - \bar{E})^2}

    Betancourt's diagnostic for whether the momentum resampling can move the
    chain across the energy distribution. Values below ~0.3 mean it cannot,
    which is the signature of a funnel or a heavy-tailed prior direction -- the
    same geometry that produces divergences the step size cannot fix.

    It MUST be computed per chain. ``_vmap_chains`` hands back a flattened
    draw axis, and ``jnp.diff`` over it silently includes one difference per
    chain boundary, between two states that have nothing to do with each other.

    Measured, because the direction is not the obvious one: for two chains
    sitting at different energy levels, flattening takes E-BFMI from 3.2 to
    0.33. The boundary adds ONE term to the numerator but adds the entire
    between-chain spread to the denominator, once per draw, so the denominator
    wins and the answer is pushed DOWN. A flattened implementation therefore
    manufactures false alarms rather than false reassurance -- it reports the
    funnel signature on chains that are perfectly healthy. When the chains
    happen to sit at similar energies the error is small, which is what makes
    it easy to ship.

    The reshape below recovers the chains, and the size check refuses rather
    than reshaping blindly: a layout change here would not raise.
    """
    energy = jnp.asarray(energy).ravel()
    if n_chains < 1 or n_samples < 1 or energy.size != n_chains * n_samples:
        return None
    per_chain = energy.reshape(n_chains, n_samples)
    if n_samples < 2:
        return None
    delta = jnp.diff(per_chain, axis=1)
    numerator = jnp.sum(delta**2, axis=1)
    centered = per_chain - jnp.mean(per_chain, axis=1, keepdims=True)
    denominator = jnp.sum(centered**2, axis=1)
    safe = denominator > 0
    return jnp.where(safe, numerator / jnp.where(safe, denominator, 1.0), jnp.nan)


def _tree_depth_stats(expansions, max_num_doublings: int) -> dict:
    """Tree-depth diagnostics from per-iteration trajectory-expansion counts.

    Parameters
    ----------
    expansions : array_like, shape (n_draws,)
        ``NUTSInfo.num_trajectory_expansions`` per post-burnin iteration.
    max_num_doublings : int
        The cap those counts ran under.

    Returns
    -------
    dict
        ``tree_depth_mean`` / ``tree_depth_max`` / ``frac_max_depth`` /
        ``max_num_doublings``, all Python scalars so the diagnostics dict
        survives pickling and repr without device arrays.
    """
    expansions = jnp.asarray(expansions)
    return {
        "max_num_doublings": int(max_num_doublings),
        "tree_depth_mean": float(jnp.mean(expansions)),
        "tree_depth_max": int(jnp.max(expansions)),
        "frac_max_depth": float(jnp.mean(expansions >= max_num_doublings)),
    }


def _warn_if_tree_depth_saturated(stats: dict) -> None:
    """Warn when a deep tree-depth cap is saturating (see NUTSTreeDepthWarning).

    Silent below ``_SATURATION_WARN_MIN_CAP``: a low cap that saturates is
    usually a deliberate wall-time bound doing its job, not a pathology.
    """
    cap = stats["max_num_doublings"]
    frac = stats["frac_max_depth"]
    if cap < _SATURATION_WARN_MIN_CAP or frac < _SATURATION_WARN_FRAC:
        return
    warn_measured(
        f"NUTS hit its tree-depth cap on {frac:.0%} of post-burnin iterations "
        f"at max_num_doublings={cap}; each such iteration paid up to "
        f"{2**cap - 1} gradient evaluations on a trajectory the U-turn "
        f"criterion never terminated. On SED posteriors this is the signature "
        f"of heavy-tailed priors or strong parameter correlations (the "
        f"nonparametric-SFH StudentT ratio priors are the measured case). "
        f"Check the model before the sampler: a nonparametric SFH whose bin "
        f"edges run past the age of the universe at the fit redshift leaves "
        f"bins with no likelihood, sampling a heavy-tailed prior that nothing "
        f"constrains. Fixing that on a D=9 continuity fit at z=1.5 cut the "
        f"wall from 174 s to 69 s on its own. After that, trajectory LENGTH is "
        f"the lever: mcmc_hmc with n_leapfrog_steps=150 measured a median "
        f"min-ESS of 118 over six seeds against 119 for this sampler, and "
        f"never fell below 64 where 80 steps returned 31 and 60 steps 23 on "
        f"their worst seed. "
        f"dense_mass_matrix=True is not a safe default here: it measured 12 "
        f"divergences per run on that fit (77 per 400 draws before the bins "
        f"were fixed) against 2 for the diagonal, so check n_divergent before "
        f"trusting its higher speed. Lowering max_num_doublings bounds the "
        f"wall instead, at a real ESS cost (cap 6 measured min-ESS 5 on the "
        f"same fit); quick looks only. "
        f"See posterior.diagnostics['tree_depth_mean'/'frac_max_depth'].",
        NUTSTreeDepthWarning,
        stacklevel=3,
        frac_max_depth=frac,
        max_num_doublings=cap,
    )


def _first_block_saturation_check(step_size: float, n_chains: int, n_samples: int, cap: int):
    """Return the ``on_first_block`` hook: warn once when the first block saturates the cap.

    The first block is the opening iterations of burn-in, so the warning arrives before the
    remaining blocks are dispatched instead of after all of them.
    """

    def _check(block_outputs):
        frac = _tree_depth_stats(block_outputs[2], cap)["frac_max_depth"]
        if frac <= TREE_DEPTH_SATURATION_WARN:
            return
        warn_measured(
            f"NUTS trees reached the depth cap (max_num_doublings={cap}) on {frac:.0%} of the "
            f"first block at adapted step size {step_size:.4g}. Each such iteration costs up to "
            f"{2**cap - 1} gradients, so the requested {n_chains} chains x {n_samples} draws "
            f"cost up to {n_chains * n_samples * 2**cap:,} gradients. The usual cause is a "
            "parameter the data do not constrain. The draws stay valid; the run is only "
            "expensive. Check the model before the sampler.",
            NUTSTreeDepthWarning,
            frac_max_depth=frac,
            max_num_doublings=cap,
        )

    return _check


def _spec_uses_dense_basis(spec) -> bool:
    """True when ``spec.mean_sfh_type`` includes ``'dense_basis'``."""
    mean_sfh_type = getattr(spec, "mean_sfh_type", None)
    if mean_sfh_type is None:
        return False
    types_iter = mean_sfh_type if isinstance(mean_sfh_type, list) else [mean_sfh_type]
    return any("dense_basis" in str(t) for t in types_iter)


def _resolve_dense_mass_matrix(dense_mass_matrix: bool | None, n_dim: int, spec=None) -> bool:
    """Resolve the ``dense_mass_matrix=None`` auto-policy (#319, revised 2026-09-11).

    Dense at ``n_dim <= 12`` unless ``spec``'s SFH is ``dense_basis``, in which
    case diagonal regardless of ``n_dim``. Above ``n_dim = 12`` always diagonal.

    Measured on ``ctl-dpl`` (D=8 photometry, 14 bands, a DPL SFH -- not
    ``dense_basis``): the dense window adaptation peaks at 1.1-1.9 GB RSS and
    costs 3.4x fewer gradients per effective sample than diagonal (dense 34
    g/draw, ESS 83; diagonal 550 g/draw, ESS 113; six-seed sweep). The earlier
    D < 8 cutoff was conservative for exactly this reason: it treated D=8-12
    DPL/parametric fits as if they carried the same risk as the documented
    22.78 GB ``dense_basis`` spike, which is a property of ``dense_basis``'s
    per-sample derived-quantity publishing, not of dimensionality alone. A
    ``dense_basis`` SFH still gets diagonal at any D in this range, unchanged
    from before.

    Pulled out of :func:`run_nuts` so the heuristic is unit-testable
    without spinning up a full NUTS warmup.

    Parameters
    ----------
    dense_mass_matrix : bool or None
        ``None`` (auto), ``True`` (force dense), or ``False`` (force diagonal).
    n_dim : int
        Number of free parameters in the model.
    spec : Parameters or None, optional
        The fit's parameter spec, consulted only for the ``dense_basis``
        exception. ``None`` (no spec available) is treated as "not
        ``dense_basis``", i.e. the plain ``n_dim <= 12`` rule applies.

    Returns
    -------
    bool
        Effective ``dense_mass_matrix`` value to pass to the warmup
        kernel. Explicit ``True`` / ``False`` round-trip unchanged.
    """
    if dense_mass_matrix is not None:
        return dense_mass_matrix
    if n_dim > 12:
        return False
    return not _spec_uses_dense_basis(spec)


#: Largest sampled dimension at which a dense mass matrix is actually allocated.
#:
#: Above this the dense request is refused and the fit falls back to a diagonal
#: metric, because the mass matrix alone is O(D^2) and warmup has been measured
#: at 20+ GB on problems well below this size (#319).
#:
#: **The fallback is not neutral, and that is why it is announced rather than
#: applied quietly.** On the D = 74 field posterior a diagonal metric recovers
#: only a small fraction of the conditioning a full one would, against a raw
#: condition number of 5.4e4; taken on the metric rather than the covariance it
#: leaves the geometry worse than it found it. A caller who asked for dense and
#: silently received diagonal has had the sampler's most important setting
#: changed underneath them.
DENSE_MASS_MAX_DIM: int = 30


def resolve_dense_mass_gate(
    dense_mass_matrix: bool | None,
    n_dim: int,
    *,
    method: str,
    verbose: bool = True,
    spec=None,
) -> bool:
    """Resolve the mass-matrix policy AND the high-D cap, in one place.

    Six sites carried six copies of the same conjunction of policy and cap,
    with four different behaviors: NUTS logged the downgrade at INFO and only
    when ``verbose``; HMC did it silently; dynamic HMC did it silently from a
    signature that defaults to ``dense_mass_matrix=True``; and the catalog path
    applied the auto-policy without the cap at all, under a comment saying it
    used "the same policy the single-galaxy samplers use". A fix or a message
    applied to one of them reached one of them, which is the failure mode this
    codebase has hit repeatedly. This is the single seam. HMC and dynamic HMC
    both call this function rather than a copy of the policy, so the
    ``dense_basis`` exception below applies to all three samplers identically
    once each call site threads its own ``spec`` through.

    Parameters
    ----------
    dense_mass_matrix : bool or None
        The caller's request. ``None`` resolves through the #319 auto-policy
        (:func:`_resolve_dense_mass_matrix`); ``True`` / ``False`` are explicit.
    n_dim : int
        Sampled dimension, i.e. the length of the flat latent vector -- not the
        count of named free parameters, which is smaller whenever a field latent
        vector is present (#1408).
    method : str
        Method name for the message, e.g. ``"mcmc_hmc"``.
    verbose : bool, optional
        Whether to log the routine (auto-policy) downgrade. The warning for an
        *explicit* request that could not be honored is emitted regardless:
        losing a setting the caller chose is not a verbosity question.
    spec : Parameters or None, optional
        Forwarded to :func:`_resolve_dense_mass_matrix` for the
        ``dense_basis`` exception. ``None`` disables that exception (plain
        ``n_dim <= 12`` rule).

    Returns
    -------
    use_dense : bool
        Whether to adapt a dense mass matrix.

    Warns
    -----
    UserWarning
        When dense was requested at ``n_dim > DENSE_MASS_MAX_DIM`` and the fit
        is proceeding on a diagonal metric instead. Carries ``n_dim`` and
        ``max_dim`` as measurements.
    """
    resolved = _resolve_dense_mass_matrix(dense_mass_matrix, n_dim, spec=spec)
    if not resolved or n_dim <= DENSE_MASS_MAX_DIM:
        return resolved
    from tengri.config.exceptions import warn_measured

    warn_measured(
        f"{method}: dense_mass_matrix=True at D={n_dim} exceeds the "
        f"D<={DENSE_MASS_MAX_DIM} cap (the mass matrix alone is O(D^2), and "
        f"warmup has been measured at 20+ GB well below this size, #319). "
        f"Falling back to a DIAGONAL metric. That fallback is not neutral: on "
        f"a D=74 field posterior the diagonal metric was measured recovering "
        f"only a small fraction of the conditioning a full one recovers, "
        f"against a raw condition number of 5.4e4, so a poorly mixing fit here "
        f"is a likely consequence of the metric rather than of the sampler. "
        f"Pass dense_mass_matrix=False to make the diagonal choice explicit "
        f"and silence this.",
        UserWarning,
        stacklevel=3,
        n_dim=n_dim,
        max_dim=DENSE_MASS_MAX_DIM,
    )
    if verbose:
        logger.info(
            "  %s: dense mass matrix refused at D=%d (> %d); using a diagonal metric.",
            method,
            n_dim,
            DENSE_MASS_MAX_DIM,
        )
    return False


def mass_matrix_label(use_dense: bool) -> str:
    """Name the metric a NUTS run adapted: ``"dense"`` or ``"diag"`` (#2484)."""
    return "dense" if use_dense else "diag"


def _maybe_warn_high_memory_nuts(n_dim: int, dense_mass_matrix: bool, spec) -> None:
    """Warn before NUTS warmup OOMs at D >= 8 with dense mass matrix (#319).

    The trace graph for full mass-matrix adaptation grows quadratically
    in D and is amplified by SFH variants that publish many per-sample
    derived quantities (``mean_sfh_type="dense_basis"`` is the
    documented worst case, peak 22.78 GB on a D=8 photometry fit).
    Small D <= 7 fits peak at 3-6 GB and are fine.

    Pulled out of :func:`run_nuts` so the heuristic is unit-testable
    without spinning up a full NUTS warmup.

    **Not gated on ``dense_basis`` itself** -- deliberately unlike
    :func:`_resolve_dense_mass_matrix`'s auto-policy. Since the D<=12
    auto-policy now defaults to dense for non-``dense_basis`` specs too
    (measured 1.1-1.9 GB there, not 20+ GB), this fires on every such
    default D=8-12 fit, not only on an explicit override; the message's
    "can peak at" framing is calibrated to the ``dense_basis`` case named in
    ``heavy_sfh_hint`` below and stays a plausible-worst-case caution rather
    than a per-call measurement for the common case.
    """
    if not (dense_mass_matrix and n_dim >= 8):
        return
    if getattr(spec, "stochastic", False):
        # Stochastic-SFH fits get a separate, more aggressive warning
        # higher up in run_nuts already.
        return
    heavy_sfh_hint = ""
    if _spec_uses_dense_basis(spec):
        heavy_sfh_hint = (
            " (your mean_sfh_type includes 'dense_basis', which "
            "amplifies this, peak was 22.78 GB on a D=8 fit in "
            "the original report)"
        )
    warnings.warn(
        # The `mcmc_hmc` recommendation is sound only because HMC now shares
        # this same auto-policy. While HMC defaulted to `dense_mass_matrix=True`
        # gated on `n_dim <= 30`, it used a DENSE matrix across the whole D =
        # 8-30 band, so this advice sent an OOM-ing user to the more expensive
        # sampler, measured at 13.47 GB and SIGKILLed at D = 9 (#1413, #1454).
        # With both on diagonal above D = 8, HMC's fixed-length trajectory is
        # genuinely lighter than NUTS's adaptive doubling.
        f"NUTS warmup with dense_mass_matrix=True at D={n_dim} can "
        f"peak at 20+ GB of RAM{heavy_sfh_hint}. If you're on a "
        "32 GB machine and the fit is OOM-ing, pass "
        "`dense_mass_matrix=False` (diagonal mass matrix; small "
        "convergence cost) or switch to `method='mcmc_hmc'` "
        "(fixed-length trajectory; lighter warmup). See issue #319.",
        stacklevel=3,
    )


def _nuts_scan_arrays(draws):
    """Return the five per-draw arrays of a NUTS ``Draw`` in diagnostics order."""
    return (
        draws.position,
        draws.divergent,
        draws.extras["expansions"],
        draws.extras["n_leapfrog"],
        draws.extras["energy"],
    )


@memo_owned()
def _nuts_block_fn(log_posterior_2arg, cfg):
    """Per-chain NUTS block ``(state, keys, n_valid, data_args, params)`` for multi-chain runs.

    Memoized on the log-density object (cached per model by ``_get_flat_logdensity``) and
    the sampler config, so the mapped program built from it is reused across fits.
    """

    def _block(state, block_keys, n_valid, data_args, params):
        state, draws = sample_block(
            NUTS, state, block_keys, n_valid, log_posterior_2arg, data_args, params, cfg
        )
        return state, _nuts_scan_arrays(draws)

    return _block


@memo_owned()
def _nuts_full_block_fn(log_posterior_2arg, cfg):
    """Per-chain NUTS full-width block ``(state, keys, data_args, params)``, unmasked.

    Memoized like :func:`_nuts_block_fn`; used for every full block of a multi-chain run.
    """

    def _block(state, block_keys, data_args, params):
        state, draws = sample_block_full(
            NUTS, state, block_keys, log_posterior_2arg, data_args, params, cfg
        )
        return state, _nuts_scan_arrays(draws)

    return _block


def run_nuts(
    context,
    *,
    key,
    init_from=None,
    n_warmup=300,
    n_burnin=100,
    n_samples=1000,
    n_chains=1,
    target_accept_rate=0.85,
    max_num_doublings=DEFAULT_MAX_NUM_DOUBLINGS,
    warmup_max_num_doublings: int | None = None,
    dense_mass_matrix: bool | None = None,
    chain_parallel: str = "auto",
    pathfinder_warmstart=False,
    precondition: bool | float | None = None,
    warmup_seed: str | None = None,
    verbose=True,
):
    """NUTS sampling via BlackJAX.

    Default strategy designed for SED fitting posteriors with strong
    degeneracies (age-dust-metallicity, SFR-mass), bounded parameters,
    and D=6-20 free parameters.

    The sampling proceeds in four phases:

    1. **MAP initialization** (automatic if ``init_from`` is None):
       1000-step MAP optimization (``_MAP_INIT_STEPS``) to find the posterior
       mode, reusing a cached MAP when there is one. Starts warmup near the
       mode instead of the prior, reducing warmup time by ~5x and improving
       mass matrix quality.
    2. **Warmup** (``n_warmup`` steps): BlackJAX window adaptation tunes
       step size and mass matrix. A dense mass matrix captures parameter
       correlations such as the age-dust-metallicity degeneracy; it is the
       default for up to 12 free parameters, except with a ``dense_basis``
       star formation history. Otherwise the default is diagonal.
    3. **Burn-in** (``n_burnin`` steps): post-warmup samples discarded.
       Lets the chain diffuse away from the MAP point estimate
       to the typical set of the posterior.
    4. **Sampling** (``n_samples`` steps): posterior samples collected.

    Convergence criterion: N > 5τ for all parameters (Sokal/Behroozi).
    Check with ``result.check_convergence()``.

    The defaults below apply to a direct call of ``run_nuts``.
    ``Fitter.run("mcmc_nuts")`` uses the packaged ``defaults.toml`` instead:
    4 chains, 1000 warmup steps, 100 burn-in steps, 2000 samples, target acceptance 0.9.

    Parameters
    ----------
    init_from : str, Posterior, or None
        Initialization strategy. None (default) runs a quick MAP
        for warm-starting the chain. Pass a Posterior to start from
        a previous result.
    n_warmup : int
        Warmup/adaptation steps (tunes step size and mass matrix).
        300 is sufficient for D≤15 with MAP init. Increase for
        high-D or difficult geometries.
    n_burnin : int
        Post-warmup burn-in steps (discarded). Lets the chain forget
        the MAP initialization and reach the typical set. Set to 0
        if init_from is already a Posterior from a converged chain.
    n_samples : int
        Posterior samples per chain to collect. 1000 gives convergence
        for most SED fitting scenarios at D≤10. Increase if
        ``check_convergence()`` reports unconverged parameters.
    n_chains : int, default 1
        Number of independent NUTS chains to run in parallel via
        ``jax.vmap`` or ``jax.shard_map`` over chain seeds (see ``chain_parallel``).
        Honored on every call. Final posterior has ``n_chains * n_samples``
        total samples. Initial chain positions start overdispersed: spread by
        2 adapted posterior widths and capped by the prior scale, so the
        chains explore independent neighborhoods.
    target_accept_rate : float
        Target acceptance rate for step size adaptation. 0.85 is
        slightly more conservative than the Stan default (0.8),
        reducing divergences in the SED degeneracy banana. Range
        0.7-0.95; higher = smaller steps = fewer divergences but
        slower mixing.
    warmup_max_num_doublings : int or None, default None
        Tree-depth cap for the **window adaptation only**, leaving the sampling
        phase on ``max_num_doublings``. ``None`` keeps the two equal, which is
        what every caller gets unless they ask otherwise.

        **Measured and NOT recommended.** The idea is sound and the mechanism is
        real: a capped adaptation cannot complete the deep trajectories a small
        step size implies, so dual averaging settles on a larger step size and
        the sampling phase then runs shallower trees. Measured on ``ctl-dpl``
        (D=8, 600 warmup + 600 draws, sampling cap 10) that produced **6.16x
        fewer gradient evaluations per draw at seed 7** — and **0.69x, i.e. 45 %
        MORE, at seed 8**. The effect does not merely shrink on a second seed,
        it reverses sign, so on the one fixture it has been tried on it is not a
        reliable win (``bench/reports/2026-08-31_fast_nuts.md`` Finding 9).

        Combining it with ``precondition`` is worse still: both knobs enlarge the
        adapted step size and composing them enlarges it too far — max split-R-hat
        1.0228, min ESS 50.4, the only measured configuration that fails the
        R-hat clause outright.

        What DID replicate on that fixture is ``precondition=0.5`` at full
        warmup: 8.16x and 2.34x fewer gradients per draw on the two seeds, and a
        per-seed cost stable to 5 % where the unpreconditioned control swings
        3.65x. Reach for that first.

        Kept because it is a correct implementation of a real degree of freedom
        and because a knob measured and found wanting is more useful documented
        than deleted. Any use of it must carry its R-hat and min-ESS columns:
        ``bench/reports/2026-04-22_pathfinder_vs_window_nuts.md`` records an 18x
        regression from an under-adapted step size, which is the failure this
        knob courts by construction.
    max_num_doublings : int, default DEFAULT_MAX_NUM_DOUBLINGS (10)
        Maximum tree depth for NUTS trajectory (up to 2^max_num_doublings - 1
        leapfrog steps per sample). Default 10 follows the BlackJAX/Stan
        convention, and survived a deliberate attempt to lower it
        (2026-08-18): on a 19-band continuity fit (D=9, 500+500 draws) cap 6
        cut the wall 118 s → 11 s but collapsed min-ESS 93 → 5, strictly
        worse per effective sample. When a fit saturates this cap (the same
        measurement saw 46% of iterations at depth 10), the geometry, not
        the cap, is the problem, and on a nonparametric SFH part of that
        geometry is self-inflicted: bin edges running past the age of the
        universe leave bins with no likelihood sampling a heavy-tailed prior
        (#1975). Matching the edges to the redshift took the same fit from
        174 s to 69 s. ``mcmc_hmc`` with ``n_leapfrog_steps=150`` then
        measured a median min-ESS of 118 per 400 draws over six seeds
        against 119 here, and never fell below 64.
        ``dense_mass_matrix=True`` is quicker still but measured 12
        divergences per run against 2 for the diagonal, so check
        ``n_divergent`` before trusting it. Lower the cap only to bound
        worst-case wall for a quick look, knowingly paying ESS. Saturation of a cap >= 7 on > 25%
        of iterations warns via
        :class:`~tengri.config.exceptions.NUTSTreeDepthWarning`, and every
        fit reports ``tree_depth_mean`` / ``tree_depth_max`` /
        ``frac_max_depth`` in ``posterior.diagnostics``. The earlier finding
        that 10→8 gave no benefit on nb06's well-conditioned posterior
        (``bench/reports/2026-05-06_compile_vs_sampling_breakdown.md``) is
        the quiet side of the same fact: a chain that never builds deep
        trees does not feel the cap. Compile cost scales with this knob but
        is typically <3s at warm cache (see docs/performance/compilation.md).
    dense_mass_matrix : bool or None, optional
        Use a dense (full) mass matrix instead of diagonal. Captures
        parameter correlations (e.g. age-dust-metallicity) and
        dramatically reduces divergences.

        Default ``None`` auto-picks based on dimensionality and SFH type
        (:func:`_resolve_dense_mass_matrix`):

        - **D <= 12, non-``dense_basis`` SFH**: dense. Measured on
          ``ctl-dpl`` (D=8 photometry, 14 bands, DPL SFH): the dense window
          adaptation uses 1.1-1.9 GB RSS and costs 3.4x fewer gradients per
          effective sample than diagonal (dense 34 g/draw, ESS 83; diagonal
          550 g/draw, ESS 113; six-seed sweep).
        - **D > 12, any SFH**: diagonal.
        - **Any D, ``mean_sfh_type="dense_basis"``**: diagonal, regardless
          of D. ``dense_basis``'s per-sample derived-quantity publishing is
          the actual driver of the historical 20+ GB warmup spike at D=8
          (issue #319, 22.78 GB peak), not dimensionality on its own, so
          this is the one case the D<=12 rule above does not cover.

        Pass ``True`` or ``False`` explicitly to override. Explicit
        ``True`` at D >= 8 emits a memory warning but is honored.
    chain_parallel : {"auto", "vmap", "pmap", "sequential"}, default "auto"
        How ``n_chains > 1`` chains are dispatched (single-chain fits ignore
        this). ``"vmap"`` SIMD-batches the chains into one device's kernel
        (this sampler's original behavior). ``"pmap"`` runs one chain per
        JAX device via ``jax.shard_map``, and raises ``ValueError`` if fewer than
        ``n_chains`` devices are visible -- ``tengri`` requests
        ``min(4, cores)`` CPU devices at import unless ``TENGRI_HOST_DEVICES``
        says otherwise. ``"sequential"`` runs the chains one at a time with
        ``jax.lax.map`` over one compiled single-chain program, keeping peak
        memory at one chain's worth. ``"auto"`` (default) picks ``"pmap"`` when
        at least ``n_chains`` devices are visible, else ``"sequential"`` on a
        CPU default backend and ``"vmap"`` on an accelerator.

        Measured 2026-12-19 (NUTS default budget, 4 chains, warm, per
        chain-gradient): quickstart pmap 0.084 ms, sequential 0.31, vmap 0.50;
        uv_to_mir pmap 3.02, sequential 2.91, vmap 4.2. Vmap is the slowest on
        CPU because each vmapped step waits for the deepest tree in the batch.
        All three layouts draw the same per-chain samples, up to float
        reduction order. Per-chain adaptation was measured worse (inflated
        R-hat from per-chain metrics) and is not offered here -- only the
        sampling phase is parallelized this way.
        The resolved choice is recorded in ``posterior.diagnostics["chain_parallel"]``.
    pathfinder_warmstart : bool, default False
        Use ``blackjax.pathfinder_adaptation`` (L-BFGS mode-finding +
        Hessian-derived inverse mass matrix + short step-size refinement)
        instead of the default window adaptation. Expected to be 3-10x
        faster warmup on *high-dimensional* problems (D>~30). When
        enabled, ``dense_mass_matrix`` is ignored, Pathfinder always
        returns a full inverse-covariance matrix.

        **At low D (<~20), window adaptation is faster and produces
        better posterior geometry.** See
        ``bench/reports/2026-04-22_pathfinder_vs_window_nuts.md``.
        If you enable this, keep ``n_warmup >= 300``, reducing it
        blindly gives a poorly-conditioned mass matrix that silently
        saturates NUTS tree depth and slows sampling 10-20x.

        References:

        - Zhang et al. 2022, "Pathfinder: Parallel quasi-Newton variational
          inference", JMLR 23, 306, arXiv:2108.03782.

    warmup_seed : str or None, default None
        **Opt-in.** ``None`` (default) starts window adaptation at step size 1 with
        the identity mass matrix, as before. ``"hessian"`` starts it at step size 0.5
        with the inverse of the negative Hessian of the log density at the chain's
        start (eigenvalues floored at 1), dense or diagonal to match ``dense_mass_matrix``.
        Measured on a 7-D photometry posterior, the warmup gradient count falls from
        19,337 to 3,213 at 150 warmup steps and from 22,118 to 6,179 at 300, with a
        comparable adapted step size and mixing. No default changed.

    precondition : bool, float or None, default None
        Sample in metric-whitened coordinates. **Opt-in** (#1397): ``None``
        (default) and ``False`` are off, a NaN MAP init makes the metric
        non-finite and turned working fits into hard errors, so the feature must
        be asked for. ``True`` enables it at
        :data:`~tengri.inference.preconditioning.DEFAULT_WHITENING_STRENGTH`, and
        a float in ``[0, 1]`` sets the whitening strength directly (``1.0`` is
        full whitening, ``0.0`` is off).

        Every tengri parameter is standardized, so the prior contributes exactly
        ``I`` to the metric and everything left is the likelihood's, which on the
        correlated-field posterior spans ``cond(grad^2 H) ~ 1e5``, far beyond what
        any single mass matrix estimated from warmup draws can cover. This builds
        the metric analytically at the initial point instead and samples
        ``H(A zeta)`` with ``A A^T = G^-alpha``, mapping draws back with
        ``xi = A zeta``.

        The map is **linear**, so its Jacobian is constant and the posterior is
        unchanged, only the geometry the integrator sees. Pass ``init_from`` a
        MAP result so the metric is built where the chain will actually be.

        **The strength is not cosmetic.** For a true precision ``H`` and a metric
        ``G = H^gamma``, whitening leaves ``cond = cond(H) ** |1 - alpha*gamma|``,
        so full whitening (``alpha=1``) is worse than doing nothing as soon as
        ``gamma > 2`` and amplifies without bound past that. Measured on
        single-galaxy photometry fits, full whitening ranged from 0.10x to 5.76x
        ESS/s across seeds *of the same model* (#1442). The default strength halves
        the exponent and doubles the tolerated misspecification.

        Costs one dense ``(D, D)`` Hessian up front (``O(D)`` backward passes),
        so it is worthwhile at moderate ``D`` and on stiff posteriors, not on
        easy low-dimensional ones.

        This is the metric NIFTy hands to MGVI/geoVI (``I + J^T N^-1 J``); the
        difference is that NIFTy recomputes it every iteration while a
        Hamiltonian sampler needs one fixed metric for the whole chain.

    verbose : bool
        Print progress.
    """
    try:
        import blackjax
    except ImportError:
        raise ImportError("blackjax required for NUTS: pip install blackjax") from None

    from tengri.inference.context import InferenceContext
    from tengri.inference.posterior import Posterior

    # ``_shared.py`` helpers still take a Fitter; reach through the
    # context until they migrate. Normalize first so callers can pass
    # either a Fitter or an InferenceContext (matches HMC/raytrace).
    context = InferenceContext.from_target(context)
    fitter = context.fitter

    # Warn about high dimensionality
    if context.spec.stochastic:
        n_total = context.spec.n_free + context.spec.n_grid
        warnings.warn(
            f"Stochastic SFH with NUTS: sampling {n_total} dimensions "
            f"({context.spec.n_grid} psd_xi + {context.spec.n_free} physical). "
            f"This is computationally expensive. "
            f"Recommended: method='vi' (10-100x faster).",
            stacklevel=3,
        )

    init_params, key = _maybe_map_init(fitter, key, init_from, verbose)

    log_posterior_flat_2arg, unravel_fn, init_flat, data_args = _get_flat_logdensity(
        fitter,
        init_params,
    )

    n_dim = len(init_flat)

    # Metric preconditioning (#1301). Every parameter is standardized, so the prior
    # contributes exactly I to the metric and the rest is the likelihood's, which on
    # every configuration measured spans cond 8.5e4 to 3.1e8, far beyond what a mass
    # matrix estimated from warmup draws can cover. Sample the whitened coordinates
    # instead and map the draws back; the map is linear, so the posterior is unchanged.
    problem = prepare_preconditioning(
        log_posterior_flat_2arg, init_flat, data_args, precondition=precondition
    )
    log_posterior_flat_2arg, init_flat = problem.logdensity, problem.init_flat
    if problem.enabled and verbose:
        # Report the geometry, not the fact that a function was called. Whether the
        # metric was excellent or useless is the whole difference between a 5.76x
        # speedup and a 0.10x slowdown, and it used to be invisible from the log.
        logger.info(
            "NUTS preconditioning: strength=%.2f, cond %.2e -> %.2e at the initial point",
            problem.strength,
            problem.metric_condition,
            problem.whitened_condition,
        )

    # Resolve auto-policy (default since #319, dense_basis-aware since
    # 2026-09-11). Explicit True/False from the caller is honored as-is.
    user_passed_explicit = dense_mass_matrix is not None
    dense_mass_matrix = _resolve_dense_mass_matrix(dense_mass_matrix, n_dim, spec=context.spec)
    if verbose and not user_passed_explicit:
        policy = "dense (D<=12, non-dense_basis)" if dense_mass_matrix else "diagonal"
        logger.info("NUTS auto-mass-matrix: %s", policy)

    if verbose:
        _maybe_warn_high_memory_nuts(n_dim, dense_mass_matrix, context.spec)
        # Auto-adjust warnings based on dimensionality
        if n_dim > 20 and not context.spec.stochastic:
            warnings.warn(
                f"NUTS with {n_dim} dimensions may be slow. "
                f"Consider method='vi' or method='mcmc_raytrace' for D>{20}.",
                stacklevel=3,
            )
        burnin_msg = f", {n_burnin} burn-in" if n_burnin > 0 else ""
        logger.info(
            "NUTS: %d parameters, %d warmup%s, %d samples, target_accept=%.2f",
            n_dim,
            n_warmup,
            burnin_msg,
            n_samples,
            target_accept_rate,
        )

    t0 = time.time()

    # Auto-select mass matrix type based on dimensionality.
    # Dense: O(D²) per step, captures correlations. Good for D≤30.
    # Diagonal: O(D) per step, sufficient when init_from=Posterior
    #   (VI already decorrelated) or D>30.
    # (``n_dim`` already computed above for the #319 auto-policy.)
    # One seam for the policy AND the cap, shared with HMC and dynamic HMC.
    # ``dense_mass_matrix`` has already been through the #319 auto-policy above,
    # so what reaches here is an effective request; passing it back through the
    # resolver is idempotent and keeps the cap and its message in one place.
    use_dense = resolve_dense_mass_gate(
        dense_mass_matrix, n_dim, method="mcmc_nuts", verbose=verbose, spec=context.spec
    )

    # ``precondition`` changes the sampled geometry, so a cached step size and mass
    # matrix from the un-preconditioned run must not be reused.
    # n_warmup and target_accept_rate belong in the key: they *produce* the
    # adaptation, so leaving them out makes both knobs silently inert on a model
    # that already holds an entry. Grouped into one element and kept on a single
    # line because two tests read this statement as text -- the namespace guard
    # in test_preconditioning.py matches per line, and #1454 matches up to the
    # first ``)``.
    # ``max_num_doublings`` is in the key because it now reaches the *warmup*
    # kernel too (Phase 3): a step size dual-averaged under a cap of 2 is not the
    # one a cap of 10 would have found, so reusing a cached adaptation across
    # caps would silently sample at the wrong step size. Leaving a knob out of
    # this tuple is what makes it inert rather than wrong -- see
    # ``_adaptation_cache_key``.
    # Warmup may run under a SHALLOWER cap than sampling. The two halves are not
    # symmetric: during warmup the step size has not converged, so trees are at
    # their deepest and most heterogeneous exactly where they are least
    # informative -- one vmapped 100-step adaptation over 64 lanes at D = 3 cost
    # 1272 s, ~12.7 s per step, for a three-parameter model
    # (bench/reports/2026-08-31_fast_nuts.md Finding 7). Capping the adaptation
    # harder than the sampling is therefore a knob that did not exist: #2101 made
    # ``max_num_doublings`` reach warmup at all, and it reaches it with the
    # sampling value. ``None`` keeps them equal, so this is a no-op unless asked
    # for.
    #
    # It is not free, and the failure mode has a name: an adaptation that cannot
    # complete a trajectory returns a step size tuned for a truncated one.
    # ``bench/reports/2026-04-22_pathfinder_vs_window_nuts.md`` records an 18x
    # regression from an under-adapted step size, so any use of this must carry
    # its R-hat and ESS columns.
    warmup_max_doublings = int(
        max_num_doublings if warmup_max_num_doublings is None else warmup_max_num_doublings
    )
    # Every knob adaptation_method_key binds is a REAL parameter of run_nuts's
    # own signature (n_warmup, n_burnin, n_samples, n_chains, target_accept_rate,
    # max_num_doublings, warmup_max_num_doublings, dense_mass_matrix,
    # pathfinder_warmstart, precondition, verbose); _ADAPT_IRRELEVANT drops the
    # ones that do not change what warmup tunes. ``use_dense`` and
    # ``problem.cache_key`` are resolved values, not raw call kwargs
    # (dense_mass_matrix=None resolves differently depending on n_dim; the
    # preconditioning problem folds in the metric estimate), so both stay as
    # explicit extra entries alongside the policy-driven tuple.
    tuning = adaptation_method_key(
        "nuts",
        run_nuts,
        dict(
            n_warmup=n_warmup,
            n_burnin=n_burnin,
            n_samples=n_samples,
            n_chains=n_chains,
            target_accept_rate=target_accept_rate,
            max_num_doublings=max_num_doublings,
            warmup_max_num_doublings=warmup_max_num_doublings,
            dense_mass_matrix=dense_mass_matrix,
            pathfinder_warmstart=pathfinder_warmstart,
            precondition=precondition,
            warmup_seed=warmup_seed,
            verbose=verbose,
        ),
    )
    adapt_key = ("nuts", not use_dense, problem.cache_key, tuning)
    cached = _get_cached_adaptation(fitter, adapt_key)

    # Advance the key identically on both branches. Whether a cached adaptation
    # happens to be present is invisible to the caller, so it must not steer the
    # RNG stream: the warmup split below used to live only in the ``else``, which
    # left the cached path one split behind and gave two identical ``fit`` calls
    # with the same ``key`` different chains. ``warmup_key`` is simply unused
    # when the adaptation is reused.
    key, warmup_key = jax.random.split(key)

    def ld_1arg(pos):
        return log_posterior_flat_2arg(pos, data_args)

    # ── Warmup: adapt (step_size, inverse_mass_matrix) once, then cache. ──
    # Split from sampling so a fresh call and a cached one end in the SAME
    # sampling scan. While the two were fused, a first fit ran warmup+sampling
    # inside `run_chain` and every later fit on the same model ran a
    # sampling-only scan against the cached parameters, structurally different
    # computations, so one pinned `key` returned two different posteriors. HMC
    # had already been split this way and was reproducible; NUTS had not.
    dense_mass_backoffs = 0
    n_grad_adapt = 0
    if cached is not None:
        parameters = cached
        # A reused adaptation was tuned in an earlier call, so this fit measured no
        # warmup divergences of its own. The diagnostics key is then ABSENT rather
        # than None: Posterior.save() has no HDF5 representation for None and would
        # warn about a skipped entry on every warm fit (#2088). Presence of the key
        # means "measured in this call".
        warmup_record: dict = {}
        if verbose:
            logger.info(
                "  Reusing cached warmup (%.1fs). Step size: %.4f",
                time.time() - t0,
                float(parameters["step_size"]),
            )
    else:
        if pathfinder_warmstart and warmup_seed is not None:
            raise ValueError("warmup_seed applies to window adaptation, not pathfinder_warmstart")
        warmup_cfg = NUTSConfig(
            max_doublings=warmup_max_doublings,
            use_dense=use_dense,
            target_accept_rate=target_accept_rate,
            warmup_seed=warmup_seed,
        )
        with compile_timer("nuts_warmup", fitter.compile_signature(), method="mcmc_nuts"):
            (step_size, inv_mass_matrix), warmup_divergent, warmup_n_grad = adapt_chain(
                NUTS,
                nuts_adaptation(bool(pathfinder_warmstart)),
                init_flat,
                warmup_key,
                log_posterior_flat_2arg,
                data_args,
                n_warmup,
                warmup_cfg,
            )
            jax.block_until_ready(step_size)
        n_grad_adapt = int(warmup_n_grad)

        # Post-adaptation step size stability probe for dense mass matrix (#1999)

        if use_dense:
            import blackjax

            initial_state = blackjax.nuts.init(
                init_flat, lambda p: log_posterior_flat_2arg(p, data_args)
            )
            kernel = _get_nuts_kernel()
            step_size, backoff_count = _stabilize_dense_mass_step(
                kernel,
                initial_state,
                log_posterior_flat_2arg,
                data_args,
                float(step_size),
                inv_mass_matrix,
                warmup_max_doublings,
                sampler_name="NUTS",
            )
            step_size = jnp.asarray(step_size)
            dense_mass_backoffs = int(backoff_count)
            if verbose and backoff_count > 0:
                logger.info(
                    f"  Dense-mass probe: step size backoff applied ({backoff_count} halving(s))"
                )

        # Refuse before caching and before the sampling scan compiles (#2088).
        warmup_divergence_frac = final_window_divergence_frac(warmup_divergent, n_warmup)
        refuse_dead_warmup(
            warmup_divergence_frac,
            sampler="NUTS",
            step_size=float(step_size),
            n_warmup=n_warmup,
            n_samples=n_samples,
        )
        warmup_record = (
            {}
            if warmup_divergence_frac is None
            else {"warmup_divergence_frac": warmup_divergence_frac}
        )
        parameters = {"step_size": step_size, "inverse_mass_matrix": inv_mass_matrix}
        _set_cached_adaptation(fitter, adapt_key, parameters)
        if verbose:
            if warmup_divergence_frac is None:
                logger.info(
                    "  Warmup complete (%.1fs). Step size: %.4f",
                    time.time() - t0,
                    float(step_size),
                )
            else:
                logger.info(
                    "  Warmup complete (%.1fs). Step size: %.4f. "
                    "Divergent in the final warmup window: %.0f%%",
                    time.time() - t0,
                    float(step_size),
                    100.0 * warmup_divergence_frac,
                )

    # ── Sampling: one path, whether the adaptation was just tuned or reused. ──
    key, chain_key = jax.random.split(key)
    sample_cfg = NUTSSamplerConfig(max_doublings=max_num_doublings)
    sample_params = (parameters["step_size"], parameters["inverse_mass_matrix"])
    if n_chains > 1:
        # Resolved once here (rather than left to _vmap_chains) so an
        # unsatisfiable explicit "pmap" raises before the chain scan compiles,
        # and so the choice actually taken is available for the diagnostics
        # dict below.
        chain_parallel_effective = _resolve_chain_parallel(chain_parallel, n_chains)

        # The shared multi-chain start policy (#3616): OVERDISPERSION adapted
        # posterior widths plus the prior-scale cap, not the 1e-3 decorrelation
        # default, so a second mode inside the prior is not invisible to the
        # cross-chain R-hat.
        chain_jitter = start_scale(parameters["inverse_mass_matrix"], PRIOR_SCALE)

        def _settle(starts, probe_key):
            return settle_starts(
                log_posterior_flat_2arg, data_args, init_flat, starts, probe_key, *sample_params
            )

        with compile_timer("nuts_chain_scan_vmap", fitter.compile_signature(), method="mcmc_nuts"):
            (positions, divergent, expansions, n_leapfrog, energy), burnin_outputs = _vmap_chains(
                _start_fn(blackjax.mcmc.nuts.init, log_posterior_flat_2arg),
                None,
                init_flat=init_flat,
                chain_key=chain_key,
                n_chains=n_chains,
                n_iter=n_burnin + n_samples,
                n_burnin=n_burnin,
                jitter_scale=chain_jitter,
                chain_parallel=chain_parallel_effective,
                chain_block_fn=_nuts_block_fn(log_posterior_flat_2arg, sample_cfg),
                chain_full_block_fn=_nuts_full_block_fn(log_posterior_flat_2arg, sample_cfg),
                block_args=(data_args, sample_params),
                on_first_block=_first_block_saturation_check(
                    float(parameters["step_size"]), n_chains, n_samples, max_num_doublings
                ),
                settle_fn=_settle,
                start_data=data_args,
            )
            jax.block_until_ready(positions)
        # Burn-in gradients are paid in wall time, so count them before the trim drops them.
        burnin_record = {"n_grad_burnin": int(jnp.sum(burnin_outputs[3]))}
        _multichain_burnin_done = True
    else:
        chain_parallel_effective = "n/a (n_chains=1)"
        state = blackjax.mcmc.nuts.init(init_flat, ld_1arg)
        chain_keys = jax.random.split(chain_key, n_burnin + n_samples)
        with compile_timer("nuts_chain_scan", fitter.compile_signature(), method="mcmc_nuts"):
            positions, divergent, expansions, n_leapfrog, energy = _nuts_scan_arrays(
                sample_chain(
                    NUTS,
                    state,
                    chain_keys,
                    log_posterior_flat_2arg,
                    data_args,
                    sample_params,
                    sample_cfg,
                )
            )
            jax.block_until_ready(positions)
        # Burn-in gradients are paid in wall time, so count them before the slice drops them.
        burnin_record = {"n_grad_burnin": int(jnp.sum(n_leapfrog[:n_burnin]))}
        _multichain_burnin_done = False

    # Burnin discard happens Python-side (not inside JIT) so changing
    # n_burnin doesn't trigger a recompile when n_burnin + n_samples is
    # held constant. The multichain branch already discarded per-chain
    # before flattening; skip the global slice there.
    if n_burnin > 0 and not _multichain_burnin_done:
        positions = positions[n_burnin:]
        divergent = divergent[n_burnin:]
        expansions = expansions[n_burnin:]
        n_leapfrog = n_leapfrog[n_burnin:]
        energy = energy[n_burnin:]
    divergence = divergence_record(divergent)
    n_divergent = int(divergence["n_divergent"])
    n_grad_sample = int(jnp.sum(n_leapfrog))
    depth_stats = _tree_depth_stats(expansions, max_num_doublings)
    _warn_if_tree_depth_saturated(depth_stats)

    # Post-hoc dead-fit detection: any chain's draws mostly divergent (#2093).
    # Complements the pre-hoc warmup check for fits that collapse after warmup.
    # On failure, evict the cached adaptation so the next fit re-tunes.
    refuse_dead_sampling(
        divergent,
        sampler="NUTS",
        n_samples=n_samples,
        n_chains=n_chains,
        step_size=float(parameters["step_size"]),
        fitter=fitter,
        method_key=adapt_key,
    )

    wall_time = time.time() - t0

    # Back out of the whitened coordinates before anything interprets the draws as
    # parameters. ``positions`` is (n_draw, D), so ``zeta @ A^T`` applies ``xi = A zeta``
    # row-wise.
    positions = problem.restore(positions)

    samples_phys = _vmap_samples_to_physical(positions, unravel_fn, context.to_physical)
    best_params = _mean_params(samples_phys)

    # Compute sampling diagnostics (divergence fraction and unique draw count).
    diag = sampling_diagnostics(positions, divergent)

    n_total = n_samples * n_chains
    if verbose:
        logger.info(
            "  NUTS complete in %.1fs. Divergences: %d/%d (%.1f%%). "
            "Tree depth: mean %.1f, at cap on %.0f%% of iterations (max_num_doublings=%d)",
            wall_time,
            n_divergent,
            n_total,
            100.0 * n_divergent / max(n_total, 1),
            depth_stats["tree_depth_mean"],
            100.0 * depth_stats["frac_max_depth"],
            max_num_doublings,
        )

    _ebfmi = _ebfmi_per_chain(energy, n_chains, n_samples)
    _ebfmi_record = (
        {}
        if _ebfmi is None
        else {
            "ebfmi_per_chain": [float(v) for v in _ebfmi],
            "ebfmi_min": float(jnp.nanmin(_ebfmi)),
        }
    )

    return Posterior(
        samples=samples_phys,
        params=best_params,
        method="NUTS (BlackJAX)",
        wall_time_s=wall_time,
        diagnostics={
            "n_warmup": n_warmup,
            "n_burnin": n_burnin,
            "n_samples": n_samples,
            "n_chains": n_chains,
            "chain_parallel": chain_parallel_effective,
            "n_divergent": n_divergent,
            # The per-draw flag behind that count, aligned with ``samples``
            # (both are the burn-in-sliced, chain-flattened draw axis), so a
            # caller can ask WHERE the divergences are rather than only how
            # many. A count cannot distinguish 22 divergences spread over the
            # posterior from 22 in one corner of it, and those have different
            # causes and different fixes. Published as a plain bool array
            # rather than a JAX one because every consumer so far serializes
            # it. Additive: nothing reads this key yet, and the aggregate
            # ``n_divergent`` above is unchanged.
            "divergent_mask": jnp.asarray(divergence["divergent_mask"]).astype(bool),
            # The energy trace, on the same flattened draw axis as ``samples``
            # and ``divergent_mask`` so the three can be joined row-wise.
            "energy": jnp.asarray(energy),
            **_ebfmi_record,
            # The metric the adaptation actually used, after the #319 policy and
            # the D cap. ``dense_mass_matrix`` is what was requested; this is
            # what ran (#2484), so a diagonal fallback is visible in the record.
            "mass_matrix": mass_matrix_label(use_dense),
            "dense_mass_step_backoffs": dense_mass_backoffs,
            # Gradient counts, the unit bench/reports compare samplers on:
            # adaptation (0 when a cached adaptation was reused), burn-in, the
            # kept draws (burn-in excluded, summed over chains), and their sum.
            "n_grad_adapt": n_grad_adapt,
            **burnin_record,
            "n_grad_sample": n_grad_sample,
            "n_grad_total": n_grad_adapt + burnin_record.get("n_grad_burnin", 0) + n_grad_sample,
            **warmup_record,
            "step_size": float(parameters["step_size"]),
            "warmup": "pathfinder" if pathfinder_warmstart else "window",
            # "none" rather than None: Posterior.save() cannot store None.
            "warmup_seed": "none" if warmup_seed is None else warmup_seed,
            **diag,
            "warmup_max_num_doublings": warmup_max_doublings,
            **depth_stats,
        },
        loss_history=None,
        _model=context.model,
    )
