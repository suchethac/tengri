# SPDX-License-Identifier: BSD-3-Clause
"""One adapted-chain runner for the MCMC families.

A chain is an adaptation followed by a sampling scan. The adaptation tunes the step
size and the mass matrix from a warmup of ``n_warmup`` steps; the sampling scan then
draws from the tuned kernel. Each MCMC family differs only in its kernel, its
adaptation and the quantities it collects per draw, so a family is described once as
a :class:`ChainProgram` and an :class:`Adaptation`, and the entries below run any
pair of them.

Seam: ``adapt_chain`` returns the tuned parameters, ``sample_chain`` draws from a
given state with given parameters, and ``run_chain`` fuses both. The runner takes
PRNG keys and never splits them, so the caller owns the key order and a run is
reproduced exactly by the same keys. The log density is passed as a static
two-argument function and ``data_args`` as a traced pytree, bound in one place by
:func:`bind_logdensity`.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.core import Tracer

from tengri.inference.backends.mcmc import _shared
from tengri.inference.preconditioning import negative_hessian_metric
from tengri.inference.sampling.chains import (
    jittered_starts,
    run_jittered_chains,
    start_scale,
)

#: Warmup seed that starts window adaptation from the inverse negative Hessian at the start.
HESSIAN_WARMUP_SEED = "hessian"

#: Initial step size of the Hessian-seeded warmup. From the prototype that measured the seed:
#: with it, adaptation reached a step size and mixing comparable to the unseeded run.
HESSIAN_SEED_STEP_SIZE = 0.5


@dataclass(frozen=True)
class NUTSConfig:
    """Static statics of the NUTS family.

    Parameters
    ----------
    max_doublings : int
        Maximum tree doublings per step, for warmup and sampling alike.
    use_dense : bool
        Dense mass matrix when True, diagonal when False.
    target_accept_rate : float
        Target acceptance rate of the step-size adaptation.
    warmup_seed : str or None
        None starts window adaptation at step size 1 with the identity metric (today's
        behavior). ``"hessian"`` seeds it from the inverse negative Hessian at the start.
    """

    max_doublings: int
    use_dense: bool
    target_accept_rate: float
    warmup_seed: str | None = None

    def __post_init__(self):
        """Refuse an unknown warmup seed."""
        if self.warmup_seed not in (None, HESSIAN_WARMUP_SEED):
            raise ValueError(f"unknown warmup_seed {self.warmup_seed!r}")

    def sampling(self) -> NUTSSamplerConfig:
        """Return the sampling-scan config: the tree-depth cap, nothing else."""
        return NUTSSamplerConfig(max_doublings=self.max_doublings)


@dataclass(frozen=True)
class NUTSSamplerConfig:
    """Static statics of the NUTS sampling scan: the only field the sampler reads.

    Keeping the sampling scan's static argument to the tree-depth cap means a change
    in the adaptation's target acceptance rate or mass policy does not recompile it.

    Parameters
    ----------
    max_doublings : int
        Maximum tree doublings per sampling step.
    """

    max_doublings: int


#: Relative half-width of the per-step step-size jitter of fixed-trajectory HMC. A fixed
#: ``n_leapfrog * step_size`` is periodic on a Gaussian: when it sits near a multiple of a
#: mode's half-period the trajectory returns to its start, the chain stops mixing in that
#: mode and the second moment is wrong while the mean is not (measured on a linear-Gaussian
#: target: |std ratio - 1| up to 0.65 at 10 leapfrogs against 0.07 at 3). Drawing the step
#: size uniformly in ``eps * [1 - j, 1 + j]`` independently of the state keeps the kernel
#: reversible (Neal 2011, sec. 5.4.2.2) and breaks the periodicity.
HMC_STEP_JITTER = 0.2


@dataclass(frozen=True)
class HMCConfig:
    """Static statics of the HMC family.

    Parameters
    ----------
    n_leapfrog : int
        Leapfrog integration steps per proposal.
    use_dense : bool
        Dense mass matrix when True, diagonal when False.
    target_accept_rate : float
        Target acceptance rate of the step-size adaptation.
    step_jitter : float
        Relative half-width of the per-step step-size jitter (:data:`HMC_STEP_JITTER`);
        0 is the plain BlackJAX kernel.
    """

    n_leapfrog: int
    use_dense: bool
    target_accept_rate: float
    step_jitter: float = HMC_STEP_JITTER


@dataclass(frozen=True)
class FirstOrderConfig:
    """Static statics of the first-order family (Barker and MALA).

    Parameters
    ----------
    proposal : str
        ``"barker"`` or ``"mala"``.
    target_accept_rate : float
        Target acceptance rate of the dual-averaging step-size adaptation.
    """

    proposal: str
    target_accept_rate: float


class Draw(NamedTuple):
    """Per-draw outputs of a sampling scan.

    Parameters
    ----------
    position : ndarray, shape (n_iter, D)
        Position after each step, in unbounded latent space.
    divergent : ndarray of bool, shape (n_iter,) or None
        Divergence flag per step; None for families that do not report one.
    extras : dict
        Family-specific per-step quantities.
    """

    position: Any
    divergent: Any
    extras: dict


@dataclass(frozen=True)
class ChainProgram:
    """The sampler half of a chain: kernel, state constructor, step and collection.

    Parameters
    ----------
    name : str
        Family name.
    kernel : callable
        ``kernel(cfg)`` returning the BlackJAX kernel for the statics; cached per family.
    init : callable
        ``init(position, log_density, key, cfg)`` returning the initial sampler state;
        families that take no key or no statics ignore them.
    step : callable
        ``step(kernel, state, key, log_density, params, cfg)`` returning ``(state, info)``.
    collect : callable
        ``collect(state, info)`` returning a :class:`Draw` for the advanced state.
    starts_from_warmup : bool
        True when sampling continues from the adaptation's final state.
    wall : bool
        True when the log density maps non-finite values to walls.
    """

    name: str
    kernel: Any
    init: Any
    step: Any
    collect: Any
    starts_from_warmup: bool
    wall: bool = False


@dataclass(frozen=True)
class Adaptation:
    """The warmup half of a chain.

    Parameters
    ----------
    name : str
        Adaptation name.
    run : callable
        ``run(warmup_key, init_flat, log_density, n_warmup, cfg, info_fn)`` returning
        ``(state, parameters, info)`` with ``parameters`` a dict holding
        ``step_size`` and ``inverse_mass_matrix``, and ``alpha`` and ``delta`` when the
        family tunes them.
    ensemble : bool
        True when ``state`` is a batch of warmed states, one per sampling chain, that
        the sampling chains start from (MEADS); False when it is one state.
    adapts_metric : bool
        True when the returned ``inverse_mass_matrix`` estimates the posterior covariance;
        False when it is the identity of a family that tunes the step size alone (Barker,
        MALA), which says nothing about the posterior's scale.
    """

    name: str
    run: Any
    ensemble: bool = False
    adapts_metric: bool = True


class CompilePlan(NamedTuple):
    """The statics a precompilation pass warms for one registered family.

    Parameters
    ----------
    kwargs : dict
        Resolved runner kwargs, passed to ``BackendEntry.adaptation_for``.
    adapt_cfg : object
        Statics of the warmup program (and of the fused program when ``fused``).
    sample_cfg : object or None
        Statics of the sampling program; None for families that read none.
    fused : bool
        True to warm one fused ``run_chain`` program instead of ``adapt_chain``
        followed by ``sample_chain``.
    """

    kwargs: dict
    adapt_cfg: Any
    sample_cfg: Any
    fused: bool = False


def bind_logdensity(ld2, data_args, wall: bool = False):
    """Return the one-argument log density of ``position`` with ``data_args`` bound.

    Parameters
    ----------
    ld2 : callable
        ``log_p(position, data_args)``.
    data_args : pytree
        Observed data, traced under jit.
    wall : bool, optional
        Map non-finite values to walls with a zero gradient there.

    Returns
    -------
    callable
        ``log_p(position)``.
    """
    if wall:
        return _shared._walled_logdensity(ld2, data_args)

    def ld_1arg(position):
        return ld2(position, data_args)

    return ld_1arg


def divergence_record(divergent) -> dict:
    """Reduce per-step divergence flags to the diagnostics record.

    Parameters
    ----------
    divergent : ndarray of bool or None
        Divergence flag per step, or None when the family does not report one.

    Returns
    -------
    dict
        Empty for None, else ``n_divergent`` (count) and ``divergent_mask``.
    """
    if divergent is None:
        return {}
    return {"n_divergent": jnp.sum(divergent), "divergent_mask": divergent}


def _adapt_info_fn(keep_info: bool):
    """Return the BlackJAX adaptation-info filter, keeping divergence flags on request."""
    from blackjax.adaptation.base import get_filter_adapt_info_fn

    if keep_info:
        return get_filter_adapt_info_fn(info_keys={"is_divergent", "num_integration_steps"})
    return get_filter_adapt_info_fn()


def _nuts_warmup_seed(init_flat, ld, cfg) -> dict:
    """Return the extra window-adaptation arguments of the warmup seed; empty by default."""
    if cfg.warmup_seed is None:
        return {}
    # Inverse of -Hessian at the start: the first window begins at the posterior's scale.
    inverse = jnp.linalg.inv(negative_hessian_metric(lambda p, _data: ld(p), init_flat, None))
    return {
        "initial_inverse_mass_matrix": inverse if cfg.use_dense else jnp.diag(inverse),
        "initial_step_size": HESSIAN_SEED_STEP_SIZE,
    }


def _window_nuts(warmup_key, init_flat, ld, n_warmup, cfg, info_fn):
    """Run BlackJAX window adaptation around the NUTS kernel, seeded when ``cfg`` asks."""
    import blackjax

    warmup = blackjax.window_adaptation(
        blackjax.nuts,
        ld,
        is_mass_matrix_diagonal=not cfg.use_dense,
        target_acceptance_rate=cfg.target_accept_rate,
        adaptation_info_fn=info_fn,
        max_num_doublings=cfg.max_doublings,
        **_nuts_warmup_seed(init_flat, ld, cfg),
    )
    (state, parameters), info = warmup.run(warmup_key, init_flat, num_steps=n_warmup)
    return state, parameters, info


def _pathfinder_nuts(warmup_key, init_flat, ld, n_warmup, cfg, info_fn):
    """Run BlackJAX Pathfinder adaptation around the NUTS kernel."""
    import blackjax
    from blackjax.adaptation.pathfinder_adaptation import pathfinder_adaptation

    warmup = pathfinder_adaptation(
        blackjax.nuts,
        ld,
        target_acceptance_rate=cfg.target_accept_rate,
        adaptation_info_fn=info_fn,
        max_num_doublings=cfg.max_doublings,
    )
    with _shared._bounded_pathfinder_elbo_draws():
        (state, parameters), info = warmup.run(warmup_key, init_flat, num_steps=n_warmup)
    return state, parameters, info


def _nuts_init(position, ld, key=None, cfg=None):
    """Return the NUTS state at ``position``; the key is unused."""
    import blackjax

    return blackjax.mcmc.nuts.init(position, ld)


def _nuts_step(kernel, state, key, ld, params, cfg):
    """Advance NUTS one step with the tuned step size and mass matrix."""
    step_size, inv_mass_matrix = params
    return kernel(key, state, ld, step_size, inv_mass_matrix, cfg.max_doublings)


def _nuts_collect(state, info) -> Draw:
    """Collect the position, divergence flag, tree depth, leapfrog count and energy."""
    return Draw(
        position=state.position,
        divergent=info.is_divergent,
        extras={
            "expansions": info.num_trajectory_expansions,
            "n_leapfrog": info.num_integration_steps,
            "energy": info.energy,
        },
    )


#: NUTS sampler. The kernel is the cached BlackJAX NUTS kernel, so it is identity-stable.
NUTS = ChainProgram(
    name="nuts",
    kernel=lambda cfg: _shared._get_nuts_kernel(),
    init=_nuts_init,
    step=_nuts_step,
    collect=_nuts_collect,
    starts_from_warmup=True,
)

#: Window adaptation: BlackJAX Stan-style windows over the NUTS kernel.
WINDOW_NUTS = Adaptation(name="window_nuts", run=_window_nuts)

#: Pathfinder adaptation: an L-BFGS Gaussian seeds the mass matrix and step size.
PATHFINDER_NUTS = Adaptation(name="pathfinder_nuts", run=_pathfinder_nuts)


def nuts_adaptation(pathfinder: bool) -> Adaptation:
    """Return the NUTS adaptation selected by the Pathfinder flag."""
    return PATHFINDER_NUTS if pathfinder else WINDOW_NUTS


def _hmc_init(position, ld, key=None, cfg=None):
    """Return the HMC state at ``position``; the key is unused."""
    import blackjax

    return blackjax.mcmc.hmc.init(position, ld)


def _hmc_step(kernel, state, key, ld, params, cfg):
    """Advance HMC one step with the tuned step size, jittered, and mass matrix."""
    step_size, inv_mass_matrix = params
    if cfg.step_jitter == 0.0:
        return kernel(key, state, ld, step_size, inv_mass_matrix, cfg.n_leapfrog)
    key, jitter_key = jax.random.split(key)
    u = jax.random.uniform(jitter_key, dtype=jnp.result_type(step_size))
    step = step_size * (1.0 + cfg.step_jitter * (2.0 * u - 1.0))
    return kernel(key, state, ld, step, inv_mass_matrix, cfg.n_leapfrog)


def _hmc_collect(state, info) -> Draw:
    """Collect the position and divergence flag of an HMC step."""
    return Draw(position=state.position, divergent=info.is_divergent, extras={})


#: HMC sampler with a fixed trajectory length. The kernel is the cached BlackJAX HMC kernel.
HMC = ChainProgram(
    name="hmc",
    kernel=lambda cfg: _shared._get_hmc_kernel(),
    init=_hmc_init,
    step=_hmc_step,
    collect=_hmc_collect,
    starts_from_warmup=True,
)


def _window_hmc_run(n_leapfrog, diag, warmup_key, init_flat, ld, n_warmup, cfg, info_fn):
    """Run BlackJAX window adaptation around the HMC kernel with ``n_leapfrog`` steps."""
    import blackjax

    warmup = blackjax.window_adaptation(
        blackjax.hmc,
        ld,
        is_mass_matrix_diagonal=diag,
        target_acceptance_rate=cfg.target_accept_rate,
        num_integration_steps=n_leapfrog,
        adaptation_info_fn=info_fn,
    )
    (state, parameters), info = warmup.run(warmup_key, init_flat, num_steps=n_warmup)
    return state, parameters, info


@functools.cache
def WINDOW_HMC(n_leapfrog: int, diag: bool) -> Adaptation:
    """Return the HMC window adaptation with ``n_leapfrog`` steps and a diagonal or dense metric.

    Parameters
    ----------
    n_leapfrog : int
        Leapfrog steps per proposal during adaptation.
    diag : bool
        True for a diagonal mass matrix, False for a dense one.

    Returns
    -------
    Adaptation
        Cached per argument pair, so the same pair is the same static object under jit.
    """
    name = f"window_hmc_{n_leapfrog}_{'diag' if diag else 'dense'}"
    return Adaptation(name=name, run=functools.partial(_window_hmc_run, n_leapfrog, diag))


def _dynamic_hmc_init(position, ld, key, cfg=None):
    """Return the dynamic HMC state at ``position``, seeded from ``key``."""
    import blackjax

    return blackjax.mcmc.dynamic_hmc.init(position, ld, key)


def _dynamic_hmc_step(kernel, state, key, ld, params, cfg):
    """Advance dynamic HMC one step; the trajectory length is drawn per step, ``cfg`` unused."""
    step_size, inv_mass_matrix = params
    return kernel(key, state, ld, step_size, inv_mass_matrix)


def _dynamic_hmc_collect(state, info) -> Draw:
    """Collect the position and divergence flag of a dynamic HMC step."""
    return Draw(position=state.position, divergent=info.is_divergent, extras={})


#: Integration steps used to tune dynamic HMC, not to sample with. ``dynamic_hmc.init``
#: needs a random generator that window adaptation cannot supply, so the step size and
#: mass matrix come from plain HMC window adaptation at this fixed trajectory length.
DYNAMIC_HMC_TUNING_LEAPFROG_STEPS = 10

#: Dynamic HMC sampler: the trajectory length is drawn each step. Starts from a fresh
#: state at ``init_flat`` built with the caller's init key, not from the warmup state.
DYNAMIC_HMC = ChainProgram(
    name="dynamic_hmc",
    kernel=lambda cfg: _shared._get_dynamic_hmc_kernel(),
    init=_dynamic_hmc_init,
    step=_dynamic_hmc_step,
    collect=_dynamic_hmc_collect,
    starts_from_warmup=False,
)


@dataclass(frozen=True)
class GHMCConfig:
    """Static statics of the GHMC family.

    Parameters
    ----------
    alpha : float or None
        Momentum persistence. A float is a static argument of the kernel; None reads the
        traced value from the tuned parameters.
    delta : float or None
        Slice-translation scaling. Same convention as ``alpha``.
    use_dense : bool
        Must be False: GHMC's momentum generator takes a diagonal inverse scale.
    target_accept_rate : float or None
        Target acceptance rate of the window adaptation; unused by MEADS.
    n_ensemble : int
        MEADS ensemble width; unused by the window adaptation.
    n_folds : int
        MEADS folds K.
    jitter_scale : float
        Gaussian dispersion of the MEADS ensemble around the seed position.
    low_rank_rank : int or None
        MEADS-LRD rank; None adapts the diagonal metric.
    low_rank_window_fraction : float
        Fraction of warmup over which the low-rank covariance accumulates.
    """

    alpha: float | None
    delta: float | None
    use_dense: bool = False
    target_accept_rate: float | None = None
    n_ensemble: int = 0
    n_folds: int = 4
    jitter_scale: float = 0.0
    low_rank_rank: int | None = None
    low_rank_window_fraction: float = 0.5

    def __post_init__(self):
        """Refuse a dense metric: GHMC's momentum generator is diagonal."""
        if self.use_dense:
            raise ValueError("GHMC refuses use_dense=True: its momentum generator is diagonal")


def _ghmc_init(position, ld, key, cfg=None):
    """Return the GHMC state at ``position``, with momentum drawn from ``key``."""
    import blackjax

    # Keyword args: blackjax reordered ghmc.init's (rng_key, logdensity_fn) between 1.3 and 1.6.
    return blackjax.mcmc.ghmc.init(position=position, logdensity_fn=ld, rng_key=key)


def _ghmc_step(kernel, state, key, ld, params, cfg):
    """Advance GHMC one step; alpha and delta come from ``cfg`` when pinned, else ``params``."""
    step_size, momentum_inv_scale = params[0], params[1]
    alpha = params[2] if cfg.alpha is None else cfg.alpha
    delta = params[3] if cfg.delta is None else cfg.delta
    return kernel(key, state, ld, step_size, momentum_inv_scale, alpha, delta)


def _ghmc_collect(state, info) -> Draw:
    """Collect the position and divergence flag of a GHMC step."""
    return Draw(position=state.position, divergent=info.is_divergent, extras={})


#: Generalized HMC sampler. The kernel is the cached BlackJAX GHMC kernel.
GHMC = ChainProgram(
    name="ghmc",
    kernel=lambda cfg: _shared._get_ghmc_kernel(),
    init=_ghmc_init,
    step=_ghmc_step,
    collect=_ghmc_collect,
    starts_from_warmup=False,
)

#: Integration steps of the HMC window that tunes GHMC's diagonal metric.
GHMC_TUNING_LEAPFROG_STEPS = 10


def _window_ghmc_run(warmup_key, init_flat, ld, n_warmup, cfg, info_fn):
    """Run the diagonal HMC window and hand GHMC the square root of its adapted variance.

    BlackJAX's GHMC kernel squares a one-dimensional ``momentum_inverse_scale`` into an
    inverse mass matrix, so the window's inverse mass (a variance) must enter as its square
    root. The window pairing is diagonal by construction, so the result is always a vector.
    """
    state, parameters, info = _window_hmc_run(
        GHMC_TUNING_LEAPFROG_STEPS, True, warmup_key, init_flat, ld, n_warmup, cfg, info_fn
    )
    variance = parameters["inverse_mass_matrix"]
    assert variance.ndim == 1, "GHMC's window pairing is diagonal"
    return state, {**parameters, "inverse_mass_matrix": jnp.sqrt(variance)}, info


#: Window adaptation for GHMC: diagonal HMC window adaptation, since GHMC's momentum
#: generator takes a diagonal metric. Its ``inverse_mass_matrix`` is the momentum inverse
#: scale, the square root of the adapted variance (#3318). Sampling re-initializes at
#: ``init_flat``.
WINDOW_GHMC = Adaptation(name="window_ghmc_10_diag", run=_window_ghmc_run)


def _meads_run(warmup_key, init_flat, ld, n_warmup, cfg, info_fn):
    """Run MEADS over a jittered ensemble; return the warmed ensemble, its parameters and info.

    The key is split into the ensemble-dispersion key and the MEADS adaptation key here,
    so the runner never splits keys itself.
    """
    import blackjax
    from blackjax.adaptation.base import get_filter_adapt_info_fn

    jitter_key, adapt_key = jax.random.split(warmup_key)
    ensemble = init_flat[None, :] + cfg.jitter_scale * jax.random.normal(
        jitter_key, (cfg.n_ensemble, init_flat.shape[0]), dtype=init_flat.dtype
    )
    # An empty info filter: the adapted values come back in ``parameters``, and keeping
    # every ensemble state per warmup step would cost n_warmup * n_ensemble * D floats.
    warmup = blackjax.meads_adaptation(
        ld,
        num_chains=cfg.n_ensemble,
        num_folds=cfg.n_folds,
        adaptation_info_fn=get_filter_adapt_info_fn(),
        low_rank_rank=cfg.low_rank_rank,
        low_rank_window_fraction=cfg.low_rank_window_fraction,
    )
    (last_states, parameters), info = warmup.run(adapt_key, ensemble, num_steps=n_warmup)
    alpha = parameters["alpha"] if cfg.alpha is None else jnp.asarray(cfg.alpha)
    delta = parameters["delta"] if cfg.delta is None else jnp.asarray(cfg.delta)
    tuned = {
        "step_size": parameters["step_size"],
        "inverse_mass_matrix": parameters["momentum_inverse_scale"],
        "alpha": alpha,
        "delta": delta,
    }
    return last_states, tuned, info


#: MEADS adaptation (Hoffman and Sountsov 2022): the ensemble's warmed states become the
#: sampling chains' starting states, and alpha and delta are tuned from the ensemble.
MEADS = Adaptation(name="meads", run=_meads_run, ensemble=True)


def _first_order_init_state(position, ld, key, cfg):
    """Return the Barker or MALA state at ``position``; the key is unused."""
    return _shared._first_order_init(cfg.proposal, position, ld)


def _first_order_step(kernel, state, key, ld, params, cfg):
    """Advance a first-order sampler one step with the tuned step size; the mass is unused."""
    step_size, _ = params
    return kernel(key, state, ld, step_size)


def _first_order_collect(state, info) -> Draw:
    """Collect the position and Metropolis acceptance probability of a first-order step."""
    return Draw(position=state.position, divergent=None, extras={"accept": info.acceptance_rate})


#: Barker or MALA sampler, selected by ``cfg.proposal``. Metropolis-corrected, so a rejected
#: step is counted as acceptance rather than divergence: ``divergent`` is None.
FIRST_ORDER = ChainProgram(
    name="first_order",
    kernel=lambda cfg: _shared._get_first_order_kernel(cfg.proposal),
    init=_first_order_init_state,
    step=_first_order_step,
    collect=_first_order_collect,
    starts_from_warmup=True,
)


def _dual_averaging_run(warmup_key, init_flat, ld, n_warmup, cfg, info_fn):
    """Run dual averaging on the step size from ``init_flat``; return the warmed state.

    The warmup key is split into ``n_warmup`` step keys here, so the runner never splits
    keys itself. The mass is the identity, which is why ``inverse_mass_matrix`` is None.
    """
    from blackjax.adaptation.step_size import dual_averaging_adaptation

    kernel = _shared._get_first_order_kernel(cfg.proposal)
    da_init, da_update, da_final = dual_averaging_adaptation(cfg.target_accept_rate)
    state = _first_order_init_state(init_flat, ld, None, cfg)
    warmup_keys = jax.random.split(warmup_key, n_warmup)

    def _warmup_step(carry, k):
        """Advance one kernel step and feed its acceptance to dual averaging."""
        s, da = carry
        step_size = jnp.exp(da.log_step_size)
        s, info = kernel(k, s, ld, step_size)
        da = da_update(da, info.acceptance_rate)
        return (s, da), info.acceptance_rate

    (state, da_state), _ = jax.lax.scan(
        _warmup_step, (state, da_init(_shared.FIRST_ORDER_INITIAL_STEP_SIZE)), warmup_keys
    )
    parameters = {"step_size": da_final(da_state), "inverse_mass_matrix": None}
    return state, parameters, None


#: Dual-averaging step-size adaptation for the first-order family. Adapts the step size
#: only, with the identity mass matrix, and reports no adaptation info.
DUAL_AVERAGING = Adaptation(name="dual_averaging", run=_dual_averaging_run, adapts_metric=False)


def _adapt_body(
    program, adaptation, init_flat, warmup_key, ld2, data_args, n_warmup, cfg, keep_info
):
    """Adapt from ``init_flat`` and return the final state, parameters and adaptation info."""
    ld = bind_logdensity(ld2, data_args, wall=program.wall)
    state, parameters, info = adaptation.run(
        warmup_key, init_flat, ld, n_warmup, cfg, _adapt_info_fn(keep_info)
    )
    params = (parameters["step_size"], parameters["inverse_mass_matrix"])
    if "alpha" in parameters:
        params += (parameters["alpha"], parameters["delta"])
    return state, params, info


#: Steps per compiled sampling block. One program of this width serves every chain length
#: and the stability probe, so changing the draw count does not recompile the forward model.
SAMPLE_BLOCK_STEPS = 128


def _sample_body(program, state, chain_keys, ld, params, cfg, n_valid=None):
    """Scan the sampler over ``chain_keys``; return ``(final_state, draws)``.

    With ``n_valid``, step ``i`` runs only when ``i < n_valid``. A padded step leaves the
    state unchanged and emits zero draws shaped like a real one.
    """
    kernel = program.kernel(cfg)

    def _run(s, k):
        s, info = program.step(kernel, s, k, ld, params, cfg)
        return s, program.collect(s, info)

    if n_valid is None:
        return jax.lax.scan(_run, state, chain_keys)
    out_struct = jax.eval_shape(_run, state, chain_keys[0])[1]

    def _skip(s, k):
        return s, jax.tree.map(lambda sd: jnp.zeros(sd.shape, sd.dtype), out_struct)

    def _step(s, indexed):
        i, k = indexed
        return jax.lax.cond(i < n_valid, _run, _skip, s, k)

    return jax.lax.scan(_step, state, (jnp.arange(chain_keys.shape[0]), chain_keys))


@functools.partial(jax.jit, static_argnums=(0, 1, 4, 6, 7))
def adapt_chain(
    program, adaptation, init_flat, warmup_key, ld2, data_args, n_warmup, cfg
) -> tuple[Any, Any, Any]:
    """Adapt the chain and return ``(params, warmup_divergent, warmup_n_grad)``.

    Parameters
    ----------
    program : ChainProgram (static)
        Sampler family.
    adaptation : Adaptation (static)
        Warmup strategy.
    init_flat : ndarray, shape (D,)
        Start position in unbounded latent space.
    warmup_key : PRNGKey
        Key of the adaptation.
    ld2 : callable (static)
        ``log_p(position, data_args)``.
    data_args : pytree
        Observed data, traced.
    n_warmup : int (static)
        Warmup steps.
    cfg : NUTSConfig (static)
        Family statics.

    Returns
    -------
    params : tuple
        ``(step_size, inverse_mass_matrix)``.
    warmup_divergent : ndarray of bool, shape (n_warmup,)
        Divergence flag per warmup step.
    warmup_n_grad : scalar int
        Leapfrog steps spent in the warmup.
    """
    _, params, info = _adapt_body(
        program, adaptation, init_flat, warmup_key, ld2, data_args, n_warmup, cfg, True
    )
    if info is None:
        return params, None, None
    warmup_divergent = jnp.asarray(info.info.is_divergent)
    warmup_n_grad = jnp.sum(jnp.asarray(info.info.num_integration_steps))
    return params, warmup_divergent, warmup_n_grad


@functools.partial(jax.jit, static_argnums=(0, 3, 6))
def _sample_scan(program, state, chain_keys, ld2, data_args, params, cfg) -> Draw:
    """Single jitted scan of length ``n_iter``: the traced route of :func:`sample_chain`."""
    ld = bind_logdensity(ld2, data_args, wall=program.wall)
    return _sample_body(program, state, chain_keys, ld, params, cfg)[1]


@functools.partial(jax.jit, static_argnums=(0, 4, 7))
def sample_block(program, state, block_keys, n_valid, ld2, data_args, params, cfg):
    """Sample the first ``n_valid`` steps of a fixed-width block; return ``(state, draws)``.

    The masked form, used for a partial block only: each step sits behind a conditional,
    which costs XLA the loop-invariant hoisting a plain scan gets. Full blocks use
    :func:`sample_block_full`.

    Parameters
    ----------
    block_keys : ndarray, shape (SAMPLE_BLOCK_STEPS, 2)
        One key per step; rows from ``n_valid`` on are padding and never run.
    n_valid : int (traced)
        Number of steps that run.
    Other parameters as in :func:`sample_chain`.
    """
    ld = bind_logdensity(ld2, data_args, wall=program.wall)
    return _sample_body(program, state, block_keys, ld, params, cfg, n_valid=n_valid)


@functools.partial(jax.jit, static_argnums=(0, 3, 6))
def sample_block_full(program, state, block_keys, ld2, data_args, params, cfg):
    """Sample a full block of :data:`SAMPLE_BLOCK_STEPS` steps without masking.

    Same draws as :func:`sample_block` with ``n_valid`` equal to the block width, but a
    plain scan with no per-step conditional, so it runs at the speed of the single scan.
    """
    ld = bind_logdensity(ld2, data_args, wall=program.wall)
    return _sample_body(program, state, block_keys, ld, params, cfg)


def _is_traced(*trees) -> bool:
    """True when any leaf of ``trees`` is a tracer, that is, the call sits under a transform."""
    return any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves(trees))


def _trim(draws, n_valid: int):
    """Keep the first ``n_valid`` rows of every leaf of a block's draws."""
    return jax.tree.map(lambda x: x[:n_valid], draws)


def _sample_blocks(program, state, chain_keys, ld2, data_args, params, cfg) -> Draw:
    """Run concrete keys as consecutive fixed-width blocks and join their valid draws.

    Full blocks run the unmasked program; only a final partial block runs the masked one.
    """
    n_iter = chain_keys.shape[0]
    parts = []
    for start in range(0, n_iter, SAMPLE_BLOCK_STEPS):
        stop = min(start + SAMPLE_BLOCK_STEPS, n_iter)
        keys = jnp.asarray(chain_keys[start:stop])
        if stop - start == SAMPLE_BLOCK_STEPS:
            state, draws = sample_block_full(program, state, keys, ld2, data_args, params, cfg)
        else:
            padding = jnp.repeat(keys[-1:], SAMPLE_BLOCK_STEPS - keys.shape[0], axis=0)
            block_keys = jnp.concatenate([keys, padding])
            state, draws = sample_block(
                program, state, block_keys, stop - start, ld2, data_args, params, cfg
            )
            draws = _trim(draws, stop - start)
        parts.append(draws)
    return jax.tree.map(lambda *xs: jnp.concatenate(xs), *parts)


def sample_chain(program, state, chain_keys, ld2, data_args, params, cfg) -> Draw:
    """Sample from ``state`` with fixed adaptation and return the stacked draws.

    Concrete inputs run as blocks of :data:`SAMPLE_BLOCK_STEPS` steps through one compiled
    program, so the chain length does not recompile it. Traced inputs (under ``vmap`` or
    ``jit``) run one scan of length ``n_iter``.

    Parameters
    ----------
    program : ChainProgram (static)
        Sampler family.
    state : sampler state
        Initial state, for example from ``program.init``.
    chain_keys : ndarray, shape (n_iter, 2)
        One key per step, used as given.
    ld2 : callable (static)
        ``log_p(position, data_args)``.
    data_args : pytree
        Observed data, traced.
    params : tuple
        ``(step_size, inverse_mass_matrix)`` from :func:`adapt_chain`.
    cfg : NUTSSamplerConfig (static)
        Sampling statics, only the fields the sampler reads.

    Returns
    -------
    Draw
        Positions, divergence flags and extras, each with leading axis ``n_iter``.
    """
    if chain_keys.shape[0] == 0 or _is_traced(state, chain_keys, params, data_args):
        return _sample_scan(program, state, chain_keys, ld2, data_args, params, cfg)
    return _sample_blocks(program, state, chain_keys, ld2, data_args, params, cfg)


def _dense_probe_plan(program, cfg):
    """Return ``(probe_program, probe_cfg)`` of the dense-mass stability probe, or None.

    The probe is the one :func:`_shared._probe_divergence_fraction` runs: NUTS at the
    family's ``max_doublings``; plain HMC, unjittered, at the family's ``n_leapfrog`` for
    HMC and for dynamic HMC (whose statics carry its tuning trajectory length). Families
    without a dense metric, or with a diagonal one, are not probed.
    """
    if not getattr(cfg, "use_dense", False):
        return None
    if program is NUTS:
        return NUTS, NUTSSamplerConfig(max_doublings=cfg.max_doublings)
    if program is HMC or program is DYNAMIC_HMC:
        return HMC, HMCConfig(
            n_leapfrog=cfg.n_leapfrog, use_dense=True, target_accept_rate=0.0, step_jitter=0.0
        )
    return None


def stabilize_dense_step_traced(program, init_flat, ld2, data_args, params, cfg):
    """Halve a dense-metric step size until the stability probe passes; traced-safe.

    The traced form of :func:`_shared._stabilize_dense_mass_step` (#1999, #2157): the
    same probe (``STABILITY_PROBE_LENGTH`` fixed-key trajectories from a fresh state at
    ``init_flat``), the same majority threshold and the same cap of
    ``STABILITY_PROBE_MAX_BACKOFFS`` halvings, in a ``lax.while_loop`` so it runs inside
    :func:`run_chain`'s one jit.

    Parameters
    ----------
    program : ChainProgram
        Sampler family; only NUTS, HMC and dynamic HMC with ``cfg.use_dense`` are probed.
    init_flat : ndarray, shape (D,)
        Start position the probe trajectories leave from.
    ld2 : callable
        ``log_p(position, data_args)``.
    data_args : pytree
        Observed data, traced.
    params : tuple
        ``(step_size, inverse_mass_matrix)`` from the adaptation.
    cfg : NUTSConfig or HMCConfig
        Family statics.

    Returns
    -------
    params : tuple
        ``(step_size, inverse_mass_matrix)`` with the step halved ``n_backoffs`` times.
    n_backoffs : Array, int32 scalar
        Halvings applied, 0 when the adapted step is stable or the family is not probed.
    """
    plan = _dense_probe_plan(program, cfg)
    if plan is None:
        return params, jnp.asarray(0, dtype=jnp.int32)
    probe_program, probe_cfg = plan
    step_size, inv_mass = params
    ld = bind_logdensity(ld2, data_args, wall=probe_program.wall)
    state = probe_program.init(init_flat, ld, None, probe_cfg)
    keys = jax.random.split(jax.random.PRNGKey(0), _shared.STABILITY_PROBE_LENGTH)

    def divergence_fraction(step):
        draws = _sample_body(probe_program, state, keys, ld, (step, inv_mass), probe_cfg)[1]
        return jnp.mean(draws.divergent.astype(jnp.float32))

    def keep_probing(carry):
        _, n_backoffs, stable = carry
        return jnp.logical_and(~stable, n_backoffs < _shared.STABILITY_PROBE_MAX_BACKOFFS)

    def probe_once(carry):
        step, n_backoffs, _ = carry
        stable = divergence_fraction(step) < _shared.STABILITY_PROBE_DIVERGENCE_THRESHOLD
        step = jnp.where(stable, step, step / 2.0)
        return step, n_backoffs + jnp.where(stable, 0, 1).astype(jnp.int32), stable

    step0 = jnp.asarray(step_size)
    step, n_backoffs, _ = jax.lax.while_loop(
        keep_probing, probe_once, (step0, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(False))
    )
    return (step, inv_mass), n_backoffs


@functools.partial(jax.jit, static_argnums=(0, 1, 6, 8, 9))
def run_chain(
    program,
    adaptation,
    init_flat,
    warmup_key,
    init_key,
    chain_keys,
    ld2,
    data_args,
    n_warmup,
    cfg,
    chain_jitter=None,
) -> tuple[Draw, tuple]:
    """Adapt, then sample, in one program; return ``(draws, params)``.

    Parameters
    ----------
    program : ChainProgram (static)
        Sampler family.
    adaptation : Adaptation (static)
        Warmup strategy.
    init_flat : ndarray, shape (D,)
        Start position in unbounded latent space.
    warmup_key : PRNGKey
        Key of the adaptation.
    init_key : PRNGKey or None
        Key of the sampler state, read only by families that start from a fresh state
        (``starts_from_warmup=False``); None otherwise.
    chain_keys : ndarray, shape (n_iter, 2) or (n_chains, n_iter, 2)
        One key per sampling step, used as given. The three-dimensional form runs one
        chain per leading index. For an ensemble adaptation the chains start from the
        first ``n_chains`` warmed states. Otherwise every chain starts from the one
        adapted state with its position jittered by ``chain_jitter``.
    ld2 : callable (static)
        ``log_p(position, data_args)``.
    data_args : pytree
        Observed data, traced.
    n_warmup : int (static)
        Warmup steps.
    cfg : NUTSConfig (static)
        Family statics.
    chain_jitter : float or None
        Standard deviation of the overdispersed chain starts in the three-dimensional
        ``chain_keys`` form without an ensemble adaptation. Unused otherwise.

    Returns
    -------
    draws : Draw
        Sampling outputs with leading axis ``n_iter``, or ``(n_chains, n_iter)`` for the
        three-dimensional ``chain_keys`` form.
    params : tuple
        ``(step_size, inverse_mass_matrix)`` tuned by the adaptation.
    """
    if adaptation.ensemble and program is not GHMC:
        raise ValueError(
            f"the {adaptation.name} ensemble adaptation runs only with GHMC, not {program.name}"
        )
    ld = bind_logdensity(ld2, data_args, wall=program.wall)
    state, params, _ = _adapt_body(
        program, adaptation, init_flat, warmup_key, ld2, data_args, n_warmup, cfg, False
    )
    # A dense metric's adapted step can sit above the stability limit (#1999); the
    # eager entry points probe it, and this is the same probe for the fused path (#2157).
    params, _ = stabilize_dense_step_traced(program, init_flat, ld2, data_args, params, cfg)
    if adaptation.ensemble:
        n_chains = chain_keys.shape[0]
        states = jax.tree.map(lambda leaf: leaf[:n_chains], state)
        draws = jax.vmap(lambda s, k: _sample_body(program, s, k, ld, params, cfg)[1])(
            states, chain_keys
        )
        return draws, params
    if chain_keys.ndim == 3:
        if chain_jitter is None:
            raise ValueError("several chains from one adaptation need a chain_jitter scale")
        # Overdispersed chains from one adapted state: the adaptation is kept and only the
        # positions are jittered, so a split R-hat over them is a real test. A family that
        # does not start from warmup starts at ``init_flat``.
        base = state.position if program.starts_from_warmup else init_flat
        scale = start_scale(params[1] if adaptation.adapts_metric else None, chain_jitter)
        starts = jittered_starts(base, warmup_key, chain_keys.shape[0], scale)
        return run_jittered_chains(
            lambda s, k: _sample_body(program, s, k, ld, params, cfg)[1],
            lambda p: program.init(p, ld, init_key, cfg),
            starts,
            chain_keys,
        ), params
    if not program.starts_from_warmup:
        state = program.init(init_flat, ld, init_key, cfg)
    return _sample_body(program, state, chain_keys, ld, params, cfg)[1], params
