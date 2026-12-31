# SPDX-License-Identifier: BSD-3-Clause
"""The one sampler driver: a registry of samplers and the layers every one of them gets.

:func:`run_sampler` runs any registered sampler on a :class:`~.target.FlatTarget`. Two
settings are generic layers rather than per-sampler code:

* ``n_chains``: chain families adapt once and vmap overdispersed chains
  (:mod:`tengri.inference.backends.mcmc.chain_program`); every other sampler runs
  independent chains from overdispersed starts.
* ``metric="dense"``: families with a dense adaptation of their own use it; every other
  sampler runs on a target whitened by a pilot run's covariance
  (:meth:`~.target.FlatTarget.whiten`), a reparametrization of the target that applies to
  any sampler, with the draws mapped back. Where whitening cannot change the result (a MAP
  point, a Laplace Gaussian: both affine-equivariant) the sampler is marked ``invariant`` and
  runs as it is, recorded as such in its diagnostics.

The sampler implementations live in :mod:`tengri.inference.sampling.samplers`. A sampler is
an attribute of the backend entry that serves it (``register_backend(..., sampler=...)`` in
``_registration.py``), so the backend registry is the one registry and adding a sampler is
one registration that every engine reaches.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tengri.config.exceptions import warn_measured
from tengri.inference.sampling.target import FlatTarget, pilot_whitening

#: Settings every sampler may read; an unknown key is refused by name.
DEFAULTS: dict[str, Any] = {
    "n_warmup": 300,
    "n_burnin": 100,
    "n_samples": 500,
    "n_leapfrog": 10,
    "max_num_doublings": 5,
    "dense_mass_matrix": False,
    "target_accept_rate": None,
    "chain_jitter": None,
    "ghmc_alpha": 0.8,
    "ghmc_delta": 0.65,
    "mclmc_target_accept_rate": 0.65,
    "map_steps": 300,
    "map_learning_rate": 0.05,
    "laplace_grad_tol": 1e-2,
    "nss_n_live": 500,
    "nss_num_delete": 50,
    "nss_num_inner_steps": None,
    "nss_log_evidence_tol": -3.0,
    "nss_max_iterations": 10000,
    "n_ensemble": 32,
    "max_leapfrog_steps": 200,
    "max_rank": 10,
    "smc_n_particles": 512,
    "smc_n_mcmc_steps": 5,
    "smc_target_ess": 0.5,
    "smc_max_temperatures": 200,
    "vi_n_steps": 2000,
    "vi_n_mc_samples": 5,
    "vi_learning_rate": 1e-2,
    "is_n_draws": 50_000,
    "is_proposal_df": 5.0,
    "is_proposal_inflation": 1.5,
    "memory_budget_gb": 8.0,
    "verbose": False,
    "health_warnings": True,
}

KINDS = ("chain", "ensemble", "variational", "nested", "point")
FIDELITIES = ("exact", "mean_only", "point")
METRIC_MODES = ("layer", "native", "internal", "invariant")


@dataclass(frozen=True)
class SamplerResult:
    """Draws and diagnostics of one sampler run.

    Parameters
    ----------
    draws : ndarray, shape (n_chains, n, D)
        Retained draws, one row of ``n`` per chain.
    divergent : ndarray of bool, shape (n_chains, n) or None
        Divergence flags where the family reports them.
    diagnostics : dict
        Sampler-specific diagnostics.
    """

    draws: Any
    divergent: Any = None
    diagnostics: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Sampler:
    """A registered sampler.

    Parameters
    ----------
    name : str
        Driver name.
    kind : {"chain", "ensemble", "variational", "nested", "point"}
        What the sampler is; chain kinds wrap a ``ChainProgram`` and ``Adaptation``.
    run : callable
        ``run(target, key, n_chains, metric, cfg) -> SamplerResult``.
    fidelity : {"exact", "mean_only", "point"}
        What its draws promise on a Gaussian posterior: the whole posterior, only its mean
        (mean-field), or a point estimate.
    metric_mode : {"layer", "native", "internal", "invariant"}
        How ``metric="dense"`` is served: by the pilot-whitening layer, by the family's own
        dense adaptation, by the runner itself (it delegates to another sampler), or not at
        all because the result is invariant under the whitening.
    pilot : str, callable or None
        What supplies the pilot draws of the dense-metric layer when this sampler does not
        draw a posterior (a point estimate): a public method name, or a runner with the signature
        of :attr:`run`. ``None`` is the sampler itself.
    advisory : str or None
        A warning emitted once per :func:`run_sampler` call, however many internal passes
        (a pilot, then the final run) the layers make.
    engine : str or None
        The chain family the vmapped catalog engine runs for this sampler when it is a preset of
        another (``nuts`` is ``nuts`` with a dense metric); ``None`` is the sampler itself.
    dense_default : bool
        True when the sampler's preset asks for a dense metric unless the caller says otherwise.
    not_vmappable : str or None
        Why a chain or ensemble sampler has no vmapped catalog engine, stated where it is
        registered.
    vmappable : bool
        True when :func:`run_chain_family`-style traced use under ``vmap`` is supported.
    """

    name: str
    kind: str
    run: Callable
    fidelity: str = "exact"
    metric_mode: str = "layer"
    pilot: str | Callable[..., SamplerResult] | None = None
    advisory: str | None = None
    engine: str | None = None
    dense_default: bool = False
    not_vmappable: str | None = None
    vmappable: bool = False

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"sampler {self.name!r}: kind {self.kind!r} not in {KINDS}")
        if self.metric_mode not in METRIC_MODES:
            raise ValueError(f"sampler {self.name!r}: metric_mode {self.metric_mode!r}")
        if self.fidelity not in FIDELITIES:
            raise ValueError(
                f"sampler {self.name!r}: fidelity {self.fidelity!r} not in {FIDELITIES}"
            )


def _ensure_registered() -> None:
    from tengri.inference import _registration  # noqa: F401  (registers the backends)


def _served() -> dict[str, Sampler]:
    """Return ``registry method name -> sampler`` for every backend entry that carries one."""
    from tengri.inference._backend_registry import _BACKENDS

    _ensure_registered()
    return {name: entry.sampler for name, entry in _BACKENDS.items() if entry.sampler is not None}


def get_sampler(name: str) -> Sampler:
    """Return the sampler the backend registry binds to the public method name ``name``.

    Raises
    ------
    ValueError
        If no backend of that name carries a sampler.
    """
    served = _served()
    if name not in served:
        raise ValueError(f"unknown sampler {name!r}; registered: {sorted(served)}")
    return served[name]


def sampler_names() -> tuple[str, ...]:
    """Return every driver name, once, in registration order."""
    return tuple(dict.fromkeys(s.name for s in _served().values()))


def method_map() -> dict[str, str]:
    """Return ``registry method name -> driver name`` for every backend with a sampler."""
    return {method: sampler.name for method, sampler in _served().items()}


def resolve_cfg(cfg: dict) -> dict:
    """Return ``DEFAULTS`` updated with ``cfg``, refusing unknown keys by name."""
    unknown = sorted(set(cfg) - set(DEFAULTS))
    if unknown:
        raise TypeError(f"unknown sampler setting(s) {unknown}; accepted: {sorted(DEFAULTS)}")
    return {**DEFAULTS, **cfg}


#: Pilot draws per coordinate. The shrunk covariance of ``D`` coordinates needs ``D + 1``
#: usable rows to be full rank; four per coordinate keep its sampling noise below the
#: shrinkage's bias.
PILOT_ROWS_PER_DIM = 4


def pilot_rows(n_dim: int) -> int:
    """Return the pilot draws the dense-metric layer asks for at ``n_dim`` coordinates."""
    return PILOT_ROWS_PER_DIM * (int(n_dim) + 1)


def _usable_rows(result: SamplerResult):
    """Flatten a pilot result to ``(rows, mask)`` of finite, non-divergent draws."""
    draws = result.draws.reshape(-1, result.draws.shape[-1])
    mask = jnp.all(jnp.isfinite(draws), axis=-1)
    if result.divergent is not None:
        mask = mask & ~result.divergent.reshape(-1)
    return draws, mask


def run_sampler(
    name: str,
    target: FlatTarget,
    *,
    key,
    n_chains: int = 1,
    metric: str = "diag",
    vmap_items: bool = False,
    devices=None,
    **cfg,
) -> SamplerResult:
    """Run the sampler ``name`` on ``target`` with the shared ``n_chains`` and metric layers.

    Parameters
    ----------
    name : str
        Public method name of a registered backend that carries a sampler (``"mcmc_nuts"``).
    target : FlatTarget
        The problem.
    key : PRNGKey
        Random key.
    n_chains : int
        Chains. Chain families adapt once and vmap the chains; others run independent
        chains from overdispersed starts.
    metric : {"diag", "dense"}
        ``"dense"`` uses the family's own dense adaptation where it has one and a pilot
        covariance whitening otherwise. Samplers with no metric record that it was not
        applied.
    vmap_items : bool
        Reserved for engines that map the sampler over items (galaxies); a single flat
        target is one item.
    devices : sequence or None
        Reserved for engines that shard items across devices.
    **cfg
        Sampler settings, see :data:`DEFAULTS`.

    Returns
    -------
    SamplerResult
        ``draws`` of shape ``(n_chains, n, D)`` and the diagnostics, which carry
        ``metric_requested``, ``metric_applied`` and ``metric_fallback``.

    Raises
    ------
    ValueError
        For an unknown sampler, metric or ``n_chains < 1``.
    TypeError
        For a setting no sampler reads.
    """
    if metric not in ("diag", "dense"):
        raise ValueError(f"metric must be 'diag' or 'dense', got {metric!r}")
    n_chains = int(n_chains)
    if n_chains < 1:
        raise ValueError(f"n_chains must be >= 1, got {n_chains}")
    if vmap_items and not isinstance(target, FlatTarget):
        raise ValueError("vmap_items needs a FlatTarget")
    sampler = get_sampler(name)
    full = resolve_cfg(cfg)
    if sampler.advisory:
        warnings.warn(sampler.advisory, UserWarning, stacklevel=2)
    if metric == "diag" or sampler.metric_mode != "layer":
        result = sampler.run(target, key, n_chains, metric, full)
        applied = "diag" if metric == "diag" else sampler.metric_mode
        return _judged(sampler, target, _tagged(result, metric, applied, False), full)
    pilot_key, final_key = jax.random.split(key)
    # The pilot is sized from D: a covariance of D coordinates needs at least D + 1 usable
    # rows to be full rank, and PILOT_ROWS_PER_DIM rows per coordinate keep its estimate from
    # being dominated by noise. A request for fewer draws than that is raised, not refused.
    pilot_cfg = {**full, "n_samples": max(full["n_samples"], pilot_rows(target.n_dim))}
    if callable(sampler.pilot):
        pilot_run = sampler.pilot
    else:
        pilot_run = (get_sampler(sampler.pilot) if sampler.pilot else sampler).run
    pilot = pilot_run(target, pilot_key, 1, "diag", pilot_cfg)
    rows, mask = _usable_rows(pilot)
    mu, factor, fallback = pilot_whitening(rows, mask)
    if bool(fallback):
        # A pilot that cannot define a metric (too few usable draws, or a stuck chain) leaves
        # the diagonal run; the fallback is reported, never silent.
        warn_dense_fallback(
            f"{sampler.name}: ",
            f"the pilot gave {int(jnp.sum(mask))} usable draws for D={target.n_dim}",
            n_dim=target.n_dim,
            stacklevel=3,
            usable_draws=int(jnp.sum(mask)),
        )
        result = sampler.run(target, final_key, n_chains, "diag", full)
        return _judged(
            sampler, target, _tagged(result, metric, "none", True, pilot.diagnostics), full
        )
    whitened, back = target.whiten(mu, factor)
    result = sampler.run(whitened, final_key, n_chains, "diag", full)
    result = dataclasses.replace(result, draws=back(result.draws))
    return _judged(
        sampler, target, _tagged(result, metric, "pilot", False, pilot.diagnostics), full
    )


def warn_dense_fallback(
    prefix: str, found: str, *, n_dim: int, stacklevel: int = 2, **measurements
) -> None:
    """Warn that ``metric="dense"`` fell back to the diagonal metric, and why.

    The one definition of the warning: the shared driver (one flat target) and the vmapped
    catalog engine (many galaxies) both call it, so the text and its D + 1 requirement are
    stated once.

    Parameters
    ----------
    prefix : str
        What the message starts with (``"nuts: "``, or ``""``).
    found : str
        What the pilot gave, in the caller's terms (draws for one target, galaxies for many).
    n_dim : int
        Coordinates ``D``; a covariance of ``D`` coordinates needs ``D + 1`` usable draws.
    stacklevel : int
        As :func:`warnings.warn` at this function: 2 points at its caller, 3 at that
        caller's caller.
    **measurements
        Quantities the message reports, carried on the warning instance.
    """
    warn_measured(
        f"{prefix}metric='dense' fell back to the diagonal metric: {found} (it needs D + 1 = "
        f"{n_dim + 1} usable draws and a positive definite covariance).",
        UserWarning,
        stacklevel=stacklevel,
        n_dim=int(n_dim),
        **measurements,
    )


def _tagged(
    result: SamplerResult,
    requested: str,
    applied: str,
    fallback: bool,
    pilot_record: dict | None = None,
) -> SamplerResult:
    """Return ``result`` with the metric record, and the pilot's own record, in its diagnostics."""
    record = {
        **(pilot_record or {}),
        "metric_requested": requested,
        "metric_applied": applied,
        "metric_fallback": bool(fallback),
    }
    return dataclasses.replace(result, diagnostics={**result.diagnostics, **record})


def _judged(
    sampler: Sampler, target: FlatTarget, result: SamplerResult, cfg: dict
) -> SamplerResult:
    """Add the convergence diagnostics of ``result`` and warn once about what they show.

    Chain and ensemble samplers get split R-hat, bulk ESS and the fraction of steps that
    moved; variational ones the ELBO trace's relative change; a low-rank metric its rank
    against D. The estimators and thresholds are the repo's (see :mod:`.health`).
    """
    from tengri.inference.sampler_health import (
        geometry_problems,
        quality_message,
        record_quality_note,
        smc_ess_problem,
        tree_depth_problem,
    )
    from tengri.inference.sampling import health

    record: dict = {}
    problems: list[str] = []
    note = None
    diag = result.diagnostics
    if sampler.kind in ("chain", "ensemble"):
        names = health.element_names(target.layout)
        record, problems = health.chain_diagnostics(
            np.asarray(result.draws),
            names,
            exchangeable=sampler.name == "smc",
            divergent=None if result.divergent is None else np.asarray(result.divergent),
        )
        step = diag.get("step_size")
        if step is not None and not (np.isfinite(step) and step > 1e-8):
            problems.append(f"the adapted step size collapsed to {step:.3g}")
        if sampler.name == "smc" and (problem := smc_ess_problem(diag)):
            problems.append(problem)
        if "frac_max_depth" in diag and (problem := tree_depth_problem(diag["frac_max_depth"])):
            problems.append(problem)
        # Above the dead-chain share ``chain_diagnostics`` has already named the divergences.
        share = record.get("divergent_fraction")
        dead = share is not None and share > health.DEAD_DIVERGENT_FRACTION
        geometry, note = geometry_problems(None if dead else share, diag.get("ebfmi_per_chain"))
        problems += geometry
        if note and problems:
            # One warning per run: a divergent share that only misses the bar rides along.
            problems, note = [*problems, note], None
        if "lowrank_rank" in diag:
            extra, more = health.lowrank_diagnostics(
                diag["lowrank_rank"], diag["lowrank_weakest_log_lambda"], diag["lowrank_dim"]
            )
            record.update(extra)
            problems += more
        if not problems and sampler.name != "smc":
            note = record_quality_note(record, note)
    elif sampler.kind == "variational" and "elbo_history" in diag:
        record, problems = health.elbo_diagnostics(diag["elbo_history"])
    record["convergence_problems"] = problems
    if note:
        record["convergence_note"] = note
    result = dataclasses.replace(result, diagnostics={**diag, **record})
    if cfg["health_warnings"]:
        health.warn_once(f"{sampler.name}", problems)
        if note:
            warnings.warn(quality_message(sampler.name, note), UserWarning, stacklevel=2)
    return result
