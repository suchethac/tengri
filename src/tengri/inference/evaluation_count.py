# SPDX-License-Identifier: BSD-3-Clause
"""How many likelihood evaluations a fit makes, read from the settings its engine runs with.

The per-age nebular table is built only for a fit whose evaluations repay the build, so the
count decides whether the fit runs fast or slow. Two rules keep it honest:

- The settings come from the engine that will run: its own signature defaults, then
  ``defaults.toml`` where that engine reads it, then the caller's arguments. No default is
  repeated here.
- A method without a rule has an *unknown* count (``None``), never zero. The caller then builds
  the table: a needless build costs a bounded time, a wrongly skipped one slows every evaluation.

Counts are in value-and-gradient evaluations; a value-only call counts as
:data:`VALUE_ONLY_WEIGHT` of one, or :data:`BATCHED_VALUE_WEIGHT` when values are batched. Where
the sampler adapts its trajectory length or stopping point, the rule uses a typical or a minimum
length, and says which. Batched gradients (ensembles, catalogs) count in full.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any

#: Gradient evaluations per draw of a sampler that adapts its trajectory length (NUTS, ChEES): a
#: NUTS tree of depth 5. Photometry fits were measured at 50 to 77; the lower value keeps an
#: easy posterior from paying for a table it does not need.
ADAPTED_STEPS_PER_DRAW = 32
#: Value-and-gradient evaluations per L-BFGS iteration, including the line search.
MAP_EVALS_PER_STEP = 2
#: L-BFGS iterations a MAP search takes before it converges. Its ``n_steps`` is a limit it rarely
#: reaches: photometry fits converged in 5 to 200 iterations and 7 to 244 evaluations.
LBFGS_TYPICAL_STEPS = 100
#: Time a value-only call saves with the table, as a share of what a value-and-gradient call saves:
#: 0.77 to 0.97 measured on three photometry fits.
VALUE_ONLY_WEIGHT = 0.8
#: The same share for a value inside a batch, where the exact path is itself cheaper per value:
#: 0.17 to 0.25 measured on those fits in batches of 25 to 256. Laplace, nested sampling and
#: Pathfinder use 20 to 50; the 4096 of ``hmc_is`` was not measured.
BATCHED_VALUE_WEIGHT = 0.2
#: Likelihood values per slice-sampling update (elliptical or hit-and-run): a typical bracket.
SLICE_EVALS_PER_UPDATE = 4
#: Shortest prior-to-posterior compression assumed for nested sampling, in e-folds of volume.
NESTED_MIN_EFOLDS = 10
#: Conjugate-gradient steps assumed per NIFTy residual draw; each applies the metric once.
VI_CG_STEPS_PER_DRAW = 10

_BACKENDS = "tengri.inference.backends"
#: Runners behind a registered wrapper that forwards ``**kwargs``: the wrapper's signature does
#: not show the settings, so the defaults are read here.
_WRAPPED = {
    "laplace": f"{_BACKENDS}.laplace:run_laplace",
    "pathfinder": f"{_BACKENDS}.pathfinder:run_pathfinder",
    "mcmc_ess": f"{_BACKENDS}.mcmc.elliptical_slice:run_elliptical_slice",
    "vi_fullrank": f"{_BACKENDS}.vi.gaussian:run_gaussian_vi",
    "vi_meanfield": f"{_BACKENDS}.vi.gaussian:run_gaussian_vi",
    "vi": f"{_BACKENDS}.vi.nifty:run_nifty_vi",
    "vi_nonlinear": f"{_BACKENDS}.vi.nifty:run_nifty_vi",
    "vi_nonlinear_fast": f"{_BACKENDS}.vi.nifty:run_nifty_fast_vi",
    "vi_linear": f"{_BACKENDS}.vi.nifty:run_nifty_vi",
    "vi_linear_fast": f"{_BACKENDS}.vi.nifty:run_nifty_fast_vi",
    "native_vi_nonlinear": f"{_BACKENDS}.vi.native:run_native_vi",
    "native_vi_linear": f"{_BACKENDS}.vi.native:run_native_vi",
}

#: The population flat seam's spellings of the runners' setting names.
_FLAT_SPELLING = {
    "n_leapfrog": "n_leapfrog_steps",
    "nss_n_live": "n_live",
    "nss_num_inner_steps": "num_inner_steps",
    "vi_n_steps": "n_steps",
    "vi_n_mc_samples": "n_mc_samples",
    "smc_n_particles": "n_particles",
    "smc_n_mcmc_steps": "n_mcmc_steps",
    "is_n_draws": "n_is_draws",
}


def _draws(s: Mapping) -> int:
    """Transitions of one chain: warmup, burn-in and kept draws."""
    return int(s["n_warmup"]) + int(s["n_burnin"]) + int(s["n_samples"])


def _chains(s: Mapping) -> int:
    return int(s["n_chains"] or 1)


def _ensemble(s: Mapping) -> int:
    from tengri.inference.backends.mcmc._shared import _CHEES_DEFAULT_ENSEMBLE

    n = s["n_ensemble"]
    return _CHEES_DEFAULT_ENSEMBLE if n in (None, "auto") else int(n)


def _map(s, d):
    if "map_steps" in s:  # the population engine: Adam, one gradient per step
        return int(s["map_steps"])
    from tengri.inference.backends.map_dispatch import _OPTAX_OPTIMIZERS

    restarts = int(s["n_restarts"] or 1)
    optimizer = s["optimizer"]
    if not isinstance(optimizer, str) or optimizer in _OPTAX_OPTIMIZERS:
        return restarts * int(s["n_steps"])  # one gradient per step; may stop early
    return restarts * _lbfgs(s["n_steps"])


def _lbfgs(n_steps) -> int:
    """Evaluations of one L-BFGS search, which stops at convergence and not at its limit."""
    return min(int(n_steps), LBFGS_TYPICAL_STEPS) * MAP_EVALS_PER_STEP


def _laplace(s, d):
    """The MAP search (skipped when a start is given) and the value-only importance draws."""
    if "map_steps" in s:
        return int(s["map_steps"])
    search = 0 if s["init_from"] is not None else _lbfgs(s["n_map_steps"])
    return search + BATCHED_VALUE_WEIGHT * int(s["importance_draws"])


def _adapted(s, d):
    return _chains(s) * _draws(s) * ADAPTED_STEPS_PER_DRAW


def _fixed_leapfrog(s, d):
    return _chains(s) * _draws(s) * int(s["n_leapfrog_steps"])


def _hmc_is(s, d):
    return _fixed_leapfrog(s, d) + BATCHED_VALUE_WEIGHT * int(s["n_is_draws"])


def _one_per_draw(s, d):
    return _chains(s) * _draws(s)


def _ghmc(s, d):
    """MEADS warmup runs the whole ensemble; every transition is one gradient."""
    sampling = int(s["n_burnin"]) + int(s["n_samples"])
    return int(s["n_warmup"]) * _ensemble(s) + _chains(s) * sampling


def _chees(s, d):
    sampling = int(s["n_burnin"]) + int(s["n_samples"])
    transitions = int(s["n_warmup"]) * _ensemble(s) + _chains(s) * sampling
    return transitions * ADAPTED_STEPS_PER_DRAW


def _mclmc(s, d):
    """At least one gradient per step; these samplers have no burn-in setting."""
    return _chains(s) * (int(s["n_warmup"]) + int(s["n_samples"]))


def _smc(s, d):
    """One temperature rung, the least a run can take."""
    rung = int(s["n_particles"]) * int(s["n_mcmc_steps"]) * int(s["n_leapfrog_steps"])
    return _chains(s) * rung


def _raytrace(s, d):
    draws = int(s["n_burnin"]) + int(s["n_steps"])
    return int(s.get("n_chains") or 1) * draws * int(s["n_leapfrog_steps"])


def _elliptical_slice(s, d):
    updates = int(s["n_burnin"]) + int(s["n_samples"])
    return VALUE_ONLY_WEIGHT * SLICE_EVALS_PER_UPDATE * updates


def _nested(s, d):
    """``n_live`` replacements per e-fold of compression, each of ``num_inner_steps`` updates."""
    from tengri.inference.backends.evidence import _resolve_nss_settings

    # The runner spells its defaults as a preset; the population engine has none.
    n_live, *_ = _resolve_nss_settings(s.get("preset"), s["n_live"], None, None, None)
    updates = int(n_live) * NESTED_MIN_EFOLDS * int(s["num_inner_steps"] or d)
    return BATCHED_VALUE_WEIGHT * SLICE_EVALS_PER_UPDATE * updates


def _pathfinder(s, d):
    """The L-BFGS path and the value-only draws that estimate the ELBO at each point of it."""
    if "maxiter" not in s:  # the population engine: NUTS started from a Pathfinder fit
        return _adapted(s, d)
    steps = int(s["maxiter"])
    return steps * (MAP_EVALS_PER_STEP + BATCHED_VALUE_WEIGHT * int(s["n_elbo_draws"]))


def _gaussian_vi(s, d):
    return int(s["n_steps"]) * int(s["n_mc_samples"])


def _nifty_vi(s, d):
    """Conjugate-gradient steps of the mirrored residual draws; the KL steps come on top."""
    return int(s["n_iterations"]) * 2 * int(s["n_samples"]) * VI_CG_STEPS_PER_DRAW


#: One rule per registered method: ``(settings, n_dim) -> evaluations``.
_RULES: dict[str, Callable[[Mapping, int], float]] = {
    "map": _map,
    "laplace": _laplace,
    "pathfinder": _pathfinder,
    "nss": _nested,
    "mcmc_nuts": _adapted,
    "mcmc_dynamic_hmc": _adapted,
    "mcmc_hmc": _fixed_leapfrog,
    "mcmc_hmc_lowrank": _fixed_leapfrog,
    "hmc_is": _hmc_is,
    "mcmc_ghmc": _ghmc,
    "mcmc_chees": _chees,
    "mcmc_mclmc": _mclmc,
    "mcmc_adjusted_mclmc": _mclmc,
    "mcmc_barker": _one_per_draw,
    "mcmc_mala": _one_per_draw,
    "mcmc_smc": _smc,
    "mcmc_raytrace": _raytrace,
    "mcmc_ess": _elliptical_slice,
    "vi_fullrank": _gaussian_vi,
    "vi_meanfield": _gaussian_vi,
    "vi": _nifty_vi,
    "vi_nonlinear": _nifty_vi,
    "vi_nonlinear_fast": _nifty_vi,
    "vi_linear": _nifty_vi,
    "vi_linear_fast": _nifty_vi,
    "native_vi_nonlinear": _nifty_vi,
    "native_vi_linear": _nifty_vi,
}


def signature_defaults(fn: Callable) -> dict[str, Any]:
    """Return the defaults ``fn`` declares, by parameter name."""
    params = inspect.signature(fn).parameters.values()
    return {p.name: p.default for p in params if p.default is not inspect.Parameter.empty}


#: What each dispatcher name picks above the dimension threshold.
_HIGH_D_PICK = {"auto": "vi_nonlinear_fast", "mcmc": "mcmc_raytrace"}


def _concrete_method(method: str, n_dim: int) -> str:
    """Resolve ``"auto"`` and ``"mcmc"`` to the method ``Fitter.run`` picks at this dimension."""
    if method not in _HIGH_D_PICK:
        return method
    from tengri.parameters.defaults import get_mcmc_auto_d

    return "mcmc_nuts" if n_dim <= get_mcmc_auto_d() else _HIGH_D_PICK[method]


def _runner_settings(method: str, concrete: str) -> dict[str, Any]:
    """Defaults of a single-galaxy fit: the runner's signature, then ``defaults.toml``."""
    from tengri.inference._backend_registry import get_backend
    from tengri.parameters.defaults import get_inference_defaults

    wrapped: dict[str, Any] = {}
    if concrete in _WRAPPED:
        module, name = _WRAPPED[concrete].split(":")
        wrapped = signature_defaults(getattr(import_module(module), name))
    return {
        **wrapped,
        **signature_defaults(get_backend(concrete).runner),
        **get_inference_defaults(concrete),
        **get_inference_defaults(method),
    }


def likelihood_evaluations(
    method: str, kwargs: Mapping, *, n_dim: int, engine_defaults: Mapping | None = None
) -> int | None:
    """Return the likelihood evaluations one galaxy's fit makes, or ``None`` when unknown.

    Parameters
    ----------
    method : str
        Canonical method name.
    kwargs : Mapping
        The caller's settings; they win over every default.
    n_dim : int
        Number of sampled dimensions, which sets what ``"auto"`` and ``"mcmc"`` pick and the
        length of a nested-sampling update.
    engine_defaults : Mapping or None
        Defaults of the batch engine that runs the fit, when it is not the method's registered
        runner. They replace the runner's defaults and ``defaults.toml``, which the batch
        engines do not read.

    Returns
    -------
    int or None
        Evaluations in units of one value and gradient. ``None`` when the method has no rule
        or a setting its rule needs has no default, which must never be read as zero.
    """
    if engine_defaults is None:
        concrete = _concrete_method(method, n_dim)
    else:
        concrete = "mcmc_nuts" if method == "mcmc" else method  # the batch engines pin NUTS
    rule = _RULES.get(concrete)
    if rule is None:
        return None
    if engine_defaults is None:
        engine_defaults = _runner_settings(method, concrete)
    settings = {**engine_defaults, **kwargs}
    settings |= {new: settings[old] for old, new in _FLAT_SPELLING.items() if old in settings}
    try:
        return round(rule(settings, n_dim))
    except KeyError:
        return None
