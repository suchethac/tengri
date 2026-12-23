# SPDX-License-Identifier: BSD-3-Clause
"""Shared post-processing utilities for all inference backends.

Every sampler needs the same three operations after collecting samples:
convert flat unbounded positions → physical dicts, summarize with a
point estimate, and optionally warm-start from a MAP.  Centralizing
them here removes ~50 duplicated blocks across the backends.
"""

from __future__ import annotations

import logging
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from threading import Lock
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from jax import Array

logger = logging.getLogger(__name__)

_MAP_INIT_STEPS = 1000
#: Restarts the MCMC MAP-init seed escalates to when its single start fails the
#: stationarity certificate. The standardized prior is genuinely uniform, so one
#: start can land in a poor basin; keep-best over this many seeds all chains.
_MAP_INIT_RESTARTS = 8

_NIFTY_DRAW_METHODS = ("jit", "blackjax", "nifty", "linear")
#: ``posterior_method`` values each VI runner serves. ``"linear"`` is the older spelling of
#: ``"nifty"`` on the full NIFTy path; ``"nonlinear"`` is a geoVI-curved draw, which only the
#: fast NIFTy runner and the native runner implement.
POSTERIOR_METHODS = {
    "run_nifty_vi": _NIFTY_DRAW_METHODS,
    "run_nifty_fast_vi": ("jit", "nonlinear", "blackjax", "nifty"),
    "run_native_vi": ("jit", "nonlinear", "blackjax"),
    "Fitter._draw_posterior_samples": _NIFTY_DRAW_METHODS,
}


def check_posterior_method(posterior_method: Any, runner: str) -> None:
    """Refuse a ``posterior_method`` the runner does not serve.

    Parameters
    ----------
    posterior_method : Any
        The value the caller passed.
    runner : str
        Key of :data:`POSTERIOR_METHODS`: the runner or dispatcher about to draw.

    Raises
    ------
    ParameterError
        If ``posterior_method`` is not one of the runner's values; the message lists them.
    """
    valid = POSTERIOR_METHODS[runner]
    if posterior_method not in valid:
        from tengri.config.exceptions import ParameterError

        raise ParameterError(
            f"posterior_method={posterior_method!r} is not valid for {runner}. "
            f"Valid values: {list(valid)}."
        )


# Bound the cache so a long session iterating over many fitters does not
# accumulate compiled vmaps unboundedly. LRU-evict on insert.
_VMAP_TO_PHYSICAL_CACHE: OrderedDict = OrderedDict()
_VMAP_TO_PHYSICAL_CACHE_LOCK = Lock()
_VMAP_TO_PHYSICAL_CACHE_MAX = 8


def _vmap_samples_to_physical(
    samples: Array,
    unravel_fn: Callable[[Array], dict],
    to_physical_fn: Callable[[dict], dict],
) -> dict[str, Array]:
    """Convert a batch of flat unbounded samples to physical parameter dicts.

    The compiled vmap is cached keyed on the owning fitter's
    ``compile_signature()`` and ``n_dim``. Keying on the object identity
    missed for every galaxy (one Fitter each) and held up to eight Fitters
    alive. The signature carries the model's physics, so two fitters that
    share it convert identically; the data is not part of the conversion.
    Without this cache every ``Fitter.run`` re-traces and recompiles the
    conversion (~700 ms photometry, more on spec).
    """
    owner = getattr(to_physical_fn, "__self__", None)
    fitter = getattr(owner, "fitter", owner)  # InferenceContext wraps its Fitter
    compile_signature = getattr(fitter, "compile_signature", None)
    if compile_signature is None:
        # No bound-method fitter → can't cache safely; fall back to per-call vmap.
        return jax.vmap(lambda p: to_physical_fn(unravel_fn(p)))(samples)

    n_dim = int(samples.shape[-1])
    key = (compile_signature(), n_dim)
    with _VMAP_TO_PHYSICAL_CACHE_LOCK:
        cached = _VMAP_TO_PHYSICAL_CACHE.get(key)
        if cached is None:
            # Capture the unravel_fn closure from THIS call; structurally
            # equivalent to any future unravel_fn for the same fitter.
            unravel_captured = unravel_fn
            to_phys_captured = to_physical_fn

            @jax.jit
            def _convert_one(flat_pos: Array) -> dict[str, Array]:
                return to_phys_captured(unravel_captured(flat_pos))

            cached = jax.vmap(_convert_one)
            _VMAP_TO_PHYSICAL_CACHE[key] = cached
            while len(_VMAP_TO_PHYSICAL_CACHE) > _VMAP_TO_PHYSICAL_CACHE_MAX:
                _VMAP_TO_PHYSICAL_CACHE.popitem(last=False)
        else:
            _VMAP_TO_PHYSICAL_CACHE.move_to_end(key)
    return cached(samples)


def _clear_vmap_to_physical_cache() -> None:
    """Drop the cached vmap conversions (called by ``tengri.gc()``)."""
    with _VMAP_TO_PHYSICAL_CACHE_LOCK:
        _VMAP_TO_PHYSICAL_CACHE.clear()


def _mean_params(samples_phys: dict[str, Array]) -> dict[str, Array]:
    """Return per-parameter posterior means."""
    return {k: jnp.mean(v, axis=0) for k, v in samples_phys.items()}


def _data_fingerprint(fitter: Any) -> str:
    """Content hash of the observations this fitter was constructed against.

    The MAP cache lives in a per-model namespace keyed on the model object,
    which says nothing about the data. Reusing one model across a catalog,
    the ordinary loop, then hands every galaxy the first galaxy's MAP as its
    starting point (issue #1529). Hashing the data separates targets while
    keeping the intended win: a genuine refit of the same target still hits,
    including across sessions, because this keys on content and not identity.

    Derived from every Fitter attribute under
    ``tengri.inference._engine_policy.FINGERPRINT_POLICY``: exactly the
    six data rows (``data``, ``noise``, ``data_mask``, ``presence``, ``spec_presence``,
    ``_runtime_redshift``) are hashed by content; every other Fitter
    attribute is excluded there as structure, already covered by
    ``tengri.inference._engine_policy.ENGINE_POLICY`` (see that module's
    docstring for the full complementarity rule). A per-galaxy
    ``_line_flux_override`` (set from ``Fitter(..., line_flux_data=...)``)
    is excluded as a row -- its schema is structure -- but its flux/error
    VALUES ride the key's tail, so two Fitters with identical photometry
    but different line-flux values no longer collide on the cached MAP /
    adaptation (#4138).

    Parameters
    ----------
    fitter : Fitter
        Fitter whose ``data``/``noise`` (and optional mask, presence and
        runtime redshift) identify the target.

    Returns
    -------
    str
        Hex digest, process-stable (BLAKE2b, not Python's per-process-salted
        ``hash()``). Cost is linear in the data bytes, negligible beside the
        thousands of forward passes a MAP run would otherwise repeat.
    """
    from tengri._cache_keys import array_key, derive_key, stable_digest
    from tengri.inference._engine_policy import FINGERPRINT_POLICY, FINGERPRINT_VERSION

    override = getattr(fitter, "_line_flux_override", None)
    tail = (array_key(override.fluxes), array_key(override.errors)) if override is not None else ()
    # #4177: params_override values ride the fingerprint tail so that two Fitters
    # with identical data but different per-fit Fixed-param overrides (e.g. dust_Rv) no
    # longer collide on the MAP-init cache.
    params_override_tail = getattr(fitter, "_params_override_key", lambda: None)()
    if params_override_tail is not None:
        tail = (*tail, params_override_tail)
    key = derive_key(fitter, FINGERPRINT_POLICY, version=FINGERPRINT_VERSION, tail=tail)
    return stable_digest(repr(key).encode())


class _ParamsShim:
    """Minimal posterior-like wrapper so a plain mapping can seed a fit."""

    __slots__ = ("params",)

    def __init__(self, params):
        self.params = params


#: Slack on a prior edge, relative to the larger finite edge (to the edge itself for a
#: logarithmic prior): a fit that ended on a bound comes back a few float32 ulps outside it
#: (``Uniform(0, 2)`` returns -1.2e-7 at its lower edge).
_START_BOUND_RTOL = 1e-5


def _check_start_values(spec: Any, params: Mapping, names: Iterable[str]) -> None:
    """Refuse a non-finite or out-of-prior starting value for any of ``names``."""
    from tengri.config.exceptions import ParameterError
    from tengri.parameters.priors import LogNormal, LogUniform

    for name in names:
        value = np.asarray(params[name], dtype=float)
        prior = spec.get_distribution(name)
        lo, hi = (float(edge) for edge in prior.bounds)
        span = max(abs(edge) for edge in (lo, hi, 0.0) if np.isfinite(edge))
        # Rounding scales with the range, but in a logarithmic prior with each edge itself.
        is_log = isinstance(prior, (LogNormal, LogUniform))
        slack_lo, slack_hi = (_START_BOUND_RTOL * (abs(e) if is_log else span) for e in (lo, hi))
        # A start at or below zero is NaN wherever the prior is positive and logarithmic.
        below = np.any(value < lo - slack_lo) or (lo > 0 and np.any(value <= 0))
        above = np.any(value > hi + slack_hi)
        if below or above or not np.all(np.isfinite(value)):
            raise ParameterError(
                f"init_from starts {name!r} at {params[name]}, but the prior allows finite "
                f"values in [{lo:g}, {hi:g}]. Choose a starting value inside the prior."
            )


def _as_posterior_like(fitter: Any, init_from: Any) -> Any:
    """Accept a starting point as either a posterior-like object or a mapping.

    ``init_from`` reached ``_unbounded_from_posterior`` directly, which reads
    ``.params`` off it, so the obvious spelling -- a dict of the parameters you
    want to start at -- died on ``AttributeError: 'dict' object has no
    attribute 'params'``, a message about this function's internals rather than
    about what the caller passed. Every other parameter surface in tengri
    (``predict``, ``predict_photometry``, ``spec.get_fixed_values``) takes a
    plain ``dict[str, float]``; this one is now no exception (issue #1854).

    Every method validates its start here, and a result object follows the same
    rules as a mapping (issue #4085). They match what the conversion consumes.
    ``Fitter._unbounded_from_posterior`` reads only the *free* names and starts
    any it does not find at the standardized ``0.0`` -- the prior center -- so:

    * **Fixed parameters are accepted and ignored.** A ``Posterior.params``
      carries them, and ``dict(map_result.params)`` is the obvious thing to
      hand back; refusing those keys would reject the commonest input.
    * **A partial mapping is accepted**, with every unnamed free parameter
      starting at its prior center. That is pre-existing behavior, not a new
      promise -- seeding two of seven axes and leaving five at the center is a
      legitimate but *weak* start, and mixing may suffer accordingly.
    * **An unrecognized name is refused.** Silently ignoring a misspelled key
      would start that axis somewhere the caller did not choose while the fit
      looked perfectly healthy -- the failure mode
      ``approx.get("n_subbnads", 0)`` already cost this codebase once.
    * **A start naming no free parameter at all is refused**, because it
      cannot move the starting point and is therefore always a mistake.
    * **A non-finite value, or one outside the prior, is refused** for a free
      parameter. Standardizing it gives NaN or silently clips it to the edge.

    Parameters
    ----------
    fitter : Fitter
        Supplies the free and fixed parameter names for validation.
    init_from : Mapping or posterior-like
        Starting point. A mapping is wrapped; anything exposing ``.params``
        (a :class:`~tengri.inference.posterior.Posterior`, a MAP result) is
        returned unchanged once its ``.params`` pass the same checks.

    Returns
    -------
    posterior-like
        An object with a ``.params`` mapping.

    Raises
    ------
    ParameterError
        If the start names an unrecognized parameter, names no free parameter,
        gives a free parameter a non-finite or out-of-prior value, or if
        ``init_from`` is neither a mapping nor posterior-like.
    """
    from tengri.config.exceptions import ParameterError

    params = init_from if isinstance(init_from, Mapping) else getattr(init_from, "params", None)
    if isinstance(params, Mapping):
        # In latent mode the physical pair stands for the latents (#3871): derive them first.
        from tengri.components.stellar.sfh._latent_declining_exp import (
            declining_exp_latents_from_physical,
        )
        from tengri.components.stellar.sfh.registry import PHYSICAL_DECLINING_EXP_NAMES

        converted = declining_exp_latents_from_physical(params, fitter.spec)
        derived = converted is not params
        if derived:
            params = converted
            init_from = _ParamsShim(dict(converted))
        free = list(getattr(fitter.spec, "free_params", ()))
        try:
            fixed = set(fitter.spec.get_fixed_values())
        except (AttributeError, TypeError, ValueError):
            fixed = set()
        # ``Fitter._to_physical`` publishes the stochastic field under both names.
        known = {*fitter.spec.all_params, *fixed, "psd_xi", "sfh_field_xi"}
        if derived:
            known.update(PHYSICAL_DECLINING_EXP_NAMES)
        known.update(getattr(fitter, "_eline_amplitude_names", None) or ())

        unknown = sorted(name for name in params if name not in known)
        if unknown:
            raise ParameterError(
                f"init_from names {len(unknown)} parameter(s) this model does not "
                f"have: {unknown}. Free parameters are: {free}. A starting point "
                "for a name the model never reads would be silently ignored, so "
                "it is refused here instead."
            )
        supplied = [name for name in free if name in params]
        if not supplied:
            raise ParameterError(
                "init_from names no free parameter, so it cannot move the "
                f"starting point. Free parameters are: {free}."
            )
        missing = [name for name in free if name not in params]
        if missing:
            # Legal, but weak, and invisible otherwise: those axes start at the
            # prior center while the fit reports nothing unusual. A two-of-seven
            # seed has been measured mixing to split R-hat ~1e15 on this path.
            warnings.warn(
                f"init_from seeds {len(supplied)} of {len(free)} free parameters; "
                f"{missing} will start at the prior center. Partial starts mix "
                "poorly, check split R-hat, or pass every free parameter (a MAP "
                "result supplies them all).",
                UserWarning,
                stacklevel=3,
            )
        _check_start_values(fitter.spec, params, supplied)
        return _ParamsShim(dict(params)) if params is init_from else init_from

    raise ParameterError(
        f"init_from must be a mapping of parameter values or a result with a "
        f".params attribute, not {type(init_from).__name__}. Pass a dict like "
        "{'dust_tau_bc': 0.3}, or the result of "
        "forward.fit(..., method='map', key=key)."
    )


def _maybe_map_init(
    fitter: Any,
    key: Array,
    init_from: Any,
    verbose: bool,
    n_map_steps: int = _MAP_INIT_STEPS,
) -> tuple[dict, Array]:
    """Return (init_params_unbounded, updated_key).

    Resolution order:

    1. Explicit ``init_from`` from caller, converted to unbounded.
    2. Cached MAP point on the model, **if it was fit to this same data**
       (populated by a previous fit or by :meth:`Fitter.load_cache`), used
       directly, no fresh MAP run.
    3. Run a short MAP optimization to find a good starting point.
       Caches the result so subsequent calls / sessions can skip step 3.

    Step 2 is gated on :func:`_data_fingerprint`. Without that gate a loop that
    reuses one model across a catalog silently starts every galaxy from the
    first galaxy's MAP, which killed six of eight NUTS fits with R-hat up to
    10.74 and zero divergences (issue #1529).
    """
    if init_from is not None:
        return fitter._unbounded_from_posterior(_as_posterior_like(fitter, init_from)), key

    # Cached MAP point (from a prior fit or load_cache) for THIS data?

    from tengri.inference._model_cache import _default_owner as _model_cache_owner

    # Advance the key before branching, so a cache hit and a cache miss hand the
    # sampler the same stream. Previously the hit returned ``key`` untouched
    # while the miss returned it split for the MAP run, which made the chain
    # depend on whether a *previous* fit had happened to populate the cache,
    # invisible to the caller, and enough to give two identical ``fit`` calls
    # with one ``key`` different posteriors.
    key, map_key = jax.random.split(key)

    mc = _model_cache_owner.get_or_compile_model(fitter.model)
    fingerprint = _data_fingerprint(fitter)
    cached_map = mc.get("map_params_physical")
    if cached_map is not None and mc.get("map_data_fingerprint") != fingerprint:
        # Same model, different target: the cached point belongs to another
        # galaxy and would seed this fit somewhere its sampler may not recover
        # from. Fall through to a fresh MAP.
        cached_map = None
    if cached_map is not None:
        # Build a minimal posterior-like shim to reuse _unbounded_from_posterior.
        class _Shim:
            def __init__(self, params):
                self.params = params

        if verbose:
            print("  MAP initialization: reusing cached MAP point")
        return fitter._unbounded_from_posterior(_Shim(cached_map)), key

    # Pre-warm: one eager forward call resolves a tracing pathology in
    # ``Uniform.unstandardize`` that crashes the MAP-init JIT trace on
    # models whose forward pass has never been exercised in Python (e.g.
    # ``Fitter(model, flux_from_disk, noise).run('mcmc_hmc')`` with no
    # prior ``model.predict_photometry(...)`` or ``model.mock(...)``).
    # See issue #262 for the narrow reproducer and traceback.
    _prewarm_forward(fitter)
    if verbose:
        print(f"  MAP initialization ({n_map_steps} steps)...")
    map_result = _sampler_map_start(fitter, map_key, n_map_steps)
    # Cache the physical MAP params so future runs/sessions skip MAP. Stamped
    # with the data it was fit to, so it can never be reused for another target.
    mc["map_params_physical"] = {k: jnp.asarray(v) for k, v in map_result.params.items()}
    mc["map_data_fingerprint"] = fingerprint
    init_params = fitter._unbounded_from_posterior(map_result)
    if verbose:
        print(f"  MAP init done (loss={map_result.diagnostics['final_loss']:.2f})")
    return init_params, key


def _sampler_map_start(fitter: Any, key: Array, n_steps: int):
    """Run one MAP start; escalate to ``_MAP_INIT_RESTARTS`` starts only if it fails.

    The single start is accepted when its stationarity certificate passes
    (``map_converged``). A start that fails the certificate, or raises
    ``NonFiniteGradientError``, reruns through the same ``run_map`` with the restart
    count, which keeps the best finite start. The escalation is logged at INFO.
    """
    from tengri.config.exceptions import NonFiniteGradientError

    try:
        result = fitter._run_map(key=key, n_steps=n_steps, n_restarts=1, verbose=False)
    except NonFiniteGradientError as error:
        reason = f"the single start raised {type(error).__name__}"
    else:
        if result.diagnostics.get("map_converged"):
            return result
        reason = (
            "the single start failed its stationarity certificate "
            f"(Newton decrement {result.diagnostics.get('map_decrement')})"
        )
    logger.info("MAP initialization escalated to %d restarts: %s", _MAP_INIT_RESTARTS, reason)
    return fitter._run_map(key=key, n_steps=n_steps, n_restarts=_MAP_INIT_RESTARTS, verbose=False)


def _prewarm_forward(fitter: Any) -> None:
    """Run one eager forward pass to materialize lazy unbounded→physical state.

    Hit by issue #262: when ``Fitter`` is constructed against externally
    sourced data (e.g. ``np.load(npz)``) and the model has never had a
    Python-side forward pass on it, the first JIT trace through
    ``Uniform.unstandardize`` keeps a traced array escaping into
    ``float()``. Calling ``predict_photometry`` once eagerly before
    JIT tracing materializes the relevant arrays and resolves the
    leak. Best-effort: if the call fails for any other reason, the failure is
    logged at DEBUG level with its traceback and the real path raises.
    """
    try:
        sample_params = {}
        for name in fitter._free_names:
            dist = fitter.spec.get_distribution(name)
            if hasattr(dist, "low") or hasattr(dist, "lo"):
                lo = getattr(dist, "low", getattr(dist, "lo", 0.0))
                hi = getattr(dist, "high", getattr(dist, "hi", 1.0))
                sample_params[name] = float(0.5 * (lo + hi))
            elif hasattr(dist, "mean"):
                sample_params[name] = float(dist.mean)
            else:
                sample_params[name] = 0.0
        for name, value in fitter._fixed_values.items():
            sample_params[name] = float(value)
        fitter.model.predict_photometry(sample_params)
    except (
        ArithmeticError,
        AttributeError,
        KeyError,
        NotImplementedError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        # Pre-warm is a soft guarantee; the real path will surface
        # any genuine failure with a richer traceback.
        logger.debug("Forward pre-warm skipped", exc_info=True)
