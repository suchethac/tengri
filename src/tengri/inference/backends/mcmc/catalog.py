# SPDX-License-Identifier: BSD-3-Clause
"""Vectorized per-galaxy MCMC engine for :class:`~tengri.inference.catalog_fitter.CatalogFitter`.

Catalog fitting wants *sampled* per-galaxy posteriors, not a single point
estimate or a variational approximation: each galaxy is an independent,
low-dimensional target that is cheap to sample properly. This module builds a
single ``run_one(init_flat, key, data, noise)`` callable that runs BlackJAX
window adaptation **plus** sampling for one galaxy entirely inside JIT, so
``jax.lax.map(run_one, ..., batch_size=K)`` executes K galaxies' NUTS/HMC
chains in parallel on the accelerator while the compiled program stays O(1) in
the catalog size N.

The forward model (log-posterior) is identical across galaxies. Its large shared
inputs (SSP grid, template data, fixed values, threaded through
``data_args["_jit_inputs"]``) are passed to every call as the ``shared`` argument,
so the compiled program takes them as inputs and embeds no copy of them; only each
galaxy's observed ``data`` / ``noise`` vary per ``lax.map`` step. This mirrors the
native-VI catalog engine in :mod:`tengri.inference.backends.vi.native`.

Unlike :func:`tengri.inference.backends.mcmc.nuts.run_nuts`, warmup is run
**per galaxy** (each galaxy adapts its own step size and mass matrix), which is
the statistically correct choice for a catalog of galaxies with different SEDs
and therefore different posterior geometries.

Three adaptation conventions exist in this codebase, and they must not be
conflated
--------------------------------------------------------------------------
1. **Per-galaxy adaptation inside the vmap** — what this module does, for all
   three samplers it carries. Each lane adapts to its own posterior.
2. **One adaptation on the first galaxy, reused for all** —
   the removed ``Fitter.fit_batch``. Cheaper, and *wrong for a catalog*: every
   galaxy's step size would then be a function of whichever galaxy happened to
   be first, so its posterior would depend on batch composition.
3. **Adaptation across a chain ensemble** — ChEES (and MEADS). This is a third
   axis, not a replacement for the first: the ensemble is
   **chains-within-galaxy**, so convention 1 still holds and the ensemble sits
   *inside* each lane. See
   ``_shared._resolve_chees_ensemble`` for
   why an ensemble spanning galaxies is refused.

Convention 1 is a real lock-step hazard for NUTS and is **not** one for ChEES,
and the difference is structural rather than a matter of degree. NUTS's window
adaptation scans a kernel whose per-step cost is a data-dependent
``lax.while_loop`` tree doubling, so a vmapped batch pays the deepest tree any
lane asks for, at every step, throughout warmup. ChEES's adaptation is a
fixed-length scan of ``n_warmup`` steps, each bounded statically by
``max_leapfrog_steps``; lanes may differ in their adapted ``L``, so the batch
still runs to the widest lane, but that width is a compile-time constant rather
than ``2**depth``. ``bench/reports/2026-08-31_catalog_batched_samplers.md``
measures both.
"""

from __future__ import annotations

import math
import weakref

import jax
import jax.numpy as jnp
import jax.scipy.linalg

from tengri.config.exceptions import ConfigError
from tengri.inference.backends.mcmc._shared import (
    _CHEES_JITTER_SCALE,
    _CHEES_LEARNING_RATE,
    _MEADS_JITTER_SCALE,
    _MEADS_MIN_CHAINS_PER_FOLD,
    DEFAULT_MAX_NUM_DOUBLINGS,
    _chees_scan,
    _get_flat_logdensity,
    _resolve_chees_ensemble,
    ghmc_catalog_scan,
)
from tengri.inference.likelihoods.gaussian import inv_noise_std
from tengri.inference.preconditioning import (
    MAX_METRIC_CONDITION,
    PRECONDITION_MAX_DIM,
    PRIOR_METRIC_FLOOR,
    _resolve_whitening_strength,
    traced_metric_conditioning,
    traced_preconditioner,
)
from tengri.inference.sampling.chains import jittered_starts
from tengri.inference.sampling.families import DENSE_FAMILIES, run_chain_family
from tengri.inference.sampling.target import pilot_whitening, whiten_logdensity

#: Cache of preconditioned log-densities, keyed by ``(base_fn, strength)``.
#:
#: Not an optimization -- a correctness requirement for the warm path. The scan
#: cores in ``_shared`` take ``logdensity_fn_2arg`` as a **static** argument, so
#: JAX keys their compilation on function *identity*. ``_get_flat_logdensity``
#: caches the base function on the Model for exactly that reason; a wrapper built
#: fresh inside every ``build_catalog_mcmc_engine`` call would be a new object
#: every time and would re-trace the whole sampler on every catalog fit, turning
#: the "warm" call back into a cold one. The key's first element is already
#: model-cached, so this cannot grow without bound.
_PRECOND_LOGDENSITY_CACHE: dict = {}

#: Adaptation-ensemble width for a *catalog* ChEES fit.
#:
#: Deliberately below the single-fit
#: ``_shared._CHEES_DEFAULT_ENSEMBLE`` of 32,
#: and the reason is arithmetic rather than taste. The ensemble is
#: chains-within-galaxy, so it is an *inner* axis under the galaxy vmap: a
#: catalog cell at ``chunk_size=K`` carries ``K * n_ensemble`` live
#: chains through every adaptation step. At K = 128 an ensemble of 32 is 4096
#: concurrent chains for adaptation alone, which is a VRAM question before it is
#: a statistics one. 8 is the smallest power of two comfortably above
#: ``_shared._CHEES_MIN_ENSEMBLE`` (4), the
#: floor below which the cross-chain centered positions ChEES differentiates
#: collapse toward zero and the trajectory length stops adapting.
#:
#: This is a **default, not a cap**: pass ``n_ensemble=`` to ``run`` to raise it,
#: and expect the VRAM to scale with ``K * n_ensemble``.
CATALOG_CHEES_ENSEMBLE = 8

#: ADAM steps for the per-galaxy MAP warm start. 300 matches the single-fit
#: default in :func:`~tengri.inference.backends.map_dispatch.run_map`.
DEFAULT_MAP_INIT_STEPS = 300

#: Learning rate for that warm start, in the standardized (N(0,1)-prior) space
#: the flat vector lives in, so one value suits every parameter.
DEFAULT_MAP_INIT_LR = 0.05

#: Default number of superchains for the MEADS ("ghmc") catalog sampler.
#:
#: Each superchain shares one starting position across its chains, so the chains of
#: different superchains are independent of one another and nested R-hat can compare
#: them. Eight superchains of four chains each is the smallest layout that gives a
#: between-superchain estimate with a usable number of degrees of freedom.
GHMC_DEFAULT_SUPERCHAINS = 8

#: Default MEADS fold count K for the ("ghmc") catalog sampler, as in ``run_ghmc``.
GHMC_DEFAULT_FOLDS = 4

#: Whitening exponent of the ghmc catalog sampler when ``precondition`` is None: full
#: whitening at the MAP, the first coordinates of the MEADS schedule.
GHMC_WHITENING_STRENGTH = 1.0

#: Fraction of the MEADS warmup after which the sampled coordinates are re-estimated from the
#: ensemble. The first half adapts in the MAP-whitened coordinates; the second half adapts in
#: the coordinates of the ensemble's own covariance.
GHMC_DEFAULT_REWHITEN_AT = 0.5

#: Smallest number of MEADS chains per fold, per sampled coordinate. A fold's standard
#: deviation becomes the next fold's momentum scale, so one outlying chain in a fold of
#: fewer than this many per coordinate sets that scale.
GHMC_MIN_CHAINS_PER_FOLD_PER_DIM = 2

#: Default total chains for the ghmc catalog sampler before the per-dimension rule applies.
GHMC_DEFAULT_CHAINS = 32


def ghmc_default_chains(n_dim, n_superchains=GHMC_DEFAULT_SUPERCHAINS, n_folds=GHMC_DEFAULT_FOLDS):
    """Return the smallest default MEADS ensemble that satisfies the chains-per-fold rule.

    Parameters
    ----------
    n_dim : int
        Number of sampled coordinates D.
    n_superchains : int
        Number of superchains; the result is a multiple of it.
    n_folds : int
        MEADS fold count K; the result is a multiple of it.

    Returns
    -------
    int
        The smallest multiple of ``lcm(n_superchains, n_folds)`` that is at least
        ``max(GHMC_DEFAULT_CHAINS, 2 * D * n_folds)``.
    """
    unit = math.lcm(int(n_superchains), int(n_folds))
    need = max(GHMC_DEFAULT_CHAINS, GHMC_MIN_CHAINS_PER_FOLD_PER_DIM * int(n_dim) * int(n_folds))
    return -(-need // unit) * unit


def ghmc_ensemble_size(n_dim, n_chains, n_superchains=None, n_folds=None):
    """Return how many chains the ghmc catalog engine runs and returns per galaxy.

    Parameters
    ----------
    n_dim : int
        Number of sampled coordinates D.
    n_chains : int
        Requested chains, a minimum.
    n_superchains, n_folds : int or None
        MEADS geometry. When either is given the ensemble is exactly ``n_chains`` and the
        counts are validated by the engine; otherwise the defaults apply.

    Returns
    -------
    int
        ``n_chains`` for an explicit geometry; else the smallest multiple of
        ``lcm(n_superchains, n_folds)`` that is at least ``n_chains`` and
        :func:`ghmc_default_chains`. Every one of these chains is returned.
    """
    n_chains = max(1, int(n_chains))
    if n_superchains is not None or n_folds is not None:
        return n_chains
    n_superchains, n_folds = GHMC_DEFAULT_SUPERCHAINS, GHMC_DEFAULT_FOLDS
    unit = math.lcm(n_superchains, n_folds)
    return max(ghmc_default_chains(n_dim, n_superchains, n_folds), -(-n_chains // unit) * unit)


def ghmc_superchain_starts(init_flat, key, n_chains, n_superchains, jitter_scale):
    """Return the MEADS ensemble's starting positions, one distinct draw per superchain.

    Parameters
    ----------
    init_flat : array_like, shape (D,)
        Seed position in the latent space [dimensionless].
    key : PRNGKey
        The key of :func:`~tengri.inference.sampling.chains.jittered_starts`, the one start
        rule of every sampler; the superchain starts are its ``n_superchains`` rows.
    n_chains : int
        Total number of chains, a multiple of ``n_superchains``.
    n_superchains : int
        Number of distinct starting positions.
    jitter_scale : float
        Dispersion of the starts about ``init_flat`` [dimensionless].

    Returns
    -------
    ndarray, shape (n_chains, D)
        Starts ordered superchain-major: each block of ``n_chains // n_superchains``
        consecutive rows shares one start.

    Notes
    -----
    **JIT/vmap-compatible**: the output shape depends only on the static counts.
    """
    starts = jittered_starts(init_flat, key, n_superchains, jitter_scale)
    return jnp.repeat(starts, n_chains // n_superchains, axis=0)


def _check_ghmc_counts(n_chains, n_superchains, n_folds):
    """Refuse chain counts that do not split evenly into superchains and MEADS folds."""
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if n_superchains < 1 or n_chains % n_superchains:
        raise ValueError(
            f"n_chains={n_chains} must be a multiple of n_superchains={n_superchains}: every "
            "superchain shares one start, so each must hold the same number of chains."
        )
    if n_chains % n_folds:
        raise ValueError(f"n_chains={n_chains} must be a multiple of the MEADS n_folds={n_folds}.")
    if n_chains // n_folds < _MEADS_MIN_CHAINS_PER_FOLD:
        raise ValueError(
            f"n_chains={n_chains} gives {n_chains // n_folds} chains per fold across "
            f"n_folds={n_folds}; MEADS needs at least {_MEADS_MIN_CHAINS_PER_FOLD} per fold "
            "to estimate its adaptation."
        )


def _check_ghmc_chains_per_fold(n_chains, n_folds, n_dim):
    """Refuse a MEADS ensemble with fewer than ``2 D`` chains per fold."""
    per_fold = n_chains // n_folds
    minimum = GHMC_MIN_CHAINS_PER_FOLD_PER_DIM * n_dim
    if per_fold < minimum:
        raise ConfigError(
            f"n_chains={n_chains} gives {per_fold} chains per fold across n_folds={n_folds}, "
            f"below the {minimum} (2 per sampled coordinate, D={n_dim}) that MEADS needs: one "
            "outlying chain sets the next fold's momentum scale, and with so few chains per "
            "fold that scale runs away and the step size collapses. "
            f"Pass n_chains >= {minimum * n_folds} (the default for this problem is "
            f"{ghmc_default_chains(n_dim, GHMC_DEFAULT_SUPERCHAINS, n_folds)}), or lower n_folds."
        )


def _make_substitute(fitter, thread_redshift: bool, thread_line_fluxes: bool):
    """Build the per-galaxy ``data_args`` substitution used by every catalog kernel.

    Substituting this galaxy's data into the shared template is what keeps the
    log-posterior receiving exactly the pytree it was built for: the shared
    ``_jit_inputs`` (SSP grid, templates) arrive as the ``shared`` argument and
    only the observation varies per ``lax.map`` step. It lives in one place so the
    MAP warm start and the sampler cannot disagree about what a galaxy's data is.

    Parameters
    ----------
    fitter : Fitter
        The shared template. Its data type says which entries of a galaxy's presence are
        photometric bands and which are spectrum pixels.
    thread_redshift, thread_line_fluxes : bool
        Build-time Python bools, so the branches resolve during tracing: the
        per-galaxy ``redshift`` (#1337) and line-flux arrays (#1480) only reach
        ``data_args`` for catalogs that actually supply them.

    Returns
    -------
    callable
        ``(data, noise, presence, redshift, line_flux_obs, line_flux_err, shared) -> dict``.

    Notes
    -----
    **JIT/vmap-compatible.**
    """

    n_bands = {"photometry": None, "spectroscopy": 0}.get(fitter.data_type, "joint")
    if n_bands == "joint":
        n_bands = fitter.model.observation.n_data_phot

    def substitute(data, noise, presence, redshift, line_flux_obs, line_flux_err, shared):
        data_args = dict(shared)
        data_args["data"] = data
        data_args["noise"] = noise
        data_args["sqrt_noise_inv"] = inv_noise_std(noise)
        # Per-galaxy presence (0/1): the bands, then the spectrum pixels. The template
        # carries spec_presence when any galaxy of the catalog has an absent pixel.
        if n_bands != 0:
            data_args["presence"] = presence[:n_bands]
        if "spec_presence" in shared:
            data_args["spec_presence"] = presence[n_bands:]
        if thread_redshift:
            data_args["redshift"] = redshift
        if thread_line_fluxes:
            data_args["line_flux_obs"] = line_flux_obs
            data_args["line_flux_err"] = line_flux_err
        return data_args

    return substitute


def _preconditioned_logdensity(log_posterior_flat_2arg, strength):
    """Return a cached ``log_p(zeta, (A, data_args))`` for one whitening strength.

    The transform ``A`` arrives as the first element of the ``data_args`` pytree
    rather than as a Python closure, and that is the change that lets the metric
    cross the catalog seam at all.

    ``A`` is **per galaxy** -- it is the Cholesky factor of ``J^T N^-1 J + I``
    built at *that* galaxy's MAP from *that* galaxy's noise -- so it has a galaxy
    axis and has to ride the same ``lax.map`` batching as ``data`` and ``noise``.
    A closure-captured ``A``, which is what :meth:`LinearPreconditioner.wrap` and
    therefore :func:`prepare_preconditioning` produce, is a *static* value from
    JAX's point of view: one matrix shared by every lane. There is no shape for
    that to take. The only per-galaxy matrix is a traced one, and the traced
    arguments the scan cores in ``_shared`` accept are exactly ``init_flat``,
    the keys, and ``data_args``.

    Tupling it onto ``data_args`` rather than adding a dict key is deliberate:
    every function in ``_shared`` treats ``data_args`` as opaque and only ever
    forwards it to ``logdensity_fn_2arg``, so a tuple passes through untouched,
    whereas an extra dict key would reach the model's own jitted log-density and
    change the pytree it was built for.

    Parameters
    ----------
    log_posterior_flat_2arg : callable
        ``log_p(xi, data_args)``, the model-cached flat log-posterior.
    strength : float
        Whitening exponent, static. Part of the cache key: a density wrapped at
        one strength is not the one another strength would give, and the failure
        would be silent (#1442).

    Returns
    -------
    callable
        ``log_p(zeta, (A, data_args)) -> scalar``, stable across calls.
    """
    key = (log_posterior_flat_2arg, float(strength))
    cached = _PRECOND_LOGDENSITY_CACHE.get(key)
    if cached is None:

        def log_posterior_precond_2arg(zeta, precond_args):
            """Log posterior in whitened coordinates: ``log p(A @ zeta)``.

            The constant ``log|det A|`` is dropped, as in
            :meth:`LinearPreconditioner.wrap`: the map is linear, so it shifts
            the log-density by a constant and leaves the sampled distribution
            untouched.
            """
            matrix, data_args = precond_args
            return log_posterior_flat_2arg(matrix @ zeta, data_args)

        cached = log_posterior_precond_2arg
        _PRECOND_LOGDENSITY_CACHE[key] = cached
    return cached


def build_catalog_metric_diagnostics(
    fitter,
    *,
    strength: float,
    floor: float = PRIOR_METRIC_FLOOR,
    max_condition: float = MAX_METRIC_CONDITION,
    thread_redshift: bool = False,
    thread_line_fluxes: bool = False,
):
    """Build a vmap-safe per-galaxy report of what the metric bought.

    A catalog fit that whitened but cannot say *how much* it whitened is not
    reportable: the analytic metric's whole claim is that it takes condition
    numbers of 1e5-1e8 to ~1 at the expansion point, and only a measurement can
    say whether it did so on this catalog.

    Deliberately a **separate pass** from the sampler rather than extra outputs
    on ``run_one``. It costs two further ``(D, D)`` eigendecompositions per
    galaxy, which are worth paying once outside the sampler and not worth
    carrying inside its compiled program for the whole run.

    Returns
    -------
    callable
        ``diag_one(init_flat, data, noise, presence, redshift, line_flux_obs,
        line_flux_err, shared) -> (metric_condition, whitened_condition, ok)``, all
        scalars. ``ok`` is False for a galaxy that fell back to the identity.
    """
    init_params = fitter._initialize_unbounded(jax.random.PRNGKey(0))
    log_posterior_flat_2arg = _get_flat_logdensity(fitter, init_params)[0]
    substitute = _make_substitute(fitter, thread_redshift, thread_line_fluxes)

    def diag_one(init_flat, data, noise, presence, redshift, line_flux_obs, line_flux_err, shared):
        data_args = substitute(
            data, noise, presence, redshift, line_flux_obs, line_flux_err, shared
        )
        return traced_metric_conditioning(
            log_posterior_flat_2arg,
            init_flat,
            data_args,
            strength=strength,
            floor=floor,
            max_condition=max_condition,
        )

    return diag_one


def build_catalog_map_init(
    fitter,
    *,
    n_steps: int = DEFAULT_MAP_INIT_STEPS,
    learning_rate: float = DEFAULT_MAP_INIT_LR,
    thread_redshift: bool = False,
    thread_line_fluxes: bool = False,
):
    """Build a vmap-safe per-galaxy MAP warm start for the catalog samplers.

    The single-galaxy samplers start their warmup from a MAP estimate
    (``_maybe_map_init`` in :mod:`~tengri.inference.backends.mcmc.hmc`); the
    catalog path started every galaxy from ``0.1 * N(0, 1)`` about the prior
    center instead. That asymmetry is #1529's failure shape: "killed six of
    eight NUTS fits with R-hat up to 10.74 and zero divergences", and it is
    measurable here: on an identical model, galaxy and settings, the catalog
    path returned split R-hat 1.47 where the single-fit path returned 1.04.

    Each galaxy gets its own independent ADAM descent on its own posterior, so
    the warm start vectorizes exactly like the sampler that follows it.

    Parameters
    ----------
    fitter : Fitter
        Template fitter for the shared model, as for
        :func:`build_catalog_mcmc_engine`.
    n_steps : int, optional
        ADAM steps per galaxy.
    learning_rate : float, optional
        ADAM learning rate, in the standardized flat space.
    thread_redshift, thread_line_fluxes : bool, optional
        As for :func:`build_catalog_mcmc_engine`.

    Returns
    -------
    callable
        ``map_init_one(init_flat, data, noise, presence, redshift,
        line_flux_obs, line_flux_err, shared) -> ndarray, shape (n_dim,)``, the warm
        start for that galaxy.

    Notes
    -----
    **JIT/vmap-compatible.** A galaxy whose descent leaves the finite domain
    keeps its original random start: the optimizer is a convenience, and it must
    never turn a usable initial point into a NaN one.
    """
    import optax

    init_params = fitter._initialize_unbounded(jax.random.PRNGKey(0))
    log_posterior_flat_2arg = _get_flat_logdensity(fitter, init_params)[0]
    substitute = _make_substitute(fitter, thread_redshift, thread_line_fluxes)
    optimizer = optax.adam(learning_rate)

    def map_init_one(
        init_flat, data, noise, presence, redshift, line_flux_obs, line_flux_err, shared
    ):
        data_args = substitute(
            data, noise, presence, redshift, line_flux_obs, line_flux_err, shared
        )

        def objective(x):
            return -log_posterior_flat_2arg(x, data_args)

        def step(carry, _):
            x, opt_state = carry
            grads = jax.grad(objective)(x)
            # A non-finite gradient must not poison the position: hold still for
            # that step rather than propagating NaN into the warm start.
            grads = jnp.where(jnp.isfinite(grads), grads, 0.0)
            updates, opt_state = optimizer.update(grads, opt_state)
            return (optax.apply_updates(x, updates), opt_state), None

        (x_final, _), _ = jax.lax.scan(
            step, (init_flat, optimizer.init(init_flat)), None, length=n_steps
        )
        keep = jnp.all(jnp.isfinite(x_final))
        return jnp.where(keep, x_final, init_flat)

    return map_init_one


def map_with_shared(fn, xs, shared, *, batch_size):
    """Apply ``fn`` to every galaxy of ``xs`` in ``lax.map`` chunks, with ``shared`` as an input.

    ``fn`` is called as ``fn(*x, shared)`` for each galaxy's tuple ``x``. The
    shared pytree is an argument of the jitted map, so its arrays (the SSP grid
    and templates) are compiled as inputs and not embedded as constants.

    Parameters
    ----------
    fn : callable
        ``fn(*x, shared) -> pytree``, evaluated for one galaxy.
    xs : tuple of array_like
        Per-galaxy arrays, each with the galaxy axis leading.
    shared : pytree
        The shared ``data_args`` template, identical for every galaxy.
    batch_size : int
        Galaxies per ``lax.map`` step.

    Returns
    -------
    pytree
        ``fn`` evaluated for every galaxy, stacked on the leading axis.

    Notes
    -----
    **JIT-compatible**: yes; the map is compiled once per ``(fn, batch_size)``. A
    cached ``fn`` (the batched catalog sampler keeps one per bucket spec) reuses its
    compiled map on every later call.
    """
    return _mapped_program(fn, batch_size)(shared, xs)


#: Jitted maps keyed weakly on the mapped function, then on ``batch_size``. The jitted
#: map holds ``fn`` only through a weak reference, so a dropped ``fn`` frees its entry.
_MAPPED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _mapped_program(fn, batch_size):
    """Return the jitted ``(shared, xs) -> lax.map`` program of ``fn``, built once."""
    programs = _MAPPED.setdefault(fn, {})
    program = programs.get(batch_size)
    if program is None:
        fn_ref = weakref.ref(fn)

        def mapped(shared_arg, xs_arg):
            f = fn_ref()
            if f is None:
                raise RuntimeError("the sampler was collected while its map was in use")
            return jax.lax.map(lambda x: f(*x, shared_arg), xs_arg, batch_size=batch_size)

        program = jax.jit(mapped)
        programs[batch_size] = program
    return program


def _catalog_live_chains(
    sampler: str, *, n_chains: int, n_ensemble: int | str, n_dim: int | None = None
) -> int:
    """Chains one galaxy carries through the catalog engine, the width its budget divides by.

    ChEES vmaps its resolved adaptation ensemble, a superset of the sampling chains,
    so its live width is the ensemble. Every other sampler vmaps ``n_chains``.

    Parameters
    ----------
    sampler : str
        Catalog sampler tag, one of ``"nuts"``, ``"hmc"``, ``"chees"`` or ``"ghmc"``.
    n_chains : int
        Requested sampling chains per galaxy.
    n_ensemble : int or ``"auto"``
        ChEES adaptation ensemble; ignored by the other samplers.
    n_dim : int or None
        Sampled coordinates, read by ``"ghmc"``, whose MEADS ensemble is returned whole.

    Returns
    -------
    int
        Live chains per galaxy, ``>= 1``.
    """
    if sampler == "chees":
        return _resolve_chees_ensemble(n_ensemble, n_chains)
    if sampler == "ghmc" and n_dim is not None:
        return ghmc_ensemble_size(n_dim, n_chains)
    return max(1, int(n_chains))


def build_catalog_mcmc_engine(
    fitter,
    sampler: str,
    *,
    n_warmup: int,
    n_burnin: int,
    n_samples: int,
    max_num_doublings: int = DEFAULT_MAX_NUM_DOUBLINGS,
    n_leapfrog: int = 10,
    target_accept_rate: float = 0.85,
    use_dense: bool = False,
    thread_redshift: bool = False,
    thread_line_fluxes: bool = False,
    n_chains: int = 1,
    n_superchains: int | None = None,
    n_folds: int | None = None,
    rewhiten_at: float = GHMC_DEFAULT_REWHITEN_AT,
    n_ensemble: int | str = CATALOG_CHEES_ENSEMBLE,
    ensemble_jitter: float | None = None,
    chain_jitter: float | None = None,
    max_leapfrog_steps: int = 200,
    chees_learning_rate: float = _CHEES_LEARNING_RATE,
    chees_dense: bool = False,
    metric: str = "diag",
    return_metric_info: bool = False,
    mass_matrix_estimation=None,
    precondition: bool | float | None = None,
    precondition_floor: float = PRIOR_METRIC_FLOOR,
    precondition_max_condition: float = MAX_METRIC_CONDITION,
    flat_logdensity=None,
    substitute=None,
):
    """Build a vmap-safe per-galaxy NUTS/HMC/ChEES sampling callable.

    Parameters
    ----------
    fitter : Fitter or None
        A template :class:`~tengri.inference.fitter.Fitter` for the shared
        model. Only its structure is used, and its log-posterior is captured.
        The shared ``_jit_inputs`` travel as the ``shared`` argument of ``run_one``,
        and per-galaxy ``data``/``noise`` are supplied at call time, so the compiled
        program is reused across galaxies. May be
        None when ``flat_logdensity`` is given; it is then never read.
    sampler : {"nuts", "hmc", "chees", "ghmc"}
        Which BlackJAX sampler to vectorize. ``"ghmc"`` runs MEADS adaptation (Hoffman and
        Sountsov 2022) for a fixed ``n_warmup`` steps in two phases. The first samples in
        coordinates whitened at the galaxy's MAP with the analytic metric of ``precondition=``
        (full strength unless ``precondition`` names another), MEADS adapting a diagonal scale
        per fold, the step size, the damping and the slice translation on top. At
        ``rewhiten_at * n_warmup`` the coordinates are re-estimated from the ensemble (mean and
        Stan-regularized covariance of every chain's positions over the second half of the
        first phase), the chains are mapped into them, the momenta are redrawn and the
        adaptation continues with its state carried over. Sampling is plain GHMC with the
        warmup's fold-averaged parameters held fixed. A galaxy whose metric or ensemble
        covariance cannot be factorized returns NaN draws with every transition flagged
        divergent.
    n_warmup : int
        Adaptation steps, run per galaxy. Window adaptation for ``"nuts"`` /
        ``"hmc"``; ChEES adaptation over this galaxy's own chain ensemble for
        ``"chees"``.
    n_burnin : int
        Post-warmup samples discarded (sliced inside the traced call, static).
    n_samples : int
        Posterior samples kept per galaxy.
    max_num_doublings : int, default DEFAULT_MAX_NUM_DOUBLINGS (10)
        NUTS tree depth cap (ignored for HMC). Shares the single-fit
        default and its rationale; see ``DEFAULT_MAX_NUM_DOUBLINGS`` in
        ``tengri.inference.backends.mcmc._shared``.
    n_leapfrog : int, default 10
        HMC leapfrog steps per proposal (ignored for NUTS).
    target_accept_rate : float, default 0.85
        Dual-averaging target acceptance rate.
    use_dense : bool, default False
        Dense vs diagonal mass matrix. Catalog sampling defaults to **diagonal**:
        each galaxy is low-D and the width parallelism is over galaxies, so a
        diagonal mass keeps the vmap flat and avoids the dense-mass warmup memory
        spike documented in :func:`tengri.inference.backends.mcmc.nuts.run_nuts`.
    thread_line_fluxes : bool, default False
        Whether to thread per-galaxy emission-line fluxes through the engine.
        When False, line fluxes are not used and the compiled program is
        unchanged. When True, per-galaxy line_flux_obs and line_flux_err arrays
        are substituted into data_args.
    n_chains : int, default 1
        Sampling chains **per galaxy**, concatenated into that galaxy's draws. Every sampler
        accepts any count, which is what lets a catalog fit carry a split R-hat over
        genuinely separate chains rather than over two halves of one. ``"ghmc"`` is the one
        exception to "returns ``n_chains``": MEADS adapts from an ensemble of at least
        ``2 D K`` chains, and every chain of it is a sampling chain, so ``n_chains`` is a
        minimum and the engine returns :func:`ghmc_ensemble_size` chains (``n_chains``
        itself when ``n_superchains`` or ``n_folds`` is given, which must then divide it).
    n_ensemble : int or "auto", default :data:`CATALOG_CHEES_ENSEMBLE`
        ChEES adaptation-ensemble width, **within each galaxy**. Ignored by
        ``"nuts"`` / ``"hmc"``.
    n_superchains : int, default 8
        ``"ghmc"`` only. Number of distinct starting positions; the ``n_chains`` chains are
        split evenly among them, and ``n_chains`` must be a multiple of it.
    n_folds : int, default 4
        ``"ghmc"`` only. MEADS fold count K; ``n_chains`` must be a multiple of it, with at
        least ``2 D`` chains per fold (D = the number of sampled coordinates), so ``n_chains``
        is at least ``2 D K``. Fewer raises :class:`~tengri.config.exceptions.ConfigError`: a
        fold's scale becomes the next fold's momentum scale, and one outlying chain among too
        few sets it. :func:`ghmc_default_chains` gives the smallest default ensemble.
    rewhiten_at : float, default 0.5
        ``"ghmc"`` only. Fraction of ``n_warmup`` after which the coordinates are re-estimated
        from the ensemble; ``0`` keeps the MAP-whitened coordinates throughout. Must lie in
        ``[0, 1)``.
    ensemble_jitter : float or None, default None
        Dispersion of that ensemble around the galaxy's seed position. ``None`` resolves to
        the ChEES value for ``"chees"`` and to the MEADS value for ``"ghmc"``.
    chain_jitter : float or None, default None
        ``None`` seeds the sampling chains from the ensemble's warmed final
        states. A float seeds them independently and overdispersed, which is
        what makes a per-galaxy split R-hat a real test rather than a
        consistency check.
    chees_dense : bool, default False
        ChEES only. Samples with a dense metric instead of the diagonal one: a pilot ChEES
        run per galaxy estimates the shrunk covariance of its draws (see
        ``CATALOG_DENSE_SHRINKAGE``), and the final run samples in its whitened
        coordinates. Costs two ChEES adaptations per galaxy.
    max_leapfrog_steps : int, default 200
        Hard cap on ChEES's adapted trajectory length. **This is the parameter
        that keeps a vmapped ChEES batch bounded**: lanes with different adapted
        ``L`` batch to the widest one, and this is how wide that can get.
    chees_learning_rate : float
        Adam step on ChEES's ``log`` trajectory length.
    mass_matrix_estimation : None or "diagonal"
        ``None`` (default) leaves ChEES's metric at the identity. See
        :func:`~tengri.inference.backends.mcmc.chees.run_chees`.
    precondition : bool, float or None, default None
        Analytic metric preconditioning, **per galaxy**. ``None``/``False`` is
        off and is the default (#1397: whitening is opt-in). ``True`` whitens at
        :data:`~tengri.inference.preconditioning.DEFAULT_WHITENING_STRENGTH`
        (0.5, not 1.0 -- see #1442); a float in ``[0, 1]`` names the exponent. For
        ``"ghmc"``, ``None`` means full whitening (1.0) and ``False`` turns the MAP
        whitening off, leaving the ensemble re-whitening.

        Each lane builds its **own** ``J^T N^-1 J + I`` at its **own** MAP warm
        start, factorizes it, samples in the whitened coordinates and maps the
        draws back, all inside the ``lax.map``. The metric is not, and cannot be,
        a shared constant: ``J`` is the Jacobian at that galaxy's MAP and ``N``
        is that galaxy's noise.

        A lane whose metric is non-finite or not factorizable falls back to the
        identity for that galaxy alone rather than aborting the catalog; see
        :func:`~tengri.inference.preconditioning.traced_preconditioner`. With
        ``"ghmc"`` such a lane returns NaN draws, every transition flagged divergent.
    precondition_floor, precondition_max_condition : float, optional
        Eigenvalue floor and condition-number cap on the metric, as for
        :func:`~tengri.inference.preconditioning.prepare_preconditioning`.
    flat_logdensity : tuple or None, optional
        ``(log_posterior_flat_2arg, unravel_fn, init_flat, template_data_args)``,
        the same four values ``_get_flat_logdensity`` (``tengri.inference.backends.mcmc._shared``)
        returns for a fitter. When given, ``fitter`` is not read. Used by callers
        whose per-galaxy observation is not a Fitter's ``data``.
    substitute : callable or None, optional
        Replaces the default per-galaxy ``data_args`` builder. It takes
        ``(data, noise, presence, redshift, line_flux_obs, line_flux_err, shared)``
        and returns the ``data_args`` pytree that ``log_posterior_flat_2arg`` receives.
        When None, the builder for the template ``shared`` is used.

    Returns
    -------
    run_one : callable
        ``(init_flat, key, data, noise, presence, redshift, line_flux_obs,
        line_flux_err, shared) -> (positions, divergent)`` (or, when
        ``return_metric_info=True``, ``(positions, divergent, fallback, expansions)``;
        ``expansions`` is None for samplers without tree depth) with ``positions`` shape
        ``(n_chains * n_samples, D)`` and ``divergent`` shape
        ``(n_chains * n_samples,)``. ``shared`` is the template ``data_args``
        pytree, ``_jit_inputs`` included; it is the same for every galaxy and must be
        passed on every call. When
        ``thread_line_fluxes=False``, line_flux_obs and line_flux_err are ignored.
        Safe to wrap with ``jax.vmap`` (with ``shared`` mapped over ``None``) or
        :func:`map_with_shared`.
    unravel_fn : callable
        ``1D ndarray -> pytree`` for turning flat positions back into parameter
        dicts.

    Notes
    -----
    **JIT/vmap-compatible.** The returned ``run_one`` closes over the static
    log-posterior only. The shared ``data_args`` template (including the big
    ``_jit_inputs`` arrays) enters as the ``shared`` argument, so a jitted caller
    compiles it as an input rather than a constant. Each call substitutes the
    galaxy's ``data``/``noise`` and its derived ``sqrt_noise_inv``. The underlying scan cores
    (``run_chain`` for the NUTS and HMC chain programs) takes ``data_args`` traced,
    so different galaxies never trigger recompilation.
    """
    if metric not in ("diag", "dense"):
        raise ValueError(f"metric must be 'diag' or 'dense', got {metric!r}")
    dense_requested = metric == "dense" or bool(chees_dense)
    n_chains = max(1, int(n_chains))
    explicit_ensemble = False
    if sampler == "ghmc":
        if not 0.0 <= float(rewhiten_at) < 1.0:
            raise ValueError(f"rewhiten_at must lie in [0, 1), got {rewhiten_at!r}")
        # An explicit ensemble geometry (either count given) binds ``n_chains`` to it. Left
        # to the defaults, MEADS runs the ensemble it needs and the first ``n_chains`` of
        # its chains are the ones returned, as for the ChEES ensemble.
        explicit_ensemble = n_superchains is not None or n_folds is not None
        n_superchains = GHMC_DEFAULT_SUPERCHAINS if n_superchains is None else int(n_superchains)
        n_folds = GHMC_DEFAULT_FOLDS if n_folds is None else int(n_folds)
        if explicit_ensemble:
            _check_ghmc_counts(n_chains, n_superchains, n_folds)
    ensemble_size = _resolve_chees_ensemble(n_ensemble, n_chains) if sampler == "chees" else 0
    if ensemble_jitter is None:
        ensemble_scale = _MEADS_JITTER_SCALE if sampler == "ghmc" else _CHEES_JITTER_SCALE
    else:
        ensemble_scale = ensemble_jitter

    if flat_logdensity is not None:
        log_posterior_flat_2arg, unravel_fn, _init_flat, _template_data_args = flat_logdensity
    elif fitter is None:
        raise ValueError(
            "build_catalog_mcmc_engine needs a fitter or a flat_logdensity; both are None"
        )
    else:
        init_params = fitter._initialize_unbounded(jax.random.PRNGKey(0))
        log_posterior_flat_2arg, unravel_fn, _init_flat, _template_data_args = (
            _get_flat_logdensity(fitter, init_params)
        )
    n_chain = n_burnin + n_samples

    if substitute is None:
        substitute = _make_substitute(fitter, thread_redshift, thread_line_fluxes)

    # Resolved ONCE, at build time, from a concrete Python value: the whitening
    # strength is static, so ``strength is None`` below is a trace-time branch and
    # the unpreconditioned program is byte-for-byte the one this module compiled
    # before preconditioning existed.
    n_dim = int(_init_flat.shape[0])
    n_ensemble_ghmc = n_chains
    if sampler == "ghmc":
        if explicit_ensemble:
            _check_ghmc_chains_per_fold(n_chains, n_folds, n_dim)
        else:
            n_ensemble_ghmc = ghmc_ensemble_size(n_dim, n_chains)
    strength = (
        GHMC_WHITENING_STRENGTH
        if sampler == "ghmc" and precondition is None
        else _resolve_whitening_strength(precondition, n_dim)
    )
    if strength is not None and n_dim > PRECONDITION_MAX_DIM:
        import warnings

        warnings.warn(
            f"precondition={precondition!r} at D={n_dim} exceeds PRECONDITION_MAX_DIM "
            f"({PRECONDITION_MAX_DIM}), above which the O(D^3) factorization has no "
            f"measured cost profile. On the catalog path the metric is dense and "
            f"per galaxy, so a chunk of K galaxies holds O(K * D^2) on top of that; "
            f"lower chunk_size if memory binds. Honoring the request.",
            UserWarning,
            stacklevel=2,
        )
    sample_logdensity = (
        log_posterior_flat_2arg
        if strength is None
        else _preconditioned_logdensity(log_posterior_flat_2arg, strength)
    )

    def run_one(
        init_flat, gal_key, data, noise, presence, redshift, line_flux_obs, line_flux_err, shared
    ):
        data_args = substitute(
            data, noise, presence, redshift, line_flux_obs, line_flux_err, shared
        )

        if strength is None:
            sample_args, sample_init, precond = data_args, init_flat, None
        else:
            # THIS lane's metric, built inside the vmap at THIS lane's MAP warm
            # start from THIS lane's noise, and carried as a traced leaf of the
            # pytree the scan cores forward to the log-density -- so it batches
            # with the data instead of being a constant shared by every galaxy.
            precond, metric_ok = traced_preconditioner(
                log_posterior_flat_2arg,
                init_flat,
                data_args,
                strength=strength,
                floor=precondition_floor,
                max_condition=precondition_max_condition,
            )
            sample_args = (precond.matrix, data_args)
            sample_init = precond.to_latent(init_flat)

        n_burn = n_burnin

        def restore(positions):
            """Map draws out of the whitened coordinates. Identity when off.

            ``positions @ A.T`` is row-wise ``A @ v``, so one expression covers the
            ``(n_chains, n_iter, D)`` stack. Called on every return path: draws left in the
            sampled basis are finite, correctly shaped and wrong.
            """
            return positions if precond is None else positions @ precond.matrix.T

        def one_pass(init, logdensity, args, salt, dense_native):
            """One sampling pass: ``(n_chains, n_chain, D)`` positions and divergence flags."""
            pass_key = gal_key if salt is None else jax.random.fold_in(gal_key, salt)
            warmup_key, chain_key = jax.random.split(pass_key)
            if sampler == "ghmc":
                # MEADS over the sampling chains themselves: the ensemble starts from
                # superchain-grouped draws and its final states are the chains that sample.
                starts = ghmc_superchain_starts(
                    init,
                    jax.random.fold_in(pass_key, 1),
                    n_ensemble_ghmc,
                    n_superchains,
                    float(ensemble_scale),
                )
                gh_keys = jax.random.split(chain_key, n_ensemble_ghmc * n_chain).reshape(
                    n_ensemble_ghmc, n_chain, 2
                )
                positions, divergent, *_ = ghmc_catalog_scan(
                    starts,
                    warmup_key,
                    gh_keys,
                    logdensity,
                    args,
                    n_warmup,
                    n_folds,
                    float(rewhiten_at),
                )
                return positions, divergent, None
            if sampler == "chees":
                # This galaxy's OWN ChEES adaptation, over an ensemble of ``ensemble_size``
                # chains that all target THIS galaxy's posterior: per-galaxy adaptation,
                # ensemble on the inner axis, nothing shared with any other lane.
                ck = jax.random.split(chain_key, n_chains * n_chain).reshape(n_chains, n_chain, 2)
                positions, divergent, _step, _inv_mass, _n_leapfrog = _chees_scan(
                    init,
                    warmup_key,
                    ck,
                    logdensity,
                    args,
                    n_warmup,
                    ensemble_size,
                    n_chains,
                    n_chain,
                    float(ensemble_scale),
                    1.0,  # jitter_amount: BlackJAX's full Halton jitter
                    target_accept_rate,
                    max_leapfrog_steps,
                    float(chees_learning_rate),
                    mass_matrix_estimation,
                    None if chain_jitter is None else float(chain_jitter),
                )
                return positions, divergent, None
            settings = {
                "n_warmup": n_warmup,
                "n_leapfrog": n_leapfrog,
                "max_num_doublings": max_num_doublings,
                "target_accept_rate": target_accept_rate,
                "ghmc_alpha": 0.8,
                "ghmc_delta": 0.65,
            }
            draws, _ = run_chain_family(
                sampler,
                logdensity,
                args,
                init,
                warmup_key,
                chain_key,
                n_chains=n_chains,
                n_chain=n_chain,
                n_warmup=n_warmup,
                cfg=settings,
                dense=dense_native,
                chain_jitter=chain_jitter,
            )
            positions, divergent = draws.position, draws.divergent
            expansions = draws.extras.get("expansions")
            if divergent is None:  # Metropolis-corrected first-order families report none
                divergent = jnp.zeros(positions.shape[:-1], dtype=bool)
            if n_chains == 1:
                positions, divergent = positions[None], divergent[None]
                if expansions is not None:
                    expansions = expansions[None]
            return positions, divergent, expansions

        native_dense = bool(use_dense) or (dense_requested and sampler in DENSE_FAMILIES)
        positions, divergent, expansions = one_pass(
            sample_init, sample_logdensity, sample_args, None, native_dense
        )
        fallback = jnp.asarray(False)
        if dense_requested and sampler not in DENSE_FAMILIES:
            # A dense metric from a pilot, for any sampler without a dense adaptation of its
            # own: the diagonal pass above gives post-burn-in, non-divergent draws whose
            # shrunk covariance is Sigma. The final pass samples zeta with y = mu + L zeta,
            # L L^T = Sigma. A pilot that cannot define a metric keeps its own draws.
            dim = sample_init.shape[-1]
            pilot_burn = max(n_burnin, n_chain // 2)
            pilot = positions[:, pilot_burn:].reshape(-1, dim)
            usable = ~divergent[:, pilot_burn:].reshape(-1) & jnp.all(jnp.isfinite(pilot), axis=-1)
            mu, factor, fallback = pilot_whitening(pilot, usable)
            dense_positions, dense_divergent, dense_expansions = one_pass(
                jax.scipy.linalg.solve_triangular(factor, sample_init - mu, lower=True),
                whiten_logdensity(sample_logdensity),
                (mu, factor, sample_args),
                2,
                False,
            )
            dense_positions = mu + dense_positions @ factor.T
            positions = jnp.where(fallback, positions, dense_positions)
            divergent = jnp.where(fallback, divergent, dense_divergent)
            if expansions is not None and dense_expansions is not None:
                expansions = jnp.where(fallback, expansions, dense_expansions)
        expansions = None if expansions is None else expansions[:, n_burn:].reshape(-1)
        positions = restore(positions[:, n_burn:])
        divergent = divergent[:, n_burn:]
        if sampler == "ghmc" and precond is not None:
            # A galaxy whose metric could not be factorized is reported, not sampled in a
            # different basis: its draws are NaN and every transition is flagged divergent.
            positions = jnp.where(metric_ok, positions, jnp.nan)
            divergent = divergent | ~metric_ok
        positions = positions.reshape(-1, positions.shape[-1])
        divergent = divergent.reshape(-1)
        if return_metric_info:
            return positions, divergent, fallback, expansions
        return positions, divergent

    return run_one, unravel_fn
