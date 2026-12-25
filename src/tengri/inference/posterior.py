# SPDX-License-Identifier: BSD-3-Clause
"""Posterior inference results with sampling and diagnostics.

The Posterior object stores parameter samples (or point estimates for MAP),
provides summary statistics, derived quantities, and can convert to ArviZ
format or back to a Parameters for mock generation.

Usage:
    result = ForwardModel.build(sed=model).fit(data, noise, method="mcmc_nuts")
    print(result.stats())
    sfh_draws = [model.predict_sfh(result.resample(key)) for ...]
    idata = result.to_arviz()
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Posterior"]

import jax
import jax.numpy as jnp
import numpy as np

from tengri._deprecated import UNSET, resolve_renamed_flag
from tengri._mapping import ReadOnlyPropertyMapping
from tengri.utils.atomic_io import atomic_path

# Draws per compiled kernel when lifting properties over a posterior. Peak
# memory scales with this, not with n_samples.
_PROPERTY_CHUNK = 64

# Draws per compiled kernel for the per-draw summaries (sed_components,
# equivalent_widths, posterior_predictive). A bare vmap over 1000 draws peaked at
# 17.7 GB where this chunked map peaks near 1 GB (#715).
_DRAW_CHUNK = 16

# A reweighted posterior with fewer effective draws than this is not reported as adequate.
IMPORTANCE_ESS_FLOOR = 400


def _model_tables(model) -> dict:
    """The SSP grid and template tables the fit objective passes as jit arguments.

    The same source as ``data_term._add_jit_inputs``. Empty for any model other than
    :class:`SEDModel`: a :class:`ForwardModel` wrapper's ``predict_state`` takes no
    ``ztable_data``, so it keeps the closure form it always had.
    """
    from tengri.forward.sed_model import SEDModel

    if not isinstance(model, SEDModel):
        return {}
    supports = getattr(model, "_supports_jit_threading", None)
    if callable(supports) and not supports():
        return {}
    return {
        "ssp_data": model.ssp_data,
        "template_data": model._template_data_for_jit(),
        "ztable_data": model._ztable_data_for_jit(),
    }


def _map_over_draws(
    fn, samples, indices=None, *, owner, name, runtime, shared=None, chunk_size=_DRAW_CHUNK
):
    """Evaluate ``fn`` on every posterior draw in bounded, jitted chunks.

    Equivalent to the per-draw loop ``fn({k: v[i] if v.ndim >= 1 else v})`` for
    ``i`` in ``indices``, stacked along a new leading axis, but compiled once per
    chunk instead of once per draw.

    Parameters
    ----------
    fn : callable
        ``dict -> pytree`` of one draw's parameters, ``runtime`` included; must be
        jit-traceable. With ``shared`` given, ``(dict, shared) -> pytree``. It is reused
        for other posteriors of ``owner``, so it must not read the posterior it was
        written in.
    shared : pytree, optional
        Arguments every draw shares (the model tables), passed as jit inputs
        rather than captured by ``fn``.
    samples : Mapping
        Parameter name to array with a leading draw axis. A 0-d entry is held
        fixed across draws.
    indices : array_like of int, optional
        Draws to evaluate, in order. Default ``None`` evaluates every draw.
    owner : SEDModel
        The model ``fn`` closes over. Its compiled chunk kernel is cached on it,
        keyed by ``name`` and ``owner.compile_signature()``, so a repeated call
        reuses the program and a structural change to the model recompiles.
    name : hashable
        Identifies ``fn`` among the kernels cached on ``owner``; must include every
        value ``fn`` closes over besides ``owner``.
    runtime : dict
        The posterior's :attr:`Posterior.runtime_values` (a galaxy's redshift), the same
        for every draw. Merged into each draw's parameters as jit inputs, so galaxies
        that share ``owner`` share the program and keep their own values.
    chunk_size : int
        Draws per compiled call.

    Returns
    -------
    pytree
        Each leaf of ``fn``'s output with leading axis ``len(indices)``.

    Raises
    ------
    TypeError
        If ``fn`` closes over a :class:`Posterior`.

    Notes
    -----
    **JIT-compatible**: ``fn`` is jitted per chunk of ``chunk_size`` draws through
    :func:`tengri.utils.batching.vmap_chunked`, which falls back to an eager loop
    (with a warning) if ``fn`` is not traceable.
    """
    from tengri.inference._model_cache import _default_owner
    from tengri.utils.batching import vmap_chunked

    if any(isinstance(cell.cell_contents, Posterior) for cell in fn.__closure__ or ()):
        raise TypeError(
            f"the function mapped for {name!r} closes over a Posterior, but it is cached on the "
            "model and reused for other galaxies. Take the galaxy's values from its arguments."
        )

    def _with_inputs(draw, inputs):
        params = {**draw, **inputs["runtime"]}
        return fn(params) if shared is None else fn(params, inputs["shared"])

    runtime = {k: jnp.asarray(v) for k, v in runtime.items()}
    inputs = {"runtime": runtime, "shared": shared}

    sel = None if indices is None else np.asarray(indices)
    if sel is None:
        n = int(next(np.shape(v)[0] for v in samples.values() if np.ndim(v) >= 1))
    else:
        n = int(sel.shape[0])
    batch = {}
    for k, v in samples.items():
        arr = jnp.asarray(v)
        if arr.ndim == 0:
            batch[k] = jnp.broadcast_to(arr, (n,))
        else:
            batch[k] = arr if sel is None else arr[sel]
    signature = getattr(owner, "compile_signature", None)
    if callable(signature):
        namespace = _default_owner.get_or_compile_model(owner)
        key = ("draw_map", name, tuple(sorted(runtime)), chunk_size, signature())
        mapped = namespace.get(key)
        if mapped is None:
            mapped = namespace[key] = vmap_chunked(
                _with_inputs, chunk_size=chunk_size, shared=inputs
            )
    else:
        mapped = vmap_chunked(_with_inputs, chunk_size=chunk_size, shared=inputs)
    return mapped(batch, shared=inputs)


def _bundle_siblings(model, name: str, exclude=()) -> tuple[str, ...]:
    """``name`` and every not-yet-computed property evaluated in the same bundle.

    Parameters
    ----------
    model : object
        Any model a posterior carries (``SEDModel``, ``ForwardModel``, ...). One without an
        inspectable property catalog evaluates ``name`` on its own.
    name : str
        The requested property.
    exclude : container, optional
        Names already computed.

    Returns
    -------
    tuple of str
        ``(name,)`` unless the model's catalog marks ``name`` as part of a bundle.
    """
    ensure = getattr(model, "_ensure_property_catalog", None)
    if not callable(ensure):
        return (name,)
    catalog = ensure()
    entry = catalog.get(name) if hasattr(catalog, "get") else None
    bundle = getattr(entry, "bundle", None)
    if bundle is None:
        return (name,)
    siblings = tuple(
        k for k, e in catalog.items() if getattr(e, "bundle", None) is bundle and k not in exclude
    )
    return siblings if name in siblings else (name, *siblings)


def _population_sed(model):
    """The population model inside ``model``, or ``None`` when it fits one galaxy."""
    from tengri.inference.fitter import _population_sed as find

    return find(model)


def _scalar_columns(values, first_axis: int = 1) -> dict:
    """One entry per scalar: a parameter with several values per draw gives ``name[i]``.

    A population fit holds a per-galaxy parameter as ``(n_draws, n_galaxies)``; each galaxy
    is a chain of its own. The latent field ``psd_xi`` is left out.

    Parameters
    ----------
    values : Mapping
        Parameter name to array, shape ``(n_draws, ...)``, or ``(...)`` for a point estimate.
    first_axis : int, default 1
        Number of leading draw axes: 1 for samples, 0 for a point estimate.

    Returns
    -------
    dict
        Name to ndarray, shape ``(n_draws,)`` or ``()``.
    """
    columns = {}
    for name, value in values.items():
        if name == "psd_xi":
            continue
        array = np.asarray(value)
        array = array.reshape(*array.shape[:first_axis], -1)
        if array.shape[-1] == 1:
            columns[name] = array[..., 0]
        else:
            columns.update({f"{name}[{i}]": array[..., i] for i in range(array.shape[-1])})
    return columns


class PosteriorProperties(ReadOnlyPropertyMapping, Mapping):
    r"""The property catalog lifted over the sample axis.

    The topology-agnostic seam of contract §1, **same names, more axes**. Every
    key a :class:`~tengri.forward.prediction.Prediction` answers to, a
    :class:`Posterior` answers to as well; a scalar simply becomes
    ``(n_samples,)``. Nothing about the name, the units, or the meaning changes
    with the topology.

    Values are computed lazily (first access per name), memoized, and evaluated
    through :func:`~tengri.utils.batching.vmap_chunked` so that a large posterior
    does not materialize every intermediate for every draw at once.

    Parameters
    ----------
    posterior : Posterior
        The parent posterior, supplying ``samples`` (or ``params`` for a MAP
        fit, which has no sample axis) and the model.

    See Also
    --------
    tengri.forward.prediction.PropertyCatalog : the scalar (single-Prediction) twin.
    """

    def __init__(self, posterior):
        object.__setattr__(self, "_posterior", posterior)
        object.__setattr__(self, "_cache", {})
        object.__setattr__(self, "_rows", None)

    # ── the catalog protocol ─────────────────────────────────────

    def _model(self):
        post = object.__getattribute__(self, "_posterior")
        if post._model is None:
            raise RuntimeError(
                "No model reference on this Posterior, cannot compute properties. "
                "Fitter.run() attaches one; save() deliberately does not persist it "
                "(a model is a runtime object), so a Posterior read back with "
                "Posterior.load(path) has none. Reload passing the model: "
                "Posterior.load(path, model=model). There is no way to attach one "
                "afterwards, so reloading is the fix, not re-running the fit."
            )
        return post._model

    def __getitem__(self, name: str):
        """Property values over the sample axis, ``(n_samples,)``, or a scalar for MAP.

        A population fit adds a galaxy axis: ``(n_samples, n_galaxies)``, or
        ``(n_galaxies,)`` for MAP.
        """
        cache = object.__getattribute__(self, "_cache")
        if name in cache:
            return cache[name]

        post = object.__getattribute__(self, "_posterior")
        model = self._model()

        available = model.available_properties
        if name not in available:
            from tengri.forward.properties import missing_property_message

            raise KeyError(missing_property_message(name, available=available))

        if post._n_galaxies() is not None:
            rows = object.__getattribute__(self, "_rows")
            if rows is None:
                rows = post._galaxy_rows().properties
                object.__setattr__(self, "_rows", rows)
            by_galaxy = post._by_galaxy(rows[name])
            cache[name] = by_galaxy[0] if post.samples is None else by_galaxy
            return cache[name]

        # A property computed with siblings (``Property.bundle``, the composable AGN's energy
        # ledger) is evaluated once for every name that shares it, not once per name.
        names = _bundle_siblings(model, name, exclude=cache)
        tables = _model_tables(model)
        if post.samples is None:
            # MAP: one point, no sample axis. Same key, zero extra axes.
            values = model.predict_properties(
                post._with_runtime(post.params), properties=names, **tables
            )
        else:
            values = _map_over_draws(
                lambda p, sh: model.predict_properties(p, properties=names, **sh),
                post.samples,
                owner=model,
                name=("properties", names),
                runtime=post.runtime_values,
                shared=tables,
                chunk_size=_PROPERTY_CHUNK,
            )
        for key in names:
            cache[key] = values[key]
        return cache[name]

    def __contains__(self, name: str) -> bool:
        return name in self._model().available_properties

    def __iter__(self):
        return iter(sorted(self._model().available_properties))

    def __len__(self) -> int:
        """Number of available properties.

        Present so the class satisfies the mapping protocol it already almost
        implemented. ``__getitem__`` / ``__iter__`` / ``__contains__`` /
        ``keys`` all worked, so the object read as a dict right up to ``len()``
        and ``.items()``, the two calls one reaches for first when inspecting
        a fit result, which raised a bare ``TypeError`` / ``AttributeError``
        with nothing naming the supported surface (#1459). Registering as a
        :class:`collections.abc.Mapping` below supplies ``items``, ``values``,
        ``get`` and equality from this method plus the two that existed.
        """
        return len(self._model().available_properties)

    # ``keys`` / ``to_dict`` / read-only ``__setattr__`` come from
    # ReadOnlyPropertyMapping, which precedes Mapping in the MRO so ``keys``
    # keeps returning a list rather than Mapping's view (#1431).

    # ── the sample-axis-only verb ────────────────────────────────

    def ci(self, name: str, level: float = 0.68) -> tuple[float, float, float]:
        """Credible interval for a property.

        Parameters
        ----------
        name : str
            Property name.
        level : float, default 0.68
            Central credible level. ``0.68`` gives the 16th/84th percentiles.

        Returns
        -------
        tuple of float
            ``(lo, median, hi)``, the equal-tailed interval and the median. Each is an
            array, shape ``(n_galaxies,)``, for a population fit.

        Raises
        ------
        ValueError
            If the posterior has no samples (a MAP fit has no interval to give),
            or ``level`` is not in ``(0, 1)``.

        Examples
        --------
        >>> lo, med, hi = posterior.properties.ci("stellar_mass")  # doctest: +SKIP
        >>> lo, med, hi = posterior.properties.ci("sfr_100myr", level=0.95)  # doctest: +SKIP
        """
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be in (0, 1), got {level}")

        post = object.__getattribute__(self, "_posterior")
        if post.samples is None:
            raise ValueError(
                f"This is a {post.method!r} fit with no samples, so {name!r} has no "
                "credible interval. Use posterior.properties[name] for the point value."
            )

        tail = 100.0 * (1.0 - level) / 2.0
        arr = np.asarray(self[name])
        if post._n_galaxies() is not None:
            return tuple(np.percentile(arr, [tail, 50.0, 100.0 - tail], axis=0))
        lo, med, hi = np.percentile(arr, [tail, 50.0, 100.0 - tail])
        return float(lo), float(med), float(hi)

    def __repr__(self):
        post = object.__getattribute__(self, "_posterior")
        n = (
            "MAP"
            if post.samples is None
            else f"{next(iter(post.samples.values())).shape[0]} draws"
        )
        return f"<PosteriorProperties: {len(self.keys())} properties over {n}>"


@dataclass
class Posterior:
    """Inference results with samples, diagnostics, and derived quantities.

    Stores posterior samples (or point estimate for MAP), best-fit parameters,
    convergence diagnostics, and provides methods for summary statistics,
    derived physical quantities, ArviZ conversion, and refinement via resampling
    or additional fitting iterations.

    Parameters
    ----------
    samples : dict or None
        Posterior samples in physical parameter space (optional, set by inference).
        Free parameters only; Fixed values are on :attr:`fixed_values`.
    params : dict
        Best-fit or posterior mean parameters. Free parameters only;
        Fixed values are on :attr:`fixed_values`, not merged into this dict.
    method : str
        Inference method name (e.g., ``"vi"``, ``"mcmc_nuts"``, ``"map"``).
    wall_time_s : float
        Total wall-clock runtime in seconds.
    diagnostics : dict
        Method-specific convergence metrics.
    loss_history : ndarray or None
        Optimization loss values (optimization methods only).
    log_evidence : float or None
        Log Bayesian evidence (NSS only).
    _model : SEDModel, optional
        Forward model reference.
    _fitter : Fitter, optional
        Fitter reference for refinement methods.
    eline_fluxes : ndarray or None
        Emission line fluxes [erg/s/cm²].
    eline_flux_cov : ndarray or None
        Emission line flux covariance.
    eline_names : tuple or None
        Emission line identifiers.
    eline_wavelengths : ndarray or None
        Rest-frame vacuum wavelengths [Angstrom].
    _free_names : tuple of str, optional
        Names of the parameters the sampler moved, for a posterior with no
        forward model. Restored by :meth:`load` from the file :meth:`save` wrote.

    Returns
    -------
    Posterior
        Posterior instance with results populated.

    Attributes
    ----------
    samples : dict or None
        Posterior samples in physical parameter space. Each value has shape
        (n_samples, ...). Keys are parameter names (e.g., ``"stellar_mass"``,
        ``"age_gyr"``, ``"psd_xi"``). ``None`` for point estimates (MAP, Laplace,
        Pathfinder). Free parameters only: a key the spec declared
        ``Fixed`` never appears here, see :attr:`fixed_values`.

    params : dict
        Best-fit (MAP for point estimation) or posterior mean parameters in
        physical space. Same keys as ``samples`` (without ``"psd_xi"`` latent
        field). Free parameters only: safe to feed straight back into
        ``model.predict(posterior.params)`` on the SAME model, which fills
        Fixed values in internally.

    method : str
        Inference method name (e.g., ``"vi"``, ``"mcmc_nuts"``, ``"map"``).

    wall_time_s : float
        Total wall-clock runtime in seconds, including compilation and sampling.

    diagnostics : dict
        Method-specific convergence and quality metrics. Contents vary by method:

        - **VI methods**: ``{"kl_iter": int, "kl_final": float}``, etc.
        - **NUTS**: ``{"n_divergent": int, "accept_rate": float}``, etc.
        - **Ray Tracing**: ``{"accept_rate": float, "step_size": float}``, etc.
        - **MAP**: ``{"final_loss": float, "n_steps": int}``, etc.
        - **NSS**: ``{"n_live": int, "log_evidence_err": float,
          "information_nats": float, "n_live_effective": float}``, etc.
          ``log_evidence_err`` is the standard deviation of log Z [nats],
          sqrt(H / n_eff); ``information_nats`` is the information H [nats]
          (Kullback-Leibler divergence of the posterior from the prior);
          ``n_live_effective`` is n_eff [dimensionless], the live count corrected
          for batch deletion (n_eff = n_live when one point is deleted per
          iteration).

    loss_history : ndarray or None
        Optimization loss values over iterations (MAP/Laplace/Pathfinder only).
        Shape (n_iterations,). ``None`` for sampling methods.

    log_evidence : float or None
        Bayesian evidence log(Z) integral (NSS only). ``None`` for other methods.
        Used for model comparison via Bayes factors.

    _model : SEDModel, optional
        Reference to the forward model. Required for computing derived quantities
        (stellar mass, SFR, sSFR, etc.). Set by ``Fitter.run()`` automatically.

    _fitter : Fitter, optional
        Reference to the Fitter instance. Enables ``refine()`` and other
        refinement methods. Set by ``Fitter.run()`` automatically.

    eline_fluxes : ndarray or None
        Emission line fluxes. Shape (n_lines,) for MAP, (n_samples, n_lines) for
        sampling. ``None`` if no emission line fitting/marginalization was enabled.
        Flux units match input data [erg/s/cm²].

    eline_flux_cov : ndarray or None
        Posterior covariance of emission line fluxes. Shape (n_lines, n_lines) for
        MAP, (n_samples, n_lines, n_lines) for sampling. ``None`` if unavailable.

    eline_names : tuple or None
        Emission line identifiers (e.g., ``("Halpha", "Hbeta", ...)``)
        matching ``eline_fluxes`` column order.

    eline_wavelengths : ndarray or None
        Rest-frame vacuum wavelengths [Angstrom] of emission lines, matching
        ``eline_fluxes`` column order.

    Notes
    -----
    **Derived quantities**: The ``derived`` property computes stellar mass, SFR,
    sSFR, etc. by re-running the forward model on all samples. For MAP results,
    returns scalars; for MCMC/VI results, returns arrays (one per sample).

    **Emission line diagnostics**: Methods ``line_fluxes()``, ``bpt_nii()``,
    and ``balmer_decrement()`` provide astrophysical diagnostics on emission
    lines. Require ``observation.line_treatment.mode`` other than "off".

    **Convergence diagnostics**: Use ``check_convergence()``, ``autocorrelation()``,
    and ``effective_sample_size()`` to assess MCMC chain quality.

    **Resampling and refinement**: Use ``resample()`` to draw new samples from
    the posterior, and ``refine()`` to improve results by running additional
    inference iterations (requires a fitter, attached by ``Fitter.run()``).

    See Also
    --------
    Fitter.run : Returns Posterior with all attributes populated.
    Fitter : Primary interface for inference.

    Examples
    --------
    **Basic usage:**

    >>> result = fitter.run("mcmc_nuts")  # Returns Posterior
    >>> print(result.summary_table())
    >>> params_phys = result.params
    >>> samples = result.samples

    **Physical properties:**

    >>> stellar_masses = result.properties["stellar_mass"]  # Shape (n_samples,)
    >>> lo, med, hi = result.properties.ci("stellar_mass")
    >>> stellar_masses = result.stellar_mass  # attribute sugar, same array

    **Emission line diagnostics:**

    >>> fluxes = result.line_fluxes()
    >>> ha_med, ha_lo, ha_hi = fluxes["Halpha"]
    >>> x, y = result.bpt_nii()  # BPT diagram coordinates
    >>> plt.scatter(x, y, alpha=0.3)

    **Convergence checks:**

    >>> converged = result.check_convergence()
    >>> ess = result.effective_sample_size()
    >>> print(f"Effective sample size: {ess['stellar_mass']:.0f}")

    **Refinement via resampling:**

    >>> refined_samples = result.resample(key, n=50)  # Resample with replacement
    >>> refined = fitter.run("vi", init_from=result)  # Refine posterior
    """

    samples: dict | None
    params: dict
    method: str
    wall_time_s: float
    diagnostics: dict
    loss_history: jnp.ndarray | None = None
    log_evidence: float | None = None
    _model: object = field(default=None, repr=False)
    _fitter: object = field(default=None, repr=False)
    _runtime_values: dict | None = field(default=None, repr=False)
    eline_fluxes: jnp.ndarray | None = field(default=None, repr=False)
    eline_flux_cov: jnp.ndarray | None = field(default=None, repr=False)
    eline_names: tuple | None = field(default=None, repr=False)
    eline_wavelengths: jnp.ndarray | None = field(default=None, repr=False)
    #: Free names carried by a posterior with no ``_model``: written by
    #: :meth:`save` and restored by :meth:`load`, so a reloaded fit judges the
    #: same columns the live one did (#2087). Last field, so no positional
    #: construction moves.
    _free_names: tuple[str, ...] | None = field(default=None, repr=False)

    def __post_init__(self):
        """Detect dead MCMC fits (100% divergent or frozen parameters) and warn.

        A dead fit is unambiguous when:
        - ``n_divergent == n_samples * n_chains``: every kept draw across every
          chain diverged (all-divergent, #2087).
        - Any *free* parameter has all identical draws (``np.ptp == 0``) over >= 100
          draws (frozen parameter). ``Fixed`` parameters are constant by
          construction and are skipped when the model is known (#2087). Small
          test posteriors (< 100 draws) are exempt.

        Raises no exception (only warns) so the result is still usable for
        inspection. The warning message states the failure signature and remedies
        (shorter warmup, lower target_accept_rate, smaller step_size, or
        dense_mass_matrix=False per issue #1999).

        Does NOT warn for:
        - Posteriors without ``n_divergent`` in diagnostics (MAP, Laplace, VI).
        - Healthy chains (low divergence, varying parameters).
        - Partial divergences (not 100%).
        - Small test posteriors (< 100 draws, even if frozen).
        """
        # Only check MCMC-family results (have n_divergent in diagnostics)
        if not self.samples or "n_divergent" not in self.diagnostics:
            return
        from tengri.config.exceptions import DeadFitWarning
        from tengri.inference.backends.mcmc._shared import total_draws

        n_divergent = self.diagnostics.get("n_divergent", 0)
        n_chains = max(int(self.diagnostics.get("n_chains", 1)), 1)
        self._check_frozen_moving_chains(n_chains)
        # ``n_samples`` is per chain; ``n_divergent`` is summed over every chain
        # (#2087). The fallback reads the length of a sample column, which is the
        # flattened ``(n_chains * n_samples,)`` axis and therefore already a
        # total, so it is divided back down before ``total_draws`` multiplies it
        # again -- otherwise a posterior carrying ``n_chains`` but no
        # ``n_samples`` reports twice the draws it has.
        n_samples = self.diagnostics.get(
            "n_samples", len(next(iter(self.samples.values()))) // n_chains
        )
        n_total = total_draws(self.diagnostics, n_samples=n_samples)

        # Check all-divergent: every kept draw, across every chain, diverged.
        if n_divergent == n_total and n_total > 0:
            msg = (
                f"dead fit: {n_divergent}/{n_total} divergent transitions. "
                f"R-hat cannot detect this: the chain moved nowhere. "
                f"Remedies: shorter warmup, lower target_accept_rate, smaller step_size, "
                f"or dense_mass_matrix=False (issue #1999)."
            )
            warnings.warn(msg, DeadFitWarning, stacklevel=3)
            return

        # Check frozen parameters: a FREE parameter with all identical draws
        # (np.ptp == 0) over >= 100 draws. Fixed parameters are constant by
        # construction (#2087); without a model every column is checked.
        # ``np.ptp`` runs over the flattened draw axis, so the gate and the
        # message below count the same draws it does: the total, not the
        # per-chain count (#2087).
        if n_total >= 100:
            free = self.free_names
            candidates = (
                list(self.samples) if free is None else [n for n in free if n in self.samples]
            )
            drawn = {name: self.samples[name] for name in candidates}
            columns = _scalar_columns(drawn)
            if "psd_xi" in drawn:
                columns["psd_xi"] = np.asarray(drawn["psd_xi"])
            frozen_params = [name for name, column in columns.items() if np.ptp(column) == 0]

            if frozen_params:
                frozen_list = ", ".join(f"'{p}'" for p in frozen_params)
                msg = (
                    f"dead fit: parameter(s) {frozen_list} have 1 unique draw in {n_total} "
                    f"samples. R-hat cannot detect this. "
                    f"Remedies: shorter warmup, lower target_accept_rate, smaller step_size, "
                    f"or dense_mass_matrix=False (issue #1999)."
                )
                warnings.warn(msg, DeadFitWarning, stacklevel=3)

    def _check_frozen_moving_chains(self, n_chains: int) -> None:
        """Warn when chains move but never mix, and record the verdict (#2112).

        Sets ``diagnostics["frozen_moving_chains"]`` to ``True`` or ``False`` on
        every MCMC result, so a caller can read the verdict without parsing the
        warning. The detector is in :mod:`tengri.inference.frozen_chains`.
        """
        from tengri.config.exceptions import FrozenMovingChainWarning
        from tengri.inference.frozen_chains import frozen_moving_params

        frozen = frozen_moving_params(_scalar_columns(self.samples), n_chains=n_chains)
        self.diagnostics = {**self.diagnostics, "frozen_moving_chains": bool(frozen)}
        if frozen:
            frozen_list = ", ".join(f"'{p}'" for p in frozen)
            msg = (
                f"chains move but do not mix: parameter(s) {frozen_list} have a "
                f"within-chain spread far below both the between-chain spread and the "
                f"posterior width. Each chain is confined to its own narrow region, so "
                f"R-hat and the dead-fit guards can miss it. Remedies: a longer warmup, "
                f"a smaller step_size, or dense_mass_matrix=True, then compare the chain "
                f"means before trusting the posterior."
            )
            warnings.warn(msg, FrozenMovingChainWarning, stacklevel=4)

    @property
    def free_names(self) -> tuple[str, ...] | None:
        """Parameters the sampler moved, or ``None`` when the posterior has no model.

        A fit's ``samples`` hold only the free parameters (``Fixed`` values
        are on :attr:`fixed_values`), but a hand-built or loaded posterior may
        carry other columns, and a zero-variance column is evidence of a dead
        sampler only when it belongs to a *free* parameter. The model's spec
        is the record of which names were free; a hand-built posterior without
        a model cannot tell and gets ``None``.

        The stochastic-SFH field latent is stored under the key ``psd_xi``
        rather than as a named parameter. A frozen field is exactly as dead as
        a frozen named parameter, so when the spec is stochastic and ``psd_xi``
        is present in ``samples``, it is appended here too.

        A posterior loaded from disk has no model, but :meth:`save` writes the
        names into the file and :meth:`load` restores them, so a reloaded fit
        judges the same columns the live one did. A file written without names
        still loads, with every column checked.
        """
        if self._model is None:
            return self._free_names
        spec = self._model.spec
        names = list(spec.free_params)
        if getattr(spec, "stochastic", False) and self.samples and "psd_xi" in self.samples:
            names.append("psd_xi")
        return tuple(names)

    @property
    def fixed_values(self) -> dict:
        """Fixed parameter values actually used by this fit.

        Returns a dict of parameter name → pinned value for every parameter
        the spec declared Fixed. Use this for display/diagnostics; ``params``
        and ``samples`` carry free parameters only and are safe to feed back
        into ``model.predict(...)``.

        When the fit was made with ``Fitter(params_override=...)``, the values
        are the overridden ones, the sanctioned way to fit at a *different*
        Fixed value for one fit. Otherwise they are the values the spec
        declared.

        Under ``profile_mass`` the mass parameter is free on your model, so it
        never appears here: the profiled mass is in ``params`` and ``samples``.
        ``name in posterior.fixed_values`` is therefore true exactly for the
        parameters your model declared Fixed.

        Returns
        -------
        dict
            Fixed parameter name → value. Empty dict if the posterior has no
            model and no fitter (hand-built posteriors).
        """
        if self._fitter is not None:
            values = dict(self._fitter._fixed_values)
        elif self._model is None:
            return {}
        else:
            values = dict(self._model.spec.get_fixed_values())
        if self._model is not None:
            free_on_model = set(self._model.spec.free_params)
            values = {k: v for k, v in values.items() if k not in free_on_model}
        return values

    @property
    def runtime_values(self) -> dict:
        """This galaxy's own values of the model's runtime keys (its redshift).

        A model that reads its redshift at call time evaluates every derived quantity
        at the redshift of the galaxy that was fit, not at the placeholder it was built
        at. A catalog fit records each galaxy's value here; a single fit reads it from
        its fitter's ``params_override``.

        Returns
        -------
        dict
            Runtime key -> value [dimensionless for redshift]. Empty when the model
            reads nothing at call time.
        """
        return {} if self._model is None else self._runtime_for(self._model)

    def _runtime_for(self, model) -> dict:
        """The values of ``model``'s runtime keys that this galaxy holds."""
        from tengri.inference._prediction import assemble_eval_params

        held = dict(self._runtime_values or {})
        if not held and self._fitter is not None:
            held = dict(getattr(self._fitter, "_fixed_values", {}))
        return assemble_eval_params(model, {}, held)

    def _with_runtime(self, params: dict) -> dict:
        """``params`` with this galaxy's runtime values, for every evaluation of the model.

        Parameters
        ----------
        params : dict
            Free parameter values of one draw or point estimate.

        Returns
        -------
        dict
            A new dict; ``params`` itself is not modified.
        """
        return {**params, **self.runtime_values}

    def _derived_at(self, params: dict) -> dict:
        """The five :attr:`derived` scalars at one parameter dict.

        ``model.predict`` refuses a redshift given at call time, so a galaxy that has
        one takes the same quantities from ``_predict_sfh_quantities``.
        """
        if not self.runtime_values:
            return self._model._predict_derived(params)
        values = self._model._predict_sfh_quantities(params)
        surviving = values.stellar_mass_surviving
        return {
            "stellar_mass": values.stellar_mass,
            "stellar_mass_surviving": None if jnp.isnan(surviving) else surviving,
            "sfr_100myr": values.sfr_100myr,
            "sfr_10myr": values.sfr_10myr,
            "ssfr": values.ssfr,
        }

    # ── Derived quantities ────────────────────────────────────────

    @functools.cached_property
    def properties(self) -> PosteriorProperties:
        r"""The property catalog, lifted over the sample axis.

        Contract §1, **same names, more axes**. Every property the model
        provides is here under exactly the name a ``Prediction`` uses; a scalar
        becomes ``(n_samples,)``. Values are computed lazily per name and
        evaluated in memory-bounded chunks, so a large posterior does not OOM.

        Returns
        -------
        PosteriorProperties
            Dict-like: ``[name]``, ``keys()``, ``to_dict(names=)``, plus the
            sample-axis verb ``ci(name, level=0.68)``.

        Examples
        --------
        >>> post.properties["stellar_mass"].shape  # doctest: +SKIP
        (4000,)
        >>> post.stellar_mass.shape  # attribute sugar  # doctest: +SKIP
        (4000,)
        >>> lo, med, hi = post.properties.ci("stellar_mass")  # doctest: +SKIP

        See Also
        --------
        PosteriorProperties : the catalog object.
        tengri.vmap_chunked : the memory-bounded evaluation used underneath.
        """
        return PosteriorProperties(self)

    def __getattr__(self, name: str):
        """Attribute sugar for catalog properties, ``post.stellar_mass``.

        Only reached for attributes that do not otherwise exist, so it never
        shadows a real field. Guards against recursion during ``__init__`` and
        unpickling, when ``_model`` may not be set yet.
        """
        if name.startswith("_") or name in ("samples", "params", "method"):
            raise AttributeError(name)

        model = self.__dict__.get("_model")
        if model is None:
            raise AttributeError(name)

        try:
            available = model.available_properties
        except Exception:
            raise AttributeError(name) from None

        if name in available:
            return self.properties[name]
        raise AttributeError(
            f"{type(self).__name__!r} has no attribute {name!r}. "
            f"Available properties: {sorted(available)}"
        )

    @functools.cached_property
    def derived(self) -> dict:
        """Derived physical quantities (stellar mass, SFR, sSFR).

        .. deprecated:: 2026-07
           Use :attr:`properties` instead, it exposes **every** property the
           model provides (not a hardcoded five), under the same names as the
           model side, and evaluates them in memory-bounded chunks.
           ``posterior.derived["stellar_mass"]`` becomes
           ``posterior.properties["stellar_mass"]`` (or ``posterior.stellar_mass``).

        For MAP: computed on the single best-fit → dict of scalars.
        For NUTS/geoVI: computed on all samples → dict of arrays.

        Returns
        -------
        dict
            Keys: derived quantity names (``"stellar_mass"``, ``"sfr_100myr"``, etc.).
            For MAP: values are scalars.
            For sampling: values are arrays of shape (n_samples,).
            Units match the forward model convention (stellar mass in [Msun],
            SFR in [Msun/yr]).

        Notes
        -----
        This is a cached property, computed on first access and cached thereafter.
        Requires ``_model`` to be set (populated automatically by ``Fitter.run()``).
        For stochastic SFH, unresolved bursts are included in ``sfr_10myr`` and
        ``sfr_100myr`` outputs.

        Examples
        --------
        Prefer :attr:`properties`, the same names, every property the model
        publishes rather than a hardcoded five, and credible intervals
        without a manual percentile call:

        >>> stellar_masses = result.properties["stellar_mass"]  # (n_samples,)
        >>> lo, med, hi = result.properties.ci("stellar_mass")
        """
        warnings.warn(
            "Posterior.derived is deprecated; use Posterior.properties instead. "
            "It carries every property the model provides (not this hardcoded five) "
            "under the same names the model side uses, and evaluates them in "
            "memory-bounded chunks. Replace posterior.derived['stellar_mass'] with "
            "posterior.properties['stellar_mass'] (or posterior.stellar_mass); "
            "posterior.properties.ci('stellar_mass') gives (lo, med, hi) directly.",
            DeprecationWarning,
            stacklevel=2,
        )

        # The body below is UNCHANGED on purpose. `derived` routes through
        # `predict_sfh_quantities`, a separate internal recompute path from the
        # orchestrator `state_to_*` functions the property catalog is pinned to,
        # so the two agree to ~1e-10 but are not bit-identical (the Phase 1
        # finding). Contract §7 requires a *bit-exact* shim for one cycle, so we
        # keep the old numbers rather than silently re-routing every existing
        # user's results through the new path.
        if self._model is None:
            raise RuntimeError("No model reference, cannot compute derived quantities")

        if self.samples is None:
            # MAP: single point
            return self._derived_at(self._with_runtime(self.params))

        # vmap materializes the whole batch at once, so very large posteriors
        # can exhaust memory here with no obvious culprit, warn before it hurts.
        n_samples = next(iter(self.samples.values())).shape[0]
        if n_samples > 20_000:
            warnings.warn(
                f"Computing derived quantities vmaps the SFH forward pass over "
                f"all {n_samples} posterior samples at once, which can use "
                "significant memory. Consider thinning first, e.g. "
                "posterior.properties on result.resample(key, n=2000).",
                UserWarning,
                stacklevel=2,
            )

        # The PRIVATE twin. `predict_sfh_quantities` is deprecated (#1049), and a
        # deprecated shim must not warn about a *second* method the user never
        # called, `derived` already tells them what to do. The public name is
        # also invisible to the acceptance grep, because vmap takes the method as
        # a REFERENCE (`vmap(model.name)`), not a call (`model.name(...)`).
        predict, runtime = self._model._predict_sfh_quantities, self.runtime_values
        sfh_batch = jax.vmap(lambda p: predict({**p, **runtime}))(self.samples)

        # Extract and convert NamedTuple fields to dict
        return {
            "stellar_mass": sfh_batch.stellar_mass,
            "stellar_mass_surviving": sfh_batch.stellar_mass_surviving,
            "sfr_100myr": sfh_batch.sfr_100myr,
            "sfr_10myr": sfh_batch.sfr_10myr,
            "ssfr": sfh_batch.ssfr,
        }

    def line_fluxes(self) -> dict[str, tuple[float, float, float]]:
        """Emission line flux posterior summaries.

        Returns median and 68% credible interval for each emission line.

        Returns
        -------
        dict
            ``{line_name: (median, lo_68, hi_68)}`` for each emission line.
            Flux units match the input data [erg/s/cm²]. For MAP results, all three
            values are the same (single-point estimate).

        Raises
        ------
        ValueError
            If no emission line fluxes are available. Set
            ``LineTreatment(mode="marginalized")`` or ``"fitted"`` on the observation to enable.

        Notes
        -----
        Each line's credible interval is computed as the 16th, 50th, and 84th
        percentiles of the posterior samples. For single samples (MAP), all three
        values coincide.

        Examples
        --------
        ::

            fluxes = result.line_fluxes()
            ha_median, ha_lo, ha_hi = fluxes["Halpha"]
        """
        if self.eline_fluxes is None:
            raise ValueError(
                "No emission line fluxes available. "
                "Set LineTreatment(mode='marginalized' or 'fitted') on the observation."
            )
        result = {}
        for i, name in enumerate(self.eline_names):
            if self.eline_fluxes.ndim == 1:
                # MAP: single estimate
                val = float(self.eline_fluxes[i])
                result[name] = (val, val, val)
            else:
                flux_i = self.eline_fluxes[:, i]
                lo, med, hi = jnp.percentile(flux_i, jnp.array([16.0, 50.0, 84.0]))
                result[name] = (float(med), float(lo), float(hi))
        return result

    def bpt_nii(self) -> tuple[jnp.ndarray, jnp.ndarray]:
        """BPT-NII ([NII]/Hα vs [OIII]/Hβ) diagram coordinates.

        Returns log10 line ratios for each posterior sample.

        Returns
        -------
        log_nii_ha : ndarray, shape (n_samples,) or scalar
            log10([NII]6584 / Hα). For MAP, returns scalar.
        log_oiii_hb : ndarray, shape (n_samples,) or scalar
            log10([OIII]5007 / Hβ). For MAP, returns scalar.

        Raises
        ------
        ValueError
            If emission line fluxes are not available or BPT lines are missing.

        Notes
        -----
        The BPT diagram is a standard AGN/SF diagnostic that uses the ratios
        [NII]/Hα (x-axis) and [OIII]/Hβ (y-axis). Non-detections (negative
        or zero fluxes) are returned as NaN and will not be plotted.
        Diagnostic lines follow Kewley et al. (2001, 2006) conventions.

        Examples
        --------
        ::

            x, y = result.bpt_nii()
            plt.scatter(x, y, alpha=0.3)
            # Overlay diagnostic lines from starburst/Seyfert boundaries
        """
        if self.eline_fluxes is None:
            raise ValueError("No emission line fluxes available.")
        names = list(self.eline_names)
        required = ["NII_6584", "Halpha", "OIII_5007", "Hbeta"]
        missing = [n for n in required if n not in names]
        if missing:
            raise ValueError(f"BPT lines not in catalog: {missing}")

        def _get(name):
            """Return emission line flux (scalar or array) for the given line name."""
            idx = names.index(name)
            if self.eline_fluxes.ndim == 1:
                return self.eline_fluxes[idx]
            return self.eline_fluxes[:, idx]

        nii = _get("NII_6584")
        ha = _get("Halpha")
        oiii = _get("OIII_5007")
        hb = _get("Hbeta")
        # NaN for non-detections (negative amplitudes); clamping to 1e-30 would
        # give log10(1e-30/F) ~ -30 and corrupt BPT diagrams.
        log_nii_ha = jnp.where(
            (nii > 0) & (ha > 0),
            jnp.log10(jnp.maximum(nii, 1e-30) / jnp.maximum(ha, 1e-30)),
            jnp.nan,
        )
        log_oiii_hb = jnp.where(
            (oiii > 0) & (hb > 0),
            jnp.log10(jnp.maximum(oiii, 1e-30) / jnp.maximum(hb, 1e-30)),
            jnp.nan,
        )
        return log_nii_ha, log_oiii_hb

    def bpt_class(self):
        r"""Classify each posterior draw as SF / composite / AGN on the BPT-NII diagram.

        Uses the standard demarcation lines:

        - **Kauffmann et al. 2003** [1]_, separates pure SF from
          composite (SF + AGN admixture).
        - **Kewley et al. 2001** [2]_, separates composite from
          pure AGN/Seyfert.

        Below Kauffmann ⇒ ``"SF"``; between Kauffmann and Kewley ⇒
        ``"composite"``; above Kewley ⇒ ``"AGN"``. Non-detections
        (NaN ratios) return ``"unknown"``.

        Returns
        -------
        str or ndarray of dtype <U9
            For MAP results: a single label string.
            For sampling results: a length-``n_samples`` array of labels.

        Raises
        ------
        ValueError
            If emission line fluxes are unavailable or BPT lines absent.

        Notes
        -----
        Kauffmann+2003 demarcation:

        .. math::

            \log_{10}\!\frac{[\mathrm{O\,III}]}{H\beta} =
            \frac{0.61}{\log_{10}([\mathrm{N\,II}]/H\alpha) - 0.05} + 1.30
            \quad (\text{for }\log [\mathrm{N\,II}]/H\alpha < 0.05)

        Kewley+2001 demarcation:

        .. math::

            \log_{10}\!\frac{[\mathrm{O\,III}]}{H\beta} =
            \frac{0.61}{\log_{10}([\mathrm{N\,II}]/H\alpha) - 0.47} + 1.19
            \quad (\text{for }\log [\mathrm{N\,II}]/H\alpha < 0.47)

        Points right of the asymptote (:math:`\log [\mathrm{N\,II}]/H\alpha
        \ge 0.47`) are classified as AGN regardless of [O III]/Hβ.

        References
        ----------
        .. [1] Kauffmann, G. et al., 2003, MNRAS, 346, 1055.
        .. [2] Kewley, L. J. et al., 2001, ApJ, 556, 121.

        Examples
        --------
        >>> labels = result.bpt_class()
        >>> import numpy as np
        >>> agn_lum_ratio = float(np.mean(np.asarray(labels) == "AGN"))
        """
        x, y = self.bpt_nii()  # log_nii_ha, log_oiii_hb
        x_arr = np.asarray(x)
        y_arr = np.asarray(y)
        scalar_input = x_arr.ndim == 0
        x_arr = np.atleast_1d(x_arr)
        y_arr = np.atleast_1d(y_arr)

        # Demarcation curves; defined only for x < asymptote.
        with np.errstate(divide="ignore", invalid="ignore"):
            kauffmann = 0.61 / (x_arr - 0.05) + 1.30
            kewley = 0.61 / (x_arr - 0.47) + 1.19

        labels = np.full(x_arr.shape, "unknown", dtype="<U9")
        finite = np.isfinite(x_arr) & np.isfinite(y_arr)

        # AGN region: right of Kewley asymptote (x >= 0.47) OR above Kewley curve.
        agn = finite & ((x_arr >= 0.47) | (y_arr > kewley))
        # Composite: above Kauffmann but below Kewley (and left of Kewley asymptote).
        composite = finite & ~agn & ((x_arr >= 0.05) | (y_arr > kauffmann))
        # SF: everything finite that's not AGN or composite.
        sf = finite & ~agn & ~composite

        labels[sf] = "SF"
        labels[composite] = "composite"
        labels[agn] = "AGN"

        if scalar_input:
            return str(labels[0])
        return labels

    def balmer_decrement(self) -> tuple[float, float, float]:
        """Observed Hα/Hβ ratio from posterior line fluxes.

        Returns the posterior distribution of the Balmer decrement
        (Hα/Hβ), which is a direct dust attenuation diagnostic.
        The intrinsic Case B ratio is 2.86; higher values indicate dust.

        Returns
        -------
        tuple
            ``(median, lo_68, hi_68)`` of Hα/Hβ (dimensionless ratio).
            For MAP results, all three values are equal. NaN when no draw has
            both lines detected.

        Raises
        ------
        ValueError
            If Hα or Hβ fluxes are not available.

        Warns
        -----
        UserWarning
            If any draw has a non-positive Hα or Hβ flux. The ratio is undefined
            for such a draw, so the percentiles describe the remaining draws only.

        Notes
        -----
        The Balmer decrement (Hα/Hβ flux ratio) is insensitive to stellar
        population age and metallicity; deviations from the intrinsic Case B
        value of 2.86 (Osterbrock 1989) directly indicate dust attenuation.
        A Balmer decrement > 3.0 typically indicates significant dust.

        Examples
        --------
        ::

            med, lo, hi = result.balmer_decrement()
            print(f"Ha/Hb = {med:.2f} [{lo:.2f}, {hi:.2f}]")
            # Intrinsic Case B = 2.86; excess indicates dust attenuation
        """
        if self.eline_fluxes is None:
            raise ValueError("No emission line fluxes available.")
        names = list(self.eline_names)
        for n in ["Halpha", "Hbeta"]:
            if n not in names:
                raise ValueError(f"Required line '{n}' not in catalog.")

        def _get(name):
            """Return emission line flux (scalar or array) for the given line name."""
            idx = names.index(name)
            if self.eline_fluxes.ndim == 1:
                return self.eline_fluxes[idx]
            return self.eline_fluxes[:, idx]

        ha, hb = _get("Halpha"), _get("Hbeta")
        # Same non-detection rule as bpt_nii: a clamped ratio would read as a measurement (#1404).
        ok = (ha > 0) & (hb > 0)
        ratio = jnp.where(ok, ha / jnp.where(ok, hb, 1.0), jnp.nan)
        if ratio.ndim == 0:
            v = float(ratio)
            return (v, v, v)
        n_undefined = int(jnp.sum(~ok))
        if n_undefined:
            warnings.warn(
                f"Hα/Hβ is undefined in {n_undefined} of {ratio.shape[0]} draws (non-positive "
                "Hα or Hβ flux); the percentiles describe the remaining draws only.",
                UserWarning,
                stacklevel=2,
            )
        lo, med, hi = jnp.nanpercentile(ratio, jnp.array([16.0, 50.0, 84.0]))
        return (float(med), float(lo), float(hi))

    # ── Component decomposition (AGN + host) ─────────────────────

    def sed_components(self, wavelength=None) -> dict:
        r"""Per-component SEDs across posterior draws.

        Decomposes the model prediction into stellar (attenuated /
        intrinsic) + nebular + shock + dust IR + AGN + H2 + radio + X-ray
        for every posterior sample (or the MAP point estimate).

        Parameters
        ----------
        wavelength : array_like, optional
            Ignored. The model's SSP wavelength grid is used; interpolate the
            returned arrays if a different grid is needed.

        Returns
        -------
        dict
            Keys: ``wavelength``, ``sed_total``,
            ``sed_attenuated``, ``sed_intrinsic``, ``sed_nebular``,
            ``sed_shock``, ``sed_dust_ir``, ``sed_agn``, ``sed_agn_disc``,
            ``sed_agn_torus``, ``sed_agn_lines`` (nlr+blr+feii),
            ``sed_agn_lines_attenuated``, ``sed_agn_polar``,
            ``sed_molecular``, ``sed_radio``, ``sed_xray``. The
            ``sed_agn_*`` sub-block keys are zeros for a non-composable
            (monolithic) AGN model or no AGN component at all.
            Each component array has shape ``(n_wave,)`` for MAP and
            ``(n_samples, n_wave)`` for sampling.

        Raises
        ------
        ValueError
            If no forward model is attached.

        Notes
        -----
        ``sed_attenuated`` is the stellar SED after dust attenuation and
        ``sed_intrinsic`` the stellar SED before it. ``sed_total`` is the total
        model SED after all components are applied.

        Examples
        --------
        >>> comp = result.sed_components()
        >>> agn_to_total = comp["sed_agn"] / comp["sed_total"]
        """
        if self._model is None:
            raise ValueError(
                "No forward model attached; cannot compute sed_components(). "
                "Refit with the model accessible."
            )
        del wavelength  # reserved for a future re-grid hook
        model = self._model

        def _one(p: dict) -> dict:
            from tengri.forward.component_factory import state_to_sed_components

            # predict_state self-merges the spec's Fixed values and refuses a
            # Fixed key of its own (#2296); merging here first would hand it
            # an already-merged dict and trip that refusal on values THIS
            # call injected, not on anything the caller overrode -- the same
            # hazard Prediction/Catalog avoid by keeping a free-only params
            # dict alongside the merged one.
            state = model.predict_state(p)
            return state_to_sed_components(state)

        if self.samples is None:
            return _one(self._with_runtime(self.params))

        # Sampling path: one orchestrator pass per draw, compiled in bounded chunks.
        sample_keys = [k for k, v in self.samples.items() if v.ndim >= 1]
        if sample_keys:
            comp = _map_over_draws(
                _one,
                self.samples,
                owner=model,
                name="sed_components",
                runtime=self.runtime_values,
            )
        else:
            comp = jax.tree_util.tree_map(
                lambda x: x[None], _one(self._with_runtime(self.samples))
            )
        return {**comp, "wavelength": comp["wavelength"][0]}

    def agn_fraction(self, wavelength=None) -> jnp.ndarray:
        r"""Wavelength-resolved AGN luminosity fraction.

        Returns the median over posterior draws of ``L_agn(λ) /
        L_total(λ)`` (or the MAP point estimate as a single curve).

        Parameters
        ----------
        wavelength : array_like, optional
            Rest-frame wavelength grid. Defaults to the model's grid.

        Returns
        -------
        ndarray, shape (n_wave,)
            Median AGN fraction at each wavelength.

        Notes
        -----
        Wraps :meth:`sed_components`. To get full credible intervals
        on the fraction, call ``sed_components`` directly and compute
        percentiles on ``sed_agn / sed_total``.
        """
        comp = self.sed_components(wavelength=wavelength)
        agn = jnp.asarray(comp["sed_agn"])
        total = jnp.asarray(comp["sed_total"])
        # Select the divisor before dividing, so no quotient is formed where total is zero.
        positive = total > 0.0
        safe_total = jnp.where(positive, total, 1.0)
        ratio = jnp.where(positive, agn / safe_total, 0.0)
        if self.samples is None:
            return ratio
        return jnp.asarray(np.median(np.asarray(ratio), axis=0))

    def balmer_av(self) -> tuple[float, float, float]:
        r"""Visual extinction A(V) from the Balmer decrement (Calzetti+2000).

        Converts the observed Hα/Hβ ratio to a V-band attenuation
        assuming Case B recombination (intrinsic ratio 2.86) and the
        Calzetti et al. 2000 [1]_ starburst attenuation law
        (:math:`R_V = 4.05`, :math:`k(H\alpha) = 2.53`, :math:`k(H\beta) = 3.61`).

        Returns
        -------
        tuple
            ``(median, lo_68, hi_68)`` of A(V) in [mag]. For MAP results
            all three values are equal. Negative values are returned
            as-is (unphysical, but informative for noisy data, clip
            externally if desired).

        Raises
        ------
        ValueError
            If Hα or Hβ fluxes are not available.

        Notes
        -----
        .. math::

            E(B-V) &= \frac{\log_{10}\!\left(R_{\rm obs}/2.86\right)}
            {0.4\,\left(k(H\beta) - k(H\alpha)\right)} \\
            A(V) &= R_V \cdot E(B-V)

        For Calzetti+2000:
        :math:`0.4 \cdot (k(H\beta) - k(H\alpha)) = 0.432`,
        :math:`R_V = 4.05`, so
        :math:`A(V) \approx 9.375 \, \log_{10}(R_{\rm obs}/2.86)`.

        References
        ----------
        .. [1] Calzetti, D. et al., 2000, ApJ, 533, 682.

        Examples
        --------
        >>> av_med, av_lo, av_hi = result.balmer_av()
        """
        med, lo, hi = self.balmer_decrement()
        # Calzetti+2000 conversion constants
        _K_HALPHA = 2.53
        _K_HBETA = 3.61
        _R_V = 4.05
        _DENOM = 0.4 * (_K_HBETA - _K_HALPHA)  # 0.432
        _CASE_B = 2.86

        def _to_av(r: float) -> float:
            return _R_V * float(np.log10(r / _CASE_B)) / _DENOM

        return _to_av(med), _to_av(lo), _to_av(hi)

    def equivalent_widths(
        self,
        window_aa: float = 20.0,
        continuum_width_aa: float = 50.0,
    ) -> dict[str, tuple[float, float, float]]:
        """Rest-frame emission line equivalent widths from posterior samples.

        For each emission line, predicts the rest-frame SED for each posterior
        sample (or the MAP point estimate) using the attached forward model
        and integrates the line flux relative to the local continuum estimated
        from sidebands flanking the line. Sign convention follows
        :func:`tengri.analysis.diagnostics.spectral.equivalent_width`:
        positive EW for emission, negative for absorption.

        Parameters
        ----------
        window_aa : float, optional
            Half-width of the line integration window [Angstrom]. Default 20.
        continuum_width_aa : float, optional
            Width of each sideband used to estimate the continuum [Angstrom].
            Sidebands sit at ``[lambda_0 +/- window +/- continuum_width]``.
            Default 50.

        Returns
        -------
        dict
            ``{line_name: (median_EW, lo_68, hi_68)}`` in [Angstrom]. For MAP
            results, all three values coincide.

        Raises
        ------
        ValueError
            If ``eline_fluxes`` / ``eline_wavelengths`` are unavailable, or if
            no forward model is attached to compute the continuum.

        Warns
        -----
        UserWarning
            If a line has no defined width in some draws (the model spectrum does
            not cover its window or has no continuum there). The percentiles
            describe the remaining draws only; with none left they are NaN.

        Notes
        -----
        The continuum is estimated locally per line from the model-predicted rest-frame SED, *not*
        from a precomputed continuum-only grid. The sideband choice therefore must avoid
        contamination from neighboring
        emission lines; defaults are tuned for optical BPT lines.

        Examples
        --------
        ::

            ew = result.equivalent_widths()
            ha_med, ha_lo, ha_hi = ew["Halpha"]
        """
        if self.eline_fluxes is None or self.eline_wavelengths is None:
            raise ValueError(
                "No emission line fluxes available. "
                "Set LineTreatment(mode='marginalized' or 'fitted') on the observation."
            )
        if self._model is None:
            raise ValueError(
                "No forward model attached; cannot compute continuum for "
                "equivalent_widths(). Refit with the model accessible."
            )

        from tengri.analysis.diagnostics.spectral import equivalent_width

        names = list(self.eline_names)
        wavelengths = [float(w) for w in np.asarray(self.eline_wavelengths)]

        model = self._model

        def _ew_for_params(p: dict) -> jnp.ndarray:
            sed = model._predict_rest_sed(p)
            return jnp.stack(
                [
                    equivalent_width(sed.wavelength, sed.sed, lc, window_aa, continuum_width_aa)
                    for lc in wavelengths
                ]
            )

        if self.samples is None:
            # MAP: one prediction.
            ew_arr = np.asarray(_ew_for_params(self._with_runtime(self.params)))
            return {name: (float(ew_arr[i]),) * 3 for i, name in enumerate(names)}

        # Sampling: predict per draw, then take percentiles over draws.
        keys = [k for k, v in self.samples.items() if v.ndim >= 1]
        if not keys:
            ew_arr = np.asarray(_ew_for_params(self._with_runtime(self.params)))
            return {name: (float(ew_arr[i]),) * 3 for i, name in enumerate(names)}

        ew_name = (
            "equivalent_widths",
            float(window_aa),
            float(continuum_width_aa),
            tuple(wavelengths),
        )
        ew_samples = np.asarray(
            _map_over_draws(
                _ew_for_params,
                self.samples,
                owner=model,
                name=ew_name,
                runtime=self.runtime_values,
            )
        )

        result: dict[str, tuple[float, float, float]] = {}
        for j, name in enumerate(names):
            widths = ew_samples[:, j]
            defined = widths[~np.isnan(widths)]
            if defined.size < widths.size:
                warnings.warn(
                    f"The equivalent width of {name} is undefined in "
                    f"{widths.size - defined.size} of {widths.size} draws (no continuum or no "
                    "coverage at the line); the percentiles describe the remaining draws only.",
                    UserWarning,
                    stacklevel=2,
                )
            if not defined.size:
                result[name] = (float("nan"), float("nan"), float("nan"))
                continue
            lo, med, hi = np.percentile(defined, [16.0, 50.0, 84.0])
            result[name] = (float(med), float(lo), float(hi))
        return result

    # ── Summary statistics ────────────────────────────────────────

    def information(self, params=None):
        """How much of this posterior the data measured, mode by mode.

        A flexible model always *returns* a posterior; this reports how much of
        it the data determined and how much is the prior reflected back.

        Parameters
        ----------
        params : dict of str to float, optional
            Point to expand around, in physical units. Default ``None`` uses
            this fit's own point estimate.

        Returns
        -------
        ParameterInformation
            ``n_eff``, per-mode shrinkage, and the per-parameter attribution.
            ``print(info.summary())`` is the intended first look.

        Warns
        -----
        RuntimeWarning
            If the expansion point is not a mode, in which case the curvature
            is not the posterior precision and ``n_eff`` means nothing. This
            fires more often than expected: on a 25-parameter field model an
            under-converged MAP reported ``n_eff`` 17.6 where the converged fit
            gives 4.9.

        See Also
        --------
        tengri.parameter_information : the same measurement as a free function.

        Notes
        -----
        Not JIT-compatible; call it on a finished fit.

        Examples
        --------
        >>> post = ForwardModel.build(sed=model).fit(data, noise, method="map")  # doctest: +SKIP
        >>> print(post.information().summary())  # doctest: +SKIP
        """
        from tengri.inference.information import parameter_information

        return parameter_information(self, params)

    def stats(self) -> dict:
        """Median and 68% credible intervals for all parameters.

        Returns
        -------
        dict
            Keys: parameter names (excluding ``"psd_xi"`` latent field). A per-galaxy
            parameter of a population fit has one key per galaxy, ``name[i]``.
            Values: dict with ``"median"``, ``"lo_68"``, ``"hi_68"``
            for sampling methods, or ``"value"`` for MAP.

        Notes
        -----
        For MCMC and VI results, credible intervals are 16th and 84th percentiles.
        For MAP results, returns point estimates without intervals.
        Does not include high-dimensional latent fields (``psd_xi``).

        Examples
        --------
        >>> stats = result.stats()
        >>> print(stats["stellar_mass"])
        {"median": 10.5, "lo_68": 10.3, "hi_68": 10.7}  # sampling
        # or
        {"value": 10.5}  # MAP
        """
        result = {}

        if self.samples is None:
            # MAP: point estimates
            for name, val in _scalar_columns(self.params, first_axis=0).items():
                result[name] = {"value": float(val)}
        else:
            # Sampling: percentiles
            for name, vals in _scalar_columns(self.samples).items():
                result[name] = {
                    "median": float(np.median(vals)),
                    "lo_68": float(np.percentile(vals, 16)),
                    "hi_68": float(np.percentile(vals, 84)),
                }

        return result

    def _what_was_fit(self) -> str:
        """One line saying what was fit: free parameters, photometric bands, redshift handling.

        Empty when no model is attached (a Posterior read back with ``Posterior.load``). This is
        what ``Galaxy.explain()`` printed before the facade was removed (#3547 D2).
        """
        model = self._model
        if model is None:
            return ""
        spec = getattr(model, "spec", None)
        observation = getattr(model, "observation", None)
        photometry = getattr(observation, "photometry", None)
        n_bands = photometry.n_filters if photometry is not None else 0
        free = tuple(getattr(spec, "free_params", ()) or ())
        z_state = "z free" if "redshift" in free else "z fixed"
        n_galaxies = self._n_galaxies()
        who = "" if n_galaxies is None else f" for each of {n_galaxies} galaxies"
        shared = [name for name in free if name in getattr(_population_sed(model), "shared", ())]
        if shared:
            who += f" ({len(shared)} shared)"
        return (
            f"Fit of {len(free)} free parameters{who} to {n_bands} photometric bands, {z_state}."
        )

    def plot(self, figsize: tuple[int, int] = (14, 5)):
        """Two-panel figure: the posterior predictive SED and the star formation history.

        The one plot of a fit (it replaces ``Galaxy.plot()``, #3547 D2): :meth:`plot_sed` on
        the left, :meth:`plot_sfh` on the right.

        Parameters
        ----------
        figsize : tuple of int, optional
            Figure size (width, height) in inches.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.

        Raises
        ------
        ImportError
            If matplotlib is not installed.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("Plotting requires matplotlib: pip install matplotlib") from None

        fig, (ax_sed, ax_sfh) = plt.subplots(1, 2, figsize=figsize)
        self.plot_sed(ax=ax_sed)
        self.plot_sfh(ax=ax_sfh)
        fig.tight_layout()
        return fig

    def summary(self) -> None:
        """Print the per-parameter median ± 68% credible interval table.

        Convenience wrapper around :meth:`summary_table` that prints
        directly, typically the first call after a fit::

            posterior = fitter.run("nuts")
            posterior.summary()
        """
        print(self.summary_table())

    def summary_str(self) -> str:
        """Return the summary as a string.

        Same content as :meth:`summary_table`. ``tengri.Parameters.summary_str``
        returns the same kind of string.
        """
        return self.summary_table()

    def summary_table(self) -> str:
        """Return a formatted string table of parameter summaries.

        For MAP: shows parameter values.
        For sampling: shows median with 68% credible intervals, ESS and split R-hat.

        Returns
        -------
        str
            Formatted table string with method, sample count, wall time,
            parameter statistics, and diagnostics.

        Notes
        -----
        The table includes:

        - Method name and number of samples (or ``"MAP"``)
        - Wall-clock time in seconds
        - Parameter names with median and credible intervals
        - Effective sample size (ESS) and split R-hat for sampling methods; ``-``
          where a value is undefined (a frozen parameter, a short chain)
        - Method-specific diagnostics (accept rate, divergences, loss, etc.)
        - Log evidence (if available from nested sampling)

        Examples
        --------
        >>> print(result.summary_table())
        Posterior  method: mcmc_nuts  samples: 1000  wall_time: 5.2s
        ─────────────────────────────────────────────────────────────
          Parameter                   Median        16%        84%     ESS   R-hat
          ──────────────────────────────────────────────────────────────────────────
          ...
        """
        sep = "─" * (66 if self.samples is None else 76)
        lines: list[str] = []
        n_samples = "MAP" if self.samples is None else next(iter(self.samples.values())).shape[0]
        lines.append(
            f"Posterior  method: {self.method}  "
            f"samples: {n_samples}  "
            f"wall_time: {self.wall_time_s:.1f}s"
        )
        what = self._what_was_fit()
        if what:
            lines.append(what)
        lines.append(sep)

        stats = self.stats()
        if not stats:
            lines.append("  (no parameters)")
            lines.append(sep)
            return "\n".join(lines)

        if self.samples is None:
            # MAP table
            hdr = f"  {'Parameter':<32s} {'Value':>12s}"
            lines.append(hdr)
            lines.append("  " + "─" * 44)
            for name in sorted(stats):
                val = stats[name]["value"]
                lines.append(f"  {name:<32s} {val:>12.4f}")
        else:
            # Sampling table with credible intervals, ESS and split R-hat
            ess = self.effective_sample_size()
            try:
                rhat = self.rhat()
            except ValueError:
                # rhat() refuses a frozen chain (every parameter static, #1438)
                rhat = {}
            hdr = (
                f"  {'Parameter':<28s} {'Median':>9s} {'16%':>9s} {'84%':>9s} "
                f"{'ESS':>7s} {'R-hat':>7s}"
            )
            lines.append(hdr)
            lines.append("  " + "─" * 74)
            for name in sorted(stats):
                s = stats[name]
                med = f"{s['median']:.4f}"
                lo = f"{s['lo_68']:.4f}"
                hi = f"{s['hi_68']:.4f}"
                ess_val = ess.get(name, np.nan)
                ess_str = f"{ess_val:.0f}" if np.isfinite(ess_val) else "-"
                rhat_val = rhat.get(name, np.nan)
                rhat_str = f"{rhat_val:.3f}" if np.isfinite(rhat_val) else "-"
                lines.append(
                    f"  {name:<28s} {med:>9s} {lo:>9s} {hi:>9s} {ess_str:>7s} {rhat_str:>7s}"
                )

        # Diagnostics summary
        diag = self.diagnostics
        diag_parts: list[str] = []
        if "accept_rate" in diag:  # key from raytrace (fitter.py:3509)
            diag_parts.append(f"accept={diag['accept_rate']:.1%}")
        if "n_divergent" in diag:  # key from NUTS (nuts.py:193)
            diag_parts.append(f"divergences={diag['n_divergent']}")
        if "final_loss" in diag:
            diag_parts.append(f"loss={diag['final_loss']:.2f}")
        pareto_k = diag.get("pareto_k")
        if pareto_k is not None and np.isfinite(pareto_k):
            entry = f"pareto_k={pareto_k:.2f}"
            limit = diag.get("pareto_k_threshold")
            if limit is not None and pareto_k > limit:
                entry += f" (> {limit:.2f}, importance weights unreliable)"
            diag_parts.append(entry)
        importance_ess = diag.get("importance_ess")
        if importance_ess is not None and np.isfinite(importance_ess):
            entry = f"importance_ess={importance_ess:.0f}"
            if importance_ess < IMPORTANCE_ESS_FLOOR:
                entry += f" (< {IMPORTANCE_ESS_FLOOR}, low)"
            diag_parts.append(entry)
        if diag_parts:
            lines.append("")
            lines.append(f"  Diagnostics: {', '.join(diag_parts)}")

        if self.log_evidence is not None:
            err = self.diagnostics.get("log_evidence_err")
            if err is not None:
                lines.append(f"  log Z (evidence) = {self.log_evidence:.2f} ± {err:.2f}")
            else:
                lines.append(f"  log Z (evidence) = {self.log_evidence:.2f}")

        lines.append(sep)
        return "\n".join(lines)

    # ── Autocorrelation and effective sample size ─────────────────

    @staticmethod
    def _autocorrelation_1d(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
        """Compute normalized autocorrelation function for a 1D chain.

        Uses FFT for efficiency (O(N log N) instead of O(N * max_lag)).
        """
        n = len(x)
        if max_lag is None:
            max_lag = n // 2
        max_lag = min(max_lag, n - 1)

        x = x - np.mean(x)
        var = np.var(x)
        if var < 1e-30:
            return np.zeros(max_lag + 1)

        # FFT-based autocorrelation
        fft_size = 2 ** int(np.ceil(np.log2(2 * n)))
        fft_x = np.fft.rfft(x, n=fft_size)
        acf_full = np.fft.irfft(fft_x * np.conj(fft_x))
        acf = acf_full[: max_lag + 1] / (var * n)
        return acf

    def autocorrelation(self, max_lag: int | None = None) -> dict:
        """Compute autocorrelation function for each scalar parameter.

        Parameters
        ----------
        max_lag : int, optional
            Maximum lag. Default: n_samples // 2.

        Returns
        -------
        dict
            Keys: parameter names.
            Values: ndarray of autocorrelation from lag 0 to max_lag.
            ACF[0] = 1.0 for every parameter that varies.

        Notes
        -----
        Normalized so that ACF[0] = 1 and ACF[k] ∈ [-1, 1]. Parameters with
        zero variance return zeros at every lag, ACF[0] included.

        Examples
        --------
        >>> acf = result.autocorrelation()
        >>> lag_cutoff = np.argmax(acf["stellar_mass"] < 0.05)
        >>> print(f"ACF drops below 0.05 at lag {lag_cutoff}")
        """
        if self.samples is None:
            raise ValueError("Autocorrelation requires samples (not MAP)")

        return {
            name: self._autocorrelation_1d(column, max_lag)
            for name, column in _scalar_columns(self.samples).items()
        }

    def effective_sample_size(self) -> dict:
        """Estimate effective sample size (ESS) for each parameter.

        Uses Sokal's self-consistent window method (Behroozi 2025):
        τ = 1 + 2 Σ ρ(k), truncated at k > 5τ. Takes the max of
        standard and absolute-deviation autocorrelation times for
        a conservative estimate.

        Returns
        -------
        dict
            Keys: parameter names. Values: ESS (float).
            ESS = N / τ, where N is the total number of samples
            and τ is the integrated autocorrelation time.

        Notes
        -----
        ESS measures the number of independent samples. Low ESS
        (< 100 for typical analyses) indicates poor mixing.
        The threshold N > 5τ (equivalently ESS > N/5) indicates
        adequate sampling for most purposes.

        Examples
        --------
        >>> ess = result.effective_sample_size()
        >>> print(f"Stellar mass ESS: {ess['stellar_mass']:.0f}")
        >>> if ess["stellar_mass"] < 100:
        ...     print("Warning: low ESS, may need more samples")
        """
        if self.samples is None:
            raise ValueError("ESS requires samples (not MAP)")

        from tengri.analysis.diagnostics.autocorrelation import effective_sample_size_by_chain

        ess_info = effective_sample_size_by_chain(self._chain_samples())
        return {name: info["ess"] for name, info in ess_info.items()}

    def autocorrelation_time(self) -> dict:
        """Estimate integrated autocorrelation time for each parameter.

        Uses Sokal's self-consistent window method with both standard
        and absolute-deviation modes (Behroozi 2025).

        Returns
        -------
        dict
            Keys: parameter names.
            Values: dict with ``'tau_standard'``, ``'tau_absolute'``, ``'tau_max'``
            (integrated autocorrelation time), ``'ess'`` (effective sample size),
            ``'chain_converged'`` (bool, True if N > 5τ_max).

        Notes
        -----
        Two autocorrelation time estimates are computed:

        - tau_standard: based on standard ACF
        - tau_absolute: based on absolute-deviation ACF (robust to mean/variance changes)

        The maximum is returned (conservative). ESS = N / tau_max.
        Convergence flag uses the criterion N > 5τ_max from Behroozi (2025).

        Examples
        --------
        >>> tau_dict = result.autocorrelation_time()
        >>> for param, info in tau_dict.items():
        ...     converged = info["chain_converged"]
        ...     print(
        ...         f"{param}: tau_max={info['tau_max']:.1f}, "
        ...         f"ESS={info['ess']:.0f}, converged={converged}"
        ...     )
        """
        if self.samples is None:
            raise ValueError("Autocorrelation time requires samples (not MAP)")

        from tengri.analysis.diagnostics.autocorrelation import effective_sample_size_by_chain

        return effective_sample_size_by_chain(self._chain_samples())

    def check_convergence(self, verbose: bool = True) -> dict:
        """Check chain convergence using autocorrelation diagnostics.

        Follows Behroozi (2025): chain is converged when N > 5τ for
        all parameters.

        Parameters
        ----------
        verbose : bool
            Print diagnostics table.

        Returns
        -------
        dict
            Keys: ``'all_converged'`` (bool), ``'params'`` (dict per-parameter
            convergence info), ``'warnings'`` (list of unconverged parameters).

        Notes
        -----
        Convergence criterion: N > 5τ_max for all parameters.
        If N < 5τ for any parameter, the chain is flagged as unconverged.
        See Behroozi (2025) for justification of the 5τ threshold.

        Examples
        --------
        >>> conv = result.check_convergence()
        >>> if conv["all_converged"]:
        ...     print("Chain converged!")
        ... else:
        ...     print(f"Unconverged: {conv['warnings']}")
        ...     print("Run additional samples and use refine()")
        """
        if self.samples is None:
            raise ValueError("Convergence check requires samples (not MAP)")

        from tengri.analysis.diagnostics.autocorrelation import check_chain_length

        return check_chain_length(self._chain_samples(), verbose=verbose)

    def posterior_predictive(
        self,
        data: jnp.ndarray,
        noise: jnp.ndarray,
        n_samples: int | None = None,
        key=None,
    ) -> dict[str, jnp.ndarray]:
        r"""Posterior predictive predictions, residuals, and chi^2 distribution.

        Pushes posterior draws (or the MAP point estimate) through the
        attached forward model's ``predict_photometry`` and reports
        per-draw predictions, standardized residuals, and a chi^2
        distribution against the supplied data + noise.

        Parameters
        ----------
        data : array_like, shape (n_obs,)
            Observed data the posterior was conditioned on. Same units
            as ``predict_photometry``'s output.
        noise : array_like, shape (n_obs,)
            Per-observation 1-sigma uncertainty (Gaussian).
        n_samples : int, optional
            How many posterior draws to evaluate. ``None`` (default)
            uses every available draw; for MAP results this is
            implicitly 1. For sampling results, draws are selected
            via :meth:`resample` (with replacement) using ``key``.
        key : PRNGKey, optional
            JAX PRNG key for resampling. If ``None``, defaults to
            ``jax.random.PRNGKey(0)``.

        Returns
        -------
        dict
            ``predictions``: shape ``(N, n_obs)``,
            ``residuals``: ``(data - prediction) / noise`` of shape
            ``(N, n_obs)``,
            ``chi2``: per-draw :math:`\chi^2 = \sum_i r_i^2`, shape
            ``(N,)``,
            ``chi2_median``, ``chi2_lo``, ``chi2_hi``: 16/50/84
            percentiles of the chi^2 distribution (scalars).
            ``N`` is 1 for MAP, otherwise ``n_samples`` (or the full
            chain length if ``n_samples is None``).

        Raises
        ------
        ValueError
            If no forward model is attached.

        Notes
        -----
        This is a deterministic posterior predictive (no extra noise
        realization per draw). For replicated PPCs that draw observation
        noise per sample, layer ``noise * jax.random.normal`` on top of
        ``predictions``.
        """
        if self._model is None:
            raise ValueError(
                "No forward model attached; cannot compute "
                "posterior_predictive(). Refit with the model accessible."
            )
        data_arr = jnp.asarray(data)
        noise_arr = jnp.asarray(noise)

        model = self._model
        tables = _model_tables(model)

        def _predict_one(p: dict, sh) -> jnp.ndarray:
            return jnp.asarray(model.predict_photometry(p, **sh))

        if self.samples is None:
            preds = _predict_one(self._with_runtime(self.params), tables)[None, :]
        else:
            sample_keys = [k for k, v in self.samples.items() if v.ndim >= 1]
            n_total = int(self.samples[sample_keys[0]].shape[0]) if sample_keys else 0
            if not sample_keys or n_total == 0:
                preds = _predict_one(self._with_runtime(self.params), tables)[None, :]
            else:
                if n_samples is None or n_samples >= n_total:
                    indices = np.arange(n_total)
                else:
                    if key is None:
                        key = jax.random.PRNGKey(0)
                    indices = np.asarray(
                        jax.random.choice(key, n_total, shape=(int(n_samples),), replace=True)
                    )
                preds = _map_over_draws(
                    _predict_one,
                    self.samples,
                    indices=indices,
                    owner=model,
                    name="posterior_predictive",
                    runtime=self.runtime_values,
                    shared=tables,
                )

        residuals = (data_arr[None, :] - preds) / noise_arr[None, :]
        chi2 = jnp.sum(residuals**2, axis=1)
        chi2_np = np.asarray(chi2)
        if chi2_np.shape[0] >= 1:
            lo, med, hi = np.percentile(chi2_np, [16.0, 50.0, 84.0])
        else:
            lo = med = hi = float("nan")
        return {
            "predictions": preds,
            "residuals": residuals,
            "chi2": chi2,
            "chi2_median": float(med),
            "chi2_lo": float(lo),
            "chi2_hi": float(hi),
        }

    def _n_chains(self) -> int:
        return max(int((self.diagnostics or {}).get("n_chains", 1) or 1), 1)

    def _chain_samples(self) -> dict[str, np.ndarray]:
        """Scalar columns as ``(n_chains, n_draw)``: the view the ESS checks pool over."""
        from tengri.analysis.diagnostics.autocorrelation import chain_matrix

        samples = self.samples
        if samples is None:
            raise ValueError("chain view requires samples (not a MAP result)")
        n_chains = self._n_chains()
        return {k: chain_matrix(v, n_chains) for k, v in _scalar_columns(samples).items()}

    def rhat(self, exclude_prefixes: tuple[str, ...] = ("psd_xi",)) -> dict[str, float]:
        r"""Per-parameter split-:math:`\hat R` (Gelman-Rubin).

        Splits each parameter chain in half and computes the classical
        :math:`\hat R = \sqrt{\hat V / W}` against the two halves.
        :math:`\hat R \approx 1.0` indicates convergence;
        :math:`\hat R > 1.01` (Vehtari+2021) suggests failure to mix.

        Parameters
        ----------
        exclude_prefixes : tuple of str, optional
            Parameter name prefixes to skip. Default skips ``psd_xi``
            (GP latent vector, high-D, not informative per-component).

        Returns
        -------
        dict
            Parameter name → :math:`\hat R`. Static (zero-variance) and
            excluded parameters are dropped. A per-galaxy parameter of a population
            fit has one entry per galaxy, ``name[i]``.

        Raises
        ------
        ValueError
            If this is a MAP result (no samples to split).

        See Also
        --------
        tengri.analysis.diagnostics.autocorrelation.split_rhat
            Underlying implementation.

        Examples
        --------
        >>> rh = result.rhat()
        >>> bad = {k: v for k, v in rh.items() if v > 1.05}
        >>> if bad:
        ...     print(f"Unconverged: {bad}")
        """
        if self.samples is None:
            raise ValueError("R-hat requires samples (not a MAP result).")
        from tengri.analysis.diagnostics.autocorrelation import chain_matrix, rhat as _rhat

        n_chains = self._n_chains()
        field = {k: v for k, v in self.samples.items() if k == "psd_xi"}
        columns = {**_scalar_columns(self.samples), **field}
        result = _rhat(
            {k: chain_matrix(v, n_chains) for k, v in columns.items()},
            exclude_prefixes=exclude_prefixes,
        )
        # A frozen chain must not leave silently (#1438). Static parameters are
        # dropped above -- ordinary for a pinned one, but when EVERY parameter is
        # static the chain never moved and there is no convergence to report. The
        # empty dict that fell out of here was the worst possible answer: split
        # R-hat cannot see a frozen chain either (within- and between-chain
        # variance are both zero, so it scores ~1.0), and the documented idiom
        # ``max(rhat().values())`` then raised "max() iterable argument is empty"
        # -- a message about a builtin, for a dead fit.
        if not result and self.samples:
            n_draw = max((int(np.asarray(v).size) for v in self.samples.values()), default=0)
            n_divergent = self.diagnostics.get("n_divergent") if self.diagnostics else None
            divergence_note = (
                f" The sampler reported {n_divergent} divergent transition(s)."
                if n_divergent
                else ""
            )
            raise ValueError(
                f"the chain did not move: every one of {n_draw} draws is identical "
                f"for every parameter, so there is no split-R-hat to compute."
                f"{divergence_note} This is a dead fit, not a converged one, R-hat "
                "cannot detect it (both variances are zero, so it reads ~1.0). The "
                "usual cause is an adapted step size above the model's stability "
                "limit, where acceptance collapses to zero: re-run with a shorter "
                "warmup, a lower target_accept_rate, or an explicit smaller "
                "step_size, and check the divergence count."
            )
        return result

    def diagnostics_summary(self) -> str:
        """Return a diagnostics summary with ESS and credible intervals.

        Returns
        -------
        str
            Formatted table of per-parameter ESS and 68% credible intervals.

        Notes
        -----
        For MAP results, returns a simple string indicating no samples are available.
        For sampling methods, tabulates ESS for each parameter alongside median
        and 68% credible intervals. Use :meth:`rhat` for the split-chain
        Gelman-Rubin diagnostic.

        Examples
        --------
        >>> print(result.diagnostics_summary())
        Method: mcmc_nuts
        Samples: 1000
        Wall time: 5.2s

        Parameter                  Median           68% CI          ESS
        ────────────────────────────────────────────────────────────────
        stellar_mass               10.500  [10.300, 10.700]        800
        ...
        """
        if self.samples is None:
            return f"MAP result (no samples): method={self.method}"

        ess = self.effective_sample_size()
        summary = self.stats()

        lines = [
            f"Method: {self.method}",
            f"Samples: {next(iter(self.samples.values())).shape[0]}",
            f"Wall time: {self.wall_time_s:.1f}s",
            "",
            f"{'Parameter':<22s} {'Median':>8s} {'68% CI':>18s} {'ESS':>6s}",
            "-" * 58,
        ]
        for name in sorted(summary.keys()):
            s = summary[name]
            if "median" in s:
                e = ess.get(name, float("nan"))
                ci = f"[{s['lo_68']:.3f}, {s['hi_68']:.3f}]"
                lines.append(f"{name:<22s} {s['median']:>8.3f} {ci:>18s} {e:>6.0f}")

        return "\n".join(lines)

    # ── Observables over the sample axis ──────────────────────────

    def observables(
        self, filters=None, n_draws=None, approx=False, key=None, chunk_size=64, *, fast=UNSET
    ):
        r"""Photometry for every posterior draw, the arrays an SED plot needs.

        **Exact by default**: the default path integrates the model SED through
        the filters with no approximation, per draw. ``approx=True`` opts into
        the approximate path the model was built with (its build-time
        ``approx=``, if any).

        Parameters
        ----------
        filters : sequence of str or FilterCurve, or Photometry, optional
            Bands to integrate, filter names (``["jwst_f356w", ...]``), curves, or
            a prebuilt :class:`~tengri.observation.Photometry`. Accepts exactly what
            :meth:`Prediction.photometry` accepts. Defaults to the ones the model
            was built with.
        n_draws : int, optional
            Thin to this many draws (resampled with replacement) before
            evaluating. ``None`` uses every draw. Evaluation is chunked either
            way.
        approx : bool, default False
            Use the approximation the model was built with (its build-time
            ``approx=``) instead of the exact projector. On a model built
            without one this is a no-op, not an error: the result is exact.
        key : PRNGKey, optional
            Used only when ``n_draws`` is given. Defaults to ``PRNGKey(0)``.
        chunk_size : int, default 64
            Draws evaluated per chunk.
        fast : bool, optional
            Deprecated spelling of `approx`. Removed in v1.0.

        Returns
        -------
        ndarray, shape (n_draws, n_filters)
            Observed-frame flux density per draw per band, F_nu [erg/s/cm^2/Hz].
            For a MAP fit (no samples), shape ``(1, n_filters)``. A population fit
            adds a galaxy axis: ``(n_draws, n_galaxies, n_filters)``.

        Raises
        ------
        RuntimeError
            If no model is attached.

        Notes
        -----
        **JIT-compatible**: no.

        Examples
        --------
        >>> bands = post.observables(n_draws=200)  # exact  # doctest: +SKIP
        >>> lo, med, hi = np.percentile(bands, [16, 50, 84], axis=0)  # doctest: +SKIP
        """
        from tengri.observation.photometry import project_photometry
        from tengri.observation.photometry_config import resolve_runtime_photometry
        from tengri.utils.batching import vmap_chunked

        approx = resolve_renamed_flag(
            approx,
            fast,
            old_name="fast",
            new_name="approx",
            caller="Posterior.observables",
        )
        if self._model is None:
            raise RuntimeError("No model reference, cannot compute observables")
        if self._n_galaxies() is not None:
            rows = self._galaxy_rows(n_draws=n_draws, key=key)
            return self._by_galaxy(
                rows.observables(filters=filters, approx=approx, chunk_size=chunk_size)
            )

        model = self._model
        build_time = model.observation.photometry
        if filters is None:
            phot = build_time
        else:
            # Same normalizer as Prediction.photometry, so ``filters=`` means the
            # same thing on both surfaces, names, curves, or a Photometry (#1129).
            phot = resolve_runtime_photometry(filters, build_time=build_time)
        if phot is None:
            raise RuntimeError("This model has no photometry to evaluate.")

        draws = self._draws_for_lift(n_draws=n_draws, key=key)
        # ``draws`` carries every Fixed value merged in (``_draws_for_lift``'s
        # whole reason to exist, #1124/#1127: the exact projector below reads
        # ``redshift`` straight out of its params dict). ``predict_photometry``
        # / ``predict_state`` refuse a Fixed key of their own (#2296), so the
        # branches below strip the merged-in names back out before calling
        # into either -- the same free-only/merged split
        # :class:`~tengri.forward.prediction.Prediction` keeps.
        fixed_names = set(model.spec.fixed_params)

        tables = _model_tables(model)
        if approx:
            # The lean hot-loop path: honors whatever `approx=` the model was
            # built with. Faster, and an approximation.
            def fn(p, sh):
                free_p = {k: v for k, v in p.items() if k not in fixed_names}
                return model.predict_photometry(self._with_runtime(free_p), **sh)
        else:
            # The canonical exact projector, the same kernel Prediction.photometry()
            # uses, so a posterior band and a Prediction band answer the same question.
            def fn(p, sh):
                free_p = {k: v for k, v in p.items() if k not in fixed_names}
                state = model.predict_state(self._with_runtime(free_p), **sh)
                return project_photometry(state, p, phot)

        return vmap_chunked(fn, chunk_size=chunk_size, shared=tables)(draws)

    def spectra(
        self, wave_obs=None, n_draws=None, approx=False, key=None, chunk_size=64, *, fast=UNSET
    ):
        r"""Model spectrum for every posterior draw, the other half of an SED plot.

        The spectroscopic counterpart of :meth:`observables`, and the posterior
        lift of :meth:`Prediction.spectrum`. **Exact by default**: the spectrum
        is LSF-convolved and calibrated exactly as the likelihood sees it.
        ``approx=True`` opts into the build-time ``approx=`` path.

        Parameters
        ----------
        wave_obs : array_like, shape (n_wave,), optional
            Observed-frame wavelength grid [Angstrom]. Defaults to the
            instrument grid the model was built with.
        n_draws : int, optional
            Thin to this many draws (resampled with replacement). ``None`` uses
            every draw, chunked either way.
        approx : bool, default False
            Use the build-time ``SpectrumPrecomp`` approximation instead of the
            exact projector.
        key : PRNGKey, optional
            Used only when ``n_draws`` is given. Defaults to ``PRNGKey(0)``.
        chunk_size : int, default 64
            Draws evaluated per chunk.
        fast : bool, optional
            Deprecated spelling of `approx`. Removed in v1.0.

        Returns
        -------
        ndarray, shape (n_draws, n_wave)
            Observed-frame flux density per draw, F_nu [erg/s/cm^2/Hz].
            For a MAP fit (no samples), shape ``(1, n_wave)``. A population fit
            adds a galaxy axis: ``(n_draws, n_galaxies, n_wave)``.

        Raises
        ------
        RuntimeError
            If no model is attached, or the model has no spectroscopy and no
            ``wave_obs`` was given.
        TypeError
            If both `approx` and the deprecated `fast` are passed with
            contradictory values.

        Notes
        -----
        **JIT-compatible**: no.

        Examples
        --------
        >>> spec = post.spectra(n_draws=200)  # doctest: +SKIP
        >>> lo, med, hi = np.percentile(spec, [16, 50, 84], axis=0)  # doctest: +SKIP
        """
        from tengri.utils.batching import vmap_chunked

        approx = resolve_renamed_flag(
            approx,
            fast,
            old_name="fast",
            new_name="approx",
            caller="Posterior.spectra",
        )
        if self._model is None:
            raise RuntimeError("No model reference, cannot compute spectra")
        if self._n_galaxies() is not None:
            rows = self._galaxy_rows(n_draws=n_draws, key=key)
            return self._by_galaxy(
                rows.spectra(wave_obs=wave_obs, approx=approx, chunk_size=chunk_size)
            )

        model: Any = self._model
        if model.observation.spectroscopy is None:
            raise RuntimeError(
                "No spectroscopy is configured on the model, so there is no LSF to "
                "convolve with. Build it with observation=Observation(spectroscopy=...); "
                "wave_obs=... then overrides the grid."
            )

        draws = self._draws_for_lift(n_draws=n_draws, key=key)

        if approx:
            # Mirrors Prediction.spectrum: the LUT is an approximation (measured
            # 5-7% off on a SpectrumPrecomp model), so it is opt-in and must not be
            # silently substituted for the exact answer.
            if not model._approx.get("spectrum_precomp"):
                raise ValueError(
                    "approx=True requires the model to be built with "
                    "approx=SpectrumPrecomp(...). Rebuild the model with "
                    "approx=SpectrumPrecomp() and try again."
                )

            fixed_names = set(model.spec.fixed_params)

            def fn(p, sh):
                free_p = {k: v for k, v in p.items() if k not in fixed_names}
                return model.predict_spectrum(self._with_runtime(free_p), wave_obs=wave_obs, **sh)
        else:
            # Exact, and the same kernel Prediction.spectrum uses:
            # Observation.predict calls project_spectrum (#1052) and applies the flux
            # calibration (#1086), so a posterior spectrum and the likelihood's
            # spec_fnu answer the same question by construction.
            #
            # ``p`` here is ``draws`` from _draws_for_lift, Fixed values already
            # merged in for the exact projector; predict_state refuses a Fixed
            # key of its own (#2296), so it gets the free-only subset instead.
            fixed_names = set(model.spec.fixed_params)
            # ``redshift`` is traced inside the per-draw kernel, so ``"auto"`` is
            # decided here, at the model's reference redshift (#3701).
            resample_z_ref = model._resample_z_ref()

            def fn(p, sh):
                free_p = {k: v for k, v in p.items() if k not in fixed_names}
                state = model.predict_state(self._with_runtime(free_p), **sh)
                out = model.observation.predict(
                    state, p, wave_obs=wave_obs, resample_z_ref=resample_z_ref
                )
                return out["spec_fnu"]

        return vmap_chunked(fn, chunk_size=chunk_size, shared=_model_tables(model))(draws)

    def _n_galaxies(self) -> int | None:
        """Number of galaxies of a population fit, ``None`` for any other posterior."""
        return getattr(_population_sed(self._model), "n_galaxies", None)

    def _galaxy_rows(self, *, n_draws=None, key=None) -> Posterior:
        """This population fit as a one-galaxy posterior with a row per draw and galaxy.

        Every quantity of a galaxy is then evaluated by the one-galaxy code path, from its
        own parameters and the shared ones. :meth:`_by_galaxy` restores the two axes.
        """
        from tengri.inference.fitter import _one_galaxy_model

        population = _population_sed(self._model)
        assert population is not None  # callers check _n_galaxies() first
        if any(np.ndim(value) for value in self.runtime_values.values()):
            raise NotImplementedError(
                "This population fit holds a different redshift for each galaxy, which "
                "observables(), spectra() and properties do not support."
            )
        if self.samples is None:
            draws = {name: jnp.asarray(value)[None] for name, value in self.params.items()}
        else:
            draws = self._draw_batch(n_draws=n_draws, key=key)
        axes = population.parameter_axes({name: value[0] for name, value in draws.items()})
        rows = {
            name: jnp.repeat(value, population.n_galaxies, axis=0)
            if axes[name] is None
            else jnp.reshape(value, (-1, *value.shape[2:]))
            for name, value in draws.items()
        }
        return dataclasses.replace(
            self,
            samples=rows,
            diagnostics={},
            _model=_one_galaxy_model(self._model),
            _fitter=None,
            _runtime_values=self.runtime_values,
        )

    def _by_galaxy(self, rows):
        """Split the leading axis of ``rows`` into ``(n_draws, n_galaxies)``."""
        return rows.reshape(-1, self._n_galaxies(), *rows.shape[1:])

    def _draw_batch(self, *, n_draws=None, key=None) -> dict:
        """The samples, or ``n_draws`` of them, always with a leading draw axis."""
        assert self.samples is not None  # callers handle a point estimate themselves
        if n_draws is None:
            return self.samples
        draws = self.resample(jax.random.PRNGKey(0) if key is None else key, n=n_draws)
        # resample(n=1) returns the draw itself, without the axis.
        return {k: jnp.asarray(v)[None] for k, v in draws.items()} if n_draws == 1 else draws

    def _draws_for_lift(self, *, n_draws=None, key=None):
        r"""The draw batch to map a per-draw kernel over, with fixed values filled in.

        Posterior draws carry only the FREE parameters. The exact projectors read
        the luminosity distance out of this dict, so a ``Fixed`` redshift would be
        silently dropped and every draw evaluated at 10 pc (#1124, #1127). Resolve
        once, here, so every lift on this class inherits it, rather than each new
        method rediscovering the bug.
        """
        from tengri.parameters.resolve import resolve_fixed_params

        if self.samples is None:
            draws = {k: jnp.atleast_1d(v) for k, v in self.params.items()}
        else:
            draws = self._draw_batch(n_draws=n_draws, key=key)

        n = next(iter(draws.values())).shape[0]
        # A runtime key's Fixed value is the build placeholder; this galaxy's own value wins.
        fixed = {**resolve_fixed_params(self._model, {}), **self.runtime_values}
        return {**{k: jnp.broadcast_to(v, (n,)) for k, v in fixed.items()}, **draws}

    # ── Resampling ────────────────────────────────────────────────

    def resample(self, key, n=1) -> dict:
        """Resample from posterior with replacement.

        Parameters
        ----------
        key : PRNGKey
            JAX random key.
        n : int
            Number of resamples.

        Returns
        -------
        dict
            If n=1: parameter name → scalar value.
            If n>1: parameter name → array of shape (n, ...).

        Notes
        -----
        For MAP results, returns the point estimate (repeated n times if n > 1).
        For sampling results, draws n indices uniformly from [0, n_samples) with
        replacement. Use for Monte Carlo propagation of posterior uncertainty
        through forward models.

        Examples
        --------
        >>> key = jax.random.PRNGKey(0)
        >>> sample = result.resample(key, n=1)  # Single draw
        >>> samples = result.resample(key, n=100)  # 100 resamples
        >>> sfhs = [model.predict_sfh(samples) for ...]  # Propagate
        """
        if self.samples is None:
            # MAP: just return the point estimate
            if n == 1:
                return dict(self.params)
            return {k: jnp.broadcast_to(v, (n, *v.shape)) for k, v in self.params.items()}

        n_available = next(iter(self.samples.values())).shape[0]
        indices = jax.random.choice(key, n_available, shape=(n,), replace=True)

        if n == 1:
            idx = indices[0]
            return {k: v[idx] for k, v in self.samples.items()}

        return {k: v[indices] for k, v in self.samples.items()}

    # ── Conversion ────────────────────────────────────────────────

    def to_param_spec(self):
        """Convert posterior to an empirical Parameters.

        For MAP: all parameters become Fixed at their best-fit values.
        For sampling: fit clipped Gaussian to each marginal.

        Returns
        -------
        Parameters
            New Parameters object with priors fit to the posterior.

        Notes
        -----
        For MAP results, all parameters become ``Fixed`` at the MAP value.
        For sampling methods, each parameter gets a ``Gaussian`` prior with:

        - mean: median of samples
        - sigma: standard deviation of samples
        - bounds: [min, max] from samples (clipping)

        Inherits ``stochastic`` and ``n_grid`` settings from the original model.

        Examples
        --------
        >>> posterior_params = result.to_param_spec()
        >>> # Use as starting point for next fit
        >>> refined = fitter.run("mcmc_nuts", init_from=posterior_params)
        """
        from tengri.parameters.priors import Fixed, Gaussian

        kwargs = {}

        if self.samples is None:
            # MAP: all Fixed
            for name, val in self.params.items():
                if name == "psd_xi":
                    continue
                kwargs[name] = Fixed(float(jnp.mean(val)))
        else:
            # Sampling: fit Gaussian to each marginal
            for name, arr in self.samples.items():
                if name == "psd_xi":
                    continue
                if arr.ndim == 1:
                    vals = np.array(arr)
                    kwargs[name] = Gaussian(
                        mu=float(np.median(vals)),
                        sigma=float(np.std(vals)),
                        lo=float(np.min(vals)),
                        hi=float(np.max(vals)),
                    )

        # Reconstruct groups from the model spec and inject posterior distributions
        # through the grammar, avoiding hardcoded allowlists and mutations.
        if self._model is not None:
            from tengri.parameters.groups import (
                _extract_short_name,
                _partition_by_group,
                parse_groups,
            )

            # Start with the model's structural groups
            groups = self._model.spec.to_groups()

            # Route each posterior param through the grammar's partition helpers
            partition = _partition_by_group(
                list(kwargs.keys()),
                dust_emission_active="dust.emission" in groups,
            )

            for param_name, param_dist in kwargs.items():
                group_path = partition[param_name]

                if group_path == "_structural":
                    # Skip structural metadata parameters like noise_dof
                    continue
                elif group_path == "_toplevel":
                    # Top-level params like 'redshift'
                    groups[param_name] = param_dist
                elif "." in group_path:
                    # Nested group like "dust.emission"
                    base, sub = group_path.split(".", 1)
                    if base not in groups:
                        raise ValueError(
                            f"Parameter {param_name!r} belongs to group {base!r}, "
                            f"which is not active in this model. The reference model "
                            f"does not have {base!r}. Use Posterior.load(path, model=model) "
                            f"to provide a compatible model."
                        )
                    if not isinstance(groups[base], dict):
                        raise ValueError(
                            f"Parameter {param_name!r} expects {base!r} to be a dict "
                            f"group, but got {type(groups[base]).__name__}. The posterior "
                            f"and model are structurally incompatible."
                        )
                    if sub not in groups[base]:
                        groups[base][sub] = {}
                    if isinstance(groups[base][sub], dict):
                        short = _extract_short_name(param_name, groups[base][sub])
                        groups[base][sub][short] = param_dist
                    else:
                        raise ValueError(
                            f"Parameter {param_name!r} expects {base}.{sub} to be a dict, "
                            f"but got {type(groups[base][sub]).__name__}. The posterior "
                            f"and model are structurally incompatible."
                        )
                else:
                    # Flat group like "sfh"
                    if group_path not in groups:
                        raise ValueError(
                            f"Parameter {param_name!r} belongs to group {group_path!r}, "
                            f"which is not active in this model. The reference model "
                            f"does not have {group_path!r}. Use Posterior.load(path, model=model) "
                            f"to provide a compatible model."
                        )
                    if not isinstance(groups[group_path], dict):
                        raise ValueError(
                            f"Parameter {param_name!r} expects {group_path!r} to be a dict "
                            f"group, but got {type(groups[group_path]).__name__}. The posterior "
                            f"and model are structurally incompatible."
                        )
                    short = _extract_short_name(param_name, groups[group_path])
                    groups[group_path][short] = param_dist

            return parse_groups(**groups)
        else:
            # Posterior without a model cannot reconstruct the structure.
            raise ValueError(
                "This Posterior has no model reference, so to_param_spec() cannot "
                "reconstruct the structural model spec. Posteriors from Fitter.run() "
                "have _model set. A saved-and-reloaded Posterior has no model (models "
                "are runtime objects, not serialized). Use "
                "Posterior.load(path, model=model) to reattach it."
            )

    def pointwise_log_likelihood(self, n_draws: int | None = None, key=None):
        """Log-likelihood of every data point under every posterior draw.

        Parameters
        ----------
        n_draws : int, optional
            Number of draws to use. Default: all.
        key : jax PRNG key, optional
            Selects the subset when ``n_draws`` is given.

        Returns
        -------
        ndarray, shape (n_draws, n_points)
            Input of :func:`tengri.inference.waic`, :func:`tengri.inference.loo`
            and :func:`tengri.inference.compare_models`.

        Raises
        ------
        ValueError
            If the posterior has no draws or no fitter (a reloaded or hand-built
            posterior), or the likelihood does not factorize over data points.

        Notes
        -----
        See :func:`tengri.inference.pointwise_log_likelihood`.
        """
        from tengri.inference.predictive import pointwise_log_likelihood

        if self._fitter is None or self.samples is None:
            raise ValueError(
                "pointwise_log_likelihood needs the posterior's draws and its fitter; a "
                "reloaded posterior carries no fitter. Call "
                "tengri.inference.pointwise_log_likelihood(fitter, samples) with a "
                "rebuilt fitter."
            )
        return pointwise_log_likelihood(self._fitter, self.samples, n_draws=n_draws, key=key)

    def to_arviz(self):
        """Convert to ArviZ InferenceData for diagnostics.

        Returns
        -------
        az.InferenceData
            ArviZ InferenceData object with posterior group containing
            all scalar parameters.

        Notes
        -----
        Requires arviz to be installed: ``pip install arviz``.
        High-dimensional latent fields (``psd_xi``) are excluded.
        Samples are reshaped to (n_chains, n_draws), or (1, n_samples) for a
        single chain.
        Use ArviZ tools for advanced visualization and diagnostics
        (forest plots, rank plots, etc.).

        Examples
        --------
        >>> idata = result.to_arviz()
        >>> az.plot_forest(idata)
        >>> az.summary(idata)
        """
        try:
            import arviz as az
        except ImportError:
            raise ImportError("arviz required: pip install arviz") from None
        from tengri.analysis.diagnostics.autocorrelation import chain_matrix

        if self.samples is None:
            raise ValueError("Cannot convert MAP result to ArviZ (no samples)")

        posterior = {}
        for name, arr in self.samples.items():
            if name == "psd_xi":
                continue  # skip high-dimensional latent
            arr_np = np.array(arr)
            if arr_np.ndim == 1:
                # (n_chains, n_draw) for a multi-chain run, (1, n_samples) otherwise
                posterior[name] = np.atleast_2d(chain_matrix(arr_np, self._n_chains()))

        return az.from_dict(posterior=posterior)

    # ── HDF5 serialization ────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save posterior to HDF5 file.

        Serializes samples, params, diagnostics, loss history, and
        emission line data. Model and fitter references are NOT saved
        (they are non-serializable runtime objects).

        Parameters
        ----------
        path : str
            Output HDF5 file path.

        Returns
        -------
        None

        Notes
        -----
        Saves to HDF5 format with groups:

        - ``samples``: posterior samples (if available)
        - ``params``: best-fit or MAP parameters
        - ``runtime_values``: this galaxy's runtime values, e.g. its redshift
          (if any); restored by ``load()``
        - ``loss_history``: optimization loss over iterations (if available)
        - ``diagnostics``: method-specific convergence metrics
        - ``eline``: emission line fluxes, covariances, names, wavelengths

        and root attributes ``method``, ``wall_time_s``, ``log_evidence`` (when
        set) and ``free_names`` (when the posterior knows which parameters were
        free), the last so a reload without ``model=`` still restricts the
        dead-fit check to them.

        Use ``load()`` to restore the Posterior from disk.

        Examples
        --------
        >>> result.save("posterior_result.h5")
        >>> later_result = Posterior.load("posterior_result.h5")
        """
        import h5py

        with atomic_path(path) as tmp, h5py.File(tmp, "w") as f:
            f.attrs["method"] = self.method
            f.attrs["wall_time_s"] = self.wall_time_s
            if self.log_evidence is not None:
                f.attrs["log_evidence"] = self.log_evidence
            # The free names, so a reload without ``model=`` still knows which
            # columns the sampler actually moved (#2087). Absent when the
            # posterior never knew them; old files have no such attribute and
            # load exactly as before.
            free_names = self.free_names
            if free_names is not None:
                f.attrs["free_names"] = np.array(
                    list(free_names), dtype=h5py.string_dtype(encoding="utf-8")
                )

            if self.samples is not None:
                grp = f.create_group("samples")
                for name, arr in self.samples.items():
                    grp.create_dataset(name, data=np.asarray(arr))

            grp = f.create_group("params")
            for name, val in self.params.items():
                grp.create_dataset(name, data=np.asarray(val))

            # This galaxy's runtime values (its redshift), the model's runtime keys
            # only. Without them a reloaded posterior evaluates the model at the
            # build-time placeholder. Absent when there are none, so files without
            # the group load exactly as before.
            runtime = self.runtime_values
            if runtime:
                rt_grp = f.create_group("runtime_values")
                for name, val in runtime.items():
                    rt_grp.create_dataset(name, data=np.asarray(val))

            if self.loss_history is not None:
                f.create_dataset("loss_history", data=np.asarray(self.loss_history))

            self._save_diagnostics(f, self.diagnostics)

            if self.eline_fluxes is not None:
                eline = f.create_group("eline")
                eline.create_dataset("fluxes", data=np.asarray(self.eline_fluxes))
                if self.eline_flux_cov is not None:
                    eline.create_dataset("flux_cov", data=np.asarray(self.eline_flux_cov))
                if self.eline_names is not None:
                    eline.attrs["names"] = list(self.eline_names)
                if self.eline_wavelengths is not None:
                    eline.create_dataset("wavelengths", data=np.asarray(self.eline_wavelengths))

    @staticmethod
    def _write_diagnostic(container, key, val, path: str, skipped: list[str]) -> None:
        """Write one diagnostics entry into ``container``, or record that it could not be.

        Recurses into nested dicts, so a nested array or list is stored exactly
        the way a top-level one is.

        Until 2026-08 this was an ``if/elif`` chain with no ``else`` and a
        nested branch that handled only int/float/str. Anything it had no
        clause for was dropped without a word, measured on
        ``{"a_float", "a_str", "a_none", "a_list_of_str", "nested":
        {"inner_float", "inner_none", "inner_list"}}``, three of the eight keys
        vanished: ``a_none``, ``nested.inner_none`` and ``nested.inner_list``.
        A ``None`` matched no branch at either level, and a list matched none
        when nested.

        Parameters
        ----------
        container : h5py.Group
            Group to write into, the diagnostics group, or a nested subgroup.
        key : str
            Entry name within ``container``.
        val : object
            Value to store.
        path : str
            Dotted prefix of ``key`` for reporting, e.g. ``"nested."``. Empty
            at the top level.
        skipped : list of str
            Accumulator, appended in place for entries h5py cannot hold.
        """
        if isinstance(val, dict):
            sub = container.create_group(key)
            for k2, v2 in val.items():
                Posterior._write_diagnostic(sub, k2, v2, f"{path}{key}.", skipped)
            return
        if isinstance(val, (int, float, np.integer, np.floating)):
            container.attrs[key] = float(val)
            return
        if isinstance(val, str):
            container.attrs[key] = val
            return
        if isinstance(val, (np.ndarray, jnp.ndarray)):
            container.create_dataset(key, data=np.asarray(val))
            return
        if isinstance(val, (list, tuple)):
            try:
                container.create_dataset(key, data=np.asarray(val))
            except (TypeError, ValueError):
                container.attrs[key] = str(val)
            return
        # No representation for this type, including ``None``, which h5py
        # cannot store as an attribute. Recorded rather than invented: writing
        # ``str(None)`` would load back as the string "None", which is a
        # different wrong answer from an absent key.
        skipped.append(f"{path}{key} ({type(val).__name__})")

    @staticmethod
    def _save_diagnostics(f, diagnostics: dict) -> None:
        """Save diagnostics dict to HDF5, handling nested dicts and mixed types.

        Entries h5py cannot hold are named in the group's ``skipped_keys``
        attribute and warned about. This warns rather than raising, unlike
        :meth:`tengri.results.FitResult.save`: diagnostics are metadata about a
        fit, so losing one should be visible but must not cost the samples.
        """
        grp = f.create_group("diagnostics")
        skipped: list[str] = []
        for key, val in diagnostics.items():
            Posterior._write_diagnostic(grp, key, val, "", skipped)
        if skipped:
            import json

            grp.attrs["skipped_keys"] = json.dumps(skipped)
            warnings.warn(
                f"{len(skipped)} diagnostic entr"
                f"{'y' if len(skipped) == 1 else 'ies'} could not be written to "
                "HDF5 and are absent from the saved file:\n  " + "\n  ".join(skipped) + "\n"
                "The names are recorded in the file's `diagnostics.skipped_keys` "
                "attribute. Everything else was written.",
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def load(cls, path: str, model=None) -> Posterior:
        """Load a Posterior from an HDF5 file.

        Parameters
        ----------
        path : str
            Path to HDF5 file saved by :meth:`save`.
        model : SEDModel, optional
            Model reference for derived quantity computation.
            If provided, enables ``derived``, ``plot_sed()``, ``plot_sfh()``.

        Returns
        -------
        Posterior
            Loaded posterior with all attributes restored.

        Notes
        -----
        Reads HDF5 file saved by ``save()``. The fitter back-reference
        is not restored (it is runtime-only), so ``refine()`` and ``validate()``
        need a posterior from ``ForwardModel.fit(...)`` or ``Fitter.run(...)``.
        Provide ``model`` to enable derived quantity computation.

        Examples
        --------
        >>> result = Posterior.load("posterior_result.h5", model=model)
        >>> print(result.summary_table())
        >>> result.properties["stellar_mass"]  # requires ``model``
        """
        import h5py

        with h5py.File(path, "r") as f:
            method = str(f.attrs["method"])
            wall_time_s = float(f.attrs["wall_time_s"])
            log_evidence = float(f.attrs["log_evidence"]) if "log_evidence" in f.attrs else None
            free_names = None
            if "free_names" in f.attrs:
                free_names = tuple(
                    n.decode() if isinstance(n, bytes) else str(n) for n in f.attrs["free_names"]
                )

            def _read_ds(ds):
                """Load an HDF5 dataset into a JAX array, handling both scalar and array shapes."""
                return jnp.asarray(ds[()]) if ds.shape == () else jnp.asarray(ds[:])

            samples = None
            if "samples" in f:
                samples = {name: _read_ds(ds) for name, ds in f["samples"].items()}

            params = {name: _read_ds(ds) for name, ds in f["params"].items()}

            # Absent in files written before runtime values were saved; those load
            # with none, exactly as they did before.
            runtime_values = None
            rt_grp = f.get("runtime_values")
            if isinstance(rt_grp, h5py.Group):
                runtime_values = {name: _read_ds(ds) for name, ds in rt_grp.items()} or None

            loss_history = None
            if "loss_history" in f:
                loss_history = jnp.asarray(f["loss_history"][:])

            diagnostics = cls._load_diagnostics(f)

            eline_fluxes = None
            eline_flux_cov = None
            eline_names = None
            eline_wavelengths = None
            if "eline" in f:
                eg = f["eline"]
                eline_fluxes = jnp.asarray(eg["fluxes"][:])
                if "flux_cov" in eg:
                    eline_flux_cov = jnp.asarray(eg["flux_cov"][:])
                if "names" in eg.attrs:
                    eline_names = tuple(eg.attrs["names"])
                if "wavelengths" in eg:
                    eline_wavelengths = jnp.asarray(eg["wavelengths"][:])

        return cls(
            samples=samples,
            params=params,
            method=method,
            wall_time_s=wall_time_s,
            diagnostics=diagnostics,
            loss_history=loss_history,
            log_evidence=log_evidence,
            _model=model,
            _runtime_values=runtime_values,
            eline_fluxes=eline_fluxes,
            eline_flux_cov=eline_flux_cov,
            eline_names=eline_names,
            eline_wavelengths=eline_wavelengths,
            _free_names=free_names,
        )

    @staticmethod
    def _read_diagnostic_group(grp) -> dict:
        """Read one diagnostics group, recursing to whatever depth it has.

        Mirrors :meth:`_write_diagnostic`. The previous reader descended
        exactly one level and read only ``attrs`` there, so a nested dataset
        would have been written and then never read back, the asymmetry that
        made adding nested array support pointless on its own.
        """
        out: dict = {}
        for key in grp.attrs:
            if key == "skipped_keys":
                continue  # bookkeeping, not a diagnostic
            val = grp.attrs[key]
            out[key] = val.decode() if isinstance(val, bytes) else val
        for key in grp:
            item = grp[key]
            if hasattr(item, "shape"):
                out[key] = np.asarray(item[:])
            else:
                out[key] = Posterior._read_diagnostic_group(item)
        return out

    @staticmethod
    def _load_diagnostics(f) -> dict:
        """Load diagnostics dict from HDF5.

        Warns if the file records entries that could not be written when it was
        saved. The save-time warning is heard once, by whoever ran the fit;
        without this, a later reader sees a diagnostics dict that looks whole.
        """
        if "diagnostics" not in f:
            return {}
        grp = f["diagnostics"]
        diagnostics = Posterior._read_diagnostic_group(grp)
        if "skipped_keys" in grp.attrs:
            import json

            dropped = json.loads(grp.attrs["skipped_keys"])
            warnings.warn(
                f"{len(dropped)} diagnostic entr"
                f"{'y was' if len(dropped) == 1 else 'ies were'} dropped when "
                "this file was written and are absent from the loaded "
                "diagnostics:\n  " + "\n  ".join(dropped),
                UserWarning,
                stacklevel=3,
            )
        return diagnostics

    # ── Plotting ──────────────────────────────────────────────────

    def plot_corner(
        self, params=None, truths=None, figsize=None, color="C0", fig=None, axes=None, label=None
    ):
        """Plot corner (triangle) plot of posterior distributions.

        Parameters
        ----------
        params : list of str, optional
            Names to include. Defaults to all scalar varying physical parameters,
            excluding ``psd_xi`` (latent field), plus available derived properties.
            Explicit names may include posterior properties such as ``stellar_mass``.
        truths : dict, optional
            True values to mark with dashed lines. Keys should match parameter names.
        figsize : tuple, optional
            Figure size (width, height). Default: auto-scaled.
        color : str
            Color for this posterior's contours and histograms.
        fig, axes : matplotlib Figure, ndarray of Axes, optional
            If provided, overlay on existing corner plot (for comparing posteriors).
        label : str, optional
            Legend label for this posterior (appears in legend on diagonal).

        Returns
        -------
        fig : matplotlib Figure
            The corner plot figure.

        Notes
        -----
        Creates an N×N triangle plot (lower triangle only). Diagonal shows
        1D marginal distributions with KDE overlay and quantile lines.
        Off-diagonal shows 2D histograms with credible region contours at
        68% and 95%. When ``params`` is omitted, includes available derived
        quantities (``stellar_mass``, ``sfr_100myr``, ``sfr_10myr``) if a forward
        model is attached. Explicit ``params`` are plotted exactly as given.
        Derived quantities are plotted in log10 space.

        Examples
        --------
        >>> fig = result.plot_corner(color="C0", label="VI")
        >>> fig = result_mcmc.plot_corner(fig=fig, axes=fig.axes, color="C1", label="MCMC")
        >>> plt.show()
        """
        import matplotlib.pyplot as plt

        if self.samples is None:
            raise ValueError("Corner plot requires posterior samples (not MAP)")

        explicit_params = params is not None
        if params is None:
            # Exclude psd_xi (high-dimensional) and fixed params (constant values).
            params = []
            for k in sorted(self.samples.keys()):
                if k == "psd_xi":
                    continue
                arr = self.samples[k]
                if arr.ndim != 1:
                    continue
                if float(jnp.std(arr)) < 1e-10:
                    continue
                params.append(k)

        derived = {}
        derived_truths = {}
        if self._model is not None:
            cat = self.properties
            derived_names = (
                [name for name in params if name not in self.samples]
                if explicit_params
                else [name for name in ("stellar_mass", "sfr_100myr", "sfr_10myr") if name in cat]
            )
            for name in derived_names:
                try:
                    derived[name] = np.array(cat[name])
                except (AttributeError, TypeError, ValueError, KeyError, RuntimeError) as exc:
                    raise RuntimeError(
                        f"Could not compute requested posterior property {name!r}: {exc}"
                    ) from exc

            if truths is not None and derived_names:
                try:
                    d_true = self._derived_at({**self.runtime_values, **truths})
                except (AttributeError, TypeError, ValueError, KeyError, RuntimeError) as exc:
                    warnings.warn(
                        f"Could not compute truth values for derived properties "
                        f"{derived_names}: {exc}",
                        UserWarning,
                        stacklevel=2,
                    )
                else:
                    for name in derived_names:
                        if name in d_true:
                            derived_truths[name] = float(d_true[name])
                        else:
                            warnings.warn(
                                f"Truth computation did not return derived property {name!r}.",
                                UserWarning,
                                stacklevel=2,
                            )

        all_names = list(params) if explicit_params else list(params) + list(derived)
        n = len(all_names)
        if fig is None or axes is None:
            if figsize is None:
                figsize = (min(2.0 * n, 14), min(2.0 * n, 14))
            fig, axes = plt.subplots(n, n, figsize=figsize)
        if n == 1:
            axes = np.array([[axes]])
        # If axes is a flat list (e.g., from fig.axes), reshape to 2D
        if isinstance(axes, list):
            axes = np.array(axes).reshape(n, n)

        all_data = {}
        for name in params:
            if name in self.samples:
                all_data[name] = np.array(self.samples[name])
            else:
                all_data[name] = derived[name]
        all_data.update(derived)

        # Labels
        label_map = {
            "sfh_alpha": r"$\alpha$",
            "sfh_beta": r"$\beta$",
            "sfh_tau_peak_gyr": r"$\tau_{\rm peak}$ (Gyr)",
            "psd_sigma": r"$\sigma_{\rm burst}$",
            "psd_tau_myr": r"$\tau_{\rm burst}$ (Myr)",
            "met_logzsol": r"log Z",
            "dust_tau_bc": r"$\tau_{\rm bc}$",
            "dust_tau_diff": r"$\tau_{\rm diff}$",
            "stellar_mass": r"$\log\,M_*$",
            "sfr_100myr": r"$\log\,$SFR$_{100}$",
            "sfr_10myr": r"$\log\,$SFR$_{10}$",
        }

        # Merge derived truths into truths dict for truth-line plotting
        all_truths = dict(truths) if truths else {}
        all_truths.update(derived_truths)

        for i, name_i in enumerate(all_names):
            xi = all_data[name_i]
            _log_derived = ("stellar_mass", "sfr_100myr", "sfr_10myr")
            if name_i in _log_derived:
                xi = np.log10(np.maximum(xi, 1e-30))

            for j, name_j in enumerate(all_names):
                ax = axes[i, j]
                xj = all_data[name_j]
                if name_j in _log_derived:
                    xj = np.log10(np.maximum(xj, 1e-30))

                if j > i:
                    ax.set_visible(False)
                    continue

                if i == j:
                    # Diagonal: 1D histogram + KDE + quantile title
                    # (following corner.py conventions)
                    n_bins = min(20, max(5, len(xi) // 3))
                    ax.hist(
                        xi,
                        bins=n_bins,
                        color=color,
                        alpha=0.2,
                        density=True,
                        edgecolor="white",
                        lw=0.5,
                    )
                    try:
                        from scipy.stats import gaussian_kde

                        kde = gaussian_kde(xi)
                        x_grid = np.linspace(np.min(xi), np.max(xi), 200)
                        lbl = label if (i == 0 and label) else None
                        ax.plot(x_grid, kde(x_grid), color=color, lw=1.5, label=lbl)
                    except (ImportError, np.linalg.LinAlgError):
                        pass  # fall back to histogram only
                    # Quantile lines + title (corner.py style)
                    q16, q50, q84 = np.percentile(xi, [16, 50, 84])
                    ax.axvline(q50, color=color, ls="-", lw=1.0, alpha=0.6)
                    ax.axvline(q16, color=color, ls=":", lw=0.7, alpha=0.4)
                    ax.axvline(q84, color=color, ls=":", lw=0.7, alpha=0.4)
                    if all_truths and name_i in all_truths:
                        tv = all_truths[name_i]
                        if name_i in ("stellar_mass", "sfr_100myr", "sfr_10myr"):
                            tv = np.log10(max(float(tv), 1e-30))
                        ax.axvline(tv, color="#4682b4", ls="--", lw=1.5)
                else:
                    # Off-diagonal: 2D histogram contours (corner.py style)
                    # hist2d is more robust than KDE at low ESS
                    try:
                        from scipy.ndimage import gaussian_filter

                        n_bins_2d = min(30, max(10, int(np.sqrt(len(xj)))))
                        H, xe, ye = np.histogram2d(
                            xj,
                            xi,
                            bins=n_bins_2d,
                            range=[[np.min(xj), np.max(xj)], [np.min(xi), np.max(xi)]],
                        )
                        H = gaussian_filter(H, sigma=1.0)
                        # Contour levels at 68% and 95% credible regions
                        H_sorted = np.sort(H.ravel())[::-1]
                        H_cumsum = np.cumsum(H_sorted) / np.sum(H_sorted)
                        level_68 = H_sorted[np.searchsorted(H_cumsum, 0.68)]
                        level_95 = H_sorted[np.searchsorted(H_cumsum, 0.95)]
                        xc = 0.5 * (xe[:-1] + xe[1:])
                        yc = 0.5 * (ye[:-1] + ye[1:])
                        X, Y = np.meshgrid(xc, yc)
                        # Guard: contourf needs strictly increasing levels
                        levels = sorted(set([level_95, level_68, H.max()]))
                        if len(levels) < 2 or H.max() <= 0:
                            raise ValueError("degenerate histogram")
                        cs = ax.contourf(
                            X,
                            Y,
                            H.T,
                            levels=levels,
                            colors=[color],
                            alpha=np.linspace(0.1, 0.3, len(levels) - 1),
                        )
                        # Remove white edges between contour bands.
                        for c in getattr(cs, "collections", []):
                            c.set_edgecolor("face")
                            c.set_rasterized(True)
                        ax.contour(
                            X,
                            Y,
                            H.T,
                            levels=levels[:-1],
                            colors=[color],
                            linewidths=0.8,
                            alpha=0.7,
                        )
                    except (ImportError, np.linalg.LinAlgError, ValueError):
                        # Fallback to scatter if hist2d fails
                        ax.scatter(xj, xi, s=8, alpha=0.4, color=color, edgecolors="none")
                    if all_truths and name_j in all_truths and name_i in all_truths:
                        tj = float(all_truths[name_j])
                        ti = float(all_truths[name_i])
                        if name_j in _log_derived:
                            tj = np.log10(max(tj, 1e-30))
                        if name_i in _log_derived:
                            ti = np.log10(max(ti, 1e-30))
                        ax.axvline(tj, color="#4682b4", ls="--", lw=0.8, alpha=0.5)
                        ax.axhline(ti, color="#4682b4", ls="--", lw=0.8, alpha=0.5)

                # Labels on edges only
                if i == n - 1:
                    ax.set_xlabel(label_map.get(name_j, name_j), fontsize=11)
                    ax.tick_params(axis="x", labelsize=9, rotation=45)
                else:
                    ax.set_xticklabels([])
                if j == 0 and i > 0:
                    ax.set_ylabel(label_map.get(name_i, name_i), fontsize=11)
                    ax.tick_params(axis="y", labelsize=9)
                else:
                    ax.set_yticklabels([])

                ax.tick_params(labelsize=9)

        plt.tight_layout()
        return fig

    def plot_sed(self, n_draws=200, wave_range=(1000, 30000), ax=None):
        """Plot posterior predictive SED with credible interval.

        Draws ``n_draws`` parameter samples from the posterior, computes
        the rest-frame SED for each, and shades the 16th–84th percentile
        band around the median.

        Parameters
        ----------
        n_draws : int
            Number of posterior draws to use for the band. Ignored for
            MAP results (plots single SED).
        wave_range : (float, float)
            Wavelength range in [Angstrom] to display.
        ax : matplotlib Axes, optional
            Axes to plot on. Creates new figure if None.

        Returns
        -------
        fig : matplotlib Figure
            The SED plot figure.

        Notes
        -----
        Plots λ F_λ (rest-frame spectral energy density) normalized at 5500 Å.
        For MAP results, shows the single best-fit SED.
        For sampling methods, draws n_draws random samples and computes
        percentiles of the SED over those draws.
        Requires a forward model (attached by ``ForwardModel.fit()``).
        Uses log-log axes for visibility across wavelength range.

        Examples
        --------
        >>> fig = result.plot_sed(n_draws=500, wave_range=(1000, 10000))
        >>> plt.show()
        """
        import matplotlib.pyplot as plt

        if self._model is None:
            raise ValueError(
                "plot_sed requires a model reference (produced by ForwardModel.fit())"
            )

        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 4))
        else:
            fig = ax.get_figure()

        model = self._model

        if self.samples is not None and n_draws > 1:
            key = jax.random.PRNGKey(0)
            n_samples = next(iter(self.samples.values())).shape[0]
            idx = jax.random.choice(
                key, n_samples, shape=(min(n_draws, n_samples),), replace=False
            )
            seds = []
            for i in np.array(idx):
                p = {
                    k: float(v[i]) if v.ndim == 1 else np.array(v[i])
                    for k, v in self.samples.items()
                }
                try:
                    sed = np.array(model._predict_rest_sed(self._with_runtime(p)).sed)
                    seds.append(sed)
                except (AttributeError, TypeError, ValueError):
                    # AttributeError: predict_rest_sed doesn't exist or .sed attribute missing
                    # TypeError: wrong arguments or np.array() conversion failed
                    # ValueError: invalid parameter dict
                    pass
            if seds:
                seds = np.stack(seds, axis=0)
                wave = np.array(model.wavelengths)
                mask = (wave >= wave_range[0]) & (wave <= wave_range[1])
                wave_m = wave[mask]
                lo = np.percentile(seds[:, mask], 16, axis=0)
                med = np.percentile(seds[:, mask], 50, axis=0)
                hi = np.percentile(seds[:, mask], 84, axis=0)
                norm = float(med[np.argmin(np.abs(wave_m - 5500))]) or 1.0
                ax.fill_between(
                    wave_m,
                    lo * wave_m / norm,
                    hi * wave_m / norm,
                    alpha=0.3,
                    color="C0",
                    label="16–84%",
                )
                ax.plot(wave_m, med * wave_m / norm, color="C0", lw=1.8, label="median")
        else:
            wave = np.array(model.wavelengths)
            mask = (wave >= wave_range[0]) & (wave <= wave_range[1])
            sed = np.array(model._predict_rest_sed(self._with_runtime(self.params)).sed)
            norm = float(sed[np.argmin(np.abs(wave - 5500))]) or 1.0
            ax.plot(
                wave[mask], sed[mask] * wave[mask] / norm, color="C0", lw=1.8, label="best-fit"
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Wavelength [$\AA$]", fontsize=11)
        ax.set_ylabel(r"$\lambda F_\lambda$ (normalized at 5500 Å)", fontsize=11)
        ax.legend(fontsize=10, frameon=False)
        ax.set_title("Posterior Predictive SED", fontsize=11)
        fig.tight_layout()
        return fig

    def plot_sfh(self, n_draws=200, ax=None):
        """Plot posterior SFH with credible interval.

        Parameters
        ----------
        n_draws : int
            Number of posterior draws. Ignored for MAP (plots single SFH).
        ax : matplotlib Axes, optional
            Axes to plot on. Creates new figure if None.

        Returns
        -------
        fig : matplotlib Figure
            The SFH plot figure.

        Notes
        -----
        Plots both the stochastic SFH (burst component) and smooth component.
        For MAP: shows single best-fit SFH (both stochastic and smooth).
        For sampling: draws n_draws random samples and computes 16th–84th
        percentile bands.
        X-axis: lookback time [Gyr].
        Y-axis: SFR [Msun/yr].
        Requires a forward model (attached by ``ForwardModel.fit()``).

        Examples
        --------
        >>> fig = result.plot_sfh(n_draws=500)
        >>> plt.show()
        """
        import matplotlib.pyplot as plt

        if self._model is None:
            raise ValueError(
                "plot_sfh requires a model reference (produced by ForwardModel.fit())"
            )

        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 4))
        else:
            fig = ax.get_figure()

        model = self._model

        if self.samples is not None and n_draws > 1:
            key = jax.random.PRNGKey(1)
            n_samples = next(iter(self.samples.values())).shape[0]
            idx = jax.random.choice(
                key, n_samples, shape=(min(n_draws, n_samples),), replace=False
            )
            sfhs_mean, sfhs_full, t_gyr = [], [], None
            for i in np.array(idx):
                p = {
                    k: float(v[i]) if v.ndim == 1 else np.array(v[i])
                    for k, v in self.samples.items()
                }
                try:
                    sfh_dict = model.predict_sfh(self._with_runtime(p))
                    if t_gyr is None:
                        t_gyr = np.array(sfh_dict["t_gyr"])
                    sfhs_mean.append(np.array(sfh_dict["sfr_mean"]))
                    sfhs_full.append(np.array(sfh_dict["sfr_full"]))
                except (AttributeError, TypeError, ValueError, KeyError):
                    # AttributeError: predict_sfh doesn't exist
                    # TypeError: wrong arguments or np.array() conversion failed
                    # ValueError: invalid parameter dict
                    # KeyError: missing t_gyr, sfr_mean, or sfr_full in result
                    pass
            if sfhs_mean and t_gyr is not None:
                sfhs_mean = np.stack(sfhs_mean, axis=0)
                sfhs_full = np.stack(sfhs_full, axis=0)
                lo = np.percentile(sfhs_full, 16, axis=0)
                med = np.percentile(sfhs_full, 50, axis=0)
                hi = np.percentile(sfhs_full, 84, axis=0)
                ax.fill_between(t_gyr, lo, hi, alpha=0.3, color="C0", label="16–84%")
                ax.plot(t_gyr, med, color="C0", lw=1.8, label="median (stochastic)")
                med_mean = np.percentile(sfhs_mean, 50, axis=0)
                ax.plot(t_gyr, med_mean, color="0.5", lw=1.2, ls="--", label="median (smooth)")
        else:
            sfh_dict = model.predict_sfh(self._with_runtime(self.params))
            t_gyr = np.array(sfh_dict["t_gyr"])
            ax.plot(t_gyr, np.array(sfh_dict["sfr_full"]), color="C0", lw=1.8, label="best-fit")
            ax.plot(
                t_gyr,
                np.array(sfh_dict["sfr_mean"]),
                color="0.5",
                lw=1.2,
                ls="--",
                label="smooth component",
            )

        ax.set_xlabel("Lookback time [Gyr]", fontsize=11)
        ax.set_ylabel(r"SFR [$M_\odot$ yr$^{-1}$]", fontsize=11)
        ax.legend(fontsize=10, frameon=False)
        ax.set_title("Star Formation History", fontsize=11)
        fig.tight_layout()
        return fig

    # ── Display ───────────────────────────────────────────────────

    def __repr__(self) -> str:
        n = "None" if self.samples is None else next(iter(self.samples.values())).shape[0]
        return (
            f"Posterior(method='{self.method}', n_samples={n}, wall_time={self.wall_time_s:.1f}s)"
        )

    # Curated tab-completion list, the 35 public attrs/methods on
    # Posterior overwhelm a fresh user.  These ~15 are the canonical
    # postprocessing flow (inspect → diagnose → save → refine).  All
    # other names remain accessible by attribute access; only
    # ``dir(posterior)`` is filtered.
    _CURATED_DIR = (
        # 1.  Inspect what came back
        "summary",
        "summary_table",
        "summary_str",
        "samples",
        "params",
        "derived",
        "method",
        "n_samples",
        "wall_time_s",
        # 2.  Diagnose the fit
        "diagnostics_summary",
        "effective_sample_size",
        "rhat",
        "check_convergence",
        "loss_history",
        # 3.  Plot
        "plot_corner",
        "plot_sed",
        "plot_sfh",
        # 4.  Save / share / continue
        "save",
        "load",
        "to_arviz",
        "to_param_spec",
        "refine",
        "resample",
        # 5.  Post-fit physics
        "properties",
        "posterior_predictive",
        "sed_components",
    )

    def __dir__(self) -> list[str]:
        """Curated tab-completion list, plus this model's catalog properties.

        The curation is deliberate, a Posterior has a large surface and the
        useful verbs would otherwise be lost in it. The catalog property names
        are appended because they are reachable as attributes (``__getattr__``)
        and would otherwise be invisible to autocomplete.
        """
        names = list(self._CURATED_DIR)
        model = self.__dict__.get("_model")
        if model is not None:
            # AttributeError only: not every model type carries
            # ``available_properties``, and that absence is the expected case
            # this guard exists for. Catching everything also swallowed genuine
            # failures *inside* ``available_properties``, which is a property,
            # so it runs real code, and the only symptom was a short tab-
            # completion list. A `__dir__` that silently under-reports is
            # indistinguishable from a model that has fewer properties.
            with contextlib.suppress(AttributeError):
                names.extend(model.available_properties)
        return sorted(set(names))

    # ── Method chaining ───────────────────────────────────────────

    def refine(self, method: str, **kwargs):
        """Re-run inference from this result using a different method.

        Requires that this Posterior was produced by ``ForwardModel.fit()`` or
        ``fitter.run()``, both attach the fitter to the result.

        Parameters
        ----------
        method : str
            Any canonical method name accepted by ``Fitter.run()``.
            E.g. ``"mcmc_raytrace"``, ``"mcmc_nuts"``, ``"vi"``.
        **kwargs
            Passed to ``Fitter.run()`` (e.g. ``n_steps``, ``n_warmup``).

        Returns
        -------
        Posterior
            New result warm-started from this posterior.

        Raises
        ------
        RuntimeError
            If the posterior has no fitter (created outside ForwardModel.fit/fitter.run).

        Notes
        -----
        Warm-starts the new inference from this posterior's parameters or samples.
        Common use cases: VI → MCMC refinement (exact inference on top of variational
        fit), MCMC → different sampler (e.g. raytrace → nuts), or quick method
        → expensive method for publication.

        Examples
        --------
        >>> result_vi = ForwardModel.build(sed=model).fit(flux, noise)
        >>> result_exact = result_vi.refine("mcmc_raytrace", n_steps=1000)
        """
        if self._fitter is None:
            raise RuntimeError(
                "Posterior.refine() requires a back-reference to its Fitter. "
                "Use ForwardModel.fit() or fitter.run() to produce this Posterior. "
                "Posteriors loaded from disk or created manually lack this reference."
            )
        return self._fitter.run(method, init_from=self, **kwargs)

    def validate(self, n_samples: int = 200, **kwargs):
        """Run a short MCMC check and return a validation summary.

        Compares this posterior's samples against a fresh MCMC run from the
        posterior's MAP estimate. Runs ``n_samples`` of Ray Tracing (or NUTS
        for D≤20), then computes the marginal overlap between this posterior
        and the MCMC check posterior for each parameter.

        Parameters
        ----------
        n_samples : int
            Number of MCMC samples. Default 200 (quick sanity check).
        **kwargs
            Forwarded to the MCMC run.

        Returns
        -------
        dict
            Keys: ``"mcmc_result"`` (Posterior from MCMC check),
            ``"overlap"`` (dict of float per parameter, 1.0 = perfect overlap,
            0.0 = no overlap), ``"passed"`` (bool, True when all overlaps > 0.5).

        Raises
        ------
        RuntimeError
            If the posterior has no fitter (created outside ForwardModel.fit/fitter.run).

        Notes
        -----
        Validation checks whether a quick MCMC run agrees with the current
        posterior (typically from VI or MAP). High overlap (> 0.5) indicates
        the method is reliable; low overlap suggests the posterior may be
        biased or misspecified.
        Overlap is computed as the histogram intersection at each parameter.
        For sampling methods (VI, geoVI), validates the approximate posterior.
        For MCMC methods, serves as a sanity check for chain convergence.

        Examples
        --------
        >>> result_vi = ForwardModel.build(sed=model).fit(flux, noise, method="vi")
        >>> val = result_vi.validate(n_samples=500)
        >>> print(f"Validation passed: {val['passed']}")
        >>> for param, ov in val["overlap"].items():
        ...     print(f"{param}: overlap={ov:.3f}")
        """
        if self._fitter is None:
            raise RuntimeError(
                "Posterior.validate() requires a back-reference to its Fitter. "
                "Use ForwardModel.fit() or fitter.run() to produce this Posterior."
            )

        # Validation requires samples to compare histograms against
        if self.samples is None:
            raise ValueError(
                f"This is a {self.method!r} fit with no samples; validation requires a "
                "posterior with samples to compare against. Use a sampling method like "
                "'mcmc_nuts' or 'mcmc_raytrace', not 'map' or 'laplace'."
            )

        d = self._fitter.spec.n_free
        mcmc_method = "mcmc_nuts" if d <= 20 else "mcmc_raytrace"

        mcmc_result = self._fitter.run(mcmc_method, init_from=self, n_samples=n_samples, **kwargs)

        # Compute per-parameter marginal overlap (histogram intersection)
        overlap: dict[str, float] = {}
        if self.samples is not None and mcmc_result.samples is not None:
            import numpy as np

            for name in self.samples:
                if name == "psd_xi":
                    continue
                vi_arr = np.array(self.samples[name])
                mc_arr = np.array(mcmc_result.samples[name])
                if vi_arr.ndim != 1:
                    continue
                lo = min(vi_arr.min(), mc_arr.min())
                hi = max(vi_arr.max(), mc_arr.max())
                if hi <= lo:
                    overlap[name] = 1.0
                    continue
                bins = np.linspace(lo, hi, 30)
                h_vi, _ = np.histogram(vi_arr, bins=bins, density=True)
                h_mc, _ = np.histogram(mc_arr, bins=bins, density=True)
                bin_w = bins[1] - bins[0]
                overlap[name] = float(np.sum(np.minimum(h_vi, h_mc)) * bin_w)

        passed = all(v > 0.5 for v in overlap.values()) if overlap else True
        return {"mcmc_result": mcmc_result, "overlap": overlap, "passed": passed}
