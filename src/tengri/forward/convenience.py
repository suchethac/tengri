# SPDX-License-Identifier: BSD-3-Clause
"""Convenience methods delegated from SEDModel.

Extracted from core/model.py to keep model.py focused on the forward model.
Each function takes (model, ...) where model is an SEDModel instance.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tengri.inference._backend_registry import DEFAULT_METHOD
from tengri.parameters.defaults import UNSET as _UNSET
from tengri.utils.batching import GALAXY_CHUNK_SIZE, vmap_chunked

if TYPE_CHECKING:
    from tengri.forward.sed_model import MockData, PriorPredictive, SEDModel


# ── Mock data generation ──────────────────────────────────────────


def _assemble_mock(params, flux_true, noise, key) -> MockData:
    """Assemble a :class:`MockData`, adding Gaussian noise when ``key`` is given."""
    from tengri.forward.sed_model import MockData

    if key is not None:
        flux_obs = flux_true + noise * jax.random.normal(key, shape=flux_true.shape)
    else:
        flux_obs = flux_true

    return MockData(
        flux_true=flux_true,
        flux_obs=flux_obs,
        noise=noise,
        params=params,
    )


def mock(model: SEDModel, params, snr=20.0, key=None) -> MockData:
    """Generate mock photometric observation with Gaussian noise.

    Parameters
    ----------
    model : SEDModel
        Forward model instance.
    params : dict
        Parameter values (public-space names).
    snr : float, optional
        Signal-to-noise ratio. Default 20.0.
    key : PRNGKey, optional
        JAX random key for noise generation. If None, returns noiseless observation.

    Returns
    -------
    MockData
        Mock observation with ``flux_true`` [erg/s/cm²/Hz],
        ``flux_obs`` [erg/s/cm²/Hz], ``noise`` [erg/s/cm²/Hz],
        and ``params`` dict.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.
    """
    if model.filter_waves is None and getattr(model, "observation", None) is not None:
        raise ValueError(
            "mock() needs photometry, but this model's observation has no photometry. "
            "Use mock_spectrum(params, wave_obs) for spectroscopy."
        )
    flux_true = model.predict_photometry(params)
    # No abs() here (unlike mock_spectrum), inherited difference kept bit-exact.
    return _assemble_mock(params, flux_true, flux_true / snr, key)


def mock_spectrum(model: SEDModel, params, wave_obs, snr=30.0, key=None) -> MockData:
    """Generate mock spectroscopic observation with Gaussian noise.

    Parameters
    ----------
    model : SEDModel
        Forward model instance.
    params : dict
        Parameter values (public-space names).
    wave_obs : array_like, shape (n_pix,)
        Observed wavelength grid [Angstrom].
    snr : float, optional
        Signal-to-noise ratio per pixel. Default 30.0.
    key : PRNGKey, optional
        JAX random key for noise generation. If None, returns noiseless observation.

    Returns
    -------
    MockData
        Mock observation with ``flux_true`` [erg/s/cm²/Hz],
        ``flux_obs`` [erg/s/cm²/Hz], ``noise`` [erg/s/cm²/Hz],
        and ``params`` dict.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.
    """
    flux_true = model.predict_spectrum(params, wave_obs)
    return _assemble_mock(params, flux_true, jnp.abs(flux_true) / snr, key)


def mock_batch(model: SEDModel, params_batch, snr=20.0, key=None) -> MockData:
    """Generate batch of mock observations with Gaussian noise.

    Parameters
    ----------
    model : SEDModel
        Forward model instance.
    params_batch : dict of arrays
        Each value has shape (N, ...) with leading batch dimension.
    snr : float, optional
        Signal-to-noise ratio. Default 20.0.
    key : PRNGKey, optional
        JAX random key for noise generation. If None, returns noiseless observations.

    Returns
    -------
    MockData
        Mock observation batch with ``flux_true`` shape (N, n_filters) [erg/s/cm²/Hz],
        ``flux_obs`` shape (N, n_filters) [erg/s/cm²/Hz], ``noise`` shape (N, n_filters)
        [erg/s/cm²/Hz], and ``params`` dict of arrays.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.
    """
    from tengri.forward.sed_model import MockData

    first_key = next(iter(params_batch))
    n_batch = params_batch[first_key].shape[0]

    def _get_single(i):
        """Extract i-th galaxy parameters from batched dict."""
        return {k: v[i] for k, v in params_batch.items()}

    if key is not None:
        noise_keys = jax.random.split(key, n_batch)
    else:
        noise_keys = [None] * n_batch

    results = [mock(model, _get_single(i), snr=snr, key=noise_keys[i]) for i in range(n_batch)]

    return MockData(
        flux_true=jnp.stack([r.flux_true for r in results]),
        flux_obs=jnp.stack([r.flux_obs for r in results]),
        noise=jnp.stack([r.noise for r in results]),
        params=params_batch,
    )


# ── Batch predictions (vmap over galaxies) ────────────────────────


def _batch_kernel(model, method_name, chunk_size):
    """The chunked mapper for ``model.<method_name>``, compiled once per model and signature.

    The grids are passed per call as the ``shared`` argument, so one compiled kernel
    serves every call of the same model. A repeated call (a posterior predictive loop,
    a notebook timing loop) therefore reuses the compiled chunk instead of retracing.
    The cache lives on the model and follows its ``compile_signature()``, as the draw
    kernels of :mod:`tengri.forward.draw_maps` do.
    """
    signature = model.compile_signature()
    cache = vars(model).setdefault("_galaxy_batch_kernels", {})
    key = (method_name, int(chunk_size))
    hit = cache.get(key)
    if hit is not None and hit[0] == signature:
        return hit[1]
    bound = getattr(model, method_name)

    def _one(params, grids):
        ssp_arg, template_arg, ztable_arg = grids
        return bound(params, ssp_data=ssp_arg, template_data=template_arg, ztable_data=ztable_arg)

    # ``shared=()`` marks the grids as a shared argument; the real grids arrive per call.
    mapped = vmap_chunked(_one, chunk_size=chunk_size, shared=())
    cache[key] = (signature, mapped)
    return mapped


def _threaded_batch(model, method_name, params_batch, ssp_data, template_data, chunk_size):
    """Map ``method_name`` over the batch axis in chunks, with the grids broadcast, not baked.

    ``jax.vmap(model.predict_photometry)`` closure-captures ``model``, so the SSP
    grid reaches the trace as a constant and a caller who wraps the batch helper
    in their own ``jax.jit`` has no channel to pass it in, the #1753 gap, one
    level up (#1793). Making the grids *arguments* of the vmapped function, with
    ``in_axes=None`` so they are shared rather than mapped, puts them on the same
    threading footing as the scalar surfaces.

    Resolution goes through ``_resolve_threaded_data`` so the override policy is
    stated once; ``ForwardModel`` delegates that to its inner SED.

    Galaxies run in compiled chunks of ``chunk_size`` through
    :func:`tengri.utils.batching.vmap_chunked`, so peak memory scales with the
    chunk, not with the batch. The grids are the chunk's ``shared`` argument.
    """
    resolve = getattr(model, "_resolve_threaded_data", None)
    if resolve is None:  # pragma: no cover - ForwardModel delegates; SEDModel defines it
        inner = model._inner_sed_for_delegation()
        resolve = inner._resolve_threaded_data
    ssp, templates, ztable = resolve(ssp_data, template_data, None)
    mapped = _batch_kernel(model, method_name, chunk_size)
    return mapped(params_batch, shared=(ssp, templates, ztable))


def predict_photometry_batch(
    model: SEDModel,
    params_batch,
    *,
    ssp_data=None,
    template_data=None,
    chunk_size: int = GALAXY_CHUNK_SIZE,
):
    """Compute photometry for a batch of galaxies, in chunks of galaxies.

    Parameters
    ----------
    model : SEDModel
        Forward model instance.
    params_batch : dict of arrays
        Each value has shape (N, ...) with leading batch dimension.
    ssp_data, template_data : Any | None, keyword-only, optional
        The JIT-threading channel (#1793). ``None`` (default) uses the model's
        own arrays, which is correct for every ordinary call. Pass them only
        when wrapping this helper in your own JAX transform, so the grid enters
        as an argument instead of being frozen into your compiled program.
    chunk_size : int, keyword-only, default ``GALAXY_CHUNK_SIZE`` (32)
        Galaxies per compiled chunk [galaxies]. Peak memory scales with the chunk:
        each galaxy holds one ``(n_age, n_wave)`` per-age cube, about
        ``n_age * n_wave * 8`` bytes [bytes]. Larger is faster and hungrier.

    Returns
    -------
    ndarray, shape (N, n_filters)
        Photometric flux density for each galaxy [erg/s/cm²/Hz].

    Notes
    -----
    **JIT-compatible**: each chunk is one ``jit(vmap)`` kernel, and the chunks are
    driven from Python, so call this helper rather than wrapping it in ``jit``.
    The result agrees across chunk sizes to round-off (XLA compiles a different
    kernel per batch shape); see :func:`tengri.utils.batching.vmap_chunked`.

    The grids are broadcast to every galaxy: one shared table across the
    batch, never a per-galaxy copy.
    """
    return _threaded_batch(
        model, "predict_photometry", params_batch, ssp_data, template_data, chunk_size
    )


def predict_spectrum_batch(
    model: SEDModel,
    params_batch,
    *,
    ssp_data=None,
    template_data=None,
    chunk_size: int = GALAXY_CHUNK_SIZE,
):
    """Compute spectra for a batch of galaxies, in chunks of galaxies (see photometry batch).

    Requires a spectrum grid fixed at build: the model must be built with
    ``observation=Observation(spectroscopy=Spectroscopy(wave_obs=...))``, or
    this raises ``ValueError``.

    Parameters
    ----------
    model : SEDModel
        Forward model instance.
    params_batch : dict of arrays
        Each value has shape (N, ...) with leading batch dimension.
    ssp_data, template_data : Any | None, keyword-only, optional
        The JIT-threading channel, see :func:`predict_photometry_batch` (#1793).
    chunk_size : int, keyword-only, default ``GALAXY_CHUNK_SIZE`` (32)
        Galaxies per compiled chunk, see :func:`predict_photometry_batch`.

    Returns
    -------
    ndarray, shape (N, n_pix)
        Spectral flux density for each galaxy [erg/s/cm²/Hz].

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.
    See :func:`jax.vmap` for vmap internals.
    """
    return _threaded_batch(
        model, "predict_spectrum", params_batch, ssp_data, template_data, chunk_size
    )


# ── Prior predictive check ────────────────────────────────────────


def prior_predictive(
    model: SEDModel, n: int = 500, seed: int = 42, chunk_size: int = GALAXY_CHUNK_SIZE
) -> PriorPredictive:
    """Sample prior and evaluate forward model on each draw.

    Returns a ``PriorPredictive`` object with draw arrays and convenience
    methods for prior predictive checking before inference.

    Parameters
    ----------
    model : SEDModel
        Forward model instance.
    n : int, optional
        Number of prior draws. Default 500.
    seed : int, optional
        Random seed for reproducibility. Default 42.
    chunk_size : int, optional
        Draws per compiled chunk [draws]. Default 32. Each draw holds one
        ``(n_age, n_wave)`` per-age cube, about ``n_age * n_wave * 8`` bytes.

    Returns
    -------
    PriorPredictive
        Object with attributes:

        - ``flux``: ndarray, shape (n, n_filters) or None, photometry draws [erg/s/cm²/Hz]
        - ``sfh``: ndarray, shape (n, n_grid), SFR on internal time grid [Msun/yr]
        - ``params``: dict of arrays, shape (n,), parameter draws

    Notes
    -----
    **JIT-compatible**: no, uses Python-level for-loop to handle vmap failures gracefully.
    """
    from tengri.forward.sed_model import PriorPredictive

    key = jax.random.PRNGKey(seed)
    params_batch = model.spec.sample_batch(key, n)

    # SFH draws
    sfh_batch = vmap_chunked(model.predict_sfh, chunk_size=chunk_size)(params_batch)

    # Photometry draws (if filters present)
    flux_batch = None
    if model.filter_waves is not None:
        flux_batch = vmap_chunked(model.predict_photometry, chunk_size=chunk_size)(params_batch)

    return PriorPredictive(
        flux=flux_batch,
        sfh=sfh_batch,
        params=params_batch,
        _model=model,
    )


# ── Catalog summary ───────────────────────────────────────────────


def catalog_summary(
    results: list,
    percentiles: tuple[float, ...] = (16.0, 50.0, 84.0),
    include_derived: bool = True,
) -> dict[str, np.ndarray]:
    """Aggregate posteriors into a summary catalog with percentile columns.

    For each parameter (and optionally derived quantities),
    computes percentiles across posterior samples.
    MAP results contribute a single value repeated.

    Parameters
    ----------
    results : list of Posterior
        One per galaxy.
    percentiles : tuple of float, optional
        Percentiles to compute. Default (16, 50, 84) gives median + 68% CI.
    include_derived : bool, optional
        Include derived quantities (stellar_mass, sfr_100myr, etc.). Default True.

    Returns
    -------
    dict[str, ndarray]
        Keys are ``"{param}_p{pct}"`` (e.g. ``"dust_av_p50"``).
        Each value is 1-D array of length ``len(results)`` [physical units].
        Also includes ``"chi2_dof"`` if available [dimensionless].

    Notes
    -----
    **JIT-compatible**: no, uses Python loops for aggregation.

    Examples
    --------
    .. code-block:: python

        from tengri import catalog_summary

        # results is a list of Posterior objects, one per galaxy
        catalog = catalog_summary(results, percentiles=(16, 50, 84))
        # catalog["dust_av_p50"]  → shape (n_galaxies,)
        # catalog["sfr_100myr_p16"]  → lower 68% CI bound
        import numpy as np
        import astropy.table

        t = astropy.table.Table(catalog)
        t.write("catalog.fits", overwrite=True)
    """
    if not results:
        return {}

    n_gal = len(results)
    pct_arr = np.array(percentiles)

    # Collect parameter names from first result with samples
    param_names: list[str] = []
    for r in results:
        source = r.samples if r.samples is not None else r.params
        for k in sorted(source.keys()):
            if k == "psd_xi":
                continue
            arr = source[k]
            if np.asarray(arr).ndim <= 1:
                param_names.append(k)
        break

    out: dict[str, np.ndarray] = {}
    for name in param_names:
        for pct in percentiles:
            col = f"{name}_p{int(pct)}"
            out[col] = np.full(n_gal, np.nan)

    for i, r in enumerate(results):
        if r.samples is not None:
            for name in param_names:
                if name not in r.samples:
                    continue
                arr = np.asarray(r.samples[name])
                if arr.ndim != 1:
                    continue
                pvals = np.percentile(arr, pct_arr)
                for pct, pv in zip(percentiles, pvals):
                    out[f"{name}_p{int(pct)}"][i] = pv
        else:
            for name in param_names:
                if name not in r.params:
                    continue
                val = float(np.mean(np.asarray(r.params[name])))
                for pct in percentiles:
                    out[f"{name}_p{int(pct)}"][i] = val

    if include_derived:
        derived_keys: list[str] = []
        for r in results:
            if r._model is None:
                break
            try:
                d = r.derived
                derived_keys = [k for k in sorted(d.keys()) if np.asarray(d[k]).ndim <= 1]
                break
            except (RuntimeError, AttributeError) as exc:
                warnings.warn(
                    f"catalog_summary: failed to compute derived values for galaxy {i}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break

        if derived_keys:
            for dk in derived_keys:
                for pct in percentiles:
                    out[f"{dk}_p{int(pct)}"] = np.full(n_gal, np.nan)

            for i, r in enumerate(results):
                if r._model is None:
                    continue
                try:
                    d = r.derived
                except (RuntimeError, AttributeError) as exc:
                    warnings.warn(
                        f"catalog_summary: failed to compute derived values for galaxy {i}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                for dk in derived_keys:
                    if dk not in d:
                        continue
                    arr = np.asarray(d[dk])
                    if arr.ndim == 0:
                        val = float(arr)
                        for pct in percentiles:
                            out[f"{dk}_p{int(pct)}"][i] = val
                    elif arr.ndim == 1:
                        pvals = np.percentile(arr, pct_arr)
                        for pct, pv in zip(percentiles, pvals):
                            out[f"{dk}_p{int(pct)}"][i] = pv

    chi2_dof = np.full(n_gal, np.nan)
    for i, r in enumerate(results):
        val = r.diagnostics.get("chi2_dof")
        if isinstance(val, (int, float)):
            chi2_dof[i] = float(val)
    out["chi2_dof"] = chi2_dof

    return out


# ── Population fitting ────────────────────────────────────────────


def fit_population(
    model: SEDModel,
    observations_list: list,
    method: str = DEFAULT_METHOD,
    population_prior: dict | None = None,
    **kwargs,
):
    """Fit a population of galaxies with shared PSD hyperparameters.

    Thin wrapper around ``PopulationFitter`` for hierarchical inference.

    Parameters
    ----------
    model : SEDModel
        Forward model instance.
    observations_list : list
        Each element is either (flux, noise) tuple or dict with
        ``"flux_obs"`` [erg/s/cm²/Hz] and ``"noise"`` [erg/s/cm²/Hz] keys.
    method : str, optional
        Hierarchical inference method (e.g. "vi", "mcmc"). Default ``"mcmc_nuts"``.
    population_prior : dict, optional
        Hyperpriors on shared PSD parameters (e.g. ``psd_sigma``, ``psd_tau_myr``).
    **kwargs
        Forwarded to ``PopulationFitter.run()``.

    Returns
    -------
    PopulationPosterior
        Population-level posterior with shared PSD hyperparameters
        and per-galaxy individual parameters.

    Notes
    -----
    **JIT-compatible**: no, uses PopulationFitter wrapper with internal state.
    """
    from tengri.forward.sed_model import SEDModel as ModelClass
    from tengri.inference.hierarchical import PopulationFitter
    from tengri.parameters.priors import Uniform

    # Normalize input
    galaxies = []
    for obs in observations_list:
        if isinstance(obs, (list, tuple)) and len(obs) == 2:
            flux, noise = obs
            galaxies.append({"flux_obs": flux, "noise": noise})
        elif isinstance(obs, dict):
            galaxies.append(obs)
        else:
            raise TypeError(
                f"Each element of observations_list must be a (flux, noise) tuple "
                f"or a dict with 'flux_obs'/'noise' keys. Got {type(obs)}"
            )

    # Extract population prior bounds
    psd_sigma_prior = (0.1, 4.0)
    psd_tau_prior = (1.0, 300.0)
    if population_prior:
        if "psd_sigma" in population_prior:
            dist = population_prior["psd_sigma"]
            psd_sigma_prior = getattr(dist, "bounds", psd_sigma_prior)
        if "psd_tau_myr" in population_prior:
            dist = population_prior["psd_tau_myr"]
            psd_tau_prior = getattr(dist, "bounds", psd_tau_prior)

    # Translate canonical → PopulationFitter method names
    _hier_method_map = {
        "vi": "geovi",
        "vi_linear": "mgvi",
        "mcmc_raytrace": "raytrace",
        "mcmc": "raytrace",
    }
    hier_method = _hier_method_map.get(method, method)

    def _model_factory(psd_sigma, psd_tau_myr):
        """Build model with the PSD hyperparameters as the population's
        shared free parameters.

        PopulationFitter varies ``sfh_field_psd_sigma``/``sfh_field_psd_tau_myr``
        per step by writing them into each galaxy's params dict (a plain
        free-key write); a Fixed disposition here makes that write a refused
        presence override the instant the predict-side positive filter that
        used to mask it is gone (#2296 fix-round 3). Free, bounded by this
        function's own prior arguments, with the value this call received as
        the declared default (informational only -- PopulationFitter
        overrides it every step).

        ``spec.with_params`` is the wrong tool here: its whole contract is
        "skip a name already user-provided" (auto-merging NEW observation-
        level params without clobbering user intent), and every name that
        survives ``SEDModel.build`` -- explicit, wildcard-resolved, or
        left at the registry default -- is recorded user-provided. So
        ``with_params(sfh_field_psd_sigma=...)`` on an already-built model
        is a silent no-op whatever disposition is passed (measured: Free-
        before/Free-after, Fixed-before/Fixed-after, never a change). These
        two names are PopulationFitter's own operational requirement, not a
        user choice to defer to, so the distributions are replaced directly.
        """
        import copy

        new_spec = copy.copy(model.spec)
        new_distributions = dict(model.spec._distributions)
        new_distributions["sfh_field_psd_sigma"] = Uniform(
            *psd_sigma_prior, default=float(psd_sigma)
        )
        new_distributions["sfh_field_psd_tau_myr"] = Uniform(
            *psd_tau_prior, default=float(psd_tau_myr)
        )
        object.__setattr__(new_spec, "_distributions", new_distributions)

        m = ModelClass.__new__(ModelClass)
        m.__dict__.update(model.__dict__)
        m.spec = new_spec
        return m

    hfitter = PopulationFitter(
        _model_factory,
        galaxies,
        psd_sigma_prior=psd_sigma_prior,
        psd_tau_prior=psd_tau_prior,
    )
    return hfitter.run(hier_method, **kwargs)


# ── fit convenience wrapper ───────────────────────────────────────


def fit_model(
    model,
    data=None,
    noise=None,
    method=_UNSET,
    data_type: str | None = None,
    *,
    photometry: tuple | None = None,
    spectrum: tuple | None = None,
    init: str | None = None,
    approx="auto",
    **kwargs,
):
    """Removed: use :meth:`tengri.ForwardModel.fit` (#3547 D2).

    ``ForwardModel.fit`` takes every option this function did (``photometry=``,
    ``spectrum=``, ``init="map"``, ``data_type=``, a ``Data`` record, and the Fitter
    options) and is the one implementation behind ``SEDModel.fit``.
    """
    from tengri.config.exceptions import ConfigError

    raise ConfigError(
        "tengri.forward.convenience.fit_model() was removed; use "
        "ForwardModel.build(sed=model, observation=obs).fit(data, noise, method=..., "
        "photometry=..., spectrum=..., init=...)."
    )
