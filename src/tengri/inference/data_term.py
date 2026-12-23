# SPDX-License-Identifier: BSD-3-Clause
"""One data term: the Gaussian-family log-likelihood shared by every inference path.

:func:`build_data_term` returns a :class:`DataTerm` whose ``log_prob(params, data_args)``
is the positive log-likelihood ``log p(d | params)``. The per-galaxy Fitter composes this
function, and :mod:`tengri.inference.loss_functions` negates it for the minimizers.

The term reads no ``Fitter`` state. Its inputs are the physical model, the parameter spec,
the traced ``data_args`` bundle (see :func:`build_data_args`) and a
:class:`DataTermOptions`. Structure (which keys are present, the likelihood family, the
emission-line mode) is fixed at build time; values ride in ``data_args`` so one compiled
program serves every galaxy with the same structure.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tengri.inference._prediction import _build_prediction, _resolve_measured_line_defs
from tengri.inference.channels import (
    NoiseSpec,
    Predictions,
    _part,
    has_student_t_marginal,
    log_normalization,
    mode_summary,
    score,
    selected_channels,
    validate,
)
from tengri.inference.likelihoods.gaussian import inv_noise_std
from tengri.inference.likelihoods.noise_spec import ColumnBuilders, noise_spec_of
from tengri.inference.likelihoods.protocol import log_normalization_of
from tengri.observation.banded import banded_cholesky
from tengri.observation.line_treatment import LineTreatment

__all__ = [
    "DataTerm",
    "DataTermContext",
    "DataTermOptions",
    "ResolvedDataTerm",
    "build_data_args",
    "build_data_term",
    "resolve_data_term_options",
]


@dataclass(frozen=True)
class DataTermOptions:
    """Structural choices that fix which data term is built.

    Parameters
    ----------
    data_type : str
        ``"photometry"``, ``"spectroscopy"`` or ``"joint"``.
    calibration_marginalize : bool, optional
        Whether the spectral calibration polynomial is marginalized.
    cal_n_poly : int, optional
        Order of the calibration polynomial when it is marginalized.
    cal_prior_sigma : float, optional
        Gaussian prior width on the calibration coefficients.
    eline_marginalize : bool or None, optional
        Emission-line marginalization. ``None`` takes the spectroscopy ``eline_mode``.
    eline_prior_type : str or None, optional
        Line-amplitude prior, ``"flat"`` or ``"model"``. ``None`` takes the config's value.
    use_components : bool, optional
        Route the forward model through its component-split path.
    eline_band_columns : bool, optional
        The emission lines have columns in the photometric bands (see
        :func:`line_column_decline`).

    Notes
    -----
    Frozen and hashable, so two terms built from equal options share a structure.
    """

    data_type: str
    calibration_marginalize: bool = False
    cal_n_poly: int = 3
    cal_prior_sigma: float = 1.0
    eline_marginalize: bool | None = None
    eline_prior_type: str | None = None
    use_components: bool = False
    eline_band_columns: bool = False

    @classmethod
    def from_fitter(cls, fitter: Any) -> DataTermOptions:
        """Read the options from a Fitter-like object, defaulting any missing attribute.

        Parameters
        ----------
        fitter : object
            A ``Fitter`` or a duck-typed stand-in carrying the same private attributes.

        Returns
        -------
        DataTermOptions
            The options the fitter's data term is built from.
        """
        return cls(
            data_type=getattr(fitter, "data_type", "photometry"),
            calibration_marginalize=bool(getattr(fitter, "_calibration_marginalize", False)),
            cal_n_poly=getattr(fitter, "_cal_n_poly", 3),
            cal_prior_sigma=getattr(fitter, "_cal_prior_sigma", 1.0),
            eline_marginalize=getattr(fitter, "_eline_marginalize", None),
            eline_prior_type=getattr(fitter, "_eline_prior_type", None),
            use_components=bool(getattr(fitter, "use_components", False)),
            eline_band_columns=bool(getattr(fitter, "_eline_band_columns", False)),
        )


@dataclass(frozen=True)
class DataTermContext:
    """Fitter-free snapshot of the attributes the likelihood cohort reads.

    :mod:`tengri.inference.likelihood` builders accept any object with these attribute
    names, so the cohort is built from a plain record instead of a live ``Fitter``.

    Parameters
    ----------
    model : SEDModel
        The forward model.
    spec : Parameters
        The working parameter spec, including merged emission-line amplitudes.
    data, noise : array_like
        Observed values and their uncertainties.
    data_type : str
        ``"photometry"``, ``"spectroscopy"`` or ``"joint"``.
    data_mask : array_like or None
        Censoring flags, or ``None`` for an uncensored fit.
    data_args : dict
        The traced data bundle built by :func:`build_data_args`.
    has_spectroscopy : bool
        Whether the fit has a spectroscopic channel.
    fixed_values : dict
        Fixed parameter values, including any per-fit override.
    calibration_marginalize, cal_n_poly, cal_prior_sigma
        Calibration marginalization settings.
    eline_marginalize, eline_fitted, eline_prior_type, eline_prior_sigma,
    eline_prior_width_dex, eline_wavelengths, eline_independent_wavelengths,
    eline_constraint_matrix, eline_amplitude_names
        Emission-line settings, as produced by :func:`resolve_data_term_options`.

    Notes
    -----
    Values are snapshotted at construction. The Fitter builds its cohort once during
    ``__init__``, after every field here is final.
    """

    model: Any
    spec: Any
    data: Any
    noise: Any
    data_type: str
    data_mask: Any
    data_args: Mapping
    has_spectroscopy: bool
    fixed_values: Mapping
    calibration_marginalize: bool
    cal_n_poly: int
    cal_prior_sigma: float
    eline_marginalize: bool
    eline_fitted: bool
    eline_prior_type: str | None
    eline_prior_sigma: float | None
    eline_prior_width_dex: float | None
    eline_wavelengths: Any
    eline_independent_wavelengths: Any
    eline_constraint_matrix: Any
    eline_amplitude_names: list
    eline_band_columns: bool = False

    @classmethod
    def from_fitter(cls, fitter: Any) -> DataTermContext:
        """Snapshot a Fitter's attributes into a context.

        Parameters
        ----------
        fitter : Fitter
            A Fitter whose data arguments and emission-line state are final.

        Returns
        -------
        DataTermContext
            The record the likelihood cohort is built from.
        """
        return cls(
            model=fitter.model,
            spec=fitter.spec,
            data=fitter.data,
            noise=fitter.noise,
            data_type=fitter.data_type,
            data_mask=fitter.data_mask,
            data_args=fitter._data_args,
            has_spectroscopy=fitter._has_spectroscopy,
            fixed_values=fitter._fixed_values,
            calibration_marginalize=fitter._calibration_marginalize,
            cal_n_poly=fitter._cal_n_poly,
            cal_prior_sigma=fitter._cal_prior_sigma,
            eline_marginalize=fitter._eline_marginalize,
            eline_fitted=fitter._eline_fitted,
            eline_prior_type=fitter._eline_prior_type,
            eline_prior_sigma=fitter._eline_prior_sigma,
            eline_prior_width_dex=fitter._eline_prior_width_dex,
            eline_wavelengths=fitter._eline_wavelengths,
            eline_independent_wavelengths=fitter._eline_independent_wavelengths,
            eline_constraint_matrix=fitter._eline_constraint_matrix,
            eline_amplitude_names=fitter._eline_amplitude_names,
            eline_band_columns=getattr(fitter, "_eline_band_columns", False),
        )


@dataclass(frozen=True, eq=False)
class DataTerm:
    """A built data term: the positive log-likelihood of one structure.

    Parameters
    ----------
    data_args : dict
        The bundle the term was built against. Its keys and shapes fix the structure.
    likelihood : Likelihood or None
        The adapter cohort member that evaluates the channels, or ``None`` when the
        censored fall-through is used.
    options : DataTermOptions
        The resolved structural options.
    cache_key : tuple
        Hashable summary of ``options`` and the ``data_args`` key set and shapes.

    Notes
    -----
    :meth:`log_prob` closes over structure only. It is pure in ``(params, data_args)``,
    so ``jax.jit(term.log_prob)`` compiles once per shape set and a second call with new
    values reuses the program.
    """

    data_args: Mapping
    likelihood: Any
    options: DataTermOptions
    cache_key: tuple
    _log_lik: Callable = field(repr=False)
    _log_norm: Callable | None = field(repr=False, default=None)
    noise: NoiseSpec | None = None
    _predict: Callable | None = field(repr=False, default=None)

    def log_prob(self, params: Mapping, data_args: Mapping):
        """Evaluate ``log p(d | params)``.

        Parameters
        ----------
        params : dict
            Resolved physical parameters, free and fixed, with mirrors merged.
        data_args : dict
            The traced data bundle, with the same structure as ``self.data_args``.

        Returns
        -------
        ndarray, scalar
            Log-likelihood [nats], rank 0.
        """
        return self._log_lik(params, data_args)

    def predictions(self, params: Mapping, data_args: Mapping) -> Predictions:
        """The model observables :func:`~tengri.inference.channels.score` reads.

        Parameters
        ----------
        params : dict
            Resolved physical parameters, free and fixed, with mirrors merged.
        data_args : dict
            The traced data bundle, with the same structure as ``self.data_args``.

        Returns
        -------
        Predictions
            Band, line, spectrum and design-column observables at ``params``. Together with
            ``data_args`` and :attr:`noise` they give ``log_prob`` through ``score``.

        Raises
        ------
        ValueError
            If the term wraps a likelihood that is not a shipped adapter, which has no
            noise specification to score under.
        """
        if self._predict is None:
            raise ValueError("this data term wraps a user likelihood and has no NoiseSpec")
        return self._predict(params, data_args)

    def mode_report(self, params: Mapping, data_args: Mapping):
        """Convergence report of the Student-t marginals at ``params``, or ``None``.

        Parameters
        ----------
        params : dict
            Resolved physical parameters, free and fixed, with mirrors merged.
        data_args : dict
            The traced data bundle, with the same structure as ``self.data_args``.

        Returns
        -------
        dict or None
            See :func:`~tengri.inference.channels.mode_summary`; ``None`` when the term has no
            Student-t marginal, or wraps a user likelihood.
        """
        if self.noise is None or not has_student_t_marginal(data_args, self.noise):
            return None

        def diagnosed(p, d):
            return score(self.predictions(p, d), d, self.noise, return_diagnostics=True)[1]

        return mode_summary(jax.jit(diagnosed)(params, data_args))

    def log_normalization(self, data_args: Mapping):
        """Return the constant :meth:`log_prob` omits, in nats (#3427).

        ``log_prob(params, data_args) + log_normalization(data_args)`` is the exact log
        density of the data. The constant depends on the data and the fixed structure
        only: a free noise parameter's ``log sigma_eff`` is already inside ``log_prob``.

        Parameters
        ----------
        data_args : dict
            The traced data bundle, with the same structure as ``self.data_args``.

        Returns
        -------
        scalar
            The normalization [nats]. Zero when the term has no normalization to add.
        """
        if self._log_norm is None:
            return 0.0
        return self._log_norm(data_args)


@dataclass(frozen=True, eq=False)
class ResolvedDataTerm:
    """Emission-line configuration after resolution against a model.

    Parameters
    ----------
    options : DataTermOptions
        The input options with ``eline_marginalize`` and ``eline_prior_type`` resolved.
    eline_fitted : bool
        Whether line amplitudes are explicit latent parameters.
    eline_wavelengths, eline_independent_wavelengths, eline_names, eline_constraint_matrix
        Catalog arrays, or ``None`` when no line channel is marginalized or fitted.
    eline_prior_sigma, eline_prior_width_dex : float
        Prior scales for the line block.
    eline_amplitude_names : list of str
        Latent names of the fitted line amplitudes.
    eline_amp_priors : dict
        Uniform priors to merge into the spec for the fitted amplitudes.
    """

    options: DataTermOptions
    eline_fitted: bool
    eline_wavelengths: Any
    eline_independent_wavelengths: Any
    eline_names: Any
    eline_constraint_matrix: Any
    eline_prior_sigma: float
    eline_prior_width_dex: float
    eline_amplitude_names: list
    eline_amp_priors: dict


def build_data_args(
    model: Any,
    data: Any,
    noise: Any,
    *,
    data_mask: Any = None,
    presence: Any = None,
    line_flux_data: Any = None,
    runtime_redshift: Any = None,
    params_override: Mapping | None = None,
    line_model_sigma: bool = True,
) -> dict:
    """Build the traced data bundle the data term and the JIT engines consume.

    Parameters
    ----------
    model : SEDModel
        The forward model. Its ``observation`` supplies the spectroscopy, ratio and index
        channels, and its spec supplies the fixed values for threading.
    data : array_like, shape (n_data,)
        Observed values.
    noise : array_like, shape (n_data,)
        Uncertainties of ``data``.
    data_mask : array_like, shape (n_data,), optional
        Censoring flags (0 detected, 1 upper limit, -1 lower limit).
    presence : array_like, shape (n_data,), optional
        Exact 0/1 band presence.
    line_flux_data : LineFluxData, optional
        Per-fit line-flux configuration. ``None`` falls back to the observation's own.
    runtime_redshift : float, optional
        Per-galaxy redshift routed in as a traced input.
    params_override : dict, optional
        Per-fit fixed-value overrides, merged into the threaded fixed values.
    line_model_sigma : bool, optional
        Whether the model's fractional line-flux sigma is packed.

    Returns
    -------
    dict
        Keys ``data``, ``noise``, ``sqrt_noise_inv`` and ``n_data``, plus whichever of
        ``data_mask``, ``presence``, ``redshift``, the spectroscopy covariance, the
        line-flux, line-ratio and index arrays, and ``_jit_inputs`` are configured.

    Notes
    -----
    The key set is structure: a key is present exactly when its channel is configured.
    Values are data and may change between calls without a recompile.
    """
    args = {
        "data": data,
        "noise": noise,
        "sqrt_noise_inv": inv_noise_std(noise),
        "n_data": jnp.int32(len(data)),
    }
    if data_mask is not None:
        args["data_mask"] = data_mask
    if presence is not None:
        args["presence"] = presence
    if runtime_redshift is not None:
        args["redshift"] = jnp.asarray(runtime_redshift)

    obs = getattr(model, "observation", None)
    if obs is not None:
        _add_observation_channels(args, obs, model, line_flux_data, line_model_sigma)
    _add_jit_inputs(args, model, params_override)
    return args


def _add_observation_channels(args, obs, model, line_flux_data, line_model_sigma):
    """Pack the covariance, line-flux, line-ratio and index channels into ``args``."""
    spec_cfg = getattr(obs, "spectroscopy", None)
    if spec_cfg is not None and getattr(spec_cfg, "has_covariance", False):
        if spec_cfg.has_banded_covariance:
            args["spec_chol_data"] = spec_cfg.chol_data
        else:
            args["spec_cov_inv"] = spec_cfg.cov_inv
            args["spec_cov_chol_data"] = banded_cholesky(
                np.linalg.inv(np.asarray(spec_cfg.cov_inv, dtype=np.float64))
            ).data

    line_flux_cfg = (
        line_flux_data if line_flux_data is not None else getattr(obs, "line_fluxes", None)
    )
    if line_flux_cfg is not None:
        from tengri.observation.eline_marginalization import refuse_ambiguous_declared_lines

        refuse_ambiguous_declared_lines(obs, line_flux_cfg.wavelengths)
        args["line_flux_obs"] = line_flux_cfg.fluxes
        args["line_flux_err"] = line_flux_cfg.errors
        args["line_flux_waves"] = line_flux_cfg.wavelengths
        limit_mask = getattr(line_flux_cfg, "limit_mask", None)
        if limit_mask is not None:
            args["line_flux_limit_mask"] = limit_mask
        model_sigma = _line_model_sigma(model, line_flux_cfg, line_model_sigma)
        if model_sigma is not None:
            args["line_flux_model_sigma_frac"] = jnp.asarray(model_sigma)

    line_ratio_cfg = getattr(obs, "line_ratios", None)
    if line_ratio_cfg is not None:
        args["line_ratio_obs"] = line_ratio_cfg.ratios
        args["line_ratio_err"] = line_ratio_cfg.errors

    index_cfg = getattr(obs, "spectral_indices", None)
    if index_cfg is not None:
        args["index_obs"] = index_cfg.values
        args["index_err"] = index_cfg.errors


def _line_model_sigma(model, line_flux_cfg, enabled):
    """Return the model's fractional line sigma, or ``None`` when it is disabled or zero."""
    if not enabled:
        return None
    hook = getattr(model, "line_model_sigma_frac", None)
    if hook is None:
        return None
    sigma = np.asarray(hook(line_flux_cfg.wavelengths), dtype=np.float64)
    if not np.any(sigma > 0.0):
        return None
    return sigma


def _add_jit_inputs(args, model, params_override):
    """Thread the SSP grid, template arrays and fixed values under ``_jit_inputs``."""
    _supports = getattr(model, "_supports_jit_threading", None)
    _threadable = _supports() if callable(_supports) else True
    if not _threadable or not all(
        hasattr(model, attr)
        for attr in ("spec", "ssp_data", "_template_data_for_jit", "_ztable_data_for_jit")
    ):
        return
    jit_fixed_values = dict(model.spec.get_fixed_values())
    if params_override is not None:
        jit_fixed_values.update(params_override)
    args["_jit_inputs"] = {
        "fixed_values": jit_fixed_values,
        "ssp_data": model.ssp_data,
        "template_data": model._template_data_for_jit(),
        "ztable_data": model._ztable_data_for_jit(),
    }


def resolve_data_term_options(model: Any, options: DataTermOptions) -> ResolvedDataTerm:
    """Resolve emission-line defaults from the model's line treatment.

    Parameters
    ----------
    model : SEDModel
        The forward model whose ``observation.line_treatment`` carries the mode, the prior
        type and the line catalog.
    options : DataTermOptions
        The requested options. ``eline_marginalize`` and ``eline_prior_type`` may be
        ``None`` to take the config's value.

    Returns
    -------
    ResolvedDataTerm
        The resolved options and, when a line channel is marginalized or fitted, the
        catalog arrays and fitted-amplitude priors.

    Notes
    -----
    Marginalization and fitted modes read the spectrum pixels or, for a photometry-only
    fit, the band responses of the lines; the line block of a joint fit is the spectrum's.
    """
    obs = getattr(model, "observation", None)
    treatment = obs.line_treatment if obs is not None else LineTreatment()
    has_lines_data = options.data_type in ("spectroscopy", "joint", "photometry")
    eline_mode = treatment.mode

    eline_marginalize = options.eline_marginalize
    if eline_marginalize is None:
        eline_marginalize = eline_mode == "marginalized"
    eline_marginalize = bool(eline_marginalize) and has_lines_data

    eline_fitted = eline_mode == "fitted" and has_lines_data

    eline_prior_type = options.eline_prior_type
    if eline_prior_type is None:
        eline_prior_type = treatment.prior_type

    resolved = ResolvedDataTerm(
        options=replace(
            options,
            eline_marginalize=eline_marginalize,
            eline_prior_type=eline_prior_type,
        ),
        eline_fitted=eline_fitted,
        eline_wavelengths=None,
        eline_independent_wavelengths=None,
        eline_names=None,
        eline_constraint_matrix=None,
        eline_prior_sigma=100.0,
        eline_prior_width_dex=0.3,
        eline_amplitude_names=[],
        eline_amp_priors={},
    )
    if not (eline_marginalize or eline_fitted):
        return resolved
    return _resolve_eline_catalog(resolved, treatment)


def line_column_decline(
    data_type: str,
    *,
    calibration_marginalize: bool,
    covariance: bool,
    mask: bool,
    presence: bool,
) -> str | None:
    """Why the lines are not scored as asked (or get no band columns), or ``None``.

    Photometry-only and joint fits give each line one amplitude with a column in the bands
    (a joint fit stacks it under the spectrum pixel profile). A structure whose marginal over
    the stacked data is not the one kernel call returns its reason. Censored data returns one
    for every data type: the lines are then off.
    """
    if mask:
        return (
            "censored data is scored by the censoring term, which has no line block: the line "
            "amplitudes are neither marginalized nor fitted, in the bands or the spectrum"
        )
    if data_type not in ("photometry", "joint"):
        return None
    if presence:
        return "a per-band presence mask has no marginal over line amplitudes in the bands"
    if data_type == "photometry":
        return None
    if calibration_marginalize:
        return (
            "marginalized spectrum calibration shares its nuisance block with the lines only "
            "on the spectrum pixels; the bands carry no line columns"
        )
    if covariance:
        return (
            "a correlated spectrum covariance does not stack with the diagonal band errors "
            "in one whitened marginal; the bands carry no line columns"
        )
    return None


def without_lines(resolved: ResolvedDataTerm) -> ResolvedDataTerm:
    """The resolved term with every emission-line block switched off."""
    return replace(
        resolved,
        options=replace(resolved.options, eline_marginalize=False),
        eline_fitted=False,
        eline_wavelengths=None,
        eline_independent_wavelengths=None,
        eline_names=None,
        eline_constraint_matrix=None,
        eline_amplitude_names=[],
        eline_amp_priors={},
    )


def _resolve_eline_catalog(
    resolved: ResolvedDataTerm, treatment: LineTreatment
) -> ResolvedDataTerm:
    """Fill the catalog arrays, constraint matrix and fitted-amplitude priors."""
    catalog = treatment.effective_catalog
    if treatment.fix_doublets:
        constraint = catalog.build_constraint_matrix()
    else:
        constraint = jnp.eye(catalog.n_lines)

    prior_sigma = treatment.prior_sigma
    prior_width = treatment.prior_width_dex

    amplitude_names: list = []
    amp_priors: dict = {}
    if resolved.eline_fitted:
        from tengri.observation.eline_marginalization import eline_amplitude_names
        from tengri.parameters.priors import Uniform

        amplitude_names = eline_amplitude_names(catalog)
        amp_bound = 10.0 * prior_sigma
        amp_priors = {nm: Uniform(-amp_bound, amp_bound) for nm in amplitude_names}

    return replace(
        resolved,
        eline_wavelengths=catalog.wavelengths,
        eline_independent_wavelengths=catalog.independent_wavelengths,
        eline_names=catalog.names,
        eline_constraint_matrix=constraint,
        eline_prior_sigma=prior_sigma,
        eline_prior_width_dex=prior_width,
        eline_amplitude_names=amplitude_names,
        eline_amp_priors=amp_priors,
    )


def _data_term_cache_key(options: DataTermOptions, data_args: Mapping) -> tuple:
    """Return the hashable structure summary of a data term."""
    shapes = tuple(
        sorted(
            (k, tuple(jnp.shape(v))) for k, v in data_args.items() if not isinstance(v, Mapping)
        )
    )
    return (options, tuple(sorted(data_args.keys())), shapes)


def build_data_term(
    model: Any,
    *,
    spec: Any = None,
    data_args: Mapping,
    options: DataTermOptions,
    likelihood: Any = None,
    fixed_values: Mapping | None = None,
) -> DataTerm:
    """Build the positive data term for one model, structure and likelihood family.

    Parameters
    ----------
    model : SEDModel
        The forward model. Its ``observation`` gives the line-index definitions, and its
        ``_get_or_build_predict_observables_jit`` family gives the threaded forward.
    spec : Parameters, optional
        The parameter spec the physical parameters come from. Defaults to ``model.spec``;
        a Fitter passes its working spec, which can carry merged emission-line amplitudes.
    data_args : dict
        The build-time bundle. Its key set selects the channels; its values are used only
        for the eager channel-scale check.
    options : DataTermOptions
        Structural options, with emission-line fields already resolved.
    likelihood : Likelihood, optional
        The likelihood adapter cohort member. ``None`` uses the censored fall-through,
        which is only valid when ``data_args`` carries ``data_mask``.

    Returns
    -------
    DataTerm
        A term whose ``log_prob(params, data_args)`` is ``log p(d | params)`` [nats].

    Raises
    ------
    AssertionError
        If the fall-through is reached without a ``data_mask``: the auto-built cohort is
        missing coverage for that configuration.

    Notes
    -----
    Takes **physical** parameters. The unstandardize transform belongs to the callers.
    The likelihood adapter receives ``data_args`` at call time, so one compiled program
    serves every galaxy that shares this structure. Marginals go through
    :mod:`tengri.observation.linear_marginal` inside the adapters.

    **JIT compatibility**: the returned ``log_prob`` is pure and safe inside
    :func:`jax.jit`, :func:`jax.grad` and :func:`jax.vmap`.
    """
    from tengri.observation.noise import get_noise_dof, uses_student_t

    spec = model.spec if spec is None else spec
    fixed_values = spec.get_fixed_values() if fixed_values is None else fixed_values
    data_type = options.data_type
    noise_dof = get_noise_dof(spec) if uses_student_t(spec) else None
    has_line_fluxes = "line_flux_waves" in data_args
    has_line_ratios = "line_ratio_obs" in data_args
    has_indices = "index_obs" in data_args
    index_defs = None
    if has_indices:
        obs_for_idx = getattr(model, "observation", None)
        if obs_for_idx is not None and obs_for_idx.spectral_indices is not None:
            index_defs = obs_for_idx.spectral_indices.index_defs
    measured_line_defs = _resolve_measured_line_defs(model, has_line_fluxes=has_line_fluxes)
    needs_line_lums = options.eline_prior_type == "model"
    use_components = options.use_components
    noise_spec, resolved_builders = _noise_of(
        likelihood,
        options,
        data_args,
        noise_dof,
        model=model,
        spec=spec,
    )
    builders = ColumnBuilders() if resolved_builders is None else resolved_builders

    # Template threading: every channel routes through the threaded orchestrator so the
    # outer JIT trace sees the SSP grid and template arrays as Parameters, not Constants.
    _threaded_impl = (
        None
        if use_components or not hasattr(model, "_get_or_build_predict_observables_jit")
        else model._get_or_build_predict_observables_lines_jit()
        if needs_line_lums
        else model._get_or_build_predict_observables_jit()
    )

    if likelihood is not None:
        _check_reference_channel_scales(
            model,
            spec,
            likelihood,
            data_args,
            options,
            fixed_values=fixed_values,
            has_line_fluxes=has_line_fluxes,
            has_indices=has_indices,
            index_defs=index_defs,
            has_line_ratios=has_line_ratios,
            measured_line_defs=measured_line_defs,
            needs_line_lums=needs_line_lums,
            noise=noise_spec,
            builders=builders,
        )

    def predict(params, call_data_args):
        """The channel dictionary of the forward model at ``params``."""
        return _build_prediction(
            model,
            params,
            data_type,
            has_line_fluxes=has_line_fluxes,
            has_indices=has_indices,
            index_defs=index_defs,
            data_args=call_data_args,
            use_components=use_components,
            has_line_ratios=has_line_ratios,
            measured_line_defs=measured_line_defs,
            jit_inputs=call_data_args.get("_jit_inputs"),
            threaded_impl=_threaded_impl,
            needs_line_lums=needs_line_lums,
        )[0]

    def predictions(params, call_data_args):
        """The observables :func:`score` reads, design columns included."""
        return Predictions.from_mapping(
            predict(params, call_data_args),
            params,
            eline_design=builders.design_for(params),
            eline_prior_inputs=builders.prior_inputs_for(params),
        )

    # The adapters take ``data_args`` at call time; a user likelihood with the two-argument
    # signature keeps working on its baked arrays.
    takes_data_args = (
        noise_spec is None
        and likelihood is not None
        and "data_args" in _signature_parameters(likelihood.log_prob)
    )

    def log_lik(params, call_data_args):
        """log p(d | params), positive, for one structure."""
        if noise_spec is not None:
            return score(predictions(params, call_data_args), call_data_args, noise_spec)
        if likelihood is None:
            raise AssertionError(
                "Legacy χ² fall-through reached for an unexpected configuration. "
                "Auto-build (Fitter._maybe_build_default_likelihood) returned None "
                "but use_censored is False. Either extend the auto-build cohort to "
                "cover this configuration, or raise NotImplementedError at the "
                "auto-build bail-out site rather than falling through here."
            )
        prediction = predict(params, call_data_args)
        if takes_data_args:
            return likelihood.log_prob(prediction, params, data_args=call_data_args)
        return likelihood.log_prob(prediction, params)

    def log_norm(call_data_args):
        """The constant ``log_lik`` omits, for the same structure (#3427)."""
        if noise_spec is not None:
            return log_normalization(call_data_args, noise_spec)
        if likelihood is None:
            return 0.0
        return log_normalization_of(likelihood, call_data_args)

    return DataTerm(
        data_args=data_args,
        likelihood=likelihood,
        options=options,
        cache_key=_data_term_cache_key(options, data_args),
        _log_lik=log_lik,
        _log_norm=log_norm,
        noise=noise_spec,
        _predict=predictions if noise_spec is not None else None,
    )


def _noise_of(likelihood, options, data_args, noise_dof, *, model, spec=None):
    """The noise model and column builders a term scores under, or ``(None, None)``.

    A shipped likelihood cohort is read as a :class:`NoiseSpec`. With no likelihood the
    data must carry a censoring mask and the censored term scores it; any other missing
    likelihood is a hole in the auto-built cohort and is refused. A user's own likelihood
    has no spec and is called directly.
    """
    if likelihood is None:
        if "data_mask" not in data_args:
            return None, None
        spec = model.spec if spec is None else spec
        # The censored term scores through ``score`` → ``_censoring_loglik``, which reads
        # ``floor_scale`` and ``f_cal_array`` from the NoiseSpec. Take them from the same
        # source ``build_base_likelihood``'s ``_floor_kwargs`` reads
        # (``observation_noise(model)``) instead of silently scoring a model-scaled scalar
        # floor. Reuse that helper rather than re-implementing it; it raises
        # ``ParameterError`` for a floor the censored term cannot score.
        from tengri.inference.likelihood import FloorQuery, _floor_kwargs

        floor = _floor_kwargs(
            FloorQuery(
                model=model,
                spec=spec,
                data=data_args.get("data"),
                data_type=options.data_type,
                data_mask=data_args.get("data_mask"),
                data_args=data_args,
                has_spectroscopy=options.data_type in ("spectroscopy", "joint"),
                calibration_marginalize=options.calibration_marginalize,
                eline_marginalize=options.eline_marginalize,
                eline_fitted=False,
            )
        )
        spec = NoiseSpec(
            data_type=options.data_type,
            dof=noise_dof,
            f_cal_param="noise_frac_cal",
            floor_scale=floor.get("floor_scale", "model"),
        )
        if "f_cal_array" in floor:
            spec = replace(spec, f_cal_array=floor["f_cal_array"])
        validate(spec, data_args.keys())
        return spec, ColumnBuilders()
    resolved = noise_spec_of(likelihood, options.data_type, data_args.keys())
    if resolved is None:
        return None, None
    spec, builders = resolved
    if spec.lines is not None and options.eline_band_columns:
        spec = replace(spec, lines=replace(spec.lines, band_columns=True))
    validate(spec, data_args.keys())
    return spec, builders


def _signature_parameters(fn) -> set:
    """Return the parameter names of ``fn``."""
    import inspect

    return set(inspect.signature(fn).parameters)


@dataclass(frozen=True, eq=False)
class _ChannelProbe:
    """One channel scored on its own, shaped like the cohort member the scale check reads."""

    name: str
    channel: Any
    noise: NoiseSpec
    builders: ColumnBuilders

    def log_prob(self, prediction, params, data_args=None):
        preds = Predictions.from_mapping(
            prediction,
            params,
            eline_design=self.builders.design_for(params),
            eline_prior_inputs=self.builders.prior_inputs_for(params),
        )
        return self.channel.loglik(preds, data_args, self.noise)


def _check_reference_channel_scales(
    model,
    spec,
    likelihood,
    data_args,
    options,
    fixed_values,
    *,
    has_line_fluxes,
    has_indices,
    index_defs,
    has_line_ratios,
    measured_line_defs,
    needs_line_lums,
    noise=None,
    builders=None,
):
    """Evaluate every channel once at a reference draw and refuse mismatched scales.

    A units-mismatched channel makes a chi-squared that silently annihilates the others by
    floating-point absorption. This turns that into a construction error naming the channel.
    """
    import jax as _jax

    from tengri.inference.composite_likelihood import (
        CompositeLikelihood,
        _check_channel_scales,
    )

    ref_params = dict(spec.sample(_jax.random.PRNGKey(0)))
    ref_params.update(fixed_values)
    ref_prediction, _, _, _ = _build_prediction(
        model,
        ref_params,
        options.data_type,
        has_line_fluxes=has_line_fluxes,
        has_indices=has_indices,
        index_defs=index_defs,
        data_args=data_args,
        use_components=options.use_components,
        has_line_ratios=has_line_ratios,
        measured_line_defs=measured_line_defs,
        needs_line_lums=needs_line_lums,
    )
    if noise is not None:
        members = tuple(
            _ChannelProbe(channel.name, channel, noise, builders)
            for channel in selected_channels(data_args, noise)
        )
    else:
        members = (
            likelihood.likelihoods
            if isinstance(likelihood, CompositeLikelihood)
            else (likelihood,)
        )
    _check_channel_scales(members, ref_prediction, ref_params, data_args)
    if noise is not None:
        _refuse_errors_in_other_units(ref_prediction, data_args, noise)


#: Smallest credible ratio of a model flux to its error. Jansky-family values passed as
#: erg/s/cm^2/Hz are 1e23 (Jy) to 1e32 (nJy) too large; the margin covers S/N 1e4 with a
#: reference draw 1e3 brighter than the galaxy, or a model 1e16 times below the noise.
_MIN_FLUX_TO_ERROR = 1e-16


def _refuse_errors_in_other_units(prediction, data_args, noise):
    """Raise when a flux channel's errors all dwarf the model by 1e16 (#4356).

    Data and errors that share a wrong unit give an ordinary chi-squared, which
    ``_check_channel_scales`` accepts, while the model contributes nothing to it.
    """
    channels = {
        "photometry": ("phot_fnu", _part(data_args["noise"], "phot", noise), "erg/s/cm^2/Hz"),
        "spectrum": ("spec_fnu", _part(data_args["noise"], "spec", noise), "erg/s/cm^2/Hz"),
        "line fluxes": ("line_fluxes", data_args.get("line_flux_err"), "erg/s/cm^2"),
    }
    for name, (key, errors, unit) in channels.items():
        if prediction.get(key) is None or errors is None:
            continue
        model_peak = float(np.max(np.abs(np.asarray(prediction[key])), initial=0.0))
        err = np.asarray(errors)
        err = err[np.isfinite(err) & (err > 0.0)]
        # A model flux of exactly zero (every band below the Lyman break) is not a unit mistake.
        if err.size and 0.0 < model_peak < _MIN_FLUX_TO_ERROR * float(err.min()):
            raise ValueError(
                f"The {name} errors are not in the model's units: the smallest error is "
                f"{err.min():.3e}, but the brightest model flux at the reference parameters is "
                f"{model_peak:.3e} {unit}. Convert the {name} and their errors to {unit}."
            )
