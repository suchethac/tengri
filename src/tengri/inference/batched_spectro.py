# SPDX-License-Identifier: BSD-3-Clause
"""Batched spectroscopic log-likelihood and vmapped MAP across galaxies.

:mod:`tengri.forward.batched_spectrum` evaluates one galaxy's spectrum from a
:class:`~tengri.observation.batched.SpectroBatch` slice. This module adds the
Gaussian data term, the standardized negative log-posterior and a batched MAP
fit over every galaxy in a catalog.

Standardized space
------------------
The MAP fit runs in the standardized (unbounded) space of
:class:`~tengri.parameters.parameters.Parameters`. Every free parameter
:math:`\\theta` has a latent :math:`\\xi` with :math:`\\xi \\sim \\mathcal{N}(0, 1)`
under the prior, and the physical value is ``dist.unstandardize(xi)``. The
negative log-posterior in that space is

.. math::

    -\\log p(\\xi \\mid d) = -\\log p(d \\mid \\theta(\\xi)) + \\tfrac{1}{2} \\sum_i \\xi_i^2
    + \\text{const.}

where the Jacobian of the pushforward cancels against the prior density, so
the prior term carries no Jacobian correction (see
:func:`~tengri.inference.loss_functions.standardized_neg_log_prior`).

Redshift is not a latent
------------------------
``redshift`` is excluded from the latents. Each galaxy's redshift comes from
its data (``obs.z``), not from the fit. The template model keeps its redshift
free only so that the batched forward pass can read ``obs.z`` through the
parameter path; the MAP never samples it.

v1 scope
--------
Gaussian diagonal noise only. Emission lines are covered with
``mode="fitted"``: each independent line amplitude is a latent with the
prior of the non-batched fitter, and the returned ``params`` carry the
``eline_amp_*`` entries next to the physical parameters.

A banded pixel covariance is covered through
:attr:`~tengri.observation.batched.GalaxySpectrum.covariance`: the spectral term whitens
the residual by the galaxy's banded Cholesky factor (``SpectroBatch.chol_data``) in
place of ``sigma``, in the Gaussian term and in the marginals alike.

Calibration marginalization is covered: with ``calibration_marginalize=True``
the spectral term is the closed-form marginal over a Chebyshev calibration
polynomial, the same :func:`~tengri.observation.linear_marginal.marginalize_linear_nuisance`
primitive that the per-galaxy calibration-marginalized likelihood evaluates.

Emission lines marginalized analytically (``mode="marginalized"`` with a flat
prior, or with the model-centered prior ``prior_type="model"``) are covered,
jointly with the calibration polynomial when ``calibration_marginalize=True``. Emission
lines fitted as free amplitudes (``mode="fitted"``) are covered too. Not covered:
Cloudy-prior line marginalization (``prior_type="cloudy"``), Student-t and
calibration-floor noise, spectral indices, and stochastic (GP-field) SFH. A
stochastic model raises :class:`NotImplementedError`.

JIT note
--------
:func:`batched_log_likelihood` and :func:`batched_neg_log_posterior` return
pure JAX functions, safe under :func:`jax.vmap`, :func:`jax.grad` and
:func:`jax.jit`. :func:`fit_spectra_map_vmap` is a Python driver: it compiles
one optimizer run per bucket, and the bucket spec is the compile signature.
The compiled program is cached per (model, bucket spec, optimizer options), so a
repeated call with a new batch of the same spec reuses it and compiles nothing (#3247).
The template tables (SSP grid, template data, z-table) are not closed over by any
returned function: the drivers pass them as an explicit argument, so a compiled
program holds no table as a constant and its executable stays small.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from tengri.analysis.diagnostics.autocorrelation import nested_rhat
from tengri.components.stellar.sfh.young_fraction import young_fraction_prior_for_spec
from tengri.config.exceptions import ConfigError
from tengri.cosmology import luminosity_distance
from tengri.forward.batched_spectrum import (
    batched_eline_design,
    batched_line_set,
    batched_template,
    batched_template_for_batches,
    check_template_model,
    predict_batched_observables,
    require_model_spec,
)
from tengri.inference._batching import AUTO, resolve_chunk_size
from tengri.inference.backends.mcmc.catalog import (
    CATALOG_CHEES_ENSEMBLE,
    DEFAULT_MAX_NUM_DOUBLINGS,
    GHMC_DEFAULT_FOLDS,
    GHMC_DEFAULT_SUPERCHAINS,
    _catalog_live_chains,
    build_catalog_mcmc_engine,
    ghmc_default_chains,
    map_with_shared,
)
from tengri.inference.backends.mcmc.nuts import _tree_depth_stats
from tengri.inference.data_term import DataTermOptions, resolve_data_term_options
from tengri.inference.lbfgs_driver import lbfgs_to_gtol
from tengri.inference.likelihoods.gaussian import (
    diag_gaussian_log_prob,
    standardized_residual,
)
from tengri.inference.likelihoods.protocol import (
    GaussianLikelihood,
    MultivariateGaussianLikelihood,
)
from tengri.inference.loss_functions import (
    _unstandardize_parameters,
    standardized_neg_log_prior,
)
from tengri.inference.sampler_health import tree_depth_problem
from tengri.observation.banded import BandedMatrix
from tengri.observation.batched import SpectroBatch, SpectroBatchSpec
from tengri.observation.calibration import (
    calibration_basis,
    joint_calibration_line_marginal,
    marginalize_calibration_segments,
)
from tengri.observation.calibration_segments import R_BAND_EFFECTIVE_AA
from tengri.observation.eline_marginalization import (
    eline_amplitude_names,
    independent_delta_v,
    line_foreground_transmission,
    line_kinematics,
    model_line_match,
    model_line_prior,
    unit_line_prior,
    unit_model_line_prior,
)
from tengri.observation.linear_marginal import marginalize_linear_nuisance
from tengri.parameters.group_transforms import publish_physical
from tengri.parameters.priors import Gaussian, Uniform
from tengri.parameters.resolve import merge_fixed_internal
from tengri.utils.batching import GALAXY_CHUNK_SIZE

_REDSHIFT = "redshift"

#: Name of the fiber-fraction latent: ``ln q``, the log of the window-mean calibration
#: multiplier. Its template prior is the unit normal; the per-galaxy log-normal and the
#: coefficient prior's own q marginal enter in :func:`batched_neg_log_posterior`.
CAL_LOG_Q = "cal_log_q"
_LN10 = math.log(10.0)


def _segment_route(model, spec: SpectroBatchSpec) -> bool:
    """Whether the calibration marginal needs the segment/scale-free/fiber-fraction form."""
    spectroscopy = model.observation.spectroscopy
    return (
        spec.n_segments > 0
        or spectroscopy.cal_prior != "gaussian"
        or spectroscopy.cal_scale_prior is not None
    )


def _q_window(obs: SpectroBatch, window, dtype) -> jax.Array:
    """Window of the mean multiplier: ``window`` in Angstrom, else the r band's segment."""
    if window is not None:
        lo, hi = window
        return ((obs.wave >= lo) & (obs.wave <= hi)).astype(dtype)
    distance = jnp.where(obs.pix_mask > 0, jnp.abs(obs.wave - R_BAND_EFFECTIVE_AA), jnp.inf)
    return (obs.segment == obs.segment[jnp.argmin(distance)]).astype(dtype)


def _segment_marginal(
    model_flux,
    obs: SpectroBatch,
    spec: SpectroBatchSpec,
    model,
    n_poly,
    prior_sigma,
    log_q,
    lines=None,
    line_col_mask=None,
    chol=None,
):
    """Marginal over segment scales, tilt and (when given) lines: one function, both paths."""
    spectroscopy = model.observation.spectroscopy
    window = None
    if log_q is not None:
        window = _q_window(obs, spectroscopy.cal_scale_window, obs.flux.dtype)
    return marginalize_calibration_segments(
        model_flux,
        obs.flux,
        obs.sigma,
        obs.wave,
        obs.segment,
        n_segments=spec.n_segments,
        n_poly=n_poly,
        prior_sigma=prior_sigma,
        cal_prior=spectroscopy.cal_prior,
        pix_mask=obs.pix_mask,
        wave_range=(obs.cal_lo, obs.cal_hi),
        lines=lines,
        line_col_mask=line_col_mask,
        log_q=log_q,
        q_window=window,
        q_prior=True,
        chol_data=None if chol is None else chol.data,
        chol_offsets=None if chol is None else spec.cov_offsets,
    )[0]


def _refuse_stochastic(model) -> None:
    """Raise :class:`NotImplementedError` for a GP-field (stochastic) SFH spec."""
    if model.spec.stochastic:
        raise NotImplementedError(
            "batched spectroscopic fitting does not support stochastic (GP-field) SFH yet; "
            "use a parametric SFH"
        )


def _refuse_calibration_order(model) -> None:
    """Raise :class:`ConfigError` if the template also fits an explicit calibration polynomial."""
    spectroscopy = getattr(model.observation, "spectroscopy", None)
    if spectroscopy is not None and spectroscopy.calibration_order > 0:
        raise ConfigError(
            "Cannot enable both explicit calibration fitting (calibration_order > 0) "
            "and analytic calibration marginalization (calibration_marginalize=True). "
            "This would double-count the calibration polynomial degrees of freedom.\n\n"
            "Choose one:\n"
            "  • To fit calibration coefficients as free parameters:\n"
            "    Set calibration_marginalize=False (default) and keep "
            "calibration_order > 0.\n"
            "  • To marginalize calibration analytically:\n"
            "    Set calibration_order=0 on your spectroscopy and "
            "enable calibration_marginalize=True."
        )


def _log_q_log_normal(obs: SpectroBatch, log_q) -> jax.Array:
    """Log of the galaxy's log-normal prior on ``ln q``, ``N(ln10 * center, (ln10 * sigma)^2)``."""
    center, width = _LN10 * obs.cal_scale_center, _LN10 * obs.cal_scale_sigma
    z = standardized_residual(log_q, center, width)
    return -0.5 * z**2 - jnp.log(width * math.sqrt(2.0 * math.pi))


def _pixel_factor(spec: SpectroBatchSpec, obs: SpectroBatch) -> BandedMatrix | None:
    """Banded Cholesky factor of one galaxy's pixel covariance, or ``None`` for diagonal noise."""
    if not spec.cov_offsets:
        return None
    return BandedMatrix(offsets=np.asarray(spec.cov_offsets, dtype=int), data=obs.chol_data)


def _spectral_data_args(obs: SpectroBatch) -> dict:
    """Data-args entries the spectral likelihood adapters read: flux, sigma and presence."""
    return {"flux": obs.flux, "sigma": obs.sigma, "presence": obs.pix_mask}


def _whitening(obs: SpectroBatch, chol: BandedMatrix | None) -> dict:
    """Noise keyword of the marginal primitive: the factor when present, else ``sigma``."""
    return {"sigma": obs.sigma} if chol is None else {"chol_lower": chol}


def _spectral_marginal_loglik(
    model_flux,
    obs: SpectroBatch,
    n_poly: int,
    prior_sigma: float,
    segment_args=None,
    chol: BandedMatrix | None = None,
):
    """Marginal log-likelihood of one galaxy's spectrum over a Chebyshev calibration.

    The design is ``model_flux[:, None] * T(x)`` on the real grid's extremes, so padded
    pixels (zero weight through ``obs.pix_mask``) carry no information. ``segment_args``
    is ``(model, spec, log_q, chol)`` for the segment form, else the Chebyshev-only form.
    """
    if segment_args is not None:
        model, spec, log_q, segment_chol = segment_args
        return _segment_marginal(
            model_flux, obs, spec, model, n_poly, prior_sigma, log_q, chol=segment_chol
        )
    design = model_flux[:, None] * calibration_basis(obs.wave, obs.cal_lo, obs.cal_hi, n_poly)
    return marginalize_linear_nuisance(
        data=obs.flux,
        model0=model_flux,
        design=design,
        **_whitening(obs, chol),
        pix_mask=obs.pix_mask,
        prior_precision=jnp.eye(n_poly) / prior_sigma**2,
    ).log_like


def _latent_spec(model):
    """Return the spec whose free parameters are the latents the fit samples.

    With emission lines off this is ``model.spec``. With ``LineTreatment.mode`` set, each
    independent ``eline_amp_<name>`` gets the prior ``Uniform(-b, b)`` with
    ``b = 10 * eline_prior_sigma``, the same prior as ``Fitter._init_eline_arrays``.
    """
    spectroscopy = model.observation.spectroscopy
    line_treatment = model.observation.line_treatment
    extra = {}
    if spectroscopy.cal_scale_prior is not None:
        extra[CAL_LOG_Q] = Gaussian(0.0, 1.0)
    if line_treatment.mode not in ("off", "marginalized"):
        names = eline_amplitude_names(line_treatment.effective_catalog)
        bound = 10.0 * line_treatment.prior_sigma
        extra.update({nm: Uniform(-bound, bound) for nm in names})
    return model.spec.merge_observation_params(**extra) if extra else model.spec


def _free_latent_names(model) -> list[str]:
    """Free parameter names that the MAP fits, with the redshift removed."""
    return [n for n in _latent_spec(model).free_params if n != _REDSHIFT]


def _prepare_template(model) -> Any:
    """Validate the template and build its component chain outside any trace.

    Returns the threaded ``(ssp_data, template_data, ztable_data)`` tuple that
    :func:`~tengri.forward.batched_spectrum.predict_batched_observables` takes.
    """
    _refuse_stochastic(model)
    check_template_model(model)
    return model.threaded_template_inputs()


def _line_unit_prior(
    model,
    line_set,
    out: dict,
    full: dict,
    g_eff,
    obs: SpectroBatch,
    match,
    has_foreground,
    scatter,
):
    """Unit-normal form of the line prior: flat, or centered on the model's own lines.

    With a foreground screen the model-centered mean is screened at each line's observed
    wavelength with the galaxy's own E(B-V), as the projected spectrum is.
    """
    line_treatment = model.observation.line_treatment
    if match is None:
        return unit_line_prior(
            g_eff, line_treatment.prior_sigma, noise=scatter, pix_mask=obs.pix_mask
        )
    transmission = None
    if has_foreground:
        transmission = line_foreground_transmission(
            line_set.independent_wavelengths,
            obs.z,
            obs.ebmv_mw,
            model.spec.foreground_rv,
            model.spec.foreground_law,
        )
    delta_v = independent_delta_v(
        line_set.constraint_matrix, line_kinematics(full, {}, line_set.catalog)[1]
    )
    prior = model_line_prior(
        out["log_line_lums_attenuated"],
        match[0],
        match[1],
        line_set.independent_wavelengths,
        obs.z,
        jnp.asarray(luminosity_distance(obs.z)).reshape(()),
        full.get("eline_aperture_frac", 1.0),
        line_treatment.prior_width_dex,
        transmission=transmission,
        delta_v_kms=delta_v,
    )
    return unit_model_line_prior(g_eff, prior, noise=scatter, pix_mask=obs.pix_mask)


def _marginal_lines_loglik(
    model,
    line_set,
    out: dict,
    params: dict,
    obs: SpectroBatch,
    *,
    match=None,
    calibration_marginalize: bool,
    cal_n_poly: int,
    cal_prior_sigma: float,
    has_foreground: bool,
    spec: SpectroBatchSpec,
    log_q=None,
    chol: BandedMatrix | None = None,
) -> jax.Array:
    """Marginal log-likelihood over the line amplitudes, jointly with the calibration.

    The design is the line matrix of :func:`batched_eline_design`, with the
    calibration columns ``model0 * T(x)`` in front when ``calibration_marginalize``.
    A line with no support on the real grid is removed through ``col_mask``.
    ``match`` is ``None`` for the flat prior, or the static ``(match_index, matched)``
    map of the model-centered prior, which also reads ``out["log_line_lums_attenuated"]``.
    The normalization constant is dropped, as in the per-galaxy line marginal.
    """
    model0 = out["spec_fnu"]
    full = merge_fixed_internal(model.spec, params)
    g_eff = batched_eline_design(model, spec, line_set, obs, full)
    line_cols = jnp.sum(jnp.abs(g_eff), axis=0) > 0
    scatter = obs.sigma if chol is None else chol.data[0]
    line = _line_unit_prior(model, line_set, out, full, g_eff, obs, match, has_foreground, scatter)
    if calibration_marginalize and _segment_route(model, spec):
        marginal = _segment_marginal(
            model0,
            obs,
            spec,
            model,
            cal_n_poly,
            cal_prior_sigma,
            log_q,
            lines=line,
            line_col_mask=line_cols.astype(g_eff.dtype),
            chol=chol,
        )
        return marginal
    if calibration_marginalize:
        basis = calibration_basis(obs.wave, obs.cal_lo, obs.cal_hi, cal_n_poly)
        col_mask = jnp.concatenate([jnp.ones(cal_n_poly, dtype=bool), line_cols])
        result = joint_calibration_line_marginal(
            obs.flux,
            model0,
            basis,
            line,
            cal_prior_sigma,
            whitening=_whitening(obs, chol),
            pix_mask=obs.pix_mask,
            col_mask=col_mask,
        )
    else:
        result = marginalize_linear_nuisance(
            obs.flux,
            model0,
            line.design,
            **_whitening(obs, chol),
            pix_mask=obs.pix_mask,
            prior_mean=line.prior_mean,
            prior_precision=line.prior_precision,
            col_mask=line_cols.astype(line.design.dtype),
            scale=line.scale,
        )
    return result.log_like


def batched_log_likelihood(
    model,
    spec: SpectroBatchSpec,
    *,
    calibration_marginalize: bool = False,
    cal_n_poly: int = 3,
    cal_prior_sigma: float = 1.0,
    threaded: tuple | None = None,
) -> Callable[..., jax.Array]:
    """Return the one-galaxy Gaussian log-likelihood as a pure JAX function.

    Parameters
    ----------
    model : SEDModel
        Template model with a free redshift (see
        :func:`~tengri.forward.batched_spectrum.check_template_model`).
    spec : SpectroBatchSpec
        Static bucket key of the batch the function will receive. Its
        ``conserving`` flag selects the pixel integral.
    calibration_marginalize : bool, optional
        Replace the spectral Gaussian term by the marginal over a Chebyshev
        calibration polynomial of order ``cal_n_poly``, integrated out under a
        Gaussian prior. The template must carry ``calibration_order=0``. Default False.
    cal_n_poly : int, optional
        Number of calibration coefficients, T_1 through T_``cal_n_poly``. Used only
        with ``calibration_marginalize``. Default 3.
    cal_prior_sigma : float, optional
        Standard deviation of the Gaussian prior on each calibration coefficient.
        Used only with ``calibration_marginalize``. Default 1.0.
    threaded : tuple, optional
        The template tables ``(ssp_data, template_data, ztable_data)`` from
        :meth:`~tengri.forward.sed_model.SEDModel.threaded_template_inputs`. None
        (default) reads them from ``model`` here, outside any trace. A driver that
        jits the returned function passes them once and feeds them as an argument.

    Returns
    -------
    callable
        ``loglik(params, obs, tables=threaded) -> scalar``. ``params`` maps each free
        physical parameter name to a scalar [physical units]; ``obs`` is one galaxy
        (:meth:`SpectroBatch.galaxy`) and ``tables`` the template tables. The function returns
        :math:`-\\tfrac12 \\chi^2` over the real spectral pixels, plus the
        photometric term when ``spec.has_phot``. The normalization constant is
        dropped. Call under :func:`jax.vmap` for a batch.

    Raises
    ------
    NotImplementedError
        If the model's SFH is stochastic.
    ValueError
        If the template fails :func:`check_template_model`, or ``spec`` is not a
        :class:`SpectroBatchSpec`.
    ConfigError
        If ``calibration_marginalize`` is set and the template's
        ``calibration_order`` is above zero (the calibration would be counted twice).

    Notes
    -----
    **JIT-compatible**: yes; the returned function is pure JAX. The Gaussian
    term uses ``presence=obs.pix_mask``, so padded and masked pixels contribute
    exactly zero to the value and to every gradient. The template's component
    chain is built here, outside the trace.

    With ``calibration_marginalize=False`` the spectral term drops the normalization
    constant :math:`-\\tfrac12 N \\ln 2\\pi - \\sum_i \\ln\\sigma_i` over the real pixels,
    as :func:`~tengri.inference.likelihoods.gaussian.diag_gaussian_log_prob` does. With
    ``calibration_marginalize=True`` the spectral term is a marginal likelihood and
    keeps that constant, as the per-galaxy ``CalibrationMarginalizedLikelihood`` does,
    so the two settings differ by that constant and by nothing else. The photometric
    term is unchanged in both. The photometry is projected through the template's
    ``WavePrecomp`` LUT when it has one (see :mod:`tengri.forward.batched_spectrum`). With
    ``mode="marginalized"`` the spectral term is
    the marginal over the line amplitudes, and over the calibration polynomial too when
    ``calibration_marginalize=True``, with the normalization constant dropped.
    """
    model = batched_template(model, spec)
    threaded_default = _prepare_template(model) if threaded is None else threaded
    require_model_spec(model, spec)
    spectroscopy = model.observation.spectroscopy
    resolved = resolve_data_term_options(
        model,
        DataTermOptions(
            data_type="spectroscopy",
            calibration_marginalize=calibration_marginalize,
            cal_n_poly=cal_n_poly,
            cal_prior_sigma=cal_prior_sigma,
        ),
    )
    if resolved.eline_fitted and spec.cov_offsets:
        raise NotImplementedError(
            "fitted emission-line amplitudes with a pixel covariance are not evaluated; "
            "use mode='marginalized', or drop the covariance"
        )
    marginal_lines = resolved.options.eline_marginalize
    if spec.has_phot and (marginal_lines or resolved.eline_fitted):
        model.record_decline(
            "line_treatment",
            "line_columns",
            "batched fit: the line amplitudes are columns of the spectrum only, and the "
            "photometric block scores the model's own lines; the Fitter gives the bands the "
            "same amplitudes, so the two likelihoods differ for this galaxy",
        )
    if calibration_marginalize:
        _refuse_calibration_order(model)
        if resolved.eline_fitted:
            raise NotImplementedError(
                "Combined calibration marginalization + fitted (non-marginalized) "
                "emission-line amplitudes is not currently supported. Use "
                "mode='marginalized' for the joint marginal, or disable "
                "calibration_marginalize."
            )
    line_set = batched_line_set(model)
    match = (
        model_line_match(model, line_set.independent_wavelengths)
        if marginal_lines and resolved.options.eline_prior_type == "model"
        else None
    )
    has_q = spectroscopy.cal_scale_prior is not None
    if has_q and not calibration_marginalize:
        raise ConfigError(
            "cal_scale_prior needs calibration_marginalize=True: the fiber-fraction prior "
            "conditions the analytic calibration marginal."
        )
    segment_route = calibration_marginalize and _segment_route(model, spec)

    def loglik(params: dict, obs: SpectroBatch, tables: tuple = threaded_default) -> jax.Array:
        log_q = params[CAL_LOG_Q] if has_q else None
        forward_params = {k: v for k, v in params.items() if k != CAL_LOG_Q}
        out = predict_batched_observables(
            model, forward_params, obs, spec, threaded=tables, line_set=line_set
        )
        chol = _pixel_factor(spec, obs)
        if marginal_lines:
            total = _marginal_lines_loglik(
                model,
                line_set,
                out,
                forward_params,
                obs,
                match=match,
                calibration_marginalize=calibration_marginalize,
                cal_n_poly=cal_n_poly,
                cal_prior_sigma=cal_prior_sigma,
                has_foreground=spec.has_foreground,
                spec=spec,
                log_q=log_q,
                chol=chol,
            )
        elif calibration_marginalize:
            segment_args = (model, spec, log_q, chol) if segment_route else None
            total = _spectral_marginal_loglik(
                out["spec_fnu"], obs, cal_n_poly, cal_prior_sigma, segment_args, chol
            )
        elif chol is not None:
            total = MultivariateGaussianLikelihood(
                obs=obs.flux,
                chol_data=chol.data,
                chol_offsets=tuple(np.asarray(chol.offsets, dtype=int).tolist()),
                channel="spec_fnu",
                obs_key="flux",
                presence_key="presence",
            ).log_prob(out, data_args=_spectral_data_args(obs))
        else:
            total = GaussianLikelihood(
                obs=obs.flux,
                err=obs.sigma,
                channel="spec_fnu",
                obs_key="flux",
                err_key="sigma",
                presence_key="presence",
            ).log_prob(out, data_args=_spectral_data_args(obs))
        if spec.has_phot:
            total = total + diag_gaussian_log_prob(
                out["phot_fnu"], obs.phot_flux, obs.phot_err, presence=obs.phot_presence
            )
        return total

    return loglik


def batched_neg_log_posterior(
    model,
    spec: SpectroBatchSpec,
    *,
    calibration_marginalize: bool = False,
    cal_n_poly: int = 3,
    cal_prior_sigma: float = 1.0,
    threaded: tuple | None = None,
) -> Callable[..., jax.Array]:
    """Return the one-galaxy negative log-posterior in standardized space.

    Parameters
    ----------
    model : SEDModel
        Template model (see :func:`batched_log_likelihood`).
    spec : SpectroBatchSpec
        Static bucket key of the batch the function will receive.
    calibration_marginalize, cal_n_poly, cal_prior_sigma, threaded
        Forwarded to :func:`batched_log_likelihood`.

    Returns
    -------
    callable
        ``nlp(params_unbounded, obs, tables=threaded) -> scalar``. ``params_unbounded``
        maps each free parameter other than redshift to its standardized latent; ``obs``
        is one galaxy and ``tables`` the template tables. The value is
        :math:`-\\log p(d \\mid \\theta(\\xi)) + \\tfrac12 \\sum_i \\xi_i^2`, up to a
        constant.

    Raises
    ------
    NotImplementedError
        If the model's SFH is stochastic.

    Notes
    -----
    **JIT-compatible**: yes; pure JAX under :func:`jax.vmap` and
    :func:`jax.grad`. The physical values come from
    ``_unstandardize_parameters`` (``tengri.inference.loss_functions``), and only
    the free names are passed on, so fixed values never reach the forward pass.
    """
    model = batched_template(model, spec)
    threaded_default = _prepare_template(model) if threaded is None else threaded
    loglik = batched_log_likelihood(
        model,
        spec,
        calibration_marginalize=calibration_marginalize,
        cal_n_poly=cal_n_poly,
        cal_prior_sigma=cal_prior_sigma,
        threaded=threaded_default,
    )
    free_names = _free_latent_names(model)
    fixed_values = dict(model.spec.get_fixed_values())
    young_fraction = young_fraction_prior_for_spec(model.spec)
    latent_spec = _latent_spec(model)
    has_q = model.observation.spectroscopy.cal_scale_prior is not None

    def nlp(
        params_unbounded: dict, obs: SpectroBatch, tables: tuple = threaded_default
    ) -> jax.Array:
        physical = _unstandardize_parameters(
            params_unbounded,
            latent_spec,
            free_names,
            fixed_values,
            stochastic=False,
            data_args=_spectral_data_args(obs),
        )
        phys_free = {n: physical[n] for n in free_names}
        prior = standardized_neg_log_prior(
            params_unbounded,
            free_names,
            stochastic=False,
            young_fraction=young_fraction,
        )
        if has_q:
            log_q = phys_free[CAL_LOG_Q]
            prior = prior - 0.5 * log_q**2 - _log_q_log_normal(obs, log_q)
        return -loglik(phys_free, obs, tables) + prior

    return nlp


def init_unbounded_batch(model, n_galaxies: int, key) -> dict:
    """Draw one set of standardized initial latents per galaxy.

    Parameters
    ----------
    model : SEDModel
        Template model. Its free parameters, other than redshift, are initialized.
    n_galaxies : int
        Batch size ``B``.
    key : jax.Array
        PRNG key. Split into one key per galaxy.

    Returns
    -------
    dict of str to ndarray
        Each free parameter name other than redshift, including the
        ``eline_amp_*`` amplitudes when the template fits lines, maps to an array
        of shape ``(B,)``.

    Raises
    ------
    NotImplementedError
        If the model's SFH is stochastic.

    Notes
    -----
    Mirrors ``_initialize_unbounded`` (``tengri.inference.fitter.Fitter``): a
    Gaussian prior starts at its standardized mean, and any other prior starts
    at ``0.1 * N(0, 1)``. Each galaxy's keys come from splitting the key over the
    full free list, redshift included, so the non-redshift entries match the
    Fitter's draw for the same per-galaxy key.

    **JIT-compatible**: yes under :func:`jax.vmap`; this is a setup helper.
    """
    _refuse_stochastic(model)
    latent_spec = _latent_spec(model)
    names = list(latent_spec.free_params)
    dists = {n: latent_spec.get_distribution(n) for n in names}

    def init_one(galaxy_key):
        keys = jax.random.split(galaxy_key, len(names) + 1)
        out = {}
        for i, name in enumerate(names):
            if name == _REDSHIFT:
                continue
            dist = dists[name]
            if isinstance(dist, Gaussian):
                out[name] = dist.standardize(jnp.array(dist.mu))
            else:
                out[name] = 0.1 * jax.random.normal(keys[i], shape=())
        return out

    return jax.vmap(init_one)(jax.random.split(key, n_galaxies))


def _to_physical(model, params_unbounded_batch: dict) -> dict:
    """Map batched standardized latents to batched physical free parameters."""
    free_names = _free_latent_names(model)
    fixed_values = dict(model.spec.get_fixed_values())
    latent_spec = _latent_spec(model)

    def one(p):
        physical = _unstandardize_parameters(
            p, latent_spec, free_names, fixed_values, stochastic=False, data_args={}
        )
        out = {n: physical[n] for n in free_names}
        return publish_physical(out, model.spec)

    return jax.vmap(one)(params_unbounded_batch)


def _slice_tree(tree, start: int, stop: int):
    """Return ``tree`` with every leaf sliced along its leading batch axis."""
    return jax.tree_util.tree_map(lambda a: a[start:stop], tree)


def _fit_chunk(nlp, batch, init, threaded, *, n_steps, learning_rate):
    """Run Adam on one chunk of galaxies from the given latents."""
    import optax

    optimizer = optax.adam(learning_rate)
    opt_state = jax.vmap(optimizer.init)(init)
    value_and_grad = jax.vmap(jax.value_and_grad(nlp), in_axes=(0, 0, None))

    def step(carry, _):
        params, state = carry
        losses, grads = value_and_grad(params, batch, threaded)
        updates, state = jax.vmap(optimizer.update)(grads, state, params)
        params = jax.vmap(optax.apply_updates)(params, updates)
        return (params, state), losses

    (params_final, _), loss_trace = jax.lax.scan(step, (init, opt_state), None, length=n_steps)
    final_nlp = jax.vmap(nlp, in_axes=(0, 0, None))(params_final, batch, threaded)
    return params_final, final_nlp, loss_trace


def _lbfgs_chunk(nlp, batch, init, threaded, *, n_steps, gtol):
    """Run L-BFGS on one chunk of galaxies, each stopping at its own gradient tolerance.

    The chunk is one ``vmap`` of per-galaxy ``while_loop`` runs. JAX keeps a
    converged galaxy's state fixed while the slowest galaxy of the chunk iterates.
    The loss trace is ``(n_steps, B)`` as for Adam; after a galaxy stops, its
    trace holds the final value.
    """

    def one(obs, init_one, tables):
        return lbfgs_to_gtol(
            lambda params: nlp(params, obs, tables), init_one, n_steps=n_steps, gtol=gtol
        )

    params_final, final_nlp, trace = jax.vmap(one, in_axes=(0, 0, None))(batch, init, threaded)
    return params_final, final_nlp, trace.T


def _run_chunk(nlp, batch, init, threaded, *, optimizer, n_steps, learning_rate, gtol):
    """Dispatch one chunk to the optimizer named by ``optimizer``."""
    if optimizer == "adam":
        return _fit_chunk(nlp, batch, init, threaded, n_steps=n_steps, learning_rate=learning_rate)
    return _lbfgs_chunk(nlp, batch, init, threaded, n_steps=n_steps, gtol=gtol)


#: Compiled chunk programs, one inner dict per model. Keyed weakly on the model: the
#: program holds the model only through a weak reference, so dropping the model frees
#: its entry and no cached program keeps a model alive.
_CHUNK_PROGRAMS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _chunk_runner(model_ref, spec, options: dict):
    """Return the un-jitted chunk program for one bucket: builds the objective, then optimizes.

    ``tables`` is the traced template tables, passed to the objective as an argument,
    so the program holds no table as a constant. The objective's own constants (the
    emission-line set and the model-centered line match) come from JAX ops on
    constant arrays; they are built under ``ensure_compile_time_eval`` so they stay
    concrete, as the eager driver had them, because the line builder reads them with
    numpy (#3247).
    """

    def run(batch, init, tables):
        model = model_ref()
        if model is None:
            raise RuntimeError("the template model was collected while its MAP program was in use")
        with jax.ensure_compile_time_eval():
            nlp = batched_neg_log_posterior(
                model,
                spec,
                calibration_marginalize=options["calibration_marginalize"],
                cal_n_poly=options["cal_n_poly"],
                cal_prior_sigma=options["cal_prior_sigma"],
                threaded=tables,
            )
        return _run_chunk(
            nlp,
            batch,
            init,
            tables,
            optimizer=options["optimizer"],
            n_steps=options["n_steps"],
            learning_rate=options["learning_rate"],
            gtol=options["gtol"],
        )

    return run


def _chunk_program(model, spec, options: dict):
    """Return the jitted chunk program for ``(model, spec, options)``, compiling it once.

    The cache key is the bucket spec and every option that changes the traced program.
    A new batch of the same spec reuses the compiled executable.
    """
    key = (
        spec,
        options["calibration_marginalize"],
        options["cal_n_poly"],
        options["cal_prior_sigma"],
        options["optimizer"],
        options["n_steps"],
        options["learning_rate"],
        options["gtol"],
    )
    programs = _CHUNK_PROGRAMS.setdefault(model, {})
    program = programs.get(key)
    if program is None:
        program = jax.jit(_chunk_runner(weakref.ref(model), spec, options))
        programs[key] = program
    return program


def _fit_bucket(
    model,
    spec,
    batch,
    *,
    n_steps,
    learning_rate,
    key,
    chunk_size,
    calibration_marginalize=False,
    cal_n_poly=3,
    cal_prior_sigma=1.0,
    optimizer="lbfgs",
    gtol=1e-5,
    threaded,
):
    """Run one optimizer on one bucket, returning final latents, final nlp and the loss trace.

    The initial latents are drawn for the whole bucket and then sliced, so the
    result does not depend on ``chunk_size``. Each chunk is a separate ``vmap``
    of at most ``chunk_size`` galaxies, which bounds the peak memory of the
    gradient. The chunk program is jitted and cached per (model, spec, options); the
    batch, the initial latents and ``threaded`` (the template tables) are its
    arguments.
    """
    options = {
        "calibration_marginalize": calibration_marginalize,
        "cal_n_poly": cal_n_poly,
        "cal_prior_sigma": cal_prior_sigma,
        "optimizer": optimizer,
        "n_steps": n_steps,
        "learning_rate": learning_rate,
        "gtol": gtol,
    }
    program = _chunk_program(model, spec, options)
    n_gal = int(batch.z.shape[0])
    init = init_unbounded_batch(model, n_gal, key)
    step = n_gal if chunk_size is None else int(chunk_size)
    parts = []
    for start in range(0, n_gal, step):
        stop = min(start + step, n_gal)
        parts.append(
            program(_slice_tree(batch, start, stop), _slice_tree(init, start, stop), threaded)
        )
    params_final = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs), *[p[0] for p in parts])
    final_nlp = jnp.concatenate([p[1] for p in parts])
    loss_trace = jnp.concatenate([p[2] for p in parts], axis=1)
    return params_final, final_nlp, loss_trace


def fit_spectra_map_vmap(
    model,
    batches: Sequence[tuple[SpectroBatchSpec, SpectroBatch, np.ndarray]],
    *,
    n_steps: int = 500,
    learning_rate: float = 0.05,
    seed: int = 0,
    chunk_size: int | None = GALAXY_CHUNK_SIZE,
    calibration_marginalize: bool = False,
    cal_n_poly: int = 3,
    cal_prior_sigma: float = 1.0,
    optimizer: str = "lbfgs",
    gtol: float = 1e-5,
) -> dict[str, Any]:
    """Batched MAP fit of spectra across galaxies, one vmapped optimizer run per bucket.

    Parameters
    ----------
    model : SEDModel
        Template model with a free redshift (see
        :func:`~tengri.forward.batched_spectrum.check_template_model`).
    batches : sequence of (SpectroBatchSpec, SpectroBatch, ndarray)
        Output of :func:`~tengri.observation.batched.build_spectro_batches` built
        with ``model=model``.
    n_steps : int, optional
        Iteration cap per bucket: L-BFGS iterations, or Adam steps when
        ``optimizer="adam"``. Default 500.
    learning_rate : float, optional
        Adam learning rate in standardized space; unused by L-BFGS. Default 0.05.
    seed : int, optional
        PRNG seed for the initial latents. Default 0.
    chunk_size : int, optional
        Galaxies per compiled ``vmap`` call within a bucket. Default 32. Peak memory
        scales with the chunk: each galaxy holds one ``(n_age, n_wave)`` per-age
        cube, about ``n_age * n_wave * 8`` bytes. ``None`` maps the whole bucket at
        once. The result does not depend on this value beyond round-off.
    calibration_marginalize : bool, optional
        Marginalize a Chebyshev calibration polynomial out of the spectral term, as
        :func:`batched_log_likelihood` does. Default False.
    cal_n_poly : int, optional
        Calibration coefficients when ``calibration_marginalize``. Default 3.
    cal_prior_sigma : float, optional
        Prior standard deviation of each calibration coefficient. Default 1.0.
    optimizer : {"lbfgs", "adam"}, optional
        ``"lbfgs"`` (default) runs ``optax.lbfgs`` with a zoom line search on each
        galaxy until its gradient infinity-norm, in standardized space, is below
        ``gtol``, as the per-galaxy Fitter does. ``"adam"`` runs ``n_steps`` Adam
        steps with ``learning_rate``.
    gtol : float, optional
        Gradient infinity-norm tolerance [standardized units] for ``"lbfgs"``.
        Default 1e-5.

    Returns
    -------
    dict
        ``"params"``: dict of str to ndarray, shape ``(N,)``. The MAP physical
        value of each free parameter other than redshift, for every galaxy in
        the original catalog order (``N`` is the total galaxy count). With
        ``mode="fitted"`` the ``eline_amp_*`` line amplitudes are included.
        ``"nlp"``: ndarray, shape ``(N,)``. The final negative log-posterior of
        each galaxy, in the same order.
        ``"loss_history"``: list of ndarray, one per bucket in ``batches`` order,
        each of shape ``(n_steps, B_bucket)``: the negative log-posterior at
        each iteration before that iteration's update. For L-BFGS a galaxy that has
        converged holds its final value for the remaining rows.

    Raises
    ------
    NotImplementedError
        If the model's SFH is stochastic.
    ValueError
        If the template fails :func:`check_template_model`, ``batches`` is empty,
        or ``chunk_size`` is not a positive integer.
    ConfigError
        If ``calibration_marginalize`` is set and the template's
        ``calibration_order`` is above zero.

    Notes
    -----
    **JIT-compatible**: no; this is a Python driver. Each bucket compiles once for
    its :class:`SpectroBatchSpec` (and once more for a shorter final chunk). The
    compiled program is cached per (model, spec, optimizer options), so a repeated
    call on a batch of the same spec compiles nothing (#3247).
    Results are returned in the catalog order by permuting with the concatenated
    bucket index arrays.
    """
    model = batched_template_for_batches(model, batches)
    threaded = _prepare_template(model)
    if calibration_marginalize:
        _refuse_calibration_order(model)
    if not batches:
        raise ValueError("batches is empty; build it with build_spectro_batches")
    if chunk_size is not None and (not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError(f"chunk_size must be a positive integer or None, got {chunk_size!r}")
    if optimizer not in ("lbfgs", "adam"):
        raise ValueError(f"optimizer must be 'lbfgs' or 'adam', got {optimizer!r}")

    base_key = jax.random.PRNGKey(seed)
    bucket_keys = jax.random.split(base_key, len(batches))
    buckets = []
    for (spec, batch, index), key in zip(batches, bucket_keys):
        params_u, final_nlp, trace = _fit_bucket(
            model,
            spec,
            batch,
            n_steps=n_steps,
            learning_rate=learning_rate,
            key=key,
            chunk_size=chunk_size,
            calibration_marginalize=calibration_marginalize,
            cal_n_poly=cal_n_poly,
            cal_prior_sigma=cal_prior_sigma,
            optimizer=optimizer,
            gtol=gtol,
            threaded=threaded,
        )
        buckets.append(
            {
                "index": np.asarray(index, dtype=int),
                "params": _to_physical(model, params_u),
                "nlp": final_nlp,
                "trace": trace,
            }
        )

    catalog_index = np.concatenate([b["index"] for b in buckets])
    order = np.argsort(catalog_index, kind="stable")
    names = _free_latent_names(model)
    params = {n: jnp.concatenate([b["params"][n] for b in buckets])[order] for n in names}
    nlp = jnp.concatenate([b["nlp"] for b in buckets])[order]
    return {
        "params": params,
        "nlp": nlp,
        "loss_history": [b["trace"] for b in buckets],
    }


def _bucket_catalog_inputs(
    model,
    spec,
    batch,
    *,
    calibration_marginalize=False,
    cal_n_poly=3,
    cal_prior_sigma=1.0,
    threaded=None,
):
    """Flat log-density and per-galaxy substitution for one bucket's catalog sampler.

    Parameters
    ----------
    model : SEDModel
        Template model (see :func:`batched_neg_log_posterior`).
    spec : SpectroBatchSpec
        Static key of the bucket.
    batch : SpectroBatch
        The bucket's galaxies, with a leading batch axis.
    threaded : tuple, optional
        The template tables from :func:`_prepare_template`, computed once by the caller.
        None reads them from ``model``.

    Returns
    -------
    flat : tuple
        ``(log_post_2arg, unravel_fn, init_flat, template_data_args)`` in the form
        :func:`~tengri.inference.backends.mcmc.catalog.build_catalog_mcmc_engine`
        takes as ``flat_logdensity``. ``log_post_2arg(x, data_args)`` is the
        log-posterior of the standardized latents ``x`` for the galaxy in
        ``data_args["obs"]``, with the template tables in ``data_args["threaded"]``.
    substitute : callable
        ``(data, noise, presence, redshift, line_flux_obs, line_flux_err, shared) ->
        {"obs": data, "threaded": shared["threaded"]}``, the per-galaxy ``data_args``
        the engine substitutes. The tables are the shared argument, not a per-galaxy copy.

    Notes
    -----
    Build-time helper, not JIT-compatible. The unravel order is that of
    :func:`jax.flatten_util.ravel_pytree` on one galaxy's latents, which sorts the
    names, so every flat position maps back to the same named latent.
    """
    tables = _prepare_template(model) if threaded is None else threaded
    nlp = batched_neg_log_posterior(
        model,
        spec,
        calibration_marginalize=calibration_marginalize,
        cal_n_poly=cal_n_poly,
        cal_prior_sigma=cal_prior_sigma,
        threaded=tables,
    )
    init_one = {n: v[0] for n, v in init_unbounded_batch(model, 1, jax.random.PRNGKey(0)).items()}
    init_flat, unravel_fn = ravel_pytree(init_one)

    def log_post_2arg(position, data_args):
        return -nlp(unravel_fn(position), data_args["obs"], data_args["threaded"])

    def substitute(data, noise, presence, redshift, line_flux_obs, line_flux_err, shared):
        return {"obs": data, "threaded": shared["threaded"]}

    template_data_args = {"obs": batch.galaxy(0), "threaded": tables}
    return (log_post_2arg, unravel_fn, init_flat, template_data_args), substitute


def _flat_rows(latents: dict) -> jax.Array:
    """Stack a dict of ``(n_gal,)`` latents into ``(n_gal, D)`` flat rows."""
    return jax.vmap(lambda d: ravel_pytree(d)[0])(latents)


def _bucket_starts(model, n_gal: int, key, map_params, index: np.ndarray) -> jax.Array:
    """Flat sampler start, ``(n_gal, D)``, for one bucket.

    With ``map_params`` the MAP values of this bucket's galaxies are standardized
    back to latents. A row that is not finite falls back to a prior draw, so a
    failed MAP never starts a chain at NaN.
    """
    prior_rows = _flat_rows(init_unbounded_batch(model, n_gal, key))
    if map_params is None:
        return prior_rows
    latent_spec = _latent_spec(model)
    mapped = {
        n: latent_spec.get_distribution(n).standardize(
            jnp.asarray(np.asarray(map_params[n])[index])
        )
        for n in _free_latent_names(model)
    }
    map_rows = _flat_rows(mapped)
    keep = jnp.all(jnp.isfinite(map_rows), axis=1, keepdims=True)
    return jnp.where(keep, map_rows, prior_rows)


def _nested_rhat_max(chains: np.ndarray, n_superchains: int) -> float:
    """Largest nested R-hat over the coordinates of one galaxy's chains.

    Parameters
    ----------
    chains : ndarray, shape (n_chains, n_samples, D)
        Draws of one galaxy, chain-major, in the latent space [dimensionless].
    n_superchains : int
        Number of superchains the chains are grouped into.

    Returns
    -------
    float
        Maximum over the D coordinates of the nested R-hat of each coordinate's chains.
    """
    return max(
        float(nested_rhat(jnp.asarray(chains[:, :, d]), n_superchains))
        for d in range(chains.shape[-1])
    )


def _resolve_bucket_batch_size(
    batch_size: int | str | None,
    *,
    n_gal: int,
    n_data_per_gal: int,
    sampler: str,
    n_chains: int,
    n_ensemble: int | str,
) -> int | None:
    """Galaxies per ``lax.map`` step for one bucket; ``"auto"`` is sized by the budget."""
    if batch_size is None or isinstance(batch_size, int):
        return batch_size
    if batch_size != AUTO:
        raise ValueError(f"batch_size must be an int, None or {AUTO!r}, got {batch_size!r}")
    return resolve_chunk_size(
        AUTO,
        n_gal=n_gal,
        n_data_per_gal=n_data_per_gal,
        n_chains=_catalog_live_chains(sampler, n_chains=n_chains, n_ensemble=n_ensemble),
    )


#: Per-galaxy catalog samplers, one per (bucket spec, sampler, every option that changes
#: the traced sampler). The entries hold the model through their closures, so the cache
#: keeps the most recent model only; see :func:`_catalog_one_galaxy`.
_CATALOG_PROGRAMS: dict = {}
_CATALOG_MODEL: dict = {"model": None}


def _catalog_one_galaxy(
    model, spec, flat, substitute, *, calibration, sampler, n_warmup, n_burnin, n_samples, options
):
    """Return one bucket's per-galaxy sampler, built once per (spec, options) (#3252).

    The sampler closes over the flat log-density of the first batch of this spec. The
    galaxy data, the start points, the keys and the template tables are its arguments,
    so a later batch of the same spec reuses the sampler and its compiled map. A new
    model clears the cache, because the cached closures hold the model.
    """

    def build():
        run_one, _ = build_catalog_mcmc_engine(
            None,
            sampler,
            n_warmup=n_warmup,
            n_burnin=n_burnin,
            n_samples=n_samples,
            flat_logdensity=flat,
            substitute=substitute,
            return_metric_info=True,
            **options,
        )

        def one_galaxy(x0, gal_key, obs, shared, run_one=run_one):
            return run_one(x0, gal_key, obs, None, None, None, None, None, shared)

        return one_galaxy

    if _CATALOG_MODEL["model"] is not model:
        _CATALOG_PROGRAMS.clear()
        _CATALOG_MODEL["model"] = model
    run_key = (sampler, n_warmup, n_burnin, n_samples, tuple(sorted(options.items())))
    key = (spec, calibration, run_key)
    try:
        hash(key)
    except TypeError:
        return build()
    if key not in _CATALOG_PROGRAMS:
        _CATALOG_PROGRAMS[key] = build()
    return _CATALOG_PROGRAMS[key]


def fit_spectra_catalog_mcmc(
    model,
    batches: Sequence[tuple[SpectroBatchSpec, SpectroBatch, np.ndarray]],
    *,
    sampler: str = "nuts",
    n_warmup: int = 200,
    n_burnin: int = 0,
    n_samples: int = 200,
    seed: int = 0,
    init: str = "map",
    map_steps: int = 200,
    batch_size: int | str | None = AUTO,
    calibration_marginalize: bool = False,
    cal_n_poly: int = 3,
    cal_prior_sigma: float = 1.0,
    **engine_kwargs,
) -> dict[str, Any]:
    """Sample every galaxy's spectrum posterior with the catalog MCMC engine.

    Parameters
    ----------
    model : SEDModel
        Template model with a free redshift (see
        :func:`~tengri.forward.batched_spectrum.check_template_model`).
    batches : sequence of (SpectroBatchSpec, SpectroBatch, ndarray)
        Output of :func:`~tengri.observation.batched.build_spectro_batches` built
        with ``model=model``.
    sampler : {"nuts", "hmc", "chees", "ghmc"}, optional
        Sampler handed to
        :func:`~tengri.inference.backends.mcmc.catalog.build_catalog_mcmc_engine`.
        Default ``"nuts"``.
    n_warmup : int, optional
        Adaptation steps, run per galaxy. Default 200.
    n_burnin : int, optional
        Post-warmup draws discarded per galaxy. Default 0.
    n_samples : int, optional
        Draws kept per galaxy. Default 200.
    seed : int, optional
        PRNG seed for the MAP, the prior starts and the sampler. Default 0.
    init : {"map", "prior"}, optional
        ``"map"`` warm-starts every galaxy from :func:`fit_spectra_map_vmap`;
        ``"prior"`` draws starts from :func:`init_unbounded_batch`. Default
        ``"map"``.
    map_steps : int, optional
        Iterations of the MAP warm start (L-BFGS, as in :func:`fit_spectra_map_vmap`).
        Ignored when ``init="prior"``. Default 200.
    batch_size : int, None or ``"auto"``, optional
        Galaxies run together per ``jax.lax.map`` step, under one ``vmap``
        (passed as ``batch_size`` to ``lax.map``). The default ``"auto"`` follows
        :class:`~tengri.inference.catalog_fitter.CatalogFitter`'s rule (#1189): one
        galaxy per dispatch is the anti-pattern, so each bucket is sized as below.
        ``None`` is the explicit way back to one galaxy per step (a ``lax.map``
        scan), and an integer is used as given. ``"auto"`` sizes each bucket to
        ``K = floor(B / ((32 MiB + n_data * 4 KiB) * n_chains))``, clipped to
        ``[1, n_gal]``, where ``B`` is the budget in bytes, ``n_data`` the bucket's
        largest spectrum, and ``n_chains`` the live chains per galaxy (the ChEES
        ensemble for ``sampler="chees"``). ``B`` is ``TENGRI_FORWARD_MEMORY_BUDGET_GB``
        (default 2 GB). The budget is pinned, not read from the device, so the same
        K results on every machine and a run's numerics do not depend on what else
        is resident (see ``tengri.inference._batching``). On a CPU a small value
        or ``None`` is right: a wide ``vmap`` of NUTS trees waits for its deepest
        tree and costs memory. On a GPU a large value is what buys parallel
        throughput. The draws do not depend on this value, up to floating-point
        reduction order.
    calibration_marginalize : bool, optional
        Marginalize a Chebyshev calibration polynomial out of the spectral term, as
        :func:`batched_log_likelihood` does. Also applies to the MAP warm start.
        Default False.
    cal_n_poly : int, optional
        Calibration coefficients when ``calibration_marginalize``. Default 3.
    cal_prior_sigma : float, optional
        Prior standard deviation of each calibration coefficient. Default 1.0.
    **engine_kwargs
        Further keyword arguments of ``build_catalog_mcmc_engine``, such as
        ``target_accept_rate`` or ``use_dense``. With ``sampler="ghmc"`` the defaults are
        ``n_superchains=8`` and the smallest ``n_chains`` of at least 32 that is a multiple
        of ``n_superchains`` and of ``n_folds`` and gives each MEADS fold at least ``2 D``
        chains (:func:`~tengri.inference.backends.mcmc.catalog.ghmc_default_chains`, D = the
        galaxy's sampled coordinates); an explicit ``n_chains`` below that raises
        :class:`~tengri.config.exceptions.ConfigError`. ``rewhiten_at`` (default 0.5) sets
        when MEADS re-estimates its coordinates from the ensemble.

    Returns
    -------
    dict
        ``"draws"``: dict of str to ndarray, shape ``(N, n_draws)``. The physical
        posterior draws of each free parameter other than redshift, in the
        original catalog order (``N`` is the total galaxy count). With
        ``mode="fitted"`` the ``eline_amp_*`` line amplitudes are included.
        ``"divergences"``: ndarray of int, shape ``(N,)``. Divergent transitions
        per galaxy, in the same order.
        ``"n_warmup_used"``: ndarray of int, shape ``(N,)``. Adaptation steps each galaxy
        ran. The warmup is fixed-length, so this is ``n_warmup`` for every galaxy.
        ``"nested_rhat"``: ndarray of float, shape ``(N,)``, or None. For
        ``sampler="ghmc"``, the per-coordinate maximum nested R-hat over the
        ``n_superchains`` superchains of each galaxy's latent draws. None for the other
        samplers.
        ``"tree_depth_diagnostics"``: list of dict, length ``N``, in catalog order.
        For NUTS-family samplers each dict holds ``frac_max_depth``,
        ``tree_depth_mean`` and ``tree_depth_max`` of that galaxy's sampling
        transitions, plus ``convergence_problems`` (a one-item list) when the trees
        stop at ``max_num_doublings``; empty dicts for samplers with no tree depth.

    Raises
    ------
    NotImplementedError
        If the model's SFH is stochastic.
    ValueError
        If the template fails :func:`check_template_model`, ``batches`` is empty,
        the model has no free parameter other than redshift, or ``init`` is not
        ``"map"`` or ``"prior"``.

    Notes
    -----
    Build-time Python driver, not JIT-compatible; the per-galaxy sampler is.
    Each bucket compiles once for its :class:`SpectroBatchSpec`. Every galaxy
    adapts its own step size and mass matrix, so a galaxy's draws do not depend on
    the galaxies it was batched with. The sampled space is the standardized latent
    space of :func:`batched_neg_log_posterior`, whose prior is iid N(0, 1), and the
    draws are unstandardized to physical values only on return.
    """
    model = batched_template_for_batches(model, batches)
    threaded = _prepare_template(model)
    if init not in ("map", "prior"):
        raise ValueError(f"init must be 'map' or 'prior', got {init!r}")
    if not batches:
        raise ValueError("batches is empty; build it with build_spectro_batches")
    if not _free_latent_names(model):
        raise ValueError("the model has no free parameter other than redshift to sample")

    map_params = None
    if init == "map":
        map_params = fit_spectra_map_vmap(
            model,
            batches,
            n_steps=map_steps,
            seed=seed,
            calibration_marginalize=calibration_marginalize,
            cal_n_poly=cal_n_poly,
            cal_prior_sigma=cal_prior_sigma,
        )["params"]

    options = dict(engine_kwargs)
    n_superchains = int(options.get("n_superchains", GHMC_DEFAULT_SUPERCHAINS))

    bucket_keys = jax.random.split(jax.random.PRNGKey(seed), len(batches))
    per_bucket = []
    for (spec, batch, index), bucket_key in zip(batches, bucket_keys):
        index = np.asarray(index, dtype=int)
        n_gal = int(batch.z.shape[0])
        flat, substitute = _bucket_catalog_inputs(
            model,
            spec,
            batch,
            calibration_marginalize=calibration_marginalize,
            cal_n_poly=cal_n_poly,
            cal_prior_sigma=cal_prior_sigma,
            threaded=threaded,
        )
        unravel_fn = flat[1]
        if sampler == "ghmc" and "n_chains" not in engine_kwargs:
            options["n_chains"] = ghmc_default_chains(
                int(flat[2].shape[0]),
                n_superchains,
                int(options.get("n_folds", GHMC_DEFAULT_FOLDS)),
            )
        n_chains = int(options.get("n_chains", 1))
        start_key, sample_key = jax.random.split(bucket_key)
        starts = _bucket_starts(model, n_gal, start_key, map_params, index)
        bucket_batch = _resolve_bucket_batch_size(
            batch_size,
            n_gal=n_gal,
            n_data_per_gal=int(spec.n_max),
            sampler=sampler,
            n_chains=n_chains,
            n_ensemble=options.get("n_ensemble", CATALOG_CHEES_ENSEMBLE),
        )
        one_galaxy = _catalog_one_galaxy(
            model,
            spec,
            flat,
            substitute,
            calibration=(calibration_marginalize, cal_n_poly, cal_prior_sigma),
            sampler=sampler,
            n_warmup=n_warmup,
            n_burnin=n_burnin,
            n_samples=n_samples,
            options=options,
        )

        positions, divergent, all_fallback, *rest = map_with_shared(
            one_galaxy,
            (starts, jax.random.split(sample_key, n_gal), batch),
            flat[3],
            batch_size=bucket_batch,
        )
        n_draws = positions.shape[1]
        latent_draws = np.asarray(positions)
        all_fallback = np.asarray(all_fallback[:n_gal])
        if all_fallback.any():
            from tengri.inference.sampling.driver import warn_dense_fallback

            warn_dense_fallback(
                "",
                f"{int(all_fallback.sum())} of {n_gal} galaxies had a pilot that could not "
                "define a covariance; their draws are the diagonal pass's own, so raise "
                "n_samples or n_chains",
                n_dim=flat[2].shape[0],
                stacklevel=3,
                n_fallback=int(all_fallback.sum()),
                n_galaxies=int(n_gal),
            )
        rhat = None
        if sampler == "ghmc":
            per_chain = latent_draws.reshape(n_gal, n_chains, n_draws // n_chains, -1)
            rhat = [_nested_rhat_max(per_chain[g], n_superchains) for g in range(n_gal)]
        latents = jax.vmap(unravel_fn)(positions.reshape(-1, positions.shape[-1]))
        physical = _to_physical(model, latents)
        depth_diagnostics = [{} for _ in range(n_gal)]
        if rest:
            max_num_doublings = int(
                engine_kwargs.get("max_num_doublings", DEFAULT_MAX_NUM_DOUBLINGS)
            )
            for i in range(n_gal):
                stats = _tree_depth_stats(np.asarray(rest[0][i]), max_num_doublings)
                depth_diagnostics[i] = stats
                if problem := tree_depth_problem(stats["frac_max_depth"]):
                    depth_diagnostics[i]["convergence_problems"] = [problem]
        per_bucket.append(
            {
                "index": index,
                "tree_depth_diagnostics": depth_diagnostics,
                "draws": {n: np.asarray(v).reshape(n_gal, n_draws) for n, v in physical.items()},
                "divergences": np.asarray(divergent).sum(axis=1),
                "nested_rhat": rhat,
            }
        )

    catalog_index = np.concatenate([b["index"] for b in per_bucket])
    order = np.argsort(catalog_index, kind="stable")
    names = _free_latent_names(model)
    draws = {n: np.concatenate([b["draws"][n] for b in per_bucket], axis=0)[order] for n in names}
    divergences = np.concatenate([b["divergences"] for b in per_bucket])[order]
    n_warmup_used = np.full(catalog_index.shape[0], int(n_warmup), dtype=int)
    rhat_out = None
    if sampler == "ghmc":
        flat_rhat = [r for b in per_bucket for r in b["nested_rhat"]]
        rhat_out = np.asarray(flat_rhat, dtype=float)[order]
    flat_depth = [d for b in per_bucket for d in b["tree_depth_diagnostics"]]
    return {
        "draws": draws,
        "divergences": divergences,
        "n_warmup_used": n_warmup_used,
        "nested_rhat": rhat_out,
        "tree_depth_diagnostics": [flat_depth[i] for i in order],
    }
