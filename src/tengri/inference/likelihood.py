# SPDX-License-Identifier: BSD-3-Clause
"""Likelihood protocol adapters for SED fitting.

Builds a :class:`~tengri.protocols.likelihood.Likelihood` adapter from an
:class:`~tengri.inference.context.InferenceContext`.

The accepts-context signature (added in the Step-D-prime architectural
deepening, 2026-05-18) closes the leak Step D left behind: the prior
implementation accepted a raw ``Fitter`` and reached into 15+ private
attributes (``fitter._calibration_marginalize``, ``fitter._eline_*``,
``fitter._data_args`` …). With ADR-0009 in place, ``InferenceContext`` is
the right seam: data, noise, and likelihood-shape config all live on
context properties. A backend (or future hierarchical likelihood model)
that wants to build a likelihood without a full Fitter only needs an
``InferenceContext`` and the data arrays it already exposes.

Spectroscopic Calibration Modes
================================

Tengri supports two mutually-exclusive strategies for handling wavelength-
dependent spectroscopic flux calibration (a multiplicative Chebyshev polynomial):

1. **Explicit**: ``calibration_order=N`` (N > 0), ``calibration_marginalize=False``
   (default). Fit calibration coefficients ``cal_c1, ..., cal_cN`` as explicit
   free parameters in the sampler/optimizer. Each coefficient has a weak Gaussian
   prior. Use for: fitting and understanding calibration drift.

2. **Analytic**: ``calibration_order=0``, ``calibration_marginalize=True``. Integrate
   calibration coefficients out of the likelihood at each iteration, treating them as
   nuisance parameters. Reduces dimension and computational cost. Use for: focusing
   inference on astrophysics when calibration drift is a nuisance.

Never enable both simultaneously; raises
:class:`~tengri.config.exceptions.ConfigError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tengri.inference.context import InferenceContext

__all__ = ["build_base_likelihood", "build_likelihood_extras"]


def build_base_likelihood(context: InferenceContext):
    """Choose the BASE adapter for the main data channel(s).

    Routes through the likelihood protocol cohort:

    - simple diagonal Gaussian → ``PhotometryLikelihood`` /
      ``SpectroscopyLikelihood``
    - joint phot+spec → ``CompositeLikelihood``
    - Student-t (variable noise) → ``NoiseModel(student_t_dof=nu)``
    - censored data → ``CensoredLikelihood``
    - spec covariance → ``MultivariateGaussianLikelihood``
    - calibration marginalization → ``CalibrationMarginalizedLikelihood``
    - flat-prior e-line marginalization → ``ELineMarginalizedLikelihood``
      (with a per-call design-matrix builder closure)

    Parameters
    ----------
    context : InferenceContext
        Seam exposing data, noise, parameter spec, and likelihood-shape
        configuration. See :class:`InferenceContext` for the contract.

    Returns
    -------
    Likelihood or None
        A Likelihood adapter object, or None if the configuration cannot be
        expressed via the protocol (currently: Cloudy-prior e-line
        marginalization or e-line fitted amplitudes).
    """
    from tengri.config.exceptions import ConfigError
    from tengri.inference.channels import line_channel
    from tengri.inference.composite_likelihood import CompositeLikelihood
    from tengri.inference.likelihoods import (
        CalibrationELineMarginalizedLikelihood,
        CalibrationMarginalizedLikelihood,
        CensoredLikelihood,
        CloudyELineMarginalizedLikelihood,
        ELineFittedLikelihood,
        ELineMarginalizedLikelihood,
        ModelELineMarginalizedLikelihood,
        MultivariateGaussianLikelihood,
    )
    from tengri.inference.likelihoods.protocol import StudentTLikelihood
    from tengri.inference.photometry_likelihood import PhotometryLikelihood
    from tengri.inference.spectroscopy_likelihood import SpectroscopyLikelihood
    from tengri.observation.noise import (
        get_noise_dof,
        has_noise_model,
        uses_student_t,
    )

    floor = _floor_kwargs(FloorQuery.from_context(context))

    # ── Censored mask (photometry): wraps full data with CensoredLikelihood
    if context.data_mask is not None and context.data_type == "photometry":
        dof = get_noise_dof(context.spec) if uses_student_t(context.spec) else None
        return CensoredLikelihood(
            obs=context.data,
            err=context.noise,
            mask=context.data_mask,
            dof=dof,
            f_cal_param="noise_frac_cal" if has_noise_model(context.spec) else None,
            channel="phot_fnu",
            obs_key="data",
            err_key="noise",
            mask_key="data_mask",
            **floor,
        )
    # Censored mask on spec / joint isn't covered by a single-channel
    # adapter (the mask spans the concatenated data array). Defer to
    # the legacy χ² fall-through, which applies `censored_neg_log_likelihood`
    # uniformly across the concatenated prediction. Without this
    # bail-out, downstream branches would build a plain
    # SpectroscopyLikelihood / Composite that silently ignores the
    # mask, a real bug, fix is the bail-out itself.
    if context.data_mask is not None:
        return None

    # ── Variable-noise / Student-t (no censoring) ──────────────
    # When the parameter spec declares noise_frac_cal / noise_dof,
    # apply the variable-noise (Student-t) adapter per channel.
    # `f_cal_param="noise_frac_cal"` reads the fractional calibration
    # uncertainty from the params dict at log_prob time. The same
    # f_cal applies to both phot and spec channels for joint data,
    # matches the legacy `variable_noise_hamiltonian` semantics.
    floor_param = None
    marginal_dof = None
    if has_noise_model(context.spec) or uses_student_t(context.spec) or "f_cal_array" in floor:
        dof = get_noise_dof(context.spec) if uses_student_t(context.spec) else None
        if context.has_spectroscopy:
            _validate_variable_noise(context, dof)
        # A floor with a marginalized calibration or line block is scored by the marginal
        # adapters, which whiten with the floored noise and, with a Student-t dof, score the
        # Laplace approximation of the marginal.
        marginalizing = context.eline_marginalize or (
            context.has_spectroscopy and context.calibration_marginalize
        )
        if marginalizing:
            floor_param = "noise_frac_cal"
            marginal_dof = dof
        else:
            if context.eline_fitted:
                return _student_t_fitted_lines(context, dof)
            if context.has_spectroscopy:
                correlated = _student_t_covariance(context, dof)
                if correlated is not None:
                    return correlated
            if context.data_type == "photometry":
                return StudentTLikelihood(
                    obs=context.data,
                    err=context.noise,
                    dof=dof,
                    f_cal_param="noise_frac_cal",
                    channel="phot_fnu",
                    obs_key="data",
                    err_key="noise",
                    **floor,
                )
            if context.data_type == "spectroscopy":
                return StudentTLikelihood(
                    obs=context.data,
                    err=context.noise,
                    dof=dof,
                    f_cal_param="noise_frac_cal",
                    channel="spec_fnu",
                    obs_key="data",
                    err_key="noise",
                )
            if context.data_type == "joint":
                n_phot = _n_phot_split(context)
                n_total = len(context.data)
                return CompositeLikelihood(
                    StudentTLikelihood(
                        obs=context.data[:n_phot],
                        err=context.noise[:n_phot],
                        dof=dof,
                        f_cal_param="noise_frac_cal",
                        channel="phot_fnu",
                        obs_key="data",
                        err_key="noise",
                        data_slice=(0, n_phot),
                        **floor,
                    ),
                    StudentTLikelihood(
                        obs=context.data[n_phot:],
                        err=context.noise[n_phot:],
                        dof=dof,
                        f_cal_param="noise_frac_cal",
                        channel="spec_fnu",
                        obs_key="data",
                        err_key="noise",
                        data_slice=(n_phot, n_total),
                    ),
                )

    # ── Spec covariance (correlated noise on spectroscopy) ──────
    # A banded covariance enters as its Cholesky factor, read through data_args; the
    # marginalized classes whiten with it, the plain case uses the correlated Gaussian.
    chol_kw = {}
    if "spec_chol_data" in context.data_args:
        chol_kw = {
            "chol_data": context.data_args["spec_chol_data"],
            "chol_offsets": context.model.observation.spectroscopy.chol_offsets,
            "chol_key": "spec_chol_data",
        }
    elif "spec_cov_chol_data" in context.data_args:
        dense_factor = context.data_args["spec_cov_chol_data"]
        chol_kw = {
            "chol_data": dense_factor,
            "chol_offsets": tuple(-k for k in range(dense_factor.shape[1])),
            "chol_key": "spec_cov_chol_data",
        }
    marginalizes = context.calibration_marginalize or context.eline_marginalize
    has_lines = marginalizes or context.eline_fitted
    plain_covariance = "spec_cov_inv" in context.data_args or "spec_chol_data" in context.data_args
    if plain_covariance and not has_lines:
        cov_inv = context.data_args.get("spec_cov_inv")
        # The correlated Gaussian reads a banded factor or the dense inverse, never the
        # dense factor the marginalized terms whiten with.
        mvn_kw = chol_kw if "spec_chol_data" in context.data_args else {}
        if context.data_type == "spectroscopy":
            return MultivariateGaussianLikelihood(
                obs=context.data, cov_inv=cov_inv, channel="spec_fnu", obs_key="data", **mvn_kw
            )
        if context.data_type == "joint":
            n_phot = _n_phot_split(context)
            return CompositeLikelihood(
                PhotometryLikelihood(
                    fnu_obs=context.data[:n_phot],
                    fnu_err=context.noise[:n_phot],
                    data_slice=(0, n_phot),
                ),
                MultivariateGaussianLikelihood(
                    obs=context.data[n_phot:],
                    cov_inv=cov_inv,
                    channel="spec_fnu",
                    obs_key="data",
                    data_slice=(n_phot, len(context.data)),
                    **mvn_kw,
                ),
            )

    # ── Combined calibration polynomial + eline marginalization ──
    # Most common galaxy spectroscopy configuration (Prospector-style).
    # Sequential composition: solve for MAP line amplitudes (discarding the
    # emission-line marginal's log-determinant term), augment the model
    # with the point estimate, then run cal-marg on the line-augmented
    # model. This is an approximation: the line block is NOT fully
    # marginalized. Supports both flat and Cloudy eline priors via the
    # same adapter (CalibrationELineMarginalizedLikelihood).
    # eline_fitted + cal_marg is not yet expressible (would need a
    # mixed marginalized/fitted variant); legacy switch covers it.
    if context.calibration_marginalize and context.eline_fitted:
        raise NotImplementedError(
            "Combined calibration marginalization + fitted (non-marginalized) "
            "emission-line amplitudes is not currently supported. "
            'Use LineTreatment(mode="marginalized") (with optional prior_type) for '
            "the standard Prospector-style configuration, or disable "
            "calibration_marginalize."
        )

    # ── Mutual exclusivity: explicit calibration coefficients vs. analytic marginalization ──
    # Two modes for spectroscopic calibration (see docstring below for guidance):
    # 1. Explicit: calibration_order > 0 → fit cal_c1, cal_c2, ... as free parameters
    # 2. Analytic:  calibration_marginalize=True → integrate coefficients out analytically
    # Enabling both double-counts calibration; the sampler and likelihood would
    # both explore the same degrees of freedom.
    if context.calibration_marginalize:
        spectroscopy = getattr(context.model.observation, "spectroscopy", None)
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

    if context.has_spectroscopy and context.calibration_marginalize and context.eline_marginalize:
        if context.eline_prior_type == "cloudy":
            _require_cloudy_prior_params(context)
        wavelength = getattr(context.model, "wave_obs", None)
        if wavelength is None:
            raise ValueError(
                "Calibration marginalization requires a configured spectroscopy "
                "wavelength grid (model.wave_obs)."
            )
        builder = _make_eline_design_builder(context)
        if builder is None:
            raise ValueError(
                "Emission-line marginalization requires _eline_wavelengths and "
                "_eline_constraint_matrix to be set on the fitter."
            )
        if context.data_type == "spectroscopy":
            spec_obs, spec_err = context.data, context.noise
        else:  # joint
            n_phot = _n_phot_split(context)
            spec_obs = context.data[n_phot:]
            spec_err = context.noise[n_phot:]
        _spec_slice = (
            None
            if context.data_type == "spectroscopy"
            else (_n_phot_split(context), len(context.data))
        )
        cal_eline_lk = CalibrationELineMarginalizedLikelihood(
            f_cal_param=floor_param,
            dof=marginal_dof,
            fnu_obs=spec_obs,
            fnu_err=spec_err,
            fnu_obs_key="data",
            fnu_err_key="noise",
            data_slice=_spec_slice,
            wavelength=wavelength,
            design_matrix_builder=builder,
            n_poly=context.cal_n_poly,
            prior_sigma=context.cal_prior_sigma,
            **_calibration_segment_kwargs(context, wavelength),
            eline_prior_type=context.eline_prior_type or "flat",
            eline_prior_sigma=context.eline_prior_sigma or 1e10,
            eline_line_wavelengths=context.eline_independent_wavelengths,
            eline_prior_width_dex=context.eline_prior_width_dex,
            **_model_prior_kwargs(context),
            channel="spec_fnu",
            **chol_kw,
        )
        if context.data_type == "spectroscopy":
            return cal_eline_lk
        return CompositeLikelihood(
            _phot_block(context, n_phot, floor_param, marginal_dof),
            cal_eline_lk,
        )

    # ── Calibration polynomial only (no elines) ─────────────────
    if context.calibration_marginalize and context.has_spectroscopy:
        wavelength = getattr(context.model, "wave_obs", None)
        if wavelength is None:
            raise ValueError(
                "Calibration marginalization requires a configured spectroscopy "
                "wavelength grid (model.wave_obs)."
            )
        cal_lk = CalibrationMarginalizedLikelihood(
            f_cal_param=floor_param,
            dof=marginal_dof,
            fnu_obs=context.data
            if context.data_type == "spectroscopy"
            else context.data[_n_phot_split(context) :],
            fnu_err=context.noise
            if context.data_type == "spectroscopy"
            else context.noise[_n_phot_split(context) :],
            fnu_obs_key="data",
            fnu_err_key="noise",
            data_slice=(
                None
                if context.data_type == "spectroscopy"
                else (_n_phot_split(context), len(context.data))
            ),
            wavelength=wavelength,
            n_poly=context.cal_n_poly,
            prior_sigma=context.cal_prior_sigma,
            **_calibration_segment_kwargs(context, wavelength),
            channel="spec_fnu",
            **chol_kw,
        )
        if context.data_type == "spectroscopy":
            return cal_lk
        n_phot = _n_phot_split(context)
        return CompositeLikelihood(
            _phot_block(context, n_phot, floor_param, marginal_dof),
            cal_lk,
        )

    # ── E-line: marginalized (flat / cloudy prior) OR fitted ────
    if context.eline_marginalize or context.eline_fitted:
        n_phot = _n_phot_split(context) if context.data_type == "joint" else 0
        spec_obs = context.data[n_phot:]
        spec_err = context.noise[n_phot:]
        channel = line_channel(context.data_type)
        line_slice = (n_phot, len(context.data)) if context.data_type == "joint" else None
        builder = _make_eline_design_builder(context)
        if builder is None:
            raise ValueError(
                "Emission-line path requires _eline_wavelengths and "
                "_eline_constraint_matrix to be set on the fitter."
            )
        # Pick the right adapter for the eline mode.
        if context.eline_fitted:
            eline_lk = ELineFittedLikelihood(
                fnu_obs=spec_obs,
                fnu_err=spec_err,
                fnu_obs_key="data",
                fnu_err_key="noise",
                data_slice=line_slice,
                design_matrix_builder=builder,
                amplitude_names=tuple(context.eline_amplitude_names),
                channel=channel,
                cov_inv=context.data_args.get("spec_cov_inv"),
                **(chol_kw if "spec_chol_data" in context.data_args else {}),
            )
        elif context.eline_prior_type == "cloudy":
            _require_cloudy_prior_params(context)
            eline_lk = CloudyELineMarginalizedLikelihood(
                f_cal_param=floor_param,
                dof=marginal_dof,
                fnu_obs=spec_obs,
                fnu_err=spec_err,
                fnu_obs_key="data",
                fnu_err_key="noise",
                data_slice=line_slice,
                design_matrix_builder=builder,
                line_wavelengths=context.eline_independent_wavelengths,
                prior_width_dex=context.eline_prior_width_dex,
                channel=channel,
                **chol_kw,
            )
        elif context.eline_prior_type == "model":
            match_index, matched = _model_line_match(context)
            eline_lk = ModelELineMarginalizedLikelihood(
                f_cal_param=floor_param,
                dof=marginal_dof,
                fnu_obs=spec_obs,
                fnu_err=spec_err,
                fnu_obs_key="data",
                fnu_err_key="noise",
                data_slice=line_slice,
                design_matrix_builder=builder,
                prior_inputs_builder=_model_prior_inputs(context),
                match_index=match_index,
                matched=matched,
                line_wavelengths=context.eline_independent_wavelengths,
                prior_width_dex=context.eline_prior_width_dex,
                channel=channel,
                **chol_kw,
            )
        else:
            eline_lk = ELineMarginalizedLikelihood(
                f_cal_param=floor_param,
                dof=marginal_dof,
                fnu_obs=spec_obs,
                fnu_err=spec_err,
                fnu_obs_key="data",
                fnu_err_key="noise",
                data_slice=line_slice,
                design_matrix_builder=builder,
                prior_variance=(context.eline_prior_sigma or 1e10) ** 2,
                channel=channel,
                **chol_kw,
            )
        if context.data_type != "joint":
            return eline_lk
        return CompositeLikelihood(
            _phot_block(context, _n_phot_split(context), floor_param, marginal_dof),
            eline_lk,
        )

    # ── Plain diagonal Gaussian cases ───────────────────────────
    if context.data_type == "photometry":
        # presence_key="presence" makes the adapter honor the per-band presence
        # mask (heterogeneous catalogs, #1317) when it is threaded into data_args;
        # it is a no-op (bit-identical) when no presence mask is present, since the
        # adapter only applies it if the key is actually in data_args.
        return PhotometryLikelihood(
            fnu_obs=context.data, fnu_err=context.noise, presence_key="presence"
        )
    if context.data_type == "spectroscopy":
        return SpectroscopyLikelihood(fnu_obs=context.data, fnu_err=context.noise)
    if context.data_type == "joint":
        n_phot = _n_phot_split(context)
        n_total = len(context.data)
        return CompositeLikelihood(
            PhotometryLikelihood(
                fnu_obs=context.data[:n_phot],
                fnu_err=context.noise[:n_phot],
                data_slice=(0, n_phot),
            ),
            SpectroscopyLikelihood(
                fnu_obs=context.data[n_phot:],
                fnu_err=context.noise[n_phot:],
                data_slice=(n_phot, n_total),
            ),
        )
    return None


def build_likelihood_extras(context: InferenceContext):
    """Constraint-style likelihoods composed on top of the base.

    Reads the optional ``line_flux_*`` and ``index_*`` data_args
    and emits :class:`GaussianLikelihood` instances pinned to the
    ``"line_fluxes"`` / ``"indices"`` prediction-dict keys (which
    the user-likelihood short-circuit in
    :func:`tengri.inference.loss_functions.build_loss_fn`
    populates by calling ``model.predict_line_fluxes`` /
    ``model.predict_spectral_indices``).

    Parameters
    ----------
    context : InferenceContext
        Seam exposing ``data_args`` (the loss-function closure dict).

    Returns
    -------
    list of Likelihood
        Likelihood adapters for constraint terms (line fluxes, spectral indices).
    """
    import jax.numpy as jnp

    from tengri.inference.likelihoods import CensoredLikelihood, GaussianLikelihood

    data_args = context.data_args
    extras = []
    if "line_flux_waves" in data_args:
        # Lines flagged as upper/lower limits enter as censored data
        # points (ln Φ terms), not Gaussian detections at the limit value.
        # A nebular model error (line_flux_model_sigma_frac) also needs the
        # censored adapter: it carries the ln sigma_eff term that the plain
        # Gaussian (-0.5 chi2 only) lacks, and that term keeps the fit from
        # inflating F_model to inflate its own error.
        has_model_sigma = "line_flux_model_sigma_frac" in data_args
        if "line_flux_limit_mask" in data_args or has_model_sigma:
            if "line_flux_limit_mask" in data_args:
                limit_mask = data_args["line_flux_limit_mask"]
                limit_mask_key = "line_flux_limit_mask"
            else:
                # No limits: every line is a detection. The zeros are fixed by the
                # line count, which the likelihood already keys by shape, so they
                # are baked as a constant and need no data_args entry of their own.
                limit_mask = jnp.zeros(data_args["line_flux_obs"].shape[0], dtype=jnp.int32)
                limit_mask_key = None
            extras.append(
                CensoredLikelihood(
                    obs=data_args["line_flux_obs"],
                    err=data_args["line_flux_err"],
                    mask=limit_mask,
                    channel="line_fluxes",
                    name="line_flux_constraint",
                    obs_key="line_flux_obs",
                    err_key="line_flux_err",
                    mask_key=limit_mask_key,
                    model_sigma_frac_key="line_flux_model_sigma_frac" if has_model_sigma else None,
                )
            )
        else:
            extras.append(
                GaussianLikelihood(
                    obs=data_args["line_flux_obs"],
                    err=data_args["line_flux_err"],
                    channel="line_fluxes",
                    name="line_flux_constraint",
                    obs_key="line_flux_obs",
                    err_key="line_flux_err",
                )
            )
    if "line_ratio_obs" in data_args:
        extras.append(
            GaussianLikelihood(
                obs=data_args["line_ratio_obs"],
                err=data_args["line_ratio_err"],
                channel="line_ratios",
                name="line_ratio_constraint",
                obs_key="line_ratio_obs",
                err_key="line_ratio_err",
            )
        )
    if "index_obs" in data_args:
        extras.append(
            GaussianLikelihood(
                obs=data_args["index_obs"],
                err=data_args["index_err"],
                channel="indices",
                name="spectral_index_constraint",
                obs_key="index_obs",
                err_key="index_err",
            )
        )
    return extras


# ── Helpers (private) ────────────────────────────────────────────────


def _phot_block(context, n_phot, floor_param, marginal_dof):
    """The photometric block of a joint marginal: Gaussian, or floored and heavy-tailed."""
    from tengri.inference.likelihoods.protocol import StudentTLikelihood
    from tengri.inference.photometry_likelihood import PhotometryLikelihood

    if floor_param is None:
        return PhotometryLikelihood(
            fnu_obs=context.data[:n_phot],
            fnu_err=context.noise[:n_phot],
            data_slice=(0, n_phot),
        )
    return StudentTLikelihood(
        obs=context.data[:n_phot],
        err=context.noise[:n_phot],
        dof=marginal_dof,
        f_cal_param=floor_param,
        channel="phot_fnu",
        obs_key="data",
        err_key="noise",
        data_slice=(0, n_phot),
    )


def _validate_variable_noise(context, dof) -> None:
    """Ask the scorer whether heavy-tailed noise can be combined with the requested nuisance."""
    from tengri.inference.channels import CalibrationSpec, LineSpec, NoiseSpec, validate

    lines = None
    if context.eline_marginalize:
        lines = LineSpec(mode="marginalized")
    elif context.eline_fitted:
        lines = LineSpec(mode="fitted")
    noise = NoiseSpec(
        data_type=context.data_type,
        student_t=True,
        dof=dof,
        f_cal_param="noise_frac_cal",
        calibration=CalibrationSpec(wavelength=None) if context.calibration_marginalize else None,
        lines=lines,
    )
    validate(noise, ())


def _covariance_kw(context):
    """Keywords naming the dense inverse or banded factor of the spectrum covariance."""
    if "spec_chol_data" in context.data_args:
        return {
            "chol_data": context.data_args["spec_chol_data"],
            "chol_offsets": context.model.observation.spectroscopy.chol_offsets,
            "chol_key": "spec_chol_data",
        }
    if "spec_cov_inv" in context.data_args:
        return {"cov_inv": context.data_args["spec_cov_inv"]}
    return {}


def _student_t_covariance(context, dof):
    """Variable noise on a spectrum with a pixel covariance; ``None`` when it has none."""
    from tengri.inference.composite_likelihood import CompositeLikelihood
    from tengri.inference.likelihoods import MultivariateGaussianLikelihood
    from tengri.inference.likelihoods.protocol import StudentTLikelihood

    kw = _covariance_kw(context)
    if not kw:
        return None
    joint = context.data_type == "joint"
    n_phot = _n_phot_split(context) if joint else 0
    spectrum = MultivariateGaussianLikelihood(
        obs=context.data[n_phot:],
        channel="spec_fnu",
        obs_key="data",
        data_slice=(n_phot, len(context.data)) if joint else None,
        student_t=True,
        dof=dof,
        f_cal_param="noise_frac_cal",
        **kw,
    )
    if not joint:
        return spectrum
    return CompositeLikelihood(
        StudentTLikelihood(
            obs=context.data[:n_phot],
            err=context.noise[:n_phot],
            dof=dof,
            f_cal_param="noise_frac_cal",
            channel="phot_fnu",
            obs_key="data",
            err_key="noise",
            data_slice=(0, n_phot),
        ),
        spectrum,
    )


def _student_t_fitted_lines(context, dof):
    """Heavy-tailed noise with explicit line amplitudes: one block carries the lines."""
    from tengri.inference.channels import line_channel
    from tengri.inference.composite_likelihood import CompositeLikelihood
    from tengri.inference.likelihoods import ELineFittedLikelihood
    from tengri.inference.likelihoods.protocol import StudentTLikelihood

    builder = _make_eline_design_builder(context)
    if builder is None:
        raise ValueError(
            "Emission-line path requires _eline_wavelengths and "
            "_eline_constraint_matrix to be set on the fitter."
        )
    joint = context.data_type == "joint"
    n_phot = _n_phot_split(context) if joint else 0
    n_total = len(context.data)
    spec_slice = (n_phot, n_total) if joint else None
    fitted = ELineFittedLikelihood(
        fnu_obs=context.data[n_phot:],
        fnu_err=context.noise[n_phot:],
        fnu_obs_key="data",
        fnu_err_key="noise",
        data_slice=spec_slice,
        design_matrix_builder=builder,
        amplitude_names=tuple(context.eline_amplitude_names),
        channel=line_channel(context.data_type),
        student_t=True,
        dof=dof,
        f_cal_param="noise_frac_cal",
        **_covariance_kw(context),
    )
    if not joint:
        return fitted
    return CompositeLikelihood(
        StudentTLikelihood(
            obs=context.data[:n_phot],
            err=context.noise[:n_phot],
            dof=dof,
            f_cal_param="noise_frac_cal",
            channel="phot_fnu",
            obs_key="data",
            err_key="noise",
            data_slice=(0, n_phot),
        ),
        fitted,
    )


def _calibration_segment_kwargs(context: InferenceContext, wavelength) -> dict:
    """Return the segment, prior and fiber-fraction fields of the calibration likelihoods.

    Reads ``calibration_segments``, ``cal_prior``, ``cal_scale_prior`` and
    ``cal_scale_window`` off the model's spectroscopy; all defaults give the
    unsegmented Gaussian form, so a model without them is unchanged.
    """
    import jax.numpy as jnp
    import numpy as np

    from tengri.observation.calibration_segments import window_mask

    spectroscopy = getattr(context.model.observation, "spectroscopy", None)
    if spectroscopy is None:
        return {}
    ids = spectroscopy.segment_ids
    has_q = spectroscopy.cal_scale_prior is not None
    q_window = None
    if has_q:
        mask = window_mask(np.asarray(wavelength), ids, spectroscopy.cal_scale_window)
        q_window = jnp.asarray(mask)
    return {
        "segments": None if ids is None else jnp.asarray(ids),
        "n_segments": spectroscopy.n_cal_segments,
        "cal_prior": spectroscopy.cal_prior,
        "q_window": q_window,
        "has_q": has_q,
    }


@dataclass(frozen=True)
class FloorQuery:
    """What :func:`_floor_kwargs` reads to decide the floor a data term can score.

    Built from an :class:`InferenceContext` (:meth:`from_context`) on the likelihood path,
    and from the data-term options on the censored path, which has no context.
    """

    model: Any
    spec: Any
    data: Any
    data_type: str
    data_mask: Any
    data_args: Mapping[str, Any]
    has_spectroscopy: bool
    calibration_marginalize: bool
    eline_marginalize: bool
    eline_fitted: bool

    @classmethod
    def from_context(cls, context: InferenceContext) -> FloorQuery:
        """The query an inference context poses."""
        return cls(
            model=context.model,
            spec=context.spec,
            data=context.data,
            data_type=context.data_type,
            data_mask=context.data_mask,
            data_args=context.data_args,
            has_spectroscopy=context.has_spectroscopy,
            calibration_marginalize=context.calibration_marginalize,
            eline_marginalize=context.eline_marginalize,
            eline_fitted=context.eline_fitted,
        )


def _floor_kwargs(context: FloorQuery) -> dict:
    """The per-band floor and scale the photometry adapters take, refusing what they cannot score.

    Returns ``{}`` for the default scalar, model-scaled floor, which keeps the scalar path as
    it was. Refuses by name: an array with a fitted ``noise_frac_cal`` (one floor per fit), an
    array on a spectrum-only fit or a mask outside photometry, and either an array or
    ``scale='observed'`` on a marginal, fitted-line or pixel-covariance spectrum term.
    """
    from tengri.config.exceptions import ParameterError
    from tengri.observation.noise import has_noise_model
    from tengri.observation.noise_model import observation_noise

    noise = observation_noise(context.model)
    if noise is None:
        return {}
    array = noise.per_band_floor
    if array is None and noise.scale == "model":
        return {}
    what = "the per-band calibration_floor array" if array is not None else "scale='observed'"
    if array is not None and has_noise_model(context.spec):
        msg = (
            "a per-band calibration_floor array cannot be combined with a free or fitted "
            "noise_frac_cal parameter; a fit has one calibration floor"
        )
        raise ParameterError(msg)
    correlated = context.has_spectroscopy and any(
        key in context.data_args for key in ("spec_chol_data", "spec_cov_inv")
    )
    marginal = (
        context.eline_marginalize
        or context.eline_fitted
        or (context.has_spectroscopy and context.calibration_marginalize)
    )
    if correlated or marginal:
        msg = (
            f"{what} is not wired into a marginalized calibration or line term, a fitted "
            "line, or a pixel covariance yet; use a scalar model-scaled floor there"
        )
        raise ParameterError(msg)
    if context.data_mask is not None and context.data_type != "photometry":
        raise ParameterError(f"{what} is wired only for photometry, not {context.data_type}")
    if array is None:
        return {"floor_scale": noise.scale}
    if context.data_type == "spectroscopy":
        raise ParameterError("a per-band calibration_floor array needs photometric bands")
    n_bands = (
        _n_phot_of_model(context.model) if context.data_type == "joint" else len(context.data)
    )
    noise.validate_array_length(n_bands)
    return {"f_cal_array": array, "floor_scale": noise.scale}


def _n_phot_split(context: InferenceContext) -> int:
    """Number of photometric data points in joint (phot+spec) data.

    Raises ``ValueError`` if ``model.observation.n_data_phot`` is missing,
    joint data cannot be split without it.
    """
    return _n_phot_of_model(context.model)


def _n_phot_of_model(model) -> int:
    """Number of photometric data points of ``model``'s joint observation.

    See :func:`_n_phot_split`.
    """
    obs = getattr(model, "observation", None)
    n_phot = getattr(obs, "n_data_phot", None)
    if n_phot is None:
        raise ValueError(
            "Joint (phot+spec) data requires model.observation.n_data_phot to be set."
        )
    return n_phot


def _build_eline_G_eff(
    params, fixed_values, model, eline_wavelengths, constraint_matrix, *, bands=False
):
    """Build emission line design matrix with doublet constraints applied.

    The columns are line profiles on the spectrum pixels, or with ``bands`` each line's
    response in the photometric bands (the same unit-area profile of the same width and
    offset, averaged through the band weight), so a band carries the line amplitudes in the
    units of the spectrum's.
    """
    from tengri.observation.eline_marginalization import (
        apply_doublet_constraints,
        line_kinematics,
        line_on_grid,
    )

    z = params.get("redshift", fixed_values.get("redshift", 0.0))
    # Every line reads its kinematic group's width and offset (the default group's
    # ``eline_sigma_kms`` / ``eline_delta_v_kms`` when no group is named), sampled or
    # Fixed, through the one lookup the batched path also uses.
    catalog = model.observation.line_treatment.effective_catalog
    sigma_kms, delta_v = line_kinematics(params, fixed_values, catalog)
    if bands:
        from tengri.utils.band_projection import line_band_weights

        G = line_band_weights(
            eline_wavelengths,
            model._band_spec(),
            z,
            per_hz=False,
            sigma_kms=sigma_kms,
            delta_v_kms=delta_v,
        ).T
    else:
        # The loss's parameter dict already carries the Fixed values: it enters as fixed_values.
        G = model.line_design(
            {}, eline_wavelengths, sigma_kms, delta_v, fixed_values={**fixed_values, **params}
        ) * line_on_grid(model.wave_obs, eline_wavelengths, z)
    return apply_doublet_constraints(G, constraint_matrix)


_CLOUDY_PRIOR_PARAMS = ("met_logzsol", "neb_logU")


def _require_cloudy_prior_params(context: InferenceContext) -> None:
    """Refuse a Cloudy line prior on a model that does not declare its metallicity and log U.

    The prior evaluates the line ratios at ``met_logzsol`` and ``neb_logU`` read from the
    model's parameters (fixed values included). A model without them (a ramp, two-step or
    chemical-evolution metallicity, or a nebular backend with no ionization parameter)
    would otherwise be priored at silent literals (#3169).

    Raises
    ------
    ValueError
        If the model's parameter spec does not declare every name in
        ``_CLOUDY_PRIOR_PARAMS``.
    """
    declared = set(context.spec.all_params)
    missing = [name for name in _CLOUDY_PRIOR_PARAMS if name not in declared]
    if missing:
        raise ValueError(
            'LineTreatment(prior_type="cloudy") evaluates the line ratios at '
            "met_logzsol and neb_logU, "
            f"and this model declares no {' or '.join(missing)}. A metallicity mode that "
            "derives or splits Z (ramp, two_step, chem_evol) declares no met_logzsol, and a "
            "nebular backend without an ionization parameter declares no neb_logU. Use "
            'LineTreatment(prior_type="flat") for this model, or declare the '
            "parameter (a Fixed value "
            "is enough)."
        )


def _model_line_match(context: InferenceContext):
    """Static index of the model line matching each independent catalog line."""
    from tengri.observation.eline_marginalization import model_line_match

    return model_line_match(context.model, context.eline_independent_wavelengths)


def _model_prior_kwargs(context: InferenceContext) -> dict:
    """Constructor keywords of the model-centered line prior, empty for any other prior."""
    if context.eline_prior_type != "model":
        return {}
    match_index, matched = _model_line_match(context)
    return {
        "prior_inputs_builder": _model_prior_inputs(context),
        "match_index": match_index,
        "matched": matched,
    }


def _model_prior_inputs(context: InferenceContext):
    """Closure returning ``(redshift, dl_cm, aperture_frac, transmission, delta_v)`` for the prior.

    The redshift and distance follow the forward pass's resolution order, and the
    aperture fraction is read from ``params`` with ``Fixed(1.0)`` as the default. The
    transmission is the model's Milky Way screen at each catalog line, ones without one, and
    ``delta_v`` is the velocity offset of each independent line (the column's unit luminosity
    reads the shifted center).
    """
    from tengri.observation.eline_marginalization import independent_delta_v, line_kinematics

    model = context.model
    fixed_values = context.fixed_values
    catalog = model.observation.line_treatment.effective_catalog

    def inputs(params):
        redshift = model._get_redshift(params, fixed_values)
        dl_cm = model._get_dl_cm(params, fixed_values)
        aperture_frac = params.get(
            "eline_aperture_frac", fixed_values.get("eline_aperture_frac", 1.0)
        )
        transmission = _catalog_foreground(context, redshift)
        delta_v = independent_delta_v(
            context.eline_constraint_matrix, line_kinematics(params, fixed_values, catalog)[1]
        )
        return redshift, dl_cm, aperture_frac, transmission, delta_v

    return inputs


def _catalog_foreground(context: InferenceContext, redshift):
    """Milky Way transmission at the independent catalog lines; ones without a screen."""
    import jax.numpy as jnp

    from tengri.observation.eline_marginalization import line_foreground_transmission

    spec = context.model.spec
    wavelengths = context.eline_independent_wavelengths
    if getattr(spec, "foreground_ebmv_mw", 0.0) > 0.0:
        return line_foreground_transmission(
            wavelengths,
            redshift,
            spec.foreground_ebmv_mw,
            spec.foreground_rv,
            spec.foreground_law,
        )
    return jnp.ones(jnp.shape(wavelengths)[0])


def _make_eline_design_builder(context: InferenceContext):
    """Build a closure that rebuilds the e-line design matrix per call.

    The returned callable takes the params dict and returns a
    ``(n_pixels, n_lines)`` design matrix (``(n_bands, n_lines)`` for a photometry fit)
    with current redshift + line-shape parameters baked in. Required because line
    wavelengths shift with z and line widths can be free
    parameters too.

    Returns ``None`` when the underlying e-line state is absent.
    """
    if context.eline_wavelengths is None or context.eline_constraint_matrix is None:
        return None

    fixed_values = context.fixed_values
    model = context.model
    wavelengths = context.eline_wavelengths
    constraint_matrix = context.eline_constraint_matrix

    import jax.numpy as jnp

    columns = context.eline_band_columns
    joint = context.data_type == "joint"

    def builder(params):
        def rows(bands):
            return _build_eline_G_eff(
                params, fixed_values, model, wavelengths, constraint_matrix, bands=bands
            )

        if not columns:
            return rows(False)
        # A joint fit stacks the band responses over the pixel profiles: one amplitude per line.
        return jnp.concatenate([rows(True), rows(False)]) if joint else rows(True)

    return builder
