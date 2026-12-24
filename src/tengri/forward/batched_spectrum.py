# SPDX-License-Identifier: BSD-3-Clause
"""Batched spectroscopic forward pass over per-galaxy observations.

:class:`~tengri.forward.sed_model.SEDModel` binds its observation at
construction: the wavelength grid, resolution matrix and redshift are closed
over, so :func:`jax.vmap` can batch parameters for one galaxy but not galaxies.
This module evaluates one galaxy from a :class:`~tengri.observation.batched.SpectroBatch`
slice and maps that over a batch.

Static and traced split
-----------------------
The :class:`~tengri.observation.batched.SpectroBatchSpec` fixes array shapes
and control flow: the padded pixel count, the banded offsets, the grid kind
and the LSF binning. The batch arrays (wavelength, mask, resolution rows,
redshift, calibration range, photometry) are traced. The resolution path is
chosen from the static grid kind, never from a traced grid: under a trace
``_is_log_uniform`` (``tengri.observation.spectrum``) answers ``False`` (unknown),
which sends the grid down the general path (#2847).

Redshift of each galaxy
-----------------------
Every galaxy is evaluated at its own ``obs.z``, whatever the template's redshift
setting: a free redshift, a fixed redshift or a ``catalog_z_range`` window
(``WavePrecomp(catalog_z_range=...)``). The per-galaxy redshift enters through the
parameter dictionary, and any ``redshift`` key in ``params`` is ignored in favor of
``obs.z``. A fixed template's value is overridden the same way, so the batch never
reads the template's fixed redshift. Each galaxy's ``z`` must lie inside the template's
``catalog_z_range`` when it has one (:func:`~tengri.observation.batched.build_spectro_batches`
checks this at build time).

Per-galaxy SFH bin edges
------------------------
A non-parametric SFH's bin ladder is part of the model, so a template carries
one ladder for every galaxy. A ladder that follows each galaxy's redshift (for
example ``make_agebins_from_zred(zred=z)``) enters the same way the redshift
does: :class:`~tengri.observation.batched.GalaxySpectrum` takes it as
``sfh_bin_edges_gyr``, the batch carries it as a traced leaf, and this module
passes it to the stellar component as the ``sfh_bin_edges_gyr`` value of the
parameter dictionary, in place of the template's ladder. The template fixes
the edge count, since its declared ratio parameters fix the bin count; the
stellar component refuses a ladder of any other length, and any SFH type
outside ``RUNTIME_BIN_EDGE_TYPES`` (``tengri.components.stellar.sfh.registry``).

Per-galaxy Milky Way foreground
-------------------------------
The template fixes the foreground law and R_V; E(B-V) is a traced per-galaxy leaf
(``ebmv_mw`` of :class:`~tengri.observation.batched.GalaxySpectrum`, a ``(B,)`` array on
the batch). The screen multiplies the spectrum and the photometry of each galaxy at its own
observed wavelengths. A bucket whose galaxies carry no ``ebmv_mw`` compiles without the
screen. A template with a nonzero foreground E(B-V) refuses galaxies that do not carry their own.

Flux-conserving mode
--------------------
The resample mode is not a caller choice. :func:`~tengri.observation.batched.build_spectro_batches`
resolves it per galaxy from the template's ``resample`` setting, stores it in
``spec.conserving``, and every entry point here reads it from there.

Photometry projection
---------------------
With ``approx=WavePrecomp(...)`` on the template, the batched photometry is projected
through the same LUT call as the per-galaxy joint kernel (``predict_via_precomp``, beside
the exact spectrum), with the galaxy's own traced redshift ``obs.z``. Without it, the
exact projector :func:`~tengri.observation.photometry.project_photometry` is used. The
LUT is used whatever the nebular setting: a model with a fast nebular grid
(``enable_fast_nebular``) keeps the LUT photometry and the exact spectrum, as the per-galaxy
joint kernel does. Its accuracy is the LUT's own (see
``predict_via_precomp``), not the exact projector's.

JIT note
--------
:func:`make_batched_predict` returns a jitted, vmapped function. The template
model's spectrum LUT must be off (:func:`check_template_model` refuses it), and
the template's structure, not its grid, sets the compile. The redshift is a traced
per-galaxy leaf, so galaxies at different redshifts share one compile. The per-call arrays
are the batch and the parameters, so one compile serves every batch that shares
a :class:`~tengri.observation.batched.SpectroBatchSpec`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.dust.foreground import (
    combine_observed_transmission,
    foreground_rest_transmission,
)
from tengri.components.stellar.component import RUNTIME_SFH_BIN_EDGES_KEY
from tengri.observation.banded import BandedMatrix
from tengri.observation.batched import SpectroBatch, SpectroBatchSpec, require_spec
from tengri.observation.eline_marginalization import (
    apply_doublet_constraints,
    build_eline_design_matrix,
    eline_amplitude_names,
    line_kinematics,
    model_line_match,
)
from tengri.observation.spectrum import lattice_window_at
from tengri.utils.batching import GALAXY_CHUNK_SIZE, vmap_chunked

# Prefix of the per-line amplitude parameters of the fitted emission-line mode.
_ELINE_AMP_PREFIX = "eline_amp_"

# Observation channels the batched Gaussian likelihood does not evaluate. A template
# that configures one would be fitted without it, silently, so it is refused.
_UNSUPPORTED_CHANNELS = ("line_fluxes", "line_ratios", "spectral_indices", "lines")


def _is_zero_floor(floor) -> bool:
    """Whether a noise model's calibration floor is the scalar zero default."""
    return isinstance(floor, (int, float)) and float(floor) == 0.0


def check_template_model(model) -> None:
    """Raise if ``model`` cannot serve as a batched template.

    Parameters
    ----------
    model : SEDModel
        Template model. Its spectroscopy must be configured, and it must not use the
        spectrum LUT, line fluxes, line ratios, spectral indices, emission lines with a Cloudy
        prior, a spectral covariance, a Student-t or calibration-floor noise model, or
        marginalized photometric zero points.
        Emission lines with ``mode='fitted'`` or ``'marginalized'`` (flat or
        model-centered prior) are accepted, in kinematic groups (``LineTreatment.kinematics``)
        as on the per-galaxy path. The redshift may be free, fixed or a
        ``catalog_z_range`` window: each galaxy's ``obs.z`` is the redshift used. A pixel
        covariance is a per-galaxy input (:class:`~tengri.observation.batched.GalaxySpectrum`)
        and the template must not carry one.

    Raises
    ------
    ValueError
        If the model is refused, naming the setting that refuses it.

    Notes
    -----
    Build-time Python check, not JIT-compatible. Call once before
    :func:`make_batched_predict`. The batched likelihood is the Gaussian term on
    the spectrum and the photometry only, so each refused setting would be dropped
    without a trace.
    """
    observation = getattr(model, "observation", None)
    if observation is None or not observation.can_do_spectroscopy:
        raise ValueError("template model has no spectroscopy configured")
    if bool(model._approx.get("spectrum_precomp")):
        raise ValueError(
            "template model uses the SpectrumPrecomp spectrum LUT, which bakes the "
            "observation grid; build it with spectrum_precomp off"
        )
    spectroscopy = observation.spectroscopy
    line_treatment = observation.line_treatment
    if spectroscopy.covariance is not None:
        raise ValueError(
            "template model carries a spectral covariance; the batched path reads each "
            "GalaxySpectrum's own covariance (give every record its BandedMatrix and "
            "build the template without one)"
        )
    if line_treatment.mode == "marginalized" and line_treatment.prior_type == "cloudy":
        raise ValueError(
            "template model marginalizes emission lines with a Cloudy prior "
            "(prior_type='cloudy'), which the batched likelihood does not evaluate; "
            "use prior_type='flat', or mode='fitted' or 'off'"
        )
    if line_treatment.mode == "marginalized" and line_treatment.prior_type == "model":
        model_line_match(model, batched_line_set(model).independent_wavelengths)
    for name in _UNSUPPORTED_CHANNELS:
        if getattr(observation, name, None) is not None:
            raise ValueError(
                f"template model configures observation.{name}, which the batched "
                "likelihood does not evaluate; remove it from the template"
            )
    noise = observation.noise
    if noise is not None and (
        noise.student_t_dof is not None or not _is_zero_floor(noise.noise_frac_cal)
    ):
        raise ValueError(
            "template model has a Student-t or calibration-floor noise model, which the "
            "batched Gaussian likelihood does not evaluate; use diagonal Gaussian noise "
            "with a zero calibration floor"
        )
    zero_points = None if observation.photometry is None else observation.photometry.calibration
    if zero_points is not None and zero_points.marginalize:
        raise ValueError(
            "template model marginalizes photometric zero points "
            "(ZeroPoints(marginalize=True)), which the batched Gaussian likelihood does not "
            "evaluate; sample them with marginalize=False"
        )


def require_model_spec(model, spec) -> SpectroBatchSpec:
    """Check that a bucket spec was built for ``model`` and can be evaluated.

    Parameters
    ----------
    model : SEDModel
        Template model.
    spec : SpectroBatchSpec
        Bucket key from :func:`~tengri.observation.batched.build_spectro_batches`.

    Returns
    -------
    SpectroBatchSpec
        The same object.

    Raises
    ------
    ValueError
        If ``spec`` is not a spec, was built without the template (its
        ``conserving`` is unresolved), disagrees with the template's ``lsf_n_bins``,
        or carries photometry whose filter count differs from the template's.

    Notes
    -----
    Build-time Python check, called from every batched entry point before tracing.
    """
    require_spec(spec)
    if spec.conserving is None:
        raise ValueError(
            "this bucket's resample mode is unresolved (it was built without the "
            "template); rebuild it with build_spectro_batches(..., model=template)"
        )
    expected_lines = _template_line_count(model)
    if spec.n_lines != expected_lines:
        raise ValueError(
            f"bucket n_lines={spec.n_lines} disagrees with the template model "
            f"({expected_lines}); rebuild the batch with model=template"
        )
    template_bins = int(model._lsf_n_bins)
    if spec.lsf_n_bins != template_bins:
        raise ValueError(
            f"bucket lsf_n_bins={spec.lsf_n_bins} disagrees with the template model "
            f"({template_bins}); rebuild the batch with model=template"
        )
    if spec.has_phot:
        photometry = model.observation.photometry
        if photometry is None:
            raise ValueError("bucket carries photometry but the template has none")
        if spec.n_filt != int(photometry.n_filters):
            raise ValueError(
                f"bucket has {spec.n_filt} photometric filters but the template has "
                f"{int(photometry.n_filters)}"
            )
    return spec


def batched_template(model, spec):
    """Return the template that the batch of ``spec`` is evaluated on.

    A fixed-z template with ``WavePrecomp`` bakes its photometry LUT at the fixed
    value (see :func:`~tengri.inference.fitter.promote_to_runtime_redshift`).
    For such a bucket, ``spec.z_span`` names the span of its galaxies, and the
    evaluation uses the catalog twin over that span, so each galaxy's photometry is
    projected at its own ``obs.z``. Every other bucket gets ``model`` back.

    Parameters
    ----------
    model : SEDModel
        Template model.
    spec : SpectroBatchSpec
        Bucket key; its ``z_span`` is ``None`` unless the template needs a twin.

    Returns
    -------
    SEDModel
        ``model``, or its cached catalog twin over ``spec.z_span``.

    Notes
    -----
    Build-time Python, not JIT-compatible. The promotion is delegated to
    :func:`~tengri.inference.fitter.promote_to_runtime_redshift`, which caches it per
    model and span, so every entry point that takes the same template and bucket
    evaluates the same model object and compiles once.
    """
    span = getattr(spec, "z_span", None)
    if span is None:
        return model
    # Local import: inference.fitter imports observation, and this module is loaded
    # before fitter by the batched entry points.
    from tengri.inference.fitter import promote_to_runtime_redshift

    return promote_to_runtime_redshift(model, span)


def batched_template_for_batches(model, batches):
    """Return the template for a list of buckets, which must share one ``z_span``.

    Parameters
    ----------
    model : SEDModel
        Template model.
    batches : sequence of (SpectroBatchSpec, SpectroBatch, ndarray)
        Buckets from one :func:`~tengri.observation.batched.build_spectro_batches` call.

    Returns
    -------
    SEDModel
        The template twin shared by every bucket, or ``model`` when there are none
        or the template needs no twin.

    Raises
    ------
    ValueError
        If the buckets carry different ``z_span`` values. They then come from
        different builds and would need different twins; build the catalog in one call.

    Notes
    -----
    Build-time Python, not JIT-compatible. Delegates to :func:`batched_template`, so
    the twin is cached on the template and shared by every bucket of the call.
    """
    if not batches:
        return model
    spans = {getattr(spec, "z_span", None) for spec, _, _ in batches}
    if len(spans) > 1:
        raise ValueError(
            f"buckets carry {len(spans)} different redshift spans {sorted(map(str, spans))}; "
            "build the whole catalog in one build_spectro_batches call"
        )
    return batched_template(model, batches[0][0])


@dataclass(frozen=True)
class BatchedLineSet:
    """Emission-line data of a template, read once outside the trace.

    Attributes
    ----------
    amplitude_names : tuple of str
        ``eline_amp_<name>`` keys of the independent lines, in column order.
    catalog : LineList
        The template's effective catalog; its kinematic groups set which width and
        offset parameters each line reads (``line_kinematics``).
    wavelengths : ndarray, shape (n_lines,)
        Rest-frame vacuum line centers [Angstrom] of the full catalog.
    independent_wavelengths : ndarray, shape (n_independent,)
        Rest-frame vacuum centers [Angstrom] of the independent amplitudes, in column order.
    constraint_matrix : ndarray, shape (n_lines, n_independent)
        Doublet constraint matrix; maps independent amplitudes to all lines.

    Notes
    -----
    Frozen arrays are closed over by the compiled function; they carry no
    per-galaxy data.
    """

    amplitude_names: tuple[str, ...]
    catalog: object
    wavelengths: jax.Array
    independent_wavelengths: np.ndarray
    constraint_matrix: jax.Array


def _template_line_count(model) -> int:
    """Return the number of catalog lines the template fits, or 0 when lines are off."""
    line_treatment = model.observation.line_treatment
    if line_treatment.mode == "off":
        return 0
    return int(line_treatment.effective_catalog.n_lines)


def batched_line_set(model) -> BatchedLineSet | None:
    """Return the template's :class:`BatchedLineSet`, or ``None`` when lines are off.

    Parameters
    ----------
    model : SEDModel
        Template model (see :func:`check_template_model`).

    Returns
    -------
    BatchedLineSet or None
        ``None`` when ``eline_mode == "off"``.

    Notes
    -----
    Build-time Python function, not JIT-compatible: it reads the line catalog.
    Mirrors ``Fitter._init_eline_arrays`` for the line centers and the constraint
    matrix.
    """
    line_treatment = model.observation.line_treatment
    if line_treatment.mode == "off":
        return None
    catalog = line_treatment.effective_catalog
    constraint = (
        catalog.build_constraint_matrix()
        if line_treatment.fix_doublets
        else jnp.eye(catalog.n_lines)
    )
    independent = (
        catalog.independent_wavelengths if line_treatment.fix_doublets else catalog.wavelengths
    )
    return BatchedLineSet(
        amplitude_names=tuple(eline_amplitude_names(catalog)),
        catalog=catalog,
        wavelengths=jnp.asarray(catalog.wavelengths),
        independent_wavelengths=np.asarray(independent, dtype=np.float64),
        constraint_matrix=jnp.asarray(constraint),
    )


def batched_eline_design(
    model, spec: SpectroBatchSpec, line_set: BatchedLineSet, obs: SpectroBatch, params: dict
) -> jax.Array:
    r"""Return the doublet-constrained line design matrix of one galaxy.

    Parameters
    ----------
    model : SEDModel
        Template model (see :func:`check_template_model`); its rest grid, instrument
        settings and line kinematic groups set the columns.
    spec : SpectroBatchSpec
        Static bucket key of the batch ``obs`` belongs to.
    line_set : BatchedLineSet
        Template line data from :func:`batched_line_set`.
    obs : SpectroBatch
        One galaxy, without the batch axis. Supplies the observed grid ``wave``,
        the redshift ``z``, the resolution, the pixel mask ``pix_mask`` and the line
        mask ``line_mask``.
    params : dict
        Parameter values, fixed values included. Each line's width and offset are
        those of its kinematic group (``eline_sigma_kms[_<group>]``,
        ``eline_delta_v_kms[_<group>]``, read by ``line_kinematics``); absent ones
        are zero.

    Returns
    -------
    ndarray, shape (n_max, n_independent)
        Design matrix :math:`\mathbf{G}_\mathrm{eff} = \mathbf{G}\,\mathbf{C}` with
        padded pixels and unused lines set to zero.

    Notes
    -----
    Each column of :math:`\mathbf{G}` is the spectrum of a line of unit integrated flux as
    :func:`predict_batched_observables` renders and projects the model's own lines
    (``tengri.observation.eline_marginalization.build_eline_design_matrix``).
    :math:`m_i` is ``pix_mask`` (1 on a good real pixel) and :math:`p_j` is ``line_mask``
    (1 when line :math:`j` is redshifted onto the real grid), so
    :math:`G_{ij} \to m_i\,p_j\,G_{ij}`. :math:`\mathbf{C}` is the doublet constraint
    matrix, so each column of :math:`\mathbf{G}_\mathrm{eff}` is one independent amplitude's
    profile.

    **JIT-compatible**: yes. The catalog and constraint matrix come from
    ``line_set`` and are closed over; the per-galaxy arrays are traced.
    **Gradient-safe**: yes, with respect to ``sigma`` and the redshift. The masks
    are constants, so a zero mask gives an exactly zero column.
    **vmap-compatible**: yes, over the galaxy axis.
    """
    sigma_kms, delta_v_kms = line_kinematics(params, {}, line_set.catalog)
    wave_rest = model._rest_wavelength
    has_igm = model._line_igm_component() is not None or spec.has_foreground
    G = build_eline_design_matrix(
        wave_rest,
        line_set.wavelengths,
        sigma_kms,
        delta_v_kms,
        obs.wave,
        obs.z,
        has_igm=has_igm,
        **_spectrum_kwargs(model, spec, obs, params, model.ssp_data),
    )
    G = G * obs.line_mask[None, :] * obs.pix_mask[:, None]
    return apply_doublet_constraints(G, line_set.constraint_matrix)


def _spectrum_kwargs(model, spec: SpectroBatchSpec, obs: SpectroBatch, full: dict, ssp_data):
    """Instrument keywords of ``project_spectrum_kernel_split`` for one galaxy.

    The settings of :meth:`Observation.spectrum_kernel_kwargs`, with the galaxy's grid, resolution
    operator, calibration range and the bucket's static choices; resolved once, for the model's
    spectrum and for the columns of its lines.
    """
    _, kernel = model.observation.spectrum_kernel_kwargs(
        model._rest_wavelength,
        full,
        obs.z,
        wave_obs=obs.wave,
        lsf_sigma_lib_kms=model._sigma_lib_kms,
        lsf_sigma_lib_curve=_curve(ssp_data),
        lsf_n_bins=spec.lsf_n_bins,
        conserving=spec.conserving,
        cal_wave_range=(obs.cal_lo, obs.cal_hi),
    )
    return {
        **kernel,
        "resolution": _resolution_for(model, spec, obs),
        "resolution_matrix": _banded_operator(spec, obs),
        "sigma_v_kms": model._get_sigma_v_kms(full),
        "lsf_scale": model._get_lsf_scale(full),
        "lsf_pad_pixels": spec.lsf_pad_pixels,
        # The bucket's static cell count, with the lattice origin at this galaxy's redshift.
        "lattice_window": (
            None
            if spec.lattice_cells is None
            else lattice_window_at(obs.wave, obs.z, spec.lattice_cells)
        ),
    }


def _resolution_for(model, spec: SpectroBatchSpec, obs: SpectroBatch):
    """Return the ``resolution`` argument for the spectral projection.

    A ``"log_uniform"`` bucket has a constant resolution (the builder sends a varying
    per-pixel R to ``"nonuniform"``), so its first pixel is the value of every pixel,
    and the scalar feeds the single-FFT path. Every other Gaussian bucket passes the
    per-pixel row to the variable-R path. Banded resolution ignores this argument.
    """
    if spec.grid_kind == "banded":
        return model._lsf_resolution
    if spec.grid_kind == "log_uniform":
        return obs.resolution_pp[0]
    return obs.resolution_pp


def predict_batched_observables(
    model,
    params: dict,
    obs: SpectroBatch,
    spec: SpectroBatchSpec,
    *,
    threaded: tuple[Any, Any, Any] | None = None,
    line_set: BatchedLineSet | None = None,
) -> dict[str, jax.Array]:
    """Forward spectrum (and photometry) for one galaxy from its batch slice.

    Parameters
    ----------
    model : SEDModel
        Template model (see :func:`check_template_model`). Its redshift may be free,
        fixed or a ``catalog_z_range`` window; the galaxy is evaluated at ``obs.z``.
    params : dict
        Free parameter values for this galaxy. A ``redshift`` key is ignored;
        the redshift is ``obs.z``.
    obs : SpectroBatch
        One galaxy, without the batch axis (use :meth:`SpectroBatch.galaxy`).
    spec : SpectroBatchSpec
        Static bucket key of the batch ``obs`` belongs to. Its ``conserving``
        flag selects the pixel integral, and its ``lsf_n_bins`` and photometry
        width must match the template (see :func:`require_model_spec`).
    threaded : tuple, optional
        ``(ssp_data, template_data, ztable_data)`` from
        ``model._resolve_threaded_data``. Resolved from the model when ``None``.
    line_set : BatchedLineSet, optional
        Template line data from :func:`batched_line_set`. Built from the model
        when ``None`` and the template fits lines.

    Returns
    -------
    dict
        ``"spec_fnu"`` of shape ``(n_max,)``, F_nu [erg/s/cm^2/Hz], zero on padded
        and masked pixels. With ``mode="fitted"`` the line model
        ``G_eff @ a`` is added to the calibrated continuum before the pixel mask,
        with ``a`` the ``eline_amp_*`` entries of ``params``. With
        ``mode="marginalized"`` ``spec_fnu`` is the calibrated continuum alone:
        the line columns enter the likelihood through :func:`batched_eline_design`.
        ``"phot_fnu"`` of
        shape ``(n_filt,)`` when ``spec.has_phot``, otherwise shape ``(0,)``.
        With ``mode="marginalized"`` and ``prior_type="model"`` the dict also
        carries ``"log_line_lums_attenuated"``, shape ``(n_model_lines,)``
        [dex, log10 erg/s], the attenuated line luminosities of the same forward that
        paints the spectrum.

    Raises
    ------
    ValueError
        If ``spec`` is not a :class:`SpectroBatchSpec`, was built for a different
        template (see :func:`require_model_spec`), or carries photometry the
        template does not have. Raised at trace time if ``obs`` carries SFH bin
        edges and the template's SFH type does not take a per-galaxy ladder, or
        the ladder's length differs from the template's.

    Notes
    -----
    **JIT-compatible**: yes, with ``spec`` closed over or static (its ``conserving``
    flag and shapes select the trace).
    **Gradient-compatible**: yes, with respect to ``params`` and the real pixel data.
    Mirrors the spectral block of :meth:`Observation.predict` and the
    closed-over path of ``predict_observables_jit``; the only substitutions are the
    wavelength grid, the resolution operator, the redshift, the calibration range
    and, when ``spec.n_sfh_edges`` is nonzero, the SFH bin edges, which come from
    ``obs``.
    """
    from tengri.cosmology import luminosity_distance
    from tengri.observation.observation import project_spectrum_kernel_split
    from tengri.observation.photometry import project_photometry

    model = batched_template(model, spec)
    require_model_spec(model, spec)
    observation = model.observation

    if threaded is None:
        threaded = model._resolve_threaded_data(None, None, None)
    ssp_data, template_data, ztable_data = threaded

    if line_set is None:
        line_set = batched_line_set(model)
    free = {
        k: v for k, v in params.items() if k != "redshift" and not k.startswith(_ELINE_AMP_PREFIX)
    }
    fixed = {**dict(model.spec.get_fixed_values()), "redshift": obs.z}
    if spec.n_sfh_edges:
        fixed[RUNTIME_SFH_BIN_EDGES_KEY] = obs.sfh_bin_edges_gyr
    state = model._predict_state_scaled(
        free,
        fixed_values=fixed,
        ssp_data=ssp_data,
        template_data=template_data,
        ztable_data=ztable_data,
        observables_only=True,
    )
    full = model.spec.resolve_mirrors({**fixed, **free})

    z = obs.z
    if spec.has_foreground:
        screen = foreground_rest_transmission(
            state.wave,
            z,
            obs.ebmv_mw,
            model.spec.foreground_rv,
            model.spec.foreground_law,
        )
        state = state.with_(derived=state.derived.with_(foreground_transmission=screen))
    dl_cm = jnp.asarray(luminosity_distance(z)).reshape(())
    sed_rest = state.sed_intrinsic
    wave_rest = state.wave
    igm_trans = combine_observed_transmission(
        state.derived.get("igm_transmission", None), state.derived.get("foreground_transmission")
    )

    out: dict[str, jax.Array] = {}
    if spec.has_phot:
        if bool(model._approx.get("wave_precomp")):
            # The per-galaxy joint kernel (SEDModel._forward, mixed_phot_lut) projects
            # photometry through the same LUT call beside its exact spectrum.
            lut_obs = observation.predict_via_precomp(state, full, observables_type=None)
            out["phot_fnu"] = lut_obs["phot_fnu"]
        else:
            out["phot_fnu"] = project_photometry(state, full, observation.photometry, dl_cm=dl_cm)
    else:
        out["phot_fnu"] = jnp.zeros((0,))

    line_treatment = observation.line_treatment
    spec_fnu = project_spectrum_kernel_split(
        state,
        sed_rest,
        igm_trans,
        wave_rest,
        obs.wave,
        z,
        dl_cm,
        **_spectrum_kwargs(model, spec, obs, full, ssp_data),
    )
    if line_set is not None and line_treatment.mode == "fitted":
        amps = jnp.asarray([params[nm] for nm in line_set.amplitude_names])
        spec_fnu = spec_fnu + batched_eline_design(model, spec, line_set, obs, full) @ amps
    out["spec_fnu"] = spec_fnu * obs.pix_mask
    if line_treatment.mode == "marginalized" and line_treatment.prior_type == "model":
        derived = state.derived
        out["log_line_lums_attenuated"] = derived.get(
            "log_line_lums_attenuated", derived.get("log_line_lums")
        )
    return out


def _curve(ssp_data):
    """SSP library resolution curve as in ``predict_observables_jit``, or ``None``."""
    curve_kms = ssp_data.ssp_resolution_kms
    return (ssp_data.ssp_wave, curve_kms) if curve_kms is not None else None


def _banded_operator(spec: SpectroBatchSpec, obs: SpectroBatch):
    """The banded resolution operator for this galaxy, or ``None`` off the banded path."""
    if spec.grid_kind != "banded":
        return None
    return BandedMatrix(offsets=np.asarray(spec.offsets), data=obs.r_data)


def make_batched_predict(
    model, spec: SpectroBatchSpec, chunk_size: int = GALAXY_CHUNK_SIZE
) -> Callable[[dict, SpectroBatch], dict[str, jax.Array]]:
    """Return a function mapping a batch of parameters and observations, in galaxy chunks.

    Parameters
    ----------
    model : SEDModel
        Template model (see :func:`check_template_model`).
    spec : SpectroBatchSpec
        Static bucket key shared by every galaxy the function will receive. Its
        ``conserving`` flag is used for every galaxy.
    chunk_size : int, optional
        Galaxies per compiled chunk [galaxies]. Default 32. Peak memory scales with
        the chunk: each galaxy holds one ``(n_age, n_wave)`` per-age cube, about
        ``n_age * n_wave * 8`` bytes [bytes].

    Returns
    -------
    callable
        ``f(params, batch)``: ``params`` is a dict whose leaves have a leading
        batch axis ``B``, ``batch`` is a :class:`SpectroBatch` with that axis.
        Returns the dict of :func:`predict_batched_observables`, with a leading ``B``.

    Notes
    -----
    **JIT-compatible**: each chunk is one jitted ``vmap`` kernel, driven from
    Python through :func:`tengri.utils.batching.vmap_chunked`; one compile per
    ``spec`` and per chunk shape. The batch and parameter arrays are traced.
    The template's component chain is built here, outside the trace, so that
    the first call does not build it inside ``jit``.
    """
    model = batched_template(model, spec)
    check_template_model(model)
    require_model_spec(model, spec)
    threaded = model.threaded_template_inputs()
    line_set = batched_line_set(model)

    def one(pair):
        p, o = pair
        return predict_batched_observables(model, p, o, spec, threaded=threaded, line_set=line_set)

    mapped = vmap_chunked(one, chunk_size=chunk_size)

    def predict(params: dict, batch: SpectroBatch) -> dict[str, jax.Array]:
        return mapped((params, batch))

    return predict
