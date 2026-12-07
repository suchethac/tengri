# SPDX-License-Identifier: BSD-3-Clause
"""Spectroscopic observation configuration.

Declarative specification of the spectroscopic instrument: wavelength grid,
resolution profile, LSF settings, calibration polynomial, and emission-line
marginalization. Includes factory methods for common instruments.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tengri._cache_keys import (
    KeyPolicy,
    array_key,
    content,
    derive_key,
    exclude,
)
from tengri.observation.banded import (
    BandedMatrix,
    banded_cholesky,
    banded_to_dense,
    dense_to_banded,
)
from tengri.observation.calibration_segments import (
    CAL_PRIORS,
    check_cal_scale_prior,
    segment_ids,
    window_mask,
)
from tengri.observation.constants import ELINE_BROAD_RETIRED, ELINE_MODES
from tengri.observation.spectrum import first_invalid_wavelength
from tengri.parameters.priors import Distribution, Gaussian
from tengri.utils.wave_unit import check_wavelength_plausible, to_angstrom

if TYPE_CHECKING:
    from tengri.observation.line_list import LineList


#: Frozen form of ``eline_kinematics``: ``(group, lines, add)`` per group, hashable.
KinematicGroups = tuple[tuple[str, tuple[str, ...], bool], ...]


def _kinematics_as_mapping(
    kinematics: Mapping[str, Mapping] | KinematicGroups,
) -> dict[str, dict]:
    """Return ``eline_kinematics`` as ``{group: {"lines": [...], "add": bool}}``.

    Accepts the user's mapping or the frozen tuple :class:`Spectroscopy` stores.
    """
    if isinstance(kinematics, tuple):
        return {g: {"lines": list(lines), "add": add} for g, lines, add in kinematics}
    return {str(g): dict(spec) for g, spec in kinematics.items()}


def _x1d_flux_to_cgs(values: np.ndarray, unit: str | None, wave_aa: np.ndarray) -> np.ndarray:
    """Convert one x1d flux column from its TUNIT to erg/s/cm2/Hz (#3544).

    Parameters
    ----------
    values : ndarray, shape (n_pix,)
        Column values in ``unit``.
    unit : str or None
        The column's TUNIT. None or empty is refused.
    wave_aa : ndarray, shape (n_pix,)
        Wavelength [Angstrom], used to convert F_lambda units per pixel.

    Returns
    -------
    ndarray, shape (n_pix,)
        Spectral flux density [erg/s/cm2/Hz].

    Raises
    ------
    ValueError
        If the unit is missing or astropy cannot convert it to a flux density.
    """
    import astropy.units as u

    if not unit:
        raise ValueError("x1d flux column has no TUNIT; cannot tell its flux unit")
    try:
        quantity = values * u.Unit(unit)
        return quantity.to_value(
            u.erg / u.s / u.cm**2 / u.Hz,
            equivalencies=u.spectral_density(wave_aa * u.AA),
        )
    except ValueError as exc:
        raise ValueError(f"x1d flux unit {unit!r} is not convertible to erg/s/cm2/Hz") from exc


@dataclasses.dataclass(frozen=True)
class Spectroscopy:
    """Spectroscopic observation configuration.

    Parameters
    ----------
    wave_obs : jnp.ndarray
        Observed-frame wavelength grid [Angstrom], shape ``(n_pix,)``, unless
        ``wave_unit`` states otherwise.
    wave_unit : str, optional
        Unit of ``wave_obs`` at construction: ``"AA"`` (default; ``"angstrom"``
        is equivalent), ``"nm"``, ``"um"`` or ``"micron"``, case-insensitive.
        Converted to Angstrom once, here; the stored ``wave_obs`` is always
        Angstrom. Frequency (``"Hz"``, ``"kHz"``, ``"MHz"``, ``"GHz"``) and energy
        (``"eV"``, ``"keV"``) units are accepted, but they reverse the order, so a
        flux and error array must be reversed with ``wave_obs``. A range wholly
        below 0.01 Å or above 3e11 Å is refused with ``ValueError``. A range wholly
        in 100-1340 Å warns when the unit is Angstrom. Not a field: it is not stored
        on the instance.
    wave_obs_segment_sizes : tuple[int, ...] or None
        Pixel counts for each camera segment. Multi-camera spectrographs
        (e.g., DESI) concatenate camera grids that overlap at seams;
        segment sizes enable per-camera monotonicity checks while allowing
        wavelength overlaps between cameras. Default: None.
    resolution : float, jnp.ndarray, or None
        Spectral resolution ``R = lambda / delta_lambda``.
        Scalar for constant R, per-pixel array for wavelength-dependent,
        or None to skip LSF convolution. Default: None.
    sigma_lib_kms : float
        SSP library velocity dispersion [km/s] to subtract in quadrature
        when applying the LSF. Default: 70.0 (MILES).
    lsf_n_bins : int
        Number of bins for piecewise constant approximation of
        variable-R LSF convolution. Default: 16.
    resample : {"auto", "point", "conserving"}
        How the model is turned into pixel values (#2530). ``"point"``
        interpolates the model at each pixel center; ``"conserving"`` takes the
        mean of the model over the pixel (the integral between the midpoints
        of neighboring pixel centers, divided by the width); ``"auto"``
        takes the mean where some pixel is wider than the model-grid
        interval it lies in and the point sample otherwise. The decision is
        made once, before tracing, in the model's rest frame at the fixed
        redshift (the lowest redshift of the prior when redshift is free).
        Default: ``"auto"``.
    calibration_order : int
        Order of multiplicative Chebyshev calibration polynomial.
        0 = no calibration (default). Order N adds N free params
        (``cal_c1``, ..., ``cal_cN``) with ``Gaussian(0, 0.1)`` priors.
    calibration_segments : tuple[int, ...], ndarray or None
        Camera segments of the calibration multiplier: the pixel count of each
        segment (for example ``wave_obs_segment_sizes``) or one integer id per
        pixel, the ids being ``0 .. n_seg - 1``. Each segment gets its own free
        scale in the analytic calibration marginal. Default: None (the multiplier
        is ``1 + sum_j a_j T_j``).
    cal_prior : {"gaussian", "scale_free"}
        Prior on the calibration coefficients in the analytic marginal.
        ``"gaussian"`` is ``N(0, sigma^2)`` on the tilt and ``N(1, sigma^2)`` on each
        segment scale; ``"scale_free"`` is flat in data-flux units. Default:
        ``"gaussian"``.
    cal_scale_prior : tuple[float, float] or None
        ``(log10_center, sigma_dex)`` of a log-normal prior on the mean calibration
        multiplier ``q`` over the window. ``q`` becomes one extra sampled latent,
        ``cal_log_q = ln q``. A Gaussian in ``q`` itself at 0.3 dex would put 7 % of
        its mass at ``q < 0`` and much more on the high side, which is why the
        log-normal is the form. Default: None.
    cal_scale_window : tuple[float, float] or None
        ``(lo, hi)`` [Angstrom] inside the grid over which ``q`` is averaged.
        Default: None, every fitted pixel of the segment that contains the r band's
        effective wavelength (6231 Angstrom). Needs ``cal_scale_prior``.
    eline_prior_sigma : float
        Width ``w`` [data units] of the zero-mean Gaussian prior on each emission-line
        amplitude that is marginalized. The marginal is exact at that finite width, not the
        improper-prior limit, so each constrained line lowers the evidence by about
        ``ln w`` nats; compare the evidences of models with different numbers of
        marginalized lines only at the same width. Default: 100.0.
    eline_mode : str
        Emission line fitting mode. One of:

        - ``"off"``: No emission line fitting (default).
        - ``"marginalized"``: Analytically marginalize line amplitudes
          (recommended for spectroscopic fitting).
        - ``"fitted"``: Line amplitudes as free MCMC parameters.

        Default: ``"off"``.

        **Retired mode:** ``"fixed"`` was accepted but unused; pass ``"off"`` instead.
    eline_catalog : LineList or None
        Line catalog. ``None`` falls back to ``LineList.default_13()`` for
        Use ``LineList.default_optical()`` for
        FastSpecFit parity. Default: None.
    eline_prior_type : str
        Prior type for line amplitudes. One of ``"flat"`` (uninformative) or
        ``"cloudy"`` (CLOUDY-grid-interpolated), or ``"model"`` (a Gaussian centered on the
        model's own attenuated line luminosity, on the per-galaxy and the batched path).
        Default: ``"flat"``.
    eline_prior_width_dex : float
        Prior scatter in dex for the ``"cloudy"`` and ``"model"`` priors. Default: 0.3.
    eline_fix_doublets : bool
        Enforce atomic physics doublet ratios. Default: True.
    eline_broad : bool
        Retired; ``True`` raises. Use ``eline_kinematics`` with ``"add": True``.
    eline_broad_fwhm_min_kms : float
        Unused; kept so existing configurations load.
    eline_kinematics : mapping or None
        Kinematic groups, ``{group: {"lines": [names], "add": bool}}``. Every line
        of a group shares ``eline_sigma_kms_<group>`` and
        ``eline_delta_v_kms_<group>``; lines named in no group keep
        ``eline_sigma_kms`` and ``eline_delta_v_kms``. ``"add": True`` gives the
        named lines a second component with its own amplitude (a broad component).
        See :meth:`LineList.with_kinematics`. Default: None (one group).
    nebular_lines : bool
        Whether the predicted spectrum carries the nebular emission lines.
        ``True`` (default) projects the full ``sed_nebular``. ``False`` drops
        the lines from ``spec_fnu`` and keeps the nebular continuum, for a
        likelihood that models the lines itself; photometry is unchanged.
        Needs a Cue nebular component built with
        ``neb={"type": "cue", "publish_line_fraction": True}`` and dust that
        republishes the reddened ``sed_nebular`` (``two_component``,
        ``age_binned``, or no dust). Default: True.
    covariance : jnp.ndarray, BandedMatrix or None
        Spectral covariance matrix, a dense array of shape ``(n_pix, n_pix)`` or a
        symmetric :class:`~tengri.observation.banded.BandedMatrix`. When provided, the
        likelihood whitens the residual with the Cholesky factor of the covariance
        instead of dividing by per-pixel sigma. A banded matrix, and a dense matrix
        whose entries beyond a half-bandwidth below a quarter of ``n_pix`` are zero to
        1e-12 of the largest variance, is factored once at construction into a banded
        lower factor (:func:`~tengri.observation.banded.banded_cholesky`). Any other
        dense matrix is inverted once. Default: None (diagonal noise).

    Returns
    -------
    Spectroscopy
        Spectroscopy instance with covariance matrix inverted and metadata set.

    Attributes
    ----------
    wave_obs : ndarray, shape (n_pix,)
        Observed-frame wavelength grid [Angstrom].
    resolution : float, ndarray, or None
        Spectral resolution.
    sigma_lib_kms : float
        SSP library velocity dispersion [km/s].
    lsf_n_bins : int
        Number of LSF approximation bins.
    calibration_order : int
        Chebyshev polynomial order.
    eline_prior_sigma : float
        Emission line prior width.
    eline_mode : str
        Emission line fitting mode.
    eline_catalog : LineList or None
        Emission line catalog.
    eline_prior_type : str
        Prior type for line marginalization.
    eline_prior_width_dex : float
        Prior scatter [dex].
    eline_fix_doublets : bool
        Whether to enforce doublet ratios.
    eline_broad : bool
        Whether broad AGN component is enabled.
    eline_broad_fwhm_min_kms : float
        Minimum broad component FWHM [km/s].
    nebular_lines : bool
        Whether ``spec_fnu`` carries the nebular emission lines.
    covariance : ndarray, shape (n_pix, n_pix), BandedMatrix or None
        Spectral covariance matrix.
    chol_data : ndarray, shape (p + 1, n_pix) or None
        Bands of the lower Cholesky factor of a banded covariance.
    chol_offsets : tuple of int or None
        Diagonal offsets ``(0, -1, ..., -p)`` of the factor.

    Notes
    -----
    A frozen dataclass that encapsulates spectroscopic instrument metadata,
    including wavelength grid, resolution profile, calibration strategy,
    and emission-line fitting configuration. Factors a banded covariance, or
    inverts a dense one, at initialization for efficient likelihood evaluation.
    Used by SEDModel to configure spectral prediction and by the inference
    engine to set up calibration priors.

    **Pixel values.** A pixel records the mean of the spectrum over its edges.
    A point sample equals that mean only where the model is smooth across the
    pixel; for a Gaussian line of sigma = 1 Angstrom in 2 Angstrom pixels it
    reads 13.7 % high at the line center, and an unresolved line 166 % high.
    The pixel mean of the model is exact for a model that is linear between
    its nodes and is continuous, with a continuous derivative in redshift.
    In the pixel-mean modes the kinematic and Gaussian instrument broadening
    act on the model grid and the mean over the pixel is taken last; a banded
    resolution matrix acts on the pixels. The point mode resamples first. What a point
    sample leaves wrong on pixels wider than the model grid, as a fraction of
    the line peak: 3-13 % for 2 Angstrom pixels (up to 40 % for narrow lines),
    17-100 % for a prism (R = 100), and 2-33 % in integrated line flux.

    **Other codes.** BAGPIPES resamples its model spectrum onto the observed
    pixels with SpectRes, a flux-conserving bin integral
    (``bagpipes/models/model_galaxy.py``, ``spectres.spectres``); with a
    resolution curve it first resamples onto a grid oversampled by 4 per
    resolution FWHM, disperses there, and integrates onto the pixels last.
    Prospector
    smooths the model on its own grid and then interpolates at the pixel
    wavelengths (``sedpy.smoothing.smoothspec`` with ``outwave``, called from
    ``prospect/models/sedmodel.py``), a point sample. SpectRes: Carnall (2017),
    arXiv:1705.05165.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri import Spectroscopy
    >>> wave = jnp.linspace(4000.0, 9000.0, 500)
    >>> spec = Spectroscopy(wave_obs=wave, resolution=1000.0)
    >>> spec.n_pixels
    500

    """

    wave_obs: jnp.ndarray = dataclasses.field(hash=False)
    resolution: float | jnp.ndarray | None = dataclasses.field(default=None, hash=False)
    sigma_lib_kms: float = 70.0
    lsf_n_bins: int = 16
    calibration_order: int = 0
    resample: str = "auto"
    eline_prior_sigma: float = 100.0
    eline_mode: str = "off"
    eline_catalog: object | None = dataclasses.field(default=None, hash=False)
    eline_prior_type: str = "flat"
    eline_prior_width_dex: float = 0.3
    eline_fix_doublets: bool = True
    eline_broad: bool = False
    eline_broad_fwhm_min_kms: float = 500.0
    #: ``{group: {"lines": [...], "add": bool}}``; stored as a hashable tuple.
    eline_kinematics: Mapping[str, Mapping] | KinematicGroups | None = None
    nebular_lines: bool = True
    covariance: jnp.ndarray | BandedMatrix | None = dataclasses.field(default=None, hash=False)
    resolution_matrix: object | None = dataclasses.field(default=None, hash=False)
    wave_obs_segment_sizes: tuple[int, ...] | None = dataclasses.field(default=None, hash=False)
    calibration_segments: object | None = dataclasses.field(default=None, hash=False)
    cal_prior: str = "gaussian"
    cal_scale_prior: tuple[float, float] | None = None
    cal_scale_window: tuple[float, float] | None = None
    #: Unit of ``wave_obs`` at construction [AA | angstrom | nm | um | micron].
    #: Init-only: ``wave_obs`` is converted to Angstrom here and stored in Angstrom.
    wave_unit: dataclasses.InitVar[str] = "AA"

    def __post_init__(self, wave_unit: str) -> None:
        # Convert once, at ingestion, before any check reads the numbers as Angstrom.
        # Angstrom input is returned as the same object, so it is not re-wrapped.
        w_in = np.asarray(self.wave_obs, dtype=np.float64)
        w_aa = to_angstrom(w_in, wave_unit)
        if w_aa is not w_in:
            object.__setattr__(self, "wave_obs", jnp.asarray(w_aa))

        # Validate wave_obs first (finite, positive, monotonic)
        w = np.asarray(self.wave_obs, dtype=np.float64)

        # Validate segment sizes early (if provided, before checking monotonicity)
        if self.wave_obs_segment_sizes is not None:
            self._validate_segment_sizes(w)

        # Check if entirely descending (applies regardless of segments)
        if len(w) > 1 and np.all(np.diff(w) < 0.0):
            raise ValueError(
                "wave_obs is descending; reverse wave_obs and the matching flux and error arrays."
            )

        result = first_invalid_wavelength(w)
        if result is not None:
            idx, reason = result
            if reason == "non-finite":
                raise ValueError(f"wave_obs contains non-finite value at index {idx}: {w[idx]}")
            elif reason == "non-positive":
                raise ValueError(f"wave_obs must be strictly positive; index {idx} is {w[idx]}")
            elif reason == "non-increasing":
                # Check per-segment monotonicity if segments are provided
                if self.wave_obs_segment_sizes is not None:
                    self._validate_segments_monotonicity(w)
                else:
                    # No segments: report global monotonicity error
                    raise ValueError(
                        f"wave_obs must be strictly increasing; index {idx} "
                        f"({w[idx]}) >= index {idx + 1} ({w[idx + 1]})"
                    )

        check_wavelength_plausible(
            w, "spectrum", source="Spectroscopy wave_obs", wave_unit=wave_unit
        )

        # Validate other fields
        if self.calibration_order < 0:
            raise ValueError(
                f"calibration_order must be non-negative, got {self.calibration_order}"
            )

        self._validate_calibration_options(w)

        if self.eline_mode not in ELINE_MODES:
            if self.eline_mode == "fixed":
                raise ValueError(
                    f"eline_mode='fixed' is no longer supported. "
                    f"Pass 'off' for no emission line fitting, or "
                    f"'marginalized'/'fitted' for the analysis modes. "
                    f"Valid modes: {ELINE_MODES}"
                )
            else:
                raise ValueError(
                    f"eline_mode must be one of {ELINE_MODES}, got {self.eline_mode!r}"
                )

        if self.eline_broad:
            raise ValueError(ELINE_BROAD_RETIRED)
        if self.eline_kinematics is not None:
            groups = _kinematics_as_mapping(self.eline_kinematics)
            # Validate against the catalog now, so a bad group fails at construction.
            self._base_catalog().with_kinematics(groups)
            has_added = any(spec.get("add", False) for spec in groups.values())
            if has_added and self.eline_prior_type != "flat":
                raise ValueError(
                    f"eline_prior_type={self.eline_prior_type!r} centers each line's "
                    "amplitude on a predicted flux, which has no share for a second "
                    "component ('add': True in eline_kinematics); use "
                    "eline_prior_type='flat'"
                )
            frozen = tuple(
                (g, tuple(spec.get("lines", ())), bool(spec.get("add", False)))
                for g, spec in groups.items()
            )
            object.__setattr__(self, "eline_kinematics", frozen)

        _valid_resample = ("point", "conserving", "auto")
        if self.resample not in _valid_resample:
            raise ValueError(f"resample must be one of {_valid_resample}, got {self.resample!r}")

        if self.resolution is not None and not isinstance(self.resolution, (int, float)):
            res_arr = jnp.asarray(self.resolution)
            if res_arr.ndim > 0 and res_arr.shape[0] != len(self.wave_obs):
                raise ValueError(
                    f"resolution array length {res_arr.shape[0]} does not match "
                    f"wave_obs length {len(self.wave_obs)}"
                )

        self._set_up_covariance(len(self.wave_obs))

        # Validate resolution matrix
        if self.resolution_matrix is not None:
            data = jnp.asarray(self.resolution_matrix.data)
            if data.shape[1] != len(self.wave_obs):
                raise ValueError(
                    f"resolution_matrix has {data.shape[1]} columns but wave_obs "
                    f"has length {len(self.wave_obs)}"
                )

    def _validate_calibration_options(self, w: np.ndarray) -> None:
        """Validate the segment layout, prior kind, fiber-fraction prior and window."""
        if self.cal_prior not in CAL_PRIORS:
            raise ValueError(f"cal_prior must be one of {CAL_PRIORS}, got {self.cal_prior!r}")
        prior = check_cal_scale_prior(self.cal_scale_prior)
        object.__setattr__(self, "cal_scale_prior", prior)
        ids = (
            None
            if self.calibration_segments is None
            else segment_ids(self.calibration_segments, int(w.shape[0]))
        )
        if self.cal_scale_window is not None and prior is None:
            raise ValueError("cal_scale_window needs cal_scale_prior")
        if prior is not None:
            window_mask(w, ids, self.cal_scale_window)

    @property
    def segment_ids(self) -> np.ndarray | None:
        """Per-pixel calibration segment id, or None without ``calibration_segments``.

        Returns
        -------
        ndarray of int, shape (n_pix,), or None
            Id of the camera segment of every pixel, in ``range(n_cal_segments)``.

        Notes
        -----
        ``calibration_segments`` takes the per-segment pixel counts (for example
        ``wave_obs_segment_sizes``) or one integer id per pixel. Build-time NumPy
        property, not JIT-compatible.
        """
        if self.calibration_segments is None:
            return None
        return segment_ids(self.calibration_segments, int(self.wave_obs.shape[0]))

    @property
    def n_cal_segments(self) -> int:
        """Number of calibration segments; 0 without ``calibration_segments``."""
        ids = self.segment_ids
        return 0 if ids is None else int(ids.max()) + 1

    def _validate_segment_sizes(self, w: np.ndarray) -> None:
        """Validate segment size structure.

        Parameters
        ----------
        w : ndarray, shape (n,)
            The wavelength grid [Angstrom].

        Raises
        ------
        ValueError
            If segment sizes are invalid.
        """
        if self.wave_obs_segment_sizes is None:
            return

        seg_sizes = self.wave_obs_segment_sizes

        # Validate segment sizes: all >= 1
        for i, size in enumerate(seg_sizes):
            if size < 1:
                raise ValueError(f"wave_obs_segment_sizes[{i}] must be >= 1, got {size}")

        # Validate segment sizes sum to len(wave_obs)
        total_size = sum(seg_sizes)
        if total_size != len(w):
            raise ValueError(
                f"sum(wave_obs_segment_sizes)={total_size} does not match len(wave_obs)={len(w)}"
            )

    def _validate_segments_monotonicity(self, w: np.ndarray) -> None:
        """Check that wave_obs is strictly increasing within each segment.

        Multi-camera spectrographs (e.g., DESI) concatenate camera grids that may
        overlap at seams. Segment sizes specify the pixel count of each camera.
        This validator enforces strict monotonicity within each camera's grid while
        allowing overlaps between cameras.

        Parameters
        ----------
        w : ndarray, shape (n,)
            The wavelength grid [Angstrom] (concatenated camera grids).

        Raises
        ------
        ValueError
            If monotonicity is violated within a segment.
        """
        if self.wave_obs_segment_sizes is None:
            return

        seg_sizes = self.wave_obs_segment_sizes
        boundaries = np.cumsum(seg_sizes)

        # Check monotonicity within each segment using the shared predicate
        start = 0
        for seg_idx, seg_end in enumerate(boundaries):
            w_seg = w[start:seg_end]

            result = first_invalid_wavelength(w_seg)
            if result is not None and result[1] == "non-increasing":
                # Translate segment-relative index back to global index
                idx, _ = result
                abs_idx = start + idx
                pixel_range = f"pixels {start}–{seg_end - 1}"
                raise ValueError(
                    f"wave_obs segment {seg_idx} ({pixel_range}) must be strictly "
                    f"increasing; index {abs_idx} ({w[abs_idx]}) >= "
                    f"index {abs_idx + 1} ({w[abs_idx + 1]})"
                )

            start = seg_end

    # ── Properties ────────────────────────────────────────────────

    @property
    def n_pixels(self) -> int:
        """Number of spectral pixels.

        Returns
        -------
        int
            Number of wavelength grid points.

        Notes
        -----
        Read-only property; computed from the length of ``wave_obs``.

        """
        return len(self.wave_obs)

    def resolve_conserving(self, wave_rest_model, z_ref: float = 0.0, wave_obs=None) -> bool:
        """Resolve the ``resample`` mode to a flux-conserving flag (#1166, #2530).

        ``"point"`` maps to ``False`` and ``"conserving"`` to ``True``. ``"auto"``
        returns ``True`` when, anywhere in the overlap of the pixels and the
        model, a pixel is wider than the model-grid interval it falls in: there
        a point sample skips model structure that the pixel integral keeps.
        Where every pixel is at least as fine as the model the two modes agree
        to the interpolation error of the model itself, so the decision is
        made per pixel, not from a median spacing that a grid with a coarse
        and a fine region would hide. Every path that turns a model into
        pixels calls this one function, so they cannot disagree.

        The decision is evaluated in the model's rest frame: the observed pixels
        are divided by ``1 + z_ref``. It is a pure-Python decision made once
        before tracing, so the forward branch stays static.

        Parameters
        ----------
        wave_rest_model : array_like, shape (n_wave,)
            Rest-frame model wavelength grid [Angstrom], increasing.
        z_ref : float, optional
            Redshift at which observed pixels are mapped to the rest frame.
            Pass the fixed redshift, or the lowest redshift of the prior when
            redshift is free (the coarsest rest-frame pixels). Default 0.0.
        wave_obs : array_like, shape (n_pix,), optional
            Pixel grid actually being evaluated, when it is not the configured
            one. A traced grid cannot be inspected and the configured grid is
            used instead. Default ``None`` (the configured grid).

        Returns
        -------
        bool
            Whether to use the flux-conserving resample.

        Raises
        ------
        ValueError
            If ``resample="conserving"`` on a pixel grid that is not strictly
            increasing (overlapping camera seams); the bin integral needs bin
            edges that increase. ``"auto"`` point-samples such a grid.
        """
        grid = self.wave_obs if wave_obs is None or _is_traced(wave_obs) else wave_obs
        return resolve_resample_mode(self.resample, grid, wave_rest_model, z_ref)

    def _set_up_covariance(self, n: int) -> None:
        """Factor a banded covariance, or invert a dense one, and store the result."""
        factor, inverse = None, None
        cov = self.covariance
        if isinstance(cov, BandedMatrix):
            if np.shape(cov.data)[1] != n:
                raise ValueError(
                    f"covariance has {np.shape(cov.data)[1]} columns but wave_obs has length {n}"
                )
            factor = banded_cholesky(cov)
        elif cov is not None:
            dense = jnp.asarray(cov)
            if dense.shape != (n, n):
                raise ValueError(
                    f"covariance shape {dense.shape} does not match expected ({n}, {n})"
                )
            banded = dense_to_banded(np.asarray(dense))
            if banded is None:
                inverse = jnp.linalg.inv(dense)
            else:
                factor = banded_cholesky(banded)
        object.__setattr__(self, "_chol", factor)
        object.__setattr__(self, "_cov_inv", inverse)

    @property
    def has_covariance(self) -> bool:
        """Whether a full covariance matrix is configured.

        Returns
        -------
        bool
            True if covariance matrix is present.

        Notes
        -----
        Read-only property; determined at initialization.

        """
        return self.covariance is not None

    @property
    def has_resolution_matrix(self) -> bool:
        """Whether a banded instrument resolution matrix is configured (#1163).

        Returns
        -------
        bool
            True if a :class:`~tengri.observation.banded.BandedMatrix` is set,
            in which case it replaces the Gaussian ``apply_lsf`` in projection
            (the DESI/PFS spectro-perfectionism convention; Bolton & Schlegel
            2010).

        Notes
        -----
        Read-only property; determined at initialization.
        """
        return self.resolution_matrix is not None

    @property
    def chol_data(self) -> jnp.ndarray | None:
        """Bands of the lower Cholesky factor of a banded covariance, or None.

        Returns
        -------
        ndarray, shape (p + 1, n_pix) or None
            ``data[k, i] = L[i, i - k]`` [data units], or None when the covariance is
            absent or dense and not banded.
        """
        return None if self._chol is None else self._chol.data

    @property
    def chol_offsets(self) -> tuple[int, ...] | None:
        """Diagonal offsets ``(0, -1, ..., -p)`` of :attr:`chol_data`, or None."""
        if self._chol is None:
            return None
        return tuple(int(k) for k in np.asarray(self._chol.offsets).ravel())

    @property
    def has_banded_covariance(self) -> bool:
        """Whether the covariance is held as a banded Cholesky factor."""
        return self._chol is not None

    @property
    def cov_inv(self) -> jnp.ndarray | None:
        """Inverse covariance matrix, or None.

        Returns
        -------
        ndarray or None
            Inverse covariance matrix, shape ``(n_pix, n_pix)``, or None
            if diagonal noise is assumed.

        Notes
        -----
        Read-only. A dense, non-banded covariance is inverted at construction. A
        banded covariance is inverted here on each call; the likelihoods use the
        banded factor and never read it.
        """
        if self._cov_inv is not None:
            return self._cov_inv
        if self._chol is None:
            return None
        cov = self.covariance
        dense = banded_to_dense(cov) if isinstance(cov, BandedMatrix) else np.asarray(cov)
        return jnp.linalg.inv(jnp.asarray(dense))

    def cache_key(self) -> tuple:
        """Return a hashable cache key for this spectroscopy configuration.

        Returns
        -------
        tuple
            Cache key derived from configuration attributes.

        Notes
        -----
        Covariance matrix shape is keyed by content only (grid size fixes the likelihood).
        Covariance values move the key since two same-shaped matrices with different
        values must not share a compiled kernel.
        """
        resolution_matrix_key = None
        if self.resolution_matrix is not None:
            # BandedMatrix has offsets and data; the spectrum projector closes over
            # both, so two matrices with the same shape but different values must not
            # share a kernel. Key the offsets and the data array by its full content.
            offsets = self.resolution_matrix.offsets
            data = self.resolution_matrix.data
            resolution_matrix_key = (array_key(offsets), array_key(data))

        tail = ()
        if resolution_matrix_key is not None:
            tail = (("resolution_matrix", resolution_matrix_key),)
        if self._chol is not None:
            tail = (
                *tail,
                ("covariance_factor", (self.chol_offsets, tuple(self._chol.data.shape))),
            )
        elif self.covariance is not None:
            tail = (*tail, ("covariance_dense", tuple(np.shape(self.covariance))))

        return derive_key(self, _SPECTROSCOPY_CACHE_KEY_POLICY, tail=tail)

    @property
    def has_lsf(self) -> bool:
        """Whether LSF convolution is configured.

        Returns
        -------
        bool
            True if resolution profile is specified.

        Notes
        -----
        Read-only property; determines whether LSF convolution is applied
        in the forward model.

        """
        return self.resolution is not None

    @property
    def has_calibration(self) -> bool:
        """Whether a calibration polynomial is configured.

        Returns
        -------
        bool
            True if calibration order is > 0.

        Notes
        -----
        Read-only property; determines whether calibration coefficients
        are registered as free parameters.

        """
        return self.calibration_order > 0

    @property
    def has_eline_fitting(self) -> bool:
        """True if emission lines are being fit (marginalized or fitted mode).

        Returns
        -------
        bool
            True if eline_mode is "marginalized" or "fitted".

        Notes
        -----
        Read-only property; determines whether emission line amplitudes are
        treated as free parameters or analytically marginalized.

        """
        return self.eline_mode in ("marginalized", "fitted")

    @property
    def effective_catalog(self) -> object:
        """Return the catalog, falling back to default_13() if not set.

        Returns
        -------
        LineList
            The active line catalog (either explicitly configured or default).

        Notes
        -----
        Provides convenient fallback logic: if eline_catalog is None,
        automatically returns the default 13-line catalog.

        """
        catalog = self._base_catalog()
        if self.eline_kinematics:
            return catalog.with_kinematics(_kinematics_as_mapping(self.eline_kinematics))
        return catalog

    def _base_catalog(self) -> LineList:
        """The configured catalog before kinematic groups, or ``LineList.default_13()``."""
        from tengri.observation.line_list import LineList

        if self.eline_catalog is None:
            return LineList.default_13()
        if not isinstance(self.eline_catalog, LineList):
            raise TypeError(
                f"eline_catalog must be a LineList, got {type(self.eline_catalog).__name__}"
            )
        return self.eline_catalog

    # ── Parameter helpers ─────────────────────────────────────────

    def get_calibration_params(self) -> dict[str, Distribution]:
        """Return Parameters entries for calibration polynomial.

        Returns
        -------
        dict[str, Distribution]
            Mapping of calibration coefficient names (``cal_c1``, ..., ``cal_cN``)
            to ``Gaussian(0, 0.1)`` priors, plus ``cal_log_q`` (the log of the mean
            multiplier, a Gaussian from ``cal_scale_prior``) when that is set. Empty
            dict if ``calibration_order == 0`` and ``cal_scale_prior`` is None.

        Notes
        -----
        Called by ``Observation.get_all_params()`` to register observation-level
        parameters with the inference engine. Each coefficient has a weak
        Gaussian prior centered at 0 in log space (unity in linear space).

        """
        params = {f"cal_c{i + 1}": Gaussian(0.0, 0.1) for i in range(self.calibration_order)}
        if self.cal_scale_prior is not None:
            center, sigma_dex = self.cal_scale_prior
            params["cal_log_q"] = Gaussian(math.log(10.0) * center, math.log(10.0) * sigma_dex)
        return params

    def calibration_coeffs(self, params) -> jnp.ndarray | None:
        """Extract calibration coefficients from parameter dict.

        Returns
        -------
        ndarray, shape (calibration_order,), or None
            Chebyshev polynomial coefficients ``[c_1, c_2, ..., c_N]``,
            extracted from ``params["cal_c1"]``, ..., ``params["cal_cN"]``.
            Returns ``None`` when ``calibration_order == 0``.

        Notes
        -----
        Keys are constructed with the same f-string shape as
        :meth:`get_calibration_params` to prevent drift.

        """
        if self.calibration_order == 0:
            return None
        return jnp.asarray([params[f"cal_c{i + 1}"] for i in range(self.calibration_order)])

    @property
    def calibration_wave_range(self):
        """Wavelength range anchoring the calibration polynomial to [-1, 1].

        Returns
        -------
        tuple of scalar
            ``(wave_min, wave_max)`` [Angstrom] of the configured ``wave_obs``.

        Notes
        -----
        **JIT-compatible**: yes. The bounds are returned as JAX scalars, never
        Python floats: ``Spectroscopy`` is a pytree, so ``wave_obs`` is a tracer
        inside ``predict_observables_jit`` and ``float()`` on it would raise
        ``ConcretizationTypeError``. They are only ever consumed arithmetically
        (by :func:`~tengri.observation.calibration.calibration_polynomial`), so
        tracers are fine.

        The polynomial is normalized to the *configured instrument* grid, not to
        whatever grid a caller passes, so a given ``cal_cN`` keeps the same
        meaning when the model is evaluated on a custom ``wave_obs``.

        """
        return (self.wave_obs.min(), self.wave_obs.max())

    # ── Instrument factories ──────────────────────────────────────

    @staticmethod
    def _from_resolution(
        wave_obs: jnp.ndarray,
        resolution: float | jnp.ndarray | None,
        sigma_lib_kms: float = 70.0,
        calibration_order: int = 0,
        **kwargs,
    ) -> Spectroscopy:
        """Shared constructor for instrument factories.

        Parameters
        ----------
        wave_obs : ndarray, shape (n_pix,)
            Observed-frame wavelength grid [Angstrom], or in ``wave_unit``.
        resolution : float, ndarray, or None
            Spectral resolution ``R = lambda / delta_lambda``. Scalar for
            constant R, per-pixel array for wavelength-dependent, or None
            to skip LSF convolution.
        sigma_lib_kms : float, optional
            SSP library velocity dispersion to subtract in quadrature [km/s].
            Default: 70.0 (MILES standard).
        calibration_order : int, optional
            Order of multiplicative Chebyshev calibration polynomial.
            Default: 0 (no calibration).
        **kwargs
            Additional keyword arguments passed to ``Spectroscopy.__init__``.

        Returns
        -------
        Spectroscopy
            Configured spectroscopy object with all parameters set.

        Notes
        -----
        Internal helper used by instrument-specific factories (``nirspec_prism``,
        ``nirspec_g140m``, ``constant_r``). Not intended for direct public use.

        """
        return Spectroscopy(
            wave_obs=jnp.asarray(wave_obs),
            resolution=resolution,
            sigma_lib_kms=sigma_lib_kms,
            calibration_order=calibration_order,
            **kwargs,
        )

    @staticmethod
    def nirspec_prism(wave_obs: jnp.ndarray, *, wave_unit: str = "AA", **kwargs) -> Spectroscopy:
        """JWST NIRSpec PRISM: variable R ~ 30-330 (Jakobsen+2022).

        Parameters
        ----------
        wave_obs : ndarray, shape (n_pix,)
            Observed-frame wavelength grid [Angstrom], or in ``wave_unit``.
        wave_unit : str, optional
            Unit of ``wave_obs``: ``"AA"`` (default), ``"nm"``, ``"um"``, ``"micron"``
            or ``"angstrom"``, case-insensitive. Converted to Angstrom before the
            resolution law is evaluated.
        **kwargs
            Additional keyword arguments passed to ``Spectroscopy``.

        Returns
        -------
        Spectroscopy
            Configured NIRSpec PRISM spectroscopy with wavelength-dependent
            resolution.

        Notes
        -----
        Applies wavelength-dependent resolution appropriate for NIRSpec's
        PRISM mode. Resolution varies from R~30 in the red to R~330 in
        the blue (Jakobsen et al. 2022).

        """
        from tengri.observation.spectrum import nirspec_prism_resolution

        wave_jax = jnp.asarray(to_angstrom(jnp.asarray(wave_obs), wave_unit))
        resolution = nirspec_prism_resolution(wave_jax / 1e4)
        return Spectroscopy._from_resolution(wave_jax, resolution, **kwargs)

    @staticmethod
    def nirspec_g140m(wave_obs: jnp.ndarray, *, wave_unit: str = "AA", **kwargs) -> Spectroscopy:
        """JWST NIRSpec G140M: roughly constant R ~ 1000.

        Parameters
        ----------
        wave_obs : ndarray, shape (n_pix,)
            Observed-frame wavelength grid [Angstrom], or in ``wave_unit``.
        wave_unit : str, optional
            Unit of ``wave_obs``: ``"AA"`` (default), ``"nm"``, ``"um"``, ``"micron"``
            or ``"angstrom"``, case-insensitive. Converted to Angstrom before the
            resolution law is evaluated.
        **kwargs
            Additional keyword arguments passed to ``Spectroscopy``.

        Returns
        -------
        Spectroscopy
            Configured NIRSpec G140M spectroscopy with approximately constant
            resolution R~1000.

        Notes
        -----
        Applies wavelength-dependent resolution for NIRSpec's medium-resolution
        G140M mode. Resolution is approximately constant at R~1000 across
        the wavelength range.

        """
        from tengri.observation.spectrum import nirspec_g140m_resolution

        wave_jax = jnp.asarray(to_angstrom(jnp.asarray(wave_obs), wave_unit))
        resolution = nirspec_g140m_resolution(wave_jax / 1e4)
        return Spectroscopy._from_resolution(wave_jax, resolution, **kwargs)

    @staticmethod
    def constant_r(
        wave_obs: jnp.ndarray, R: float, *, wave_unit: str = "AA", **kwargs
    ) -> Spectroscopy:
        """Constant-resolution spectrograph.

        Parameters
        ----------
        wave_obs : ndarray, shape (n_pix,)
            Observed-frame wavelength grid [Angstrom], or in ``wave_unit``.
        R : float
            Spectral resolution ``R = lambda / delta_lambda`` (constant across
            all wavelengths, dimensionless).
        wave_unit : str, optional
            Unit of ``wave_obs``: ``"AA"`` (default), ``"nm"``, ``"um"``, ``"micron"``
            or ``"angstrom"``, case-insensitive. Converted to Angstrom before the
            resolution law is evaluated.
        **kwargs
            Additional keyword arguments passed to ``Spectroscopy``.

        Returns
        -------
        Spectroscopy
            Configured spectrograph with constant wavelength-independent
            resolution.

        Notes
        -----
        Convenient factory for instruments with wavelength-independent
        spectral resolution, such as low-resolution JWST NIRSpec PRISM
        approximations or ideal spectrographs.

        """
        wave_aa = to_angstrom(jnp.asarray(wave_obs), wave_unit)
        return Spectroscopy._from_resolution(wave_aa, float(R), **kwargs)

    @classmethod
    def desi_like(
        cls,
        wave_obs: jnp.ndarray,
        resolution: float = 2500.0,
        *,
        wave_unit: str = "AA",
        **kwargs,
    ) -> Spectroscopy:
        """DESI-like spectroscopic configuration with full line fitting.

        Pre-configured with:

        - ~40-line optical catalog (FastSpecFit parity)
        - Marginalized emission lines with CLOUDY priors
        - Doublet constraints enabled
        - Calibration polynomial order 3

        Parameters
        ----------
        wave_obs : ndarray, shape (n_pix,)
            Observed-frame wavelength grid [Angstrom], or in ``wave_unit``.
        resolution : float, optional
            Spectral resolution ``R = lambda / delta_lambda`` (dimensionless).
            Default: 2500 (DESI standard).
        wave_unit : str, optional
            Unit of ``wave_obs``: ``"AA"`` (default), ``"nm"``, ``"um"``, ``"micron"``
            or ``"angstrom"``, case-insensitive. Converted to Angstrom before the
            resolution law is evaluated.
        **kwargs
            Additional keyword arguments passed to ``Spectroscopy``.

        Returns
        -------
        Spectroscopy
            Fully configured spectroscopy for DESI-like emission-line fitting
            with all standard settings pre-applied.

        Notes
        -----
        This configuration mirrors DESI's optical spectroscopy capabilities,
        including marginalized emission line amplitudes with CLOUDY-based
        priors and atomic physics constraints. Suitable for large spectroscopic
        surveys of emission-line galaxies.

        """
        from tengri.observation.line_list import LineList

        return cls(
            wave_obs=wave_obs,
            wave_unit=wave_unit,
            resolution=resolution,
            calibration_order=3,
            eline_mode="marginalized",
            eline_catalog=LineList.default_optical(),
            eline_prior_type="cloudy",
            eline_fix_doublets=True,
            **kwargs,
        )

    # ── FITS I/O factories ────────────────────────────────────────

    @classmethod
    def from_jwst_x1d(
        cls,
        fits_path: str,
        *,
        ext: int | str = 1,
        resolution: float | jnp.ndarray | None = None,
        **kwargs,
    ) -> tuple[Spectroscopy, jnp.ndarray, jnp.ndarray]:
        """Load from a JWST x1d/x1dints FITS spectrum.

        Reads WAVELENGTH (µm), FLUX and FLUX_ERROR from the specified extension
        and converts to tengri internal units (Angstrom, erg/s/cm²/Hz). Each flux
        column is converted from its own TUNIT (Jy, µJy, nJy, or F_λ units).

        Parameters
        ----------
        fits_path : str
            Path to the x1d FITS file.
        ext : int or str
            FITS extension containing the spectrum table. Default: 1.
        resolution : float, ndarray, or None
            Spectral resolution override.  If None, the ``GRATING`` header keyword
            selects ``PRISM`` or ``G140M``; any other grating needs an explicit
            ``resolution=``. Default: None.
            Additional keyword arguments passed to ``Spectroscopy``.

        Returns
        -------
        tuple[Spectroscopy, ndarray, ndarray]
            ``(spec_config, flux_obs, flux_err)`` where flux values are in
            erg/s/cm²/Hz and wavelengths in Angstrom.

        Raises
        ------
        ValueError
            If a flux column has no TUNIT or one astropy cannot convert, or if
            ``resolution`` is None and the grating has no built-in LSF.

        Notes
        -----
        Requires ``astropy``.  NaN pixels are masked by setting their
        error to infinity.

        Unit conversions:

        - Wavelength: µm → Å (×10⁴)
        - Flux: the column's TUNIT → erg/s/cm²/Hz, via ``astropy.units``

        """
        from astropy.io import fits as pyfits

        with pyfits.open(fits_path) as hdul:
            data = hdul[ext].data
            header = hdul[ext].header if hasattr(hdul[ext], "header") else {}
            primary_header = hdul[0].header

            wave_um = np.asarray(data["WAVELENGTH"], dtype=np.float64)
            flux_raw = np.asarray(data["FLUX"], dtype=np.float64)
            err_raw = np.asarray(data["FLUX_ERROR"], dtype=np.float64)
            flux_unit = data.columns["FLUX"].unit
            err_unit = data.columns["FLUX_ERROR"].unit

        wave_aa = wave_um * 1e4
        flux_cgs = jnp.asarray(_x1d_flux_to_cgs(flux_raw, flux_unit, wave_aa))
        err_cgs = jnp.asarray(_x1d_flux_to_cgs(err_raw, err_unit, wave_aa))

        nan_mask = ~(jnp.isfinite(flux_cgs) & jnp.isfinite(err_cgs) & (err_cgs > 0.0))
        err_cgs = jnp.where(nan_mask, jnp.inf, err_cgs)
        flux_cgs = jnp.where(nan_mask, 0.0, flux_cgs)

        if resolution is None:
            grating = str(header.get("GRATING", primary_header.get("GRATING", ""))).upper()
            if "PRISM" in grating:
                from tengri.observation.spectrum import nirspec_prism_resolution

                resolution = nirspec_prism_resolution(wave_um)
            elif "G140M" in grating:
                from tengri.observation.spectrum import nirspec_g140m_resolution

                resolution = nirspec_g140m_resolution(wave_um)
            else:
                raise ValueError(
                    f"no built-in LSF for GRATING={grating!r}; pass resolution= "
                    "(a float R or a per-pixel array) to from_jwst_x1d"
                )

        spec = cls._from_resolution(jnp.asarray(wave_aa), resolution, **kwargs)
        return spec, flux_cgs, err_cgs

    @classmethod
    def from_fits(
        cls,
        fits_path: str,
        *,
        wave_col: str = "WAVELENGTH",
        flux_col: str = "FLUX",
        err_col: str = "FLUX_ERROR",
        wave_unit_aa: float = 1.0,
        flux_unit_cgs: float = 1.0,
        ext: int | str = 1,
        resolution: float | jnp.ndarray | None = None,
        **kwargs,
    ) -> tuple[Spectroscopy, jnp.ndarray, jnp.ndarray]:
        """Load from a generic FITS binary table spectrum.

        Parameters
        ----------
        fits_path : str
            Path to the FITS file.
        wave_col : str
            Column name for wavelength. Default: ``"WAVELENGTH"``.
        flux_col : str
            Column name for flux. Default: ``"FLUX"``.
        err_col : str
            Column name for flux error. Default: ``"FLUX_ERROR"``.
        wave_unit_aa : float
            Multiplicative factor to convert wavelength column to Angstrom.
            E.g., 1e4 for µm input. Default: 1.0 (already Å). This is a scale
            factor read from the file's header, not a unit name; to state a unit
            name for a raw array, pass ``wave_unit=`` to the ``Spectroscopy``
            constructor instead.
        flux_unit_cgs : float
            Multiplicative factor to convert flux column to erg/s/cm²/Hz.
            E.g., 1e-29 for µJy. Default: 1.0 (already CGS).
        ext : int or str
            FITS extension. Default: 1.
        resolution : float, ndarray, or None
            Spectral resolution. Default: None.
            Additional keyword arguments passed to ``Spectroscopy``.

        Returns
        -------
        tuple[Spectroscopy, ndarray, ndarray]
            ``(spec_config, flux_obs, flux_err)`` in Angstrom and CGS.

        Notes
        -----
        Requires ``astropy``.  Generic reader for any FITS binary table
        spectrum.  For JWST x1d files, prefer ``from_jwst_x1d`` which
        handles unit conversion and resolution auto-detection.

        """
        from astropy.io import fits as pyfits

        with pyfits.open(fits_path) as hdul:
            data = hdul[ext].data
            wave_raw = jnp.asarray(data[wave_col], dtype=jnp.float64)
            flux_raw = jnp.asarray(data[flux_col], dtype=jnp.float64)
            err_raw = jnp.asarray(data[err_col], dtype=jnp.float64)

        wave_aa = wave_raw * wave_unit_aa
        flux_cgs = flux_raw * flux_unit_cgs
        err_cgs = err_raw * flux_unit_cgs

        nan_mask = ~(jnp.isfinite(flux_cgs) & jnp.isfinite(err_cgs) & (err_cgs > 0.0))
        err_cgs = jnp.where(nan_mask, jnp.inf, err_cgs)
        flux_cgs = jnp.where(nan_mask, 0.0, flux_cgs)

        spec = cls._from_resolution(wave_aa, resolution, **kwargs)
        return spec, flux_cgs, err_cgs

    # ── Summary ───────────────────────────────────────────────────

    def summary(self) -> str:
        """Return a one-line summary of the spectroscopy configuration.

        Returns
        -------
        str
            Comma-separated summary (e.g., "500 pixels, R=2500, eline=marginalized").
            Includes pixel count, resolution, calibration order, emission-line mode,
            and covariance info.

        Notes
        -----
        Used for logging and diagnostics. Provides a compact, human-readable
        representation of the instrument configuration. Intended for display to users,
        not for programmatic parsing.

        """
        parts = [f"{self.n_pixels} pixels"]
        if self.has_lsf:
            if isinstance(self.resolution, (int, float)):
                parts.append(f"R={self.resolution:.0f}")
            else:
                r_arr = jnp.asarray(self.resolution)
                parts.append(f"R={float(r_arr.min()):.0f}-{float(r_arr.max()):.0f}")
        if self.has_calibration:
            parts.append(f"cal order={self.calibration_order}")
        if self.eline_mode != "off":
            parts.append(f"eline={self.eline_mode}")
        if self.has_covariance:
            parts.append("cov_matrix")
        return ", ".join(parts)


def resolve_resample_mode(mode: str, wave_obs, wave_rest_model, z_ref: float = 0.0) -> bool:
    """Resolve a ``resample`` mode to a flux-conserving flag (#2530).

    The single decision behind :meth:`Spectroscopy.resolve_conserving` and every
    other path that turns a model into pixels without a ``Spectroscopy``.

    Parameters
    ----------
    mode : {"point", "conserving", "auto"}
        Resample mode.
    wave_obs : array_like, shape (n_pix,)
        Observed-frame pixel centers [Angstrom].
    wave_rest_model : array_like, shape (n_wave,)
        Rest-frame model wavelength grid [Angstrom], increasing.
    z_ref : float, optional
        Redshift at which the pixels are mapped to the rest frame. Default 0.0.

    Returns
    -------
    bool
        Whether to use the flux-conserving bin integral.

    Raises
    ------
    ValueError
        If ``mode`` is unknown, or ``"conserving"`` is requested on a pixel grid
        that is not strictly increasing (``"auto"`` point-samples such a grid).
    """
    if mode not in ("point", "conserving", "auto"):
        raise ValueError(f"resample must be one of ('point', 'conserving', 'auto'), got {mode!r}")
    if mode == "point":
        return False
    w_obs = np.asarray(wave_obs, dtype=np.float64)
    increasing = bool(np.all(np.diff(w_obs) > 0.0))
    if mode == "auto" and not increasing:
        # Overlapping camera seams have no pixel edges to integrate between:
        # "auto" point-samples such a grid, "conserving" refuses it below.
        return False
    if mode == "conserving":
        conserving = True
    else:
        conserving = _pixels_coarser_than_model(
            w_obs / (1.0 + float(z_ref)), np.asarray(wave_rest_model, dtype=np.float64)
        )
    if conserving and not increasing:
        raise ValueError(
            f"resample={mode!r} selects the flux-conserving bin integral, which needs a "
            "strictly increasing pixel grid, but wave_obs decreases where segments "
            "overlap. Use resample='point' (#2530)."
        )
    return conserving


def _is_traced(x) -> bool:
    """Whether ``x`` is a JAX tracer (a value that cannot be inspected before tracing)."""
    return isinstance(x, jax.core.Tracer)


def static_redshift(z) -> float:
    """Return ``z`` as a Python float, or 0.0 when it is traced (#2530).

    The resample decision is made before tracing, so a traced redshift cannot
    enter it; the lowest redshift (the coarsest rest-frame pixels) is the
    conservative stand-in.

    Parameters
    ----------
    z : float or array_like
        Redshift, concrete or traced.

    Returns
    -------
    float
        ``float(z)``, or 0.0 for a tracer or a non-scalar.
    """
    try:
        return float(z)
    except TypeError:
        return 0.0


def _pixels_coarser_than_model(wave_rest_pix, wave_rest_model) -> bool:
    """Whether any pixel in the overlap is wider than the model interval under it.

    Parameters
    ----------
    wave_rest_pix : ndarray, shape (n_pix,)
        Pixel centers in the model's rest frame [Angstrom].
    wave_rest_model : ndarray, shape (n_wave,)
        Model wavelength grid [Angstrom], increasing.

    Returns
    -------
    bool
        True if some pixel (edge to edge, the midpoints between neighboring
        centers) is wider than the model-grid interval containing its center.
    """
    if wave_rest_pix.size < 2 or wave_rest_model.size < 2:
        return False
    mid = 0.5 * (wave_rest_pix[1:] + wave_rest_pix[:-1])
    lo = wave_rest_pix[0] - 0.5 * (wave_rest_pix[1] - wave_rest_pix[0])
    hi = wave_rest_pix[-1] + 0.5 * (wave_rest_pix[-1] - wave_rest_pix[-2])
    width = np.abs(np.diff(np.concatenate([[lo], mid, [hi]])))
    inside = (wave_rest_pix >= wave_rest_model[0]) & (wave_rest_pix <= wave_rest_model[-1])
    if not np.any(inside):
        return False
    idx = np.clip(
        np.searchsorted(wave_rest_model, wave_rest_pix, side="right") - 1,
        0,
        wave_rest_model.size - 2,
    )
    return bool(np.any(width[inside] > np.diff(wave_rest_model)[idx][inside]))


_SPECTROSCOPY_CACHE_KEY_POLICY: KeyPolicy = {
    "wave_obs": content("wavelength grid is baked into the resampling program"),
    "resolution": content("spectral resolution affects LSF convolution"),
    "sigma_lib_kms": content("SSP library dispersion affects LSF deconvolution"),
    "lsf_n_bins": content("number of bins in LSF approximation affects accuracy"),
    "calibration_order": content("calibration polynomial order adds free parameters"),
    "resample": content("resample mode (point vs conserving) changes the integral"),
    "eline_prior_sigma": content("emission line prior width affects marginalization"),
    "eline_mode": content("emission line fitting mode changes the likelihood"),
    "eline_catalog": content("emission line catalog determines which lines to fit"),
    "eline_prior_type": content(
        "emission line prior type (flat vs cloudy) affects marginalization"
    ),
    "eline_prior_width_dex": content("emission line prior width in dex affects marginalization"),
    "eline_fix_doublets": content("doublet ratio constraints affect the likelihood"),
    "eline_broad": content("broad component option affects line fitting model"),
    "eline_broad_fwhm_min_kms": content("minimum broad FWHM affects the fit model"),
    "eline_kinematics": content("kinematic groups set the line widths, offsets and components"),
    "nebular_lines": content("dropping the nebular lines changes the predicted spectrum"),
    "covariance": exclude(
        "per-galaxy data: keyed through the tail by factor offsets and shape; "
        "values are a runtime input"
    ),
    "_chol": exclude("banded Cholesky factor, derived in __post_init__"),
    "resolution_matrix": exclude("keyed through the tail with full data content"),
    "_cov_inv": exclude("precomputed inverse of covariance, derived in __post_init__"),
    "calibration_segments": content("segment scales add calibration columns to the marginal"),
    "cal_prior": content("scale-free vs Gaussian coefficient prior changes the likelihood"),
    "cal_scale_prior": content("the fiber-fraction prior adds a latent and conditions the block"),
    "cal_scale_window": content("the window sets which pixels define the mean multiplier"),
    "wave_obs_segment_sizes": exclude(
        "per-camera segment validation; does not change predictions"
    ),
}


# ── Wavelength grid builder ──────────────────────────────────────


def build_wavelength_grid(
    resolution_fn: callable,
    wave_min_aa: float,
    wave_max_aa: float,
    n_pix_per_resel: float = 2.5,
) -> jnp.ndarray:
    """Build an optimal wavelength grid from an instrument resolution profile.

    Steps through wavelength space with pixel spacing matched to the local
    resolution element: Δλ = λ / (n_pix_per_resel · R(λ)).

    Parameters
    ----------
    resolution_fn : callable
        Function R(wave_um) → spectral resolution, where wave_um is in
        micrometers.  Must accept and return arrays.  Use e.g.
        ``nirspec_prism_resolution`` or ``nirspec_g140m_resolution``.
    wave_min_aa : float
        Minimum wavelength [Å].
    wave_max_aa : float
        Maximum wavelength [Å].
    n_pix_per_resel : float
        Number of pixels per resolution element (Nyquist = 2.0).
        Default: 2.5 (slight oversampling for interpolation safety).

    Returns
    -------
    ndarray, shape (n_pix,)
        Wavelength grid in Angstrom, non-uniformly spaced to match the
        instrument resolution.

    Notes
    -----
    Not JIT-compatible (uses a Python while-loop to build the grid).

    The grid construction follows the CIGALE ``new_wavegrid`` approach
    (Jakobsen+2022 convention of ~2.2 pixels per resolution element for
    NIRSpec PRISM). Here we allow the user to set this via ``n_pix_per_resel``.

    Examples
    --------
    >>> from tengri.observation.spectrum import nirspec_prism_resolution
    >>> grid = build_wavelength_grid(nirspec_prism_resolution, 6000.0, 53000.0)
    >>> grid.shape[0]  # ~400-600 pixels depending on sampling

    """
    import numpy as np

    wave_list = [wave_min_aa]
    while wave_list[-1] < wave_max_aa:
        lam = wave_list[-1]
        lam_um = lam / 1e4
        r_local = float(resolution_fn(jnp.array([lam_um]))[0])
        r_local = max(r_local, 1.0)
        step = lam / (n_pix_per_resel * r_local)
        wave_list.append(lam + step)

    grid = np.array(wave_list, dtype=np.float64)
    grid = grid[grid <= wave_max_aa]
    return jnp.asarray(grid)


# ── Wavelength masking ────────────────────────────────────────────


def apply_wavelength_mask(
    noise: jnp.ndarray,
    wave_obs: jnp.ndarray,
    mask_ranges: list[tuple[float, float]],
) -> jnp.ndarray:
    """Mask spectral regions by setting noise to infinity.

    Masked pixels are effectively removed from the likelihood (chi2
    contribution → 0). Returns a new array, does not mutate the input.

    Parameters
    ----------
    noise : ndarray, shape (n_pix,)
        Per-pixel 1-sigma noise [flux units].
    wave_obs : ndarray, shape (n_pix,)
        Observed-frame wavelength grid [Angstrom].
    mask_ranges : list[tuple[float, float]]
        Wavelength ranges to mask [Angstrom]. Each ``(lo, hi)`` pair
        defines a region where ``lo <= wave <= hi`` is masked.

    Returns
    -------
    ndarray, shape (n_pix,)
        Copy of ``noise`` with masked pixels set to ``inf``. Pixels in
        masked wavelength ranges have noise = infinity.

    Notes
    -----
    Immutable operation: returns a new array without modifying the input.
    Masked pixels contribute zero to the likelihood due to infinite noise.
    Useful for excluding sky emission lines, detector artifacts, or other
    unreliable spectral regions from inference.

    Examples
    --------
    Mask the 5577 Å sky line and a detector gap::

        noise_masked = apply_wavelength_mask(
            noise,
            wave_obs,
            mask_ranges=[(5560, 5590), (7580, 7680)],
        )

    """
    noise = jnp.array(noise)
    wave_obs = jnp.array(wave_obs)
    for lo, hi in mask_ranges:
        in_range = (wave_obs >= lo) & (wave_obs <= hi)
        noise = jnp.where(in_range, jnp.inf, noise)
    return noise


# ── Deprecated alias, removed in tengri v1.0 ─────────────────────
