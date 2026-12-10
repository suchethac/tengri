# SPDX-License-Identifier: BSD-3-Clause
"""Analytical emission-line marginalization for spectral fitting.

When fitting spectra, individual emission-line amplitudes are nuisance
parameters.  Rather than sampling them, we analytically marginalize them
out of the likelihood under a Gaussian prior, following the approach in
Prospector (Johnson et al. 2021).

Given observed data *d*, a continuum model *m*, noise *sigma*, and a
design matrix *G* whose columns are Gaussian line profiles, the model
with free line amplitudes is::

    model = m + G @ a

The marginalized log-likelihood integrates out *a* analytically:

    ln L_marg = -0.5 * (chi2_marg + prior_penalty - log_det_correction)

where chi2_marg accounts for the improvement from fitting lines, and the
prior penalty and determinant correction come from the Gaussian prior on
line amplitudes.

All functions are pure JAX, JIT-compatible, and differentiable w.r.t.
the continuum model (enabling gradient-based inference of physical
parameters).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tengri.observation.banded import BandedMatrix
from tengri.observation.eline_catalog import (
    DEFAULT_LINE_NAMES,  # noqa: F401, re-exported for convenience
    DEFAULT_LINE_WAVELENGTHS,  # noqa: F401, re-exported for convenience
)
from tengri.observation.line_list import blend_span
from tengri.observation.linear_marginal import marginalize_linear_nuisance
from tengri.utils.physics_constants import C_AA, C_KM_S, GAUSSIAN_FWHM_PER_SIGMA
from tengri.utils.scale import diag_gaussian_log_normalization, log10_four_pi_dl2

# ── Public API ────────────────────────────────────────────────────


@jax.jit
def _build_eline_design_matrix_jitted(
    wave_obs: jnp.ndarray,
    line_wavelengths: jnp.ndarray,
    spectral_resolution: jnp.ndarray,
    redshift: float,
    eline_sigma_kms: jnp.ndarray,
    eline_delta_v_kms: jnp.ndarray,
) -> jnp.ndarray:
    """Gaussian line profiles, one column per line; per-line arrays of shape ``(n_lines,)``."""

    def _single_column(lam_rest, resolution_j, sigma_j, delta_v_j):
        """Build a normalized Gaussian profile for a single emission line."""
        lam_obs = lam_rest * (1.0 + redshift)
        lam_center = lam_obs + lam_obs * delta_v_j / C_KM_S
        sigma_inst = lam_obs / (GAUSSIAN_FWHM_PER_SIGMA * resolution_j)
        sigma_vel = lam_obs * sigma_j / C_KM_S
        sigma = jnp.sqrt(sigma_inst**2 + sigma_vel**2)
        return jnp.exp(-0.5 * ((wave_obs - lam_center) / sigma) ** 2) / (
            jnp.sqrt(2.0 * jnp.pi) * sigma
        )

    # vmap over lines -> (n_lines, n_pix), then transpose -> (n_pix, n_lines)
    columns = jax.vmap(_single_column)(
        line_wavelengths, spectral_resolution, eline_sigma_kms, eline_delta_v_kms
    )
    return columns.T


def build_eline_design_matrix(
    wave_obs: jnp.ndarray,
    line_wavelengths: jnp.ndarray,
    spectral_resolution: float | jnp.ndarray,
    redshift: float,
    eline_sigma_kms: float | jnp.ndarray = 0.0,
    eline_delta_v_kms: float | jnp.ndarray = 0.0,
) -> jnp.ndarray:
    """Build the (n_pix, n_lines) Gaussian design matrix.

    Each column *j* is a normalized Gaussian profile centered at the
    redshifted line wavelength::

        G_j(lambda) = exp(-0.5 * ((lambda - lam_j*(1+z)) / sig_j)^2)
                      / (sqrt(2*pi) * sig_j)

    where ``sig_j = sqrt(sig_inst^2 + sig_vel^2)`` combines instrument
    resolution and intrinsic velocity broadening. The profile can also
    be offset by a velocity shift (eline_delta_v_kms).

    Parameters
    ----------
    wave_obs : array, shape (n_pix,)
        Observed-frame wavelength grid [Angstrom].
    line_wavelengths : array, shape (n_lines,)
        Rest-frame vacuum wavelengths of the lines [Angstrom].
    spectral_resolution : float or array, shape (n_lines,)
        Instrument spectral resolution R = lambda / delta_lambda
        [dimensionless]. An array gives each line its own resolution.
    redshift : float
        Source redshift [dimensionless].
    eline_sigma_kms : float or array, shape (n_lines,)
        Intrinsic velocity broadening [km/s]. Default 0. An array gives each
        line its own width (see :func:`line_kinematics`).
    eline_delta_v_kms : float or array, shape (n_lines,)
        Velocity offset from systemic [km/s]. Default 0. An array gives each
        line its own offset.

    Returns
    -------
    array, shape (n_pix, n_lines)
        Design matrix *G* [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, delegates to ``_build_eline_design_matrix_jitted``
    which is JIT-decorated. Differentiable w.r.t. all parameters.

    Each profile is normalized to unit integral (``int G_j dlam = 1``) to
    enable proper line amplitude marginalization in
    :func:`marginalize_emission_lines`.
    """
    n_lines = jnp.shape(line_wavelengths)[0]
    resolution, sigma_kms, delta_v_kms = (
        jnp.broadcast_to(jnp.asarray(value), (n_lines,))
        for value in (spectral_resolution, eline_sigma_kms, eline_delta_v_kms)
    )
    return _build_eline_design_matrix_jitted(
        wave_obs, line_wavelengths, resolution, redshift, sigma_kms, delta_v_kms
    )


def build_broad_design_matrix(
    wave_obs: jnp.ndarray,
    line_wavelengths: jnp.ndarray,
    spectral_resolution: float,
    redshift: float,
    broad_sigma_kms: float,
    eline_delta_v_kms: float = 0.0,
) -> jnp.ndarray:
    """Build design matrix for broad emission line component.

    Same as build_eline_design_matrix but uses broad_sigma_kms as the
    intrinsic velocity dispersion (typically 500-5000 km/s for AGN BLR).
    Instrument resolution is still added in quadrature.

    Parameters
    ----------
    wave_obs : array, shape (n_pix,)
        Observed-frame wavelength grid [Angstrom].
    line_wavelengths : array, shape (n_lines,)
        Rest-frame vacuum wavelengths of broad-line candidates [Angstrom].
    spectral_resolution : float
        Instrument spectral resolution R = lambda/delta_lambda
        [dimensionless].
    redshift : float
        Source redshift [dimensionless].
    broad_sigma_kms : float
        Broad component velocity dispersion [km/s]. Typical: 500–5000.
    eline_delta_v_kms : float
        Velocity offset of broad component from systemic [km/s]. Default 0.

    Returns
    -------
    array, shape (n_pix, n_lines)
        Broad-component design matrix G_broad [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, delegates to :func:`build_eline_design_matrix`
    and is itself JIT-decorated. Differentiable w.r.t. all parameters.

    Used for modeling broad AGN emission lines (e.g., broad H-alpha, H-beta)
    in conjunction with narrow lines from :func:`build_eline_design_matrix`.
    """
    # Delegate to build_eline_design_matrix with broad_sigma_kms as eline_sigma_kms
    return build_eline_design_matrix(
        wave_obs,
        line_wavelengths,
        spectral_resolution,
        redshift,
        eline_sigma_kms=broad_sigma_kms,
        eline_delta_v_kms=eline_delta_v_kms,
    )


# Apply JIT
build_broad_design_matrix = jax.jit(build_broad_design_matrix)


def apply_doublet_constraints(
    design_matrix: jnp.ndarray,
    constraint_matrix: jnp.ndarray,
) -> jnp.ndarray:
    """Apply doublet ratio constraints to the design matrix.

    Reduces the design matrix from shape ``(n_pix, n_lines)`` to
    ``(n_pix, n_independent)`` by enforcing fixed flux ratios between
    doublet pairs (e.g., [OIII] 5007/4959 = 2.98).

    Parameters
    ----------
    design_matrix : array, shape (n_pix, n_lines)
        Full design matrix with one column per emission line.
    constraint_matrix : array, shape (n_lines, n_independent)
        Constraint matrix from ``LineList.build_constraint_matrix()``.
        Encodes doublet ratios as a linear transformation.

    Returns
    -------
    array, shape (n_pix, n_independent)
        Constrained design matrix. Marginalizing over ``n_independent``
        amplitudes automatically enforces all doublet ratio constraints.

    Notes
    -----
    **JIT-compatible**: yes, pure matrix multiplication via ``jnp.dot``.

    Examples
    --------
    ::

        cat = LineList.default_optical()
        C = cat.build_constraint_matrix()
        G = build_eline_design_matrix(wave_obs, cat.wavelengths, R, z)
        G_eff = apply_doublet_constraints(G, C)  # (n_pix, n_independent)

    """
    return design_matrix @ constraint_matrix


def expand_constrained_amplitudes(
    a_hat: jnp.ndarray,
    a_cov: jnp.ndarray,
    constraint_matrix: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Expand independent amplitudes back to full line set.

    After marginalization with a constrained design matrix, the posterior
    amplitudes have shape ``(n_independent,)``. This function expands them
    back to ``(n_lines,)`` by applying the constraint matrix, giving the
    flux for every emission line including constrained doublet secondaries.

    Parameters
    ----------
    a_hat : array, shape (n_independent,)
        Posterior-mean amplitudes for the independent parameters.
    a_cov : array, shape (n_independent, n_independent)
        Posterior covariance for the independent parameters.
    constraint_matrix : array, shape (n_lines, n_independent)
        Constraint matrix from ``LineList.build_constraint_matrix()``.

    Returns
    -------
    a_hat_full : ndarray, shape (n_lines,)
        Amplitudes for all lines including constrained doublet secondaries
        [erg/s] or [erg/s/Angstrom] depending on line fitting context.
    a_cov_full : ndarray, shape (n_lines, n_lines)
        Full covariance, propagated through the constraint matrix:
        ``C @ a_cov @ C.T``.

    Notes
    -----
    **JIT-compatible**: yes, matrix multiplications via ``jnp.dot``.

    Examples
    --------
    ::

        G_eff = apply_doublet_constraints(G, C)
        ln_l, a_hat_ind, a_cov_ind = marginalize_emission_lines(resid, noise, G_eff)
        a_hat_full, a_cov_full = expand_constrained_amplitudes(a_hat_ind, a_cov_ind, C)

    """
    a_hat_full = constraint_matrix @ a_hat
    a_cov_full = constraint_matrix @ a_cov @ constraint_matrix.T
    return a_hat_full, a_cov_full


class UnitLinePrior(NamedTuple):
    """Unit-normal form of a Gaussian line prior, as returned by :func:`unit_line_prior`.

    Attributes
    ----------
    design : ndarray, shape (n_pix, n_lines)
        Design matrix with each column multiplied by its prior width.
    prior_mean : ndarray, shape (n_lines,)
        Prior mean of the unit coefficients, ``mu / w``.
    prior_precision : ndarray, shape (n_lines, n_lines)
        Identity: the unit coefficients carry a unit normal prior.
    scale : ndarray, shape ()
        Coefficient scale that keeps the whitened design at order unity.
    """

    design: jnp.ndarray
    prior_mean: jnp.ndarray
    prior_precision: jnp.ndarray
    scale: jnp.ndarray


def unit_line_prior(
    design: jnp.ndarray,
    prior_width: jnp.ndarray,
    *,
    noise: jnp.ndarray,
    pix_mask: jnp.ndarray | None = None,
    prior_mean: jnp.ndarray | None = None,
) -> UnitLinePrior:
    r"""Rewrite a Gaussian line prior as a unit normal on rescaled amplitudes.

    Each line amplitude is written as :math:`a_j = w_j\, a''_j` with
    :math:`a''_j \sim \mathcal{N}(\mu_j / w_j, 1)`. The line model :math:`G a` becomes
    :math:`G\,\mathrm{diag}(w)\, a''`, with no separate :math:`G\mu` term, so the design
    is the column-scaled matrix and the prior mean is carried by ``prior_mean``. By the
    determinant lemma, the marginal over :math:`a''` under this unit-normal prior equals
    the marginal over :math:`a` under :math:`\mathcal{N}(\mu, \mathrm{diag}(w^2))`
    exactly, and the normalization offset of that marginal is
    :math:`-\sum_j \ln w_j`. The prior precision :math:`1/w_j^2` is never formed,
    which matters in float32 at F_nu scale, where :math:`w_j \sim 10^{-21}` makes
    :math:`1/w_j^2` overflow.

    Parameters
    ----------
    design : array_like, shape (n_pix, n_lines)
        Design matrix :math:`G` [data units per line-amplitude unit].
    prior_width : scalar or array_like, shape (n_lines,)
        Prior standard deviation :math:`w_j` of each amplitude [data units]. A scalar
        applies to every line (the flat-prior case).
    noise : array_like, shape (n_pix,)
        Per-pixel noise standard deviation :math:`\sigma_i` [data units]. Sets the
        scale.
    pix_mask : array_like, shape (n_pix,), optional
        Pixel mask :math:`w_i \in \{0, 1\}`. Masked pixels are left out of the scale.
        Default: all ones.
    prior_mean : array_like, shape (n_lines,), optional
        Prior mean :math:`\mu_j` of each amplitude [data units]. Default: zeros.

    Returns
    -------
    UnitLinePrior
        ``(design, prior_mean, prior_precision, scale)`` for
        :func:`~tengri.observation.linear_marginal.marginalize_linear_nuisance`. The
        design is :math:`G\,\mathrm{diag}(w)`, and the prior is on the width-scaled
        coefficients :math:`a''_j = a_j / w_j`: the mean is :math:`\mu_j / w_j` and the
        precision is one, so :math:`E[a''_j] = \mu_j / w_j` and
        :math:`\mathrm{Var}[a''_j] = 1`. The primitive's ``coef_hat`` is :math:`a''`,
        and the amplitudes are :math:`a = w\, a''`.

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp`` operations.

    **Gradient-safe**: yes, with respect to ``design``, ``prior_width``, ``noise`` and
    ``prior_mean``. The scale is the geometric mean of ``noise`` over the unmasked
    pixels divided by the largest entry of the width-scaled design, so the whitened
    design is order unity whatever the flux scale of ``design`` and ``prior_width``.
    The scale is held out of the gradient, as the value does not depend on it.

    **vmap**: yes over any leading batch axis.

    The scale :math:`s` is an exact change of variables: the marginal value does not
    depend on it, as :func:`~tengri.observation.linear_marginal.marginalize_linear_nuisance`
    documents. The per-galaxy wrapper and the batched path both call this helper, so a
    line prior is written in one form on both.

    Examples
    --------
    ::

        line = unit_line_prior(G, w, noise=sigma, prior_mean=mu)
        result = marginalize_linear_nuisance(
            data,
            model0,
            line.design,
            sigma=sigma,
            prior_mean=line.prior_mean,
            prior_precision=line.prior_precision,
            scale=line.scale,
        )
        a_hat = width * result.coef_hat  # amplitudes in data units

    """
    n_lines = design.shape[1]
    width = jnp.broadcast_to(jnp.atleast_1d(prior_width), (n_lines,))
    mean = jnp.zeros(n_lines, dtype=design.dtype) if prior_mean is None else prior_mean
    weight = jnp.ones_like(noise) if pix_mask is None else pix_mask
    log_noise_mean = jnp.sum(weight * jnp.log(noise)) / jnp.sum(weight)
    scaled_design = design * width
    # The whitened design is (G diag(w)) / sigma * s, so s must divide out the design
    # magnitude, not only the width: at F_nu scale G diag(w) / sigma is ~1e6 and an
    # s set by the width alone pushes its squares below the float32 range.
    design_max = jnp.max(jnp.abs(scaled_design))
    scale_design = jnp.where(design_max > 0, design_max, 1.0)
    return UnitLinePrior(
        design=scaled_design,
        prior_mean=mean / width,
        prior_precision=jnp.eye(n_lines, dtype=design.dtype),
        scale=jax.lax.stop_gradient(jnp.exp(log_noise_mean) / scale_design),
    )


class ModelLinePrior(NamedTuple):
    """Gaussian line prior centered on the model's own line prediction.

    Attributes
    ----------
    prior_mean : ndarray, shape (n_lines,)
        Model line amplitude :math:`\\mu_l` [data units]; zero for flat lines.
    prior_width : ndarray, shape (n_lines,)
        Prior standard deviation :math:`w\\,\\mu_l` [data units] of a Gaussian line; one
        for a flat line, whose unit coefficient carries no prior.
    gaussian : ndarray, shape (n_lines,)
        One where the line has a Gaussian prior, zero where it is flat.
    unit_mean : ndarray, shape (n_lines,), optional
        Prior mean in units of the prior width, :math:`\\mu_l/w_l = 1/(10^{\\Delta} - 1)`,
        formed without dividing two float32-scale amplitudes. When absent the ratio
        ``prior_mean / prior_width`` is used.
    """

    prior_mean: jnp.ndarray
    prior_width: jnp.ndarray
    gaussian: jnp.ndarray
    unit_mean: jnp.ndarray | None = None


def match_model_lines(
    model_wavelengths: np.ndarray,
    catalog_wavelengths: np.ndarray,
    tolerance_aa: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Index the model line matching each catalog line by vacuum wavelength.

    Parameters
    ----------
    model_wavelengths : array_like, shape (n_model,)
        Rest-frame vacuum wavelengths of the model's discrete line catalog [Angstrom].
    catalog_wavelengths : array_like, shape (n_lines,)
        Rest-frame vacuum wavelengths of the emission-line catalog [Angstrom].
    tolerance_aa : float, optional
        Largest wavelength separation that counts as a match [Angstrom]. Default 1.0.

    Returns
    -------
    match_index : ndarray, shape (n_lines,), int
        Index of the nearest model line for each catalog line (zero where unmatched).
    matched : ndarray, shape (n_lines,), bool
        True where a model line lies within ``tolerance_aa`` of the catalog line.

    Notes
    -----
    Runs in NumPy at build time. The result is a static map, so the Gaussian/flat split
    of the line prior is fixed by the catalog and is not a traced quantity.
    """
    model = np.asarray(model_wavelengths, dtype=np.float64).reshape(-1)
    catalog = np.asarray(catalog_wavelengths, dtype=np.float64).reshape(-1)
    if model.size == 0:
        return np.zeros(catalog.size, dtype=int), np.zeros(catalog.size, dtype=bool)
    separation = np.abs(catalog[:, None] - model[None, :])
    nearest = np.argmin(separation, axis=1)
    rows = np.arange(catalog.size)
    return nearest.astype(int), separation[rows, nearest] <= tolerance_aa


def model_line_match(model, catalog_wavelengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index the lines a model's nebular backend publishes against a catalog.

    Parameters
    ----------
    model : SEDModel
        Model whose nebular backend publishes a discrete line catalog (Cue).
    catalog_wavelengths : array_like, shape (n_lines,)
        Rest-frame vacuum wavelengths of the independent catalog lines [Angstrom].

    Returns
    -------
    match_index : ndarray, shape (n_lines,), int
        Index of the nearest published model line for each catalog line.
    matched : ndarray, shape (n_lines,), bool
        True where a published line lies within 1 Angstrom of the catalog line.

    Raises
    ------
    ValueError
        If the model has no nebular backend that publishes a line catalog.

    Notes
    -----
    Build-time NumPy function, not JIT-compatible. The per-galaxy likelihood and the
    batched likelihood both call it, so the Gaussian/flat split is one rule.
    """
    backend = getattr(model, "_nebular_backend", None)
    if backend is None or not hasattr(backend, "published_line_wavelengths"):
        raise ValueError(
            'eline_prior_type="model" needs a nebular backend that publishes a line '
            "catalog (cue); the model's line wavelengths are read from the backend."
        )
    return match_model_lines(backend.published_line_wavelengths(), catalog_wavelengths)


def line_foreground_transmission(
    catalog_wavelengths, redshift: float, ebmv_mw, rv, law: str
) -> jnp.ndarray:
    r"""Observed-frame Milky Way transmission at each catalog line.

    Parameters
    ----------
    catalog_wavelengths : array_like, shape (n_lines,)
        Rest-frame vacuum wavelengths of the catalog lines [Angstrom].
    redshift : float
        Source redshift [dimensionless].
    ebmv_mw : float or array_like
        Foreground reddening E(B-V) [mag].
    rv : float or array_like
        Total-to-selective extinction ratio R_V [dimensionless].
    law : str
        Foreground law, a key of
        :data:`~tengri.components.dust.foreground.FOREGROUND_LAWS`.

    Returns
    -------
    ndarray, shape (n_lines,)
        Transmission :math:`T_l` of the screen at :math:`\lambda_l (1+z)` [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes; ``law`` is static. **Gradient-safe**: yes, with respect to
    ``ebmv_mw`` and ``rv``. **Vmap-safe**: yes over ``ebmv_mw``.
    """
    from tengri.components.dust.foreground import foreground_transmission

    lam_obs = jnp.asarray(catalog_wavelengths) * (1.0 + redshift)
    return foreground_transmission(lam_obs, ebmv_mw, rv, law)


def model_line_prior(
    log_line_lums: jnp.ndarray,
    match_index: np.ndarray,
    matched: np.ndarray,
    catalog_wavelengths: np.ndarray,
    redshift: float,
    dl_cm: float,
    aperture_frac: float,
    width_dex: float,
    transmission: jnp.ndarray | None = None,
) -> ModelLinePrior:
    r"""Line amplitude prior centered on the model's attenuated line luminosity.

    The model's line luminosity :math:`L_l` [erg/s] is projected onto the spectrum's
    flux-density scale with the factor that the spectral projection applies to a line.
    The integrated observed flux of a line is :math:`L_l/(4\pi d_L^2)` [erg/s/cm^2], and
    :math:`\int F_\nu\,d\lambda = F_l\,\lambda_{\rm obs}^2/c` converts it to the
    amplitude of a unit-integral profile in data units [F_nu Angstrom]. The prior mean
    and width are then

    .. math::

        \mu_l = f_\mathrm{ap}\,T_l\,\frac{L_l\,\lambda_{l,\rm obs}^2}{4\pi d_L^2\, c},
        \qquad
        w_l = (10^{\,\Delta} - 1)\,\mu_l,

    with :math:`f_\mathrm{ap}` the line aperture fraction, :math:`T_l` the observed-frame
    transmission of the Milky Way foreground screen at the line [dimensionless],
    :math:`\lambda_{l,\rm obs} = \lambda_l (1+z)` the observed line wavelength
    [Angstrom], :math:`c` the speed of light [Angstrom/s] and :math:`\Delta` the prior
    width [dex]. :math:`T_l = 1` when no transmission is given. A line the model does
    not predict has :math:`\mu_l = 0` and is flat.

    Parameters
    ----------
    log_line_lums : array_like, shape (n_model,)
        Attenuated model line luminosities :math:`\log_{10}(L_l / \mathrm{erg\,s^{-1}})`
        [dex], as published by the dust component
        (``state.derived["log_line_lums_attenuated"]``).
    match_index : ndarray, shape (n_lines,), int
        Model-line index of each catalog line, from :func:`match_model_lines`.
    matched : ndarray, shape (n_lines,), bool
        Whether each catalog line has a model counterpart, from :func:`match_model_lines`.
    catalog_wavelengths : array_like, shape (n_lines,)
        Rest-frame vacuum wavelengths of the catalog lines [Angstrom].
    redshift : float
        Source redshift [dimensionless].
    dl_cm : float
        Luminosity distance [cm].
    aperture_frac : float or scalar array
        Line aperture fraction :math:`f_\mathrm{ap}` [dimensionless]; the share of the
        line light that the fiber collects.
    width_dex : float
        Prior width :math:`\Delta` [dex].
    transmission : array_like, shape (n_lines,), optional
        Observed-frame transmission :math:`T_l` of each catalog line [dimensionless], at
        :math:`\lambda_l (1+z)`. The per-galaxy path passes the model's Milky Way screen
        (:func:`line_foreground_transmission`); the batched path passes the galaxy's own
        ``ebmv_mw``. Default: no screen, :math:`T_l = 1`.

    Returns
    -------
    ModelLinePrior
        Prior mean :math:`\mu_l` [data units], width :math:`w_l` [data units] and the
        Gaussian indicator of each line.

    Notes
    -----
    **JIT-compatible**: yes; ``match_index`` and ``matched`` are static, and the
    logarithmic form keeps :math:`\lambda^2/(4\pi d_L^2 c)` representable in float32.

    **Gradient-safe**: yes, with respect to ``log_line_lums``, ``aperture_frac``,
    ``redshift`` and ``dl_cm``. Unmatched entries are selected, not floored: the
    logarithm of an unmatched line is replaced by zero before the exponential.

    **vmap**: yes over any leading batch axis of ``log_line_lums``.

    The transmission is the Milky Way foreground screen only. The intergalactic
    transmission is not included: every catalog line lies at rest wavelength above
    1216 Angstrom, where the shipped IGM models transmit exactly one, so the foreground
    is the only observed-frame transmission a line sees.
    """
    catalog = jnp.asarray(catalog_wavelengths)
    lam_obs = catalog * (1.0 + redshift)
    log_projection = jnp.log10(lam_obs**2 / C_AA) - log10_four_pi_dl2(dl_cm)
    gaussian = jnp.asarray(matched, dtype=log_line_lums.dtype)
    safe_log = jnp.where(gaussian > 0, jnp.asarray(log_line_lums)[match_index], 0.0)
    mu = jnp.where(
        gaussian > 0,
        aperture_frac * 10.0 ** (safe_log + log_projection),
        0.0,
    )
    if transmission is not None:
        mu = mu * jnp.asarray(transmission)
    width = jnp.where(gaussian > 0, (10.0**width_dex - 1.0) * mu, 1.0)
    unit_mean = jnp.where(gaussian * (mu > 0) > 0, 1.0 / (10.0**width_dex - 1.0), 0.0)
    return ModelLinePrior(prior_mean=mu, prior_width=width, gaussian=gaussian, unit_mean=unit_mean)


def unit_model_line_prior(
    design: jnp.ndarray,
    prior: ModelLinePrior,
    *,
    noise: jnp.ndarray,
    pix_mask: jnp.ndarray | None = None,
) -> UnitLinePrior:
    r"""Rewrite a model-centered line prior as a unit-normal form for the linear primitive.

    Each amplitude is :math:`a_l = \mu_l + w_l\,a'_l`. A Gaussian line has
    :math:`a'_l \sim \mathcal{N}(0,1)`, and a flat line has no prior on :math:`a'_l`,
    which is marked by a zero entry of ``prior_precision``. A line with
    :math:`\mu_l = 0` has a zero design column and a unit prior, which contributes
    exactly nothing to the marginal, so it equals deleting the column.

    Parameters
    ----------
    design : array_like, shape (n_pix, n_lines)
        Design matrix :math:`G` [data units per line-amplitude unit].
    prior : ModelLinePrior
        Output of :func:`model_line_prior`.
    noise : array_like, shape (n_pix,)
        Per-pixel noise standard deviation :math:`\sigma_i` [data units].
    pix_mask : array_like, shape (n_pix,), optional
        Pixel mask. Default: all ones.

    Returns
    -------
    UnitLinePrior
        ``(design, prior_mean, prior_precision, scale)`` for
        :func:`~tengri.observation.linear_marginal.marginalize_linear_nuisance`, where
        ``prior_precision`` is diagonal, one for Gaussian lines and zero for flat lines.

    Notes
    -----
    **JIT-compatible**: yes. Denominators are selected with ``jnp.where`` so a zero
    width gives a zero mean with a finite gradient.

    **Gradient-safe**: yes, with respect to ``design``, ``noise`` and the prior fields.
    The coefficient scale is an exact change of variables (the marginal does not depend
    on it), so it is held out of the gradient; its derivative would divide by the squared
    line width, which overflows in float32 at F_nu scale.

    **vmap**: yes over any leading batch axis.
    """
    width = prior.prior_width
    has_width = width > 0
    safe_width = jnp.where(has_width, width, 1.0)
    weight = jnp.ones_like(noise) if pix_mask is None else pix_mask
    log_noise_mean = jnp.sum(weight * jnp.log(noise)) / jnp.sum(weight)
    max_width = jnp.max(width)
    scale_width = jnp.where(max_width > 0, max_width, 1.0)
    return UnitLinePrior(
        design=design * width,
        prior_mean=jnp.where(
            has_width,
            prior.prior_mean / safe_width if prior.unit_mean is None else prior.unit_mean,
            0.0,
        ),
        prior_precision=jnp.diag(prior.gaussian),
        scale=jax.lax.stop_gradient(jnp.exp(log_noise_mean) / scale_width),
    )


def line_marginal(
    residual,
    noise,
    design_matrix,
    prior_variance=None,
    *,
    pix_mask=None,
    col_mask=None,
    scale=None,
    prior_sigma=None,
    chol_data=None,
    chol_offsets=None,
    dof=None,
):
    r"""The normalized marginal of line amplitudes under a Gaussian prior, as a primitive result.

    Builds the unit-width line prior of :func:`marginalize_emission_lines` and calls
    :func:`~tengri.observation.linear_marginal.marginalize_linear_nuisance` on it, with a
    zero model offset so the residual is the data. Arguments are those of
    :func:`marginalize_emission_lines`.

    Returns
    -------
    tuple
        ``(result, width, scatter)``: the
        :class:`~tengri.observation.linear_marginal.MarginalResult` in units of the prior
        width (its ``log_like`` is the full normalized density, constants included), the prior
        width of each line [data units], and the noise scale the width was built with
        (``noise``, or the diagonal of the Cholesky factor) [data units].
    """
    n_lines = design_matrix.shape[1]
    if prior_sigma is not None and prior_variance is not None:
        raise ValueError("pass prior_variance or prior_sigma, not both")
    if prior_sigma is None:
        _pv = jnp.full((n_lines,), 1e10) if prior_variance is None else prior_variance
        width = jnp.sqrt(jnp.broadcast_to(jnp.atleast_1d(_pv), (n_lines,)))
    else:
        width = jnp.broadcast_to(jnp.atleast_1d(prior_sigma), (n_lines,))
    if chol_data is None:
        scatter, whitening = noise, {"sigma": noise}
    else:
        factor = BandedMatrix(np.asarray(chol_offsets, dtype=int), chol_data)
        scatter, whitening = chol_data[0], {"chol_lower": factor}
    line = unit_line_prior(design_matrix, width, noise=scatter, pix_mask=pix_mask)
    coef_scale = line.scale if scale is None else scale

    result = marginalize_linear_nuisance(
        residual,
        jnp.zeros_like(residual),
        line.design,
        **whitening,
        pix_mask=pix_mask,
        prior_mean=line.prior_mean,
        prior_precision=line.prior_precision,
        col_mask=col_mask,
        scale=coef_scale,
        dof=dof,
    )
    return result, width, scatter


def marginalize_emission_lines(
    residual: jnp.ndarray,
    noise: jnp.ndarray | None,
    design_matrix: jnp.ndarray,
    prior_variance: jnp.ndarray | None = None,
    *,
    pix_mask: jnp.ndarray | None = None,
    col_mask: jnp.ndarray | None = None,
    scale: jnp.ndarray | None = None,
    prior_sigma: jnp.ndarray | None = None,
    chol_data: jnp.ndarray | None = None,
    chol_offsets: tuple[int, ...] | None = None,
    dof: jnp.ndarray | None = None,
) -> tuple:
    r"""Analytically marginalize emission-line amplitudes under a Gaussian prior.

    Integrates the linear line amplitudes out of the residual model through
    :func:`~tengri.observation.linear_marginal.marginalize_linear_nuisance`, with a
    zero model offset, so the residual is the data.

    Parameters
    ----------
    residual : array_like, shape (n_pix,)
        Data minus continuum model, ``d - m`` [data units].
    noise : array_like, shape (n_pix,) or None
        Per-pixel noise standard deviation :math:`\sigma` [data units]. Must be
        strictly positive wherever ``pix_mask`` is nonzero. Not read when
        ``chol_data`` is given (pass ``None``).
    design_matrix : array_like, shape (n_pix, n_lines)
        Gaussian design matrix from :func:`build_eline_design_matrix`
        [data units per line-amplitude unit].
    prior_variance : scalar or array_like, shape (n_lines,), optional
        Prior variance :math:`\Lambda` of each line amplitude [data units squared].
        Large values give an uninformative prior. Default: ``1e10`` per line.
    pix_mask : array_like, shape (n_pix,), optional
        Pixel mask :math:`w \in \{0, 1\}`. Masked pixels contribute nothing to any
        term. Default: all ones.
    col_mask : array_like, shape (n_lines,), optional
        Line mask :math:`c \in \{0, 1\}`. A masked line is fixed out of the model.
        Default: all ones.
    prior_sigma : scalar or array_like, shape (n_lines,), optional
        Prior standard deviation :math:`\sqrt{\Lambda}` of each line amplitude
        [data units]. Pass this instead of ``prior_variance`` when the variance
        would underflow the working precision (below about 1e-19 in float32).
        Exactly one of the two may be given.
    scale : scalar, optional
        Coefficient scale :math:`s` that keeps the whitened design at order unity.
        The value does not depend on :math:`s` in exact arithmetic. Default: the
        geometric mean of ``noise`` over the unmasked pixels,
        :math:`\exp(\sum_i w_i \ln\sigma_i / N_\mathrm{eff})`, so float32 runs at
        flux scale stay finite.
    chol_data : array_like, shape (p + 1, n_pix), optional
        Bands of the lower Cholesky factor of the pixel covariance, from
        :func:`~tengri.observation.banded.banded_cholesky` with the same ``pix_mask``.
        The pixels are then whitened by the factor, the noise scale of the line prior is
        the factor's diagonal, and the :math:`\sum_i \ln\sigma_i` terms become
        :math:`\sum_i \ln L_{ii}`. Default: None (diagonal ``noise``).
    chol_offsets : tuple of int, optional
        Diagonal offsets ``(0, -1, ..., -p)`` of ``chol_data``. Static. Required with
        ``chol_data``.
    dof : float, optional
        Student-t degrees of freedom of the noise. Given, the value is the Laplace
        approximation at the iteratively reweighted mode of
        :func:`~tengri.observation.linear_marginal.marginalize_linear_nuisance` (independent
        Student-t data, or one multivariate Student-t with ``chol_data``), and the Gaussian
        normalization added back below is the one the caller removes again. Default: None
        (Gaussian, exact).

    Returns
    -------
    ln_L_marg : ndarray, shape ()
        Marginal log-likelihood (dimensionless).
    a_hat : ndarray, shape (n_lines,)
        Posterior-mean line amplitudes [data units].
    a_cov : ndarray, shape (n_lines, n_lines)
        Posterior covariance of the line amplitudes [data units squared].

    Notes
    -----
    **JIT-compatible**: yes; ``prior_variance`` may be traced.

    **Gradient-safe**: yes, with respect to ``residual``, ``noise``,
    ``design_matrix`` and ``prior_variance``, in float32 as well as float64.

    The value is the exact marginal likelihood of the residual under
    :math:`r = G a + \epsilon` with :math:`\epsilon \sim \mathcal{N}(0, \mathrm{diag}\,\sigma^2)`
    and :math:`a \sim \mathcal{N}(0, \Lambda)`,

    .. math::

        \ln L = -\tfrac12 \ln\det\!\big(\mathrm{diag}\,\sigma^2 + G\Lambda G^\mathsf{T}\big)
        - \tfrac12\, r^\mathsf{T}\big(\mathrm{diag}\,\sigma^2 + G\Lambda G^\mathsf{T}\big)^{-1} r
        + \sum_i \ln\sigma_i,

    with the constant :math:`-\tfrac12 N_\mathrm{eff}\ln 2\pi` and the
    :math:`-\sum_i \ln\sigma_i` of the normalized Gaussian left out. Equivalently
    :math:`\ln L = -\tfrac12\,\tilde r^\mathsf{T}\tilde r + \tfrac12\,\hat a^\mathsf{T}
    (\tilde G^\mathsf{T}\tilde G)\,\hat a + \tfrac12\,\hat a^\mathsf{T}\Lambda^{-1}\hat a
    + \tfrac12 \ln\det(\Lambda^{-1})
    - \tfrac12\ln\det(\tilde G^\mathsf{T}\tilde G + \Lambda^{-1})`,
    with :math:`\tilde G = G/\sigma`, :math:`\tilde r = r/\sigma` and
    :math:`\hat a = (\tilde G^\mathsf{T}\tilde G + \Lambda^{-1})^{-1}\tilde G^\mathsf{T}\tilde r`.
    The prior penalty :math:`\hat a^\mathsf{T}\Lambda^{-1}\hat a` enters this value
    once. A form that subtracts it a second time is lower by exactly
    :math:`\hat a^\mathsf{T}\Lambda^{-1}\hat a`.

    The masks and the scale are handled by
    :func:`~tengri.observation.linear_marginal.marginalize_linear_nuisance`; a masked
    line or pixel is selected out rather than floored.

    """
    result, width, scatter = line_marginal(
        residual,
        noise,
        design_matrix,
        prior_variance,
        pix_mask=pix_mask,
        col_mask=col_mask,
        scale=scale,
        prior_sigma=prior_sigma,
        chol_data=chol_data,
        chol_offsets=chol_offsets,
        dof=dof,
    )
    ln_l_marg = result.log_like - diag_gaussian_log_normalization(scatter, pix_mask)
    a_hat = width * result.coef_hat
    a_cov = (width[:, None] * width[None, :]) * result.coef_cov
    return ln_l_marg, a_hat, a_cov


# JIT-compiled version (prior_variance must be traced, not static)
marginalize_emission_lines = jax.jit(marginalize_emission_lines, static_argnames=("chol_offsets",))


@jax.jit
def predict_with_marginalized_lines(
    model_continuum: jnp.ndarray,
    design_matrix: jnp.ndarray,
    a_hat: jnp.ndarray,
) -> jnp.ndarray:
    """Return the full model including optimized emission lines.

    Parameters
    ----------
    model_continuum : array, shape (n_pix,)
        Continuum-only model spectrum.
    design_matrix : array, shape (n_pix, n_lines)
        Gaussian design matrix.
    a_hat : array, shape (n_lines,)
        Optimal line amplitudes from :func:`marginalize_emission_lines`.

    Returns
    -------
    ndarray, shape (n_pix,)
        Full model spectrum including continuum and optimized emission lines
        [erg/s/Hz] or [erg/s/Angstrom] depending on wavelength unit.

    Notes
    -----
    **JIT-compatible**: yes, matrix multiplication via ``jnp.dot``.

    **Gradient-safe**: yes, fully differentiable.

    """
    return model_continuum + design_matrix @ a_hat


def build_line_design_matrix(
    wave_obs: jnp.ndarray,
    narrow_wavelengths: jnp.ndarray,
    broad_wavelengths: jnp.ndarray | None = None,
    spectral_resolution: float = 2000.0,
    redshift: float = 0.0,
    narrow_sigma_kms: float = 0.0,
    broad_sigma_kms: float = 5000.0,
    delta_v_kms: float = 0.0,
) -> jnp.ndarray:
    """Unified emission line design matrix for narrow and/or broad lines.

    Returns a ``(n_pix, n_narrow + n_broad)`` design matrix suitable for
    analytical marginalization via ``marginalize_emission_lines()``.

    Narrow line columns come first, broad line columns follow. If no
    ``broad_wavelengths`` are provided, returns only the narrow columns.

    Parameters
    ----------
    wave_obs : array, shape (n_pix,)
        Observed wavelength grid [Angstrom].
    narrow_wavelengths : array, shape (n_narrow,)
        Rest-frame narrow line wavelengths [Angstrom].
    broad_wavelengths : array or None, shape (n_broad,)
        Rest-frame broad line wavelengths [Angstrom].
        If ``None``, only narrow columns are returned.
    spectral_resolution : float
        Spectral resolution R = lambda/delta_lambda. Default 2000.
    redshift : float
        Redshift for shifting lines to observed frame. Default 0.
    narrow_sigma_kms : float
        Intrinsic narrow line width [km/s]. Default 0 (instrument-limited).
    broad_sigma_kms : float
        Intrinsic broad line width [km/s]. Default 5000.
    delta_v_kms : float
        Systematic velocity offset [km/s]. Default 0.

    Returns
    -------
    ndarray, shape (n_pix, n_narrow [+ n_broad])
        Design matrix. Each column is a normalized Gaussian profile
        [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, delegates to :func:`build_eline_design_matrix` and
    :func:`build_broad_design_matrix`, which are JIT-decorated.

    If ``broad_wavelengths`` is ``None``, returns only the narrow-line portion.

    Examples
    --------
    >>> A = build_line_design_matrix(wave_obs, DEFAULT_LINE_WAVELENGTHS, redshift=0.1)

    """
    A_narrow = build_eline_design_matrix(
        wave_obs,
        narrow_wavelengths,
        spectral_resolution=spectral_resolution,
        redshift=redshift,
        eline_sigma_kms=narrow_sigma_kms,
        eline_delta_v_kms=delta_v_kms,
    )

    if broad_wavelengths is None:
        return A_narrow

    A_broad = build_broad_design_matrix(
        wave_obs,
        broad_wavelengths,
        spectral_resolution=spectral_resolution,
        redshift=redshift,
        broad_sigma_kms=broad_sigma_kms,
        eline_delta_v_kms=delta_v_kms,
    )

    return jnp.concatenate([A_narrow, A_broad], axis=1)


def kinematic_param_names(group: str) -> tuple[str, str]:
    """Return the ``(width, offset)`` parameter names of one kinematic group.

    Parameters
    ----------
    group : str
        Group name; ``""`` is the default group.

    Returns
    -------
    tuple of str
        ``("eline_sigma_kms", "eline_delta_v_kms")`` for the default group, and
        the same names with ``_<group>`` appended for a named one.
    """
    suffix = f"_{group}" if group else ""
    return f"eline_sigma_kms{suffix}", f"eline_delta_v_kms{suffix}"


#: Largest rest-wavelength distance at which a rendered line is the same line as a catalog
#: entry [Angstrom]: rounded literature values and air/vacuum slips sit inside it, distinct
#: transitions outside it. The tolerance of line identity, in the kinematic membership and the
#: nebular catalog snap.
LINE_IDENTITY_TOL_AA: float = 0.5

#: Lines of one species closer together than this are one multiplet [Angstrom]; the widest
#: resolved UV doublet in the catalogs is Si IV 1393.76/1402.77 (9 A).
_MULTIPLET_GAP_AA: float = 10.0


def _match_to_catalog(targets, catalog_wavelengths, tol_aa):
    """Nearest catalog line of each target, whether it is within ``tol_aa``, and how many are.

    Parameters
    ----------
    targets : array_like, shape (n,) or scalar
        Rest-frame vacuum wavelengths to match [Angstrom].
    catalog_wavelengths : array_like, shape (m,)
        Rest-frame vacuum catalog wavelengths [Angstrom].
    tol_aa : float or array_like
        Match tolerance [Angstrom], one value or one per target. Each site names its own.

    Returns
    -------
    nearest : array of int, shape of ``targets``
        Index of the nearest catalog line (0 when the catalog is empty).
    matched : array of bool
        True where the nearest catalog line is within ``tol_aa``.
    n_within : array of int
        Number of catalog lines within ``tol_aa``.

    Notes
    -----
    **JIT-compatible**: yes for jax-array inputs (the shapes are static); NumPy in, NumPy out.
    The one line-wavelength comparison of the package, so every site shares one rule.
    """
    # NumPy for concrete inputs (build time, no XLA program), jnp when either is a jax array.
    xp = (
        jnp if isinstance(targets, jax.Array) or isinstance(catalog_wavelengths, jax.Array) else np
    )
    catalog = xp.asarray(catalog_wavelengths)
    targets = xp.asarray(targets, dtype=catalog.dtype)
    if catalog.size == 0:
        zeros = xp.zeros(targets.shape, dtype=int)
        return zeros, xp.zeros(targets.shape, dtype=bool), zeros
    diffs = xp.abs(targets[..., None] - catalog)
    within = diffs <= xp.asarray(tol_aa)[..., None]
    return xp.argmin(diffs, axis=-1), within.any(axis=-1), within.sum(axis=-1)


def _gather_kinematics(params, fixed_values, groups, index, absent=(0.0, 0.0)):
    """Width and offset of every line from its group's parameters (the one gather).

    A name in neither mapping reads ``absent`` (width, offset).
    """
    values = [
        tuple(
            jnp.asarray(params.get(name, fixed_values.get(name, default)))
            for name, default in zip(kinematic_param_names(group), absent, strict=True)
        )
        for group in groups
    ]
    sigma = jnp.stack([v[0] for v in values])[index]
    delta_v = jnp.stack([v[1] for v in values])[index]
    return sigma, delta_v


def _declared_pair_defaults() -> tuple[float, float]:
    """The declared default width and offset of the default group, the one declaration."""
    from tengri.components.nebular._params import ELINE_PARAMS
    from tengri.protocols.component import declared_default

    return (
        float(declared_default(ELINE_PARAMS, "eline_sigma_kms")),
        float(declared_default(ELINE_PARAMS, "eline_delta_v_kms")),
    )


def line_kinematics(params, fixed_values, catalog) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""Return the intrinsic width and velocity offset of every catalog line.

    Parameters
    ----------
    params : mapping
        Sampled parameter values.
    fixed_values : mapping
        Fixed parameter values, read when a name is absent from ``params``.
    catalog : LineList
        Line catalog; its ``kinematic_groups`` and ``group_index`` set which
        parameters each line reads.

    Returns
    -------
    sigma_kms : ndarray, shape (n_lines,)
        Intrinsic velocity dispersion of each line [km/s].
    delta_v_kms : ndarray, shape (n_lines,)
        Velocity offset of each line from the systemic redshift [km/s].

    Notes
    -----
    **JIT-compatible**: yes. The group structure is static; only the parameter
    values are traced. **Gradient-safe**: yes, the gather is linear. A group whose
    parameters are absent from both mappings reads zero, the instrument-limited
    line at the systemic redshift.
    """
    return _gather_kinematics(params, fixed_values, catalog.kinematic_groups, catalog.group_index)


class KinematicMembership(NamedTuple):
    """Which kinematic group each rendered line belongs to, resolved at build.

    Attributes
    ----------
    groups : tuple of str
        Group names, the default group ``""`` first.
    index : ndarray of int, shape (n,)
        Index into ``groups`` of each rendered line; the default group where the line is
        ``ambiguous``.
    ambiguous : ndarray of bool, shape (n,)
        ``True`` where a line is equally near catalog lines of two groups, or lies inside a
        mixed-group multiplet. Only a declared line-flux target that is ambiguous is refused.
    reasons : tuple of str, length n
        Per rendered line, the sentence naming the line and the groups it ties between;
        ``""`` where the line is not ambiguous.
    """

    groups: tuple[str, ...]
    index: np.ndarray
    ambiguous: np.ndarray
    reasons: tuple[str, ...]


@jax.ensure_compile_time_eval()
def kinematic_membership(observation, rest_wavelengths) -> KinematicMembership:
    """Assign each rendered line to the kinematic group of the catalog line it is.

    Parameters
    ----------
    observation : Observation or None
        The model's observation. Its line treatment's effective catalog names the
        groups; ``None`` puts every line in the default group.
    rest_wavelengths : array_like, shape (n,)
        Rest-frame vacuum wavelengths of the lines the model renders (a nebular
        backend's catalog) [Angstrom]. Concrete values: membership is decided at
        build, never inside a trace.

    Returns
    -------
    KinematicMembership

    Raises
    ------
    ValueError
        When a declared line-flux target (``observation.line_fluxes``) is equally near two
        catalog lines of different groups, or lies inside a multiplet whose components sit in
        different groups. Other ambiguous rendered lines are marked in ``ambiguous``.

    Notes
    -----
    A rendered line takes the group of the nearest primary catalog line within
    :data:`LINE_IDENTITY_TOL_AA` (two such lines of one group are not ambiguous, and of two
    groups the nearer wins). A rendered line with none within it is a blend when it lies inside
    the span of one catalog multiplet (lines of one species within ``_MULTIPLET_GAP_AA`` of
    each other, widened by the identity tolerance), as C IV 1549.48 lies inside the resolved
    1548.19 and 1550.77; it takes the components' group. Conversely the resolved rendered
    components inside the span of a catalog row that is itself a blend (``blend_span``: C IV
    1549.48, N V 1240.81, Si IV 1396.76) take that row's group. Every other rendered line takes
    the default group. Added components (``<line>__<group>``) are spectrum-side columns only
    and never rendered. Rest wavelengths are used, so the membership does not depend on the
    redshift. Evaluated at compile time, so a call inside a trace (a nebular render) reads the
    catalog as concrete values.
    """
    membership = _resolve_membership(
        observation, np.asarray(rest_wavelengths, dtype=np.float64).reshape(-1)
    )
    declared = getattr(observation, "line_fluxes", None)
    if declared is not None:
        refuse_ambiguous_declared_lines(observation, declared.wavelengths)
    return membership


def _resolve_membership(observation, waves) -> KinematicMembership:
    """Groups of ``waves``, with ambiguous lines marked rather than refused."""
    if getattr(observation, "line_treatment", None) is None:
        return KinematicMembership(
            ("",),
            np.zeros(waves.shape, dtype=int),
            np.zeros(waves.shape, dtype=bool),
            ("",) * waves.size,
        )
    catalog = observation.line_treatment.effective_catalog
    primary = np.array(["__" not in n for n in catalog.names], dtype=bool)
    groups = ("", *(g for g in catalog.kinematic_groups if g != ""))
    order = {g: i for i, g in enumerate(groups)}
    cat_group = np.array([order[g] for g in catalog.line_groups], dtype=int)[primary]
    cat_waves = np.asarray(catalog.wavelengths, dtype=np.float64)[primary]
    cat_names = np.asarray(catalog.names)[primary]
    species = np.asarray(catalog.species)[primary]

    nearest, matched, _ = (
        np.asarray(a) for a in _match_to_catalog(waves, cat_waves, LINE_IDENTITY_TOL_AA)
    )
    if not cat_waves.size:
        return KinematicMembership(
            groups,
            np.zeros(waves.shape, dtype=int),
            np.zeros(waves.shape, dtype=bool),
            ("",) * waves.size,
        )
    # Groups holding a line as near as the nearest one: two groups is an exact tie.
    reach = np.abs(waves - cat_waves[nearest])
    in_group = [cat_group == g for g in range(len(groups))]
    at_reach = [
        np.asarray(_match_to_catalog(waves, cat_waves[m], reach)[1]) for m in in_group if m.any()
    ]
    tied = matched & (np.sum(at_reach, axis=0) > 1)
    ambiguous = tied.copy()
    index = np.where(matched & ~tied, cat_group[nearest], 0)
    present = [g for g in range(len(groups)) if in_group[g].any()]
    reasons = [""] * waves.size
    for i in np.flatnonzero(tied):
        tied_to = [_group_label(groups[g]) for g, hit in zip(present, at_reach) if hit[i]]
        reasons[i] = (
            f"rendered line at {waves[i]:.2f} A is equally near catalog lines of kinematic "
            f"groups {' and '.join(repr(t) for t in tied_to)}"
        )

    # Spans of the catalog multiplets and of the catalog rows that are blends: (lo, hi, groups).
    spans = []
    for sp in dict.fromkeys(species):
        members = np.flatnonzero(species == sp)
        members = members[np.argsort(cat_waves[members])]
        for run in np.split(
            members, np.flatnonzero(np.diff(cat_waves[members]) > _MULTIPLET_GAP_AA) + 1
        ):
            if run.size > 1:
                spans.append((cat_waves[run[0]], cat_waves[run[-1]], set(cat_group[run]), sp))
    for k, name in enumerate(cat_names):
        span = blend_span(str(name))
        if span is not None:
            spans.append((*span, {cat_group[k]}, str(name)))
    free = ~matched
    for lo, hi, member_groups, _label in spans:
        inside = free & (waves >= lo - LINE_IDENTITY_TOL_AA) & (waves <= hi + LINE_IDENTITY_TOL_AA)
        if inside.any() and len(member_groups) > 1:
            ambiguous |= inside
            labels = " and ".join(repr(_group_label(groups[g])) for g in sorted(member_groups))
            for i in np.flatnonzero(inside):
                reasons[i] = (
                    f"rendered line at {waves[i]:.2f} A lies inside the {_label} multiplet, "
                    f"whose components sit in kinematic groups {labels}"
                )
            free &= ~inside
            continue
        if inside.any():
            index[inside] = next(iter(member_groups))
            free &= ~inside
    return KinematicMembership(groups, index, ambiguous, tuple(reasons))


def _group_label(group: str) -> str:
    """The name of a kinematic group, with the default group named for the reader."""
    return group or "default"


def refuse_ambiguous_declared_lines(observation, targets) -> None:
    """Refuse when a declared line-flux target has no unique kinematic group.

    ``targets`` are the concrete rest wavelengths a fit declares for its line fluxes, whatever
    path supplied them (the observation's ``line_fluxes``, an override, or a mass-profile
    block). Only declared targets are refused: an ambiguous catalog line that no fit targets
    is recorded by the model and renders in the default group.

    Raises
    ------
    ValueError
        When a target is equally near catalog lines of two kinematic groups, or lies inside a
        multiplet whose components sit in different groups.
    """
    if getattr(observation, "line_treatment", None) is None:
        return
    waves = np.asarray(targets, dtype=np.float64).reshape(-1)
    membership = _resolve_membership(observation, waves)
    bad = membership.ambiguous
    if bad.any():
        raise ValueError(
            f"declared line-flux target at {waves[bad][0]:.2f} A has no unique kinematic group: "
            f"{membership.reasons[int(np.flatnonzero(bad)[0])]}"
        )


def line_kinematics_at(
    params, fixed_values, observation, rest_wavelengths
) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""Width and offset of every line a model renders, from the observation's groups.

    Parameters
    ----------
    params : mapping
        Sampled parameter values.
    fixed_values : mapping
        Fixed parameter values, read when a name is absent from ``params``; a name in neither
        reads the declared default of the default pair (100 km/s, 0 km/s).
    observation : Observation or None
        The model's observation (see :func:`kinematic_membership`).
    rest_wavelengths : array_like, shape (n,)
        Rest-frame vacuum wavelengths of the rendered lines [Angstrom]; concrete.

    Returns
    -------
    sigma_kms : ndarray, shape (n,)
        Intrinsic velocity dispersion of each line [km/s].
    delta_v_kms : ndarray, shape (n,)
        Velocity offset of each line from the systemic redshift [km/s].

    Notes
    -----
    The one lookup for rendered lines (the nebular forward spectrum, band tables,
    the band line projection); :func:`line_kinematics` serves the spectrum's
    catalog. Both use the same gather. **JIT-compatible**: yes, the membership is
    resolved from concrete wavelengths before tracing and only parameter values are
    traced; a traced ``rest_wavelengths`` is refused by NumPy. **Gradient-safe**:
    yes, the gather is linear.
    """
    membership = kinematic_membership(observation, rest_wavelengths)
    return _gather_kinematics(
        params, fixed_values, membership.groups, membership.index, _declared_pair_defaults()
    )


def line_resolution(resolution, wave_obs, line_wavelengths, redshift):
    r"""Return the spectral resolution at each redshifted emission line.

    Parameters
    ----------
    resolution : float, array_like of shape (n_pix,), or None
        Spectral resolution R = lambda / delta_lambda [dimensionless]: a scalar,
        a value per pixel of ``wave_obs``, or ``None`` when none is declared.
    wave_obs : array_like, shape (n_pix,)
        Observed-frame wavelength grid, increasing [Angstrom].
    line_wavelengths : array_like, shape (n_lines,)
        Rest-frame vacuum line wavelengths [Angstrom].
    redshift : float
        Source redshift [dimensionless]; may be traced.

    Returns
    -------
    float or Array, shape (n_lines,)
        The scalar itself; 2000.0 for ``None``; for a per-pixel array, R linearly
        interpolated to each line's observed center :math:`\lambda_j (1 + z)`,
        held at the end values for a line off the grid (such a line has no
        pixels, so its width does not enter the likelihood).

    Notes
    -----
    **JIT-compatible**: yes; the scalar/array branch is on the static shape.
    **Gradient-safe**: yes with respect to the redshift. The per-galaxy and
    batched likelihoods both use this rule (#3343); before it, an array was
    reduced to its median, so the instrumental width of a line at either end of
    a grating whose R changes by a factor of two was wrong by up to that factor.
    """
    if resolution is None:
        return 2000.0
    if not getattr(resolution, "ndim", 0):
        return float(resolution)
    lam_obs = jnp.asarray(line_wavelengths) * (1.0 + redshift)
    return jnp.interp(lam_obs, jnp.asarray(wave_obs), jnp.asarray(resolution))


def eline_scalar_resolution(resolution) -> float:
    """Return the scalar resolution R that sets the emission-line profile width.

    Parameters
    ----------
    resolution : float, array_like or None
        Spectral resolution R = lambda / delta_lambda [dimensionless]: a scalar,
        a per-pixel array, or ``None`` when the observation declares none.

    Returns
    -------
    float
        The scalar itself; the median of the array; or 2000.0 for ``None``.

    Notes
    -----
    Pure NumPy, evaluated at Python level. Used only where no wavelength grid
    pairs with the array (a banded-resolution galaxy of the batched path falls back
    to its template's value). Line profiles use :func:`line_resolution`.
    """
    if resolution is None:
        return 2000.0
    if getattr(resolution, "ndim", 0):
        return float(np.median(np.asarray(resolution)))
    return float(resolution)


def eline_amplitude_names(catalog) -> list[str]:
    """Return the ``eline_amp_<name>`` parameter names of the independent lines.

    Parameters
    ----------
    catalog : LineList
        Line catalog whose doublet secondaries are not sampled independently.

    Returns
    -------
    list of str
        One name per line that is not a doublet secondary, in catalog order.

    Notes
    -----
    Pure Python. The names are the keys of the amplitude priors that the fit
    adds to the spectroscopic specification.
    """
    secondary = {dc.secondary_idx for dc in catalog.doublets}
    return [f"eline_amp_{nm}" for i, nm in enumerate(catalog.names) if i not in secondary]
