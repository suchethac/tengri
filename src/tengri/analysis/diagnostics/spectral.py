# SPDX-License-Identifier: BSD-3-Clause
"""Rest-frame SED spectral diagnostics for galaxy analysis.

This module provides pure-JAX functions for computing rest-frame spectral
diagnostics (UV slopes, break indices, colors, etc.) from SED arrays.

All functions are JIT-compatible and fully differentiable.

Available Diagnostics
---------------------

- **uv_slope_beta**: Calzetti et al. (1994) UV spectral slope
- **dn4000**: Balogh et al. (1999) 4000-Å break index
- **irx**: Infrared excess from dust and FUV luminosity
- **rest_frame_luminosity**: Synthetic photometry through a filter
- **rest_frame_color**: Magnitude difference through two filters

References
----------

- Calzetti, D., Kinney, A. L., Storchi-Bergmann, T., 1994, ApJ, 429, 582
- Balogh, M. L., Morris, S. L., Yee, H. K. C., Carlberg, R. G., Ellingson, E.,
  1999, ApJ, 527, 54

"""

import jax.numpy as jnp

from tengri.utils.break_windows import DN4000_BLUE_AA, DN4000_RED_AA
from tengri.utils.filter_convention import FilterConvention, filter_weight as _filter_weight
from tengri.utils.physics_constants import C_AA
from tengri.utils.scale import ratio_or_nan, representable_denominator, representable_floor
from tengri.utils.sed_quantities import CALZETTI94_WINDOWS_AA, band_integral

# ── UV Slope (Calzetti et al. 1994) ────────────────────────────────

# The ten Calzetti et al. 1994 windows (Table 2) live in utils.sed_quantities,
# which the 1600 A UV luminosity also uses; re-exported here by name.


def uv_slope_beta(wavelength_aa: jnp.ndarray, l_nu: jnp.ndarray) -> float:
    r"""UV spectral slope β from Calzetti et al. (1994) 10-window method.

    Computes the UV slope by fitting log(F_lambda) vs log(lambda) over the
    union of 10 clean spectral windows that avoid the 2175-Å dust bump and
    strong spectral features. Implements Calzetti+1994 Eq. 3: ONE pooled
    least-squares fit across all window pixels, not per-window slopes averaged.

    Parameters
    ----------
    wavelength_aa : array_like, shape (n_wave,)
        Rest-frame wavelength grid in Ångstrom. [Å]
    l_nu : array_like, shape (n_wave,)
        Luminosity density L_ν. [erg s⁻¹ Hz⁻¹] or [Lsun Hz⁻¹]

    Returns
    -------
    float
        Spectral slope β where F_λ ∝ λ^β. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The method uses 10 wavelength windows (Calzetti+1994 Table 2) that avoid
    the 2175-Å absorption feature and Ly-alpha:

    ===== ==================
    No.   Range (Ångstrom)
    ===== ==================
    1     1268–1284
    2     1309–1316
    3     1342–1371
    4     1407–1515
    5     1562–1583
    6     1677–1740
    7     1760–1833
    8     1866–1890
    9     1930–1950
    10    2400–2580
    ===== ==================

    The slope is one ordinary least-squares fit of log F_λ against log λ over the
    pixels with ``lo <= λ <= hi`` in any window. The window bounds are hard, as in
    Eq. 3: they are constants, so the hard masks carry no derivative with respect
    to the model, and the fit is linear in log F. The fit is stable in float32.

    References
    ----------
    .. [1] Calzetti, D., Kinney, A. L., Storchi-Bergmann, T., 1994,
           ApJ, 429, 582. Equation 3 and Table 2.
           https://doi.org/10.1086/174346
    """
    # log10 F_λ up to the constant log10(c): the F_λ product itself would
    # overflow float32 for L_ν ~ 1e30.
    log_w = jnp.log10(wavelength_aa)
    log_f = jnp.log10(jnp.maximum(l_nu, representable_floor(1e-40))) - 2.0 * log_w

    in_window = jnp.zeros(wavelength_aa.shape, dtype=bool)
    for lo, hi in CALZETTI94_WINDOWS_AA:
        in_window = in_window | ((wavelength_aa >= lo) & (wavelength_aa <= hi))
    w = in_window.astype(log_w.dtype)

    n_pix = jnp.maximum(jnp.sum(w), 1.0)
    xc = log_w - jnp.sum(w * log_w) / n_pix
    yc = log_f - jnp.sum(w * log_f) / n_pix
    sxx = jnp.sum(w * xc**2)
    sxy = jnp.sum(w * xc * yc)
    # Undefined (NaN) without two in-window pixels or with a non-positive one (#4353).
    all_positive = jnp.all(jnp.where(in_window, l_nu > 0.0, True))
    return jnp.where(all_positive, ratio_or_nan(sxy, sxx), jnp.nan)


# ── Dn4000 (Balogh et al. 1999) ────────────────────────────────────


def dn4000(wavelength_aa: jnp.ndarray, l_nu: jnp.ndarray) -> float:
    r"""Dn4000 narrow-band break index (Balogh et al. 1999).

    Computes the ratio of the wavelength-averaged flux density in a red
    band (4000–4100 Å) to a blue band (3850–3950 Å), both published in air and
    applied here in vacuum (:mod:`tengri.utils.break_windows`): ⟨F⟩ = ∫F dλ / ∫dλ,
    a trapezoid integral over exactly the band, with F interpolated linearly at
    the band edges, so the value does not depend on the wavelength sampling.

    Parameters
    ----------
    wavelength_aa : array_like, shape (n_wave,)
        Rest-frame wavelength grid in Ångstrom. [Å]
    l_nu : array_like, shape (n_wave,)
        Luminosity density L_ν. [erg s⁻¹ Hz⁻¹] or [Lsun Hz⁻¹]

    Returns
    -------
    float
        Dn4000 index: ratio of red to blue band flux. [dimensionless] NaN when the
        grid does not cover both bands or the blue band has no flux.

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    Dn4000 is a diagnostic of age: young star-forming galaxies with hot OB
    stars have Dn4000 ≈ 0.4–1.0 (weak 4000-Å break), while old quiescent
    galaxies have Dn4000 > 1.5 (strong break).

    References
    ----------
    .. [1] Balogh, M. L., Morris, S. L., Yee, H. K. C., Carlberg, R. G.,
           Ellingson, E., 1999, ApJ, 527, 54.
           https://doi.org/10.1086/308056
    """

    def _mean_flux_in_band(lam_lo: float, lam_hi: float) -> float:
        """Wavelength-integrated mean flux over exactly [lam_lo, lam_hi]."""
        num, den = band_integral(wavelength_aa, l_nu, lam_lo, lam_hi)
        ok = (wavelength_aa[0] <= lam_lo) & (wavelength_aa[-1] >= lam_hi)
        return jnp.where(ok, num / jnp.where(ok, den, 1.0), jnp.nan)

    f_blue = _mean_flux_in_band(*DN4000_BLUE_AA)
    f_red = _mean_flux_in_band(*DN4000_RED_AA)

    # ``> 0`` and not a representable floor: a spectrum in flux units sits near 1e-30.
    ok = f_blue > 0.0
    return jnp.where(ok, f_red / jnp.where(ok, f_blue, 1.0), jnp.nan)


# ── Infrared Excess (IRX) ──────────────────────────────────────────


def irx(l_dust: float, l_fuv: float) -> float:
    r"""Infrared excess IRX as a function of dust and FUV luminosity.

    IRX quantifies the ratio of dust emission (IR) to non-attenuated UV
    emission (FUV).

    Parameters
    ----------
    l_dust : float
        Total dust emission luminosity. [Lsun] or [erg s⁻¹]
    l_fuv : float
        Far-UV (rest-frame 1500 Å) luminosity. [Lsun] or [erg s⁻¹]

    Returns
    -------
    float
        log₁₀(L_dust / L_FUV). [dimensionless] NaN when either is not positive.

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The infrared excess is:

    .. math::

        \text{IRX} = \log_{10}(L_{\rm dust} / L_{\rm FUV})

    High IRX (> 0.5) indicates significant dust attenuation. IRX ≈ 0
    corresponds to unobscured star formation. IRX < 0 is rare and indicates
    highly ionized ISM with little dust.

    Typical IRX–UV slope (β) relations (Meurer+1999):

    - Starbursts: IRX ≈ β_UV + 2.0 − 2.5
    - Quiescent: IRX ≈ β_UV + 0.7

    See also ``uv_slope_beta``.
    """
    ok = (jnp.asarray(l_dust) > 0.0) & (jnp.asarray(l_fuv) > 0.0)
    ratio = jnp.where(ok, l_dust, 1.0) / jnp.where(ok, l_fuv, 1.0)
    return jnp.where(ok, jnp.log10(ratio), jnp.nan)


# ── Rest-frame Photometry ──────────────────────────────────────────


# ── Equivalent Width ──────────────────────────────────────────────


def equivalent_width(
    wavelength_aa: jnp.ndarray,
    l_nu: jnp.ndarray,
    line_center_aa: float,
    window_aa: float = 20.0,
    continuum_width_aa: float = 50.0,
) -> float:
    r"""Rest-frame equivalent width of a spectral feature.

    Estimates the continuum from symmetric sidebands flanking the line
    and integrates (F - F_cont) / F_cont over the line window.

    Parameters
    ----------
    wavelength_aa : array_like, shape (n_wave,)
        Rest-frame wavelength grid [Å].
    l_nu : array_like, shape (n_wave,)
        Luminosity density L_ν [erg s⁻¹ Hz⁻¹].
    line_center_aa : float
        Central wavelength of the feature [Å].
    window_aa : float
        Half-width of the line integration window [Å].
        Default: 20.0.
    continuum_width_aa : float
        Width of each sideband used for continuum estimation [Å].
        Sidebands are placed at ``[line_center ± window ± continuum_width]``.
        Default: 50.0.

    Returns
    -------
    float
        Equivalent width [Å].  Positive for emission, negative for
        absorption (astronomical convention). NaN when the grid does not cover the
        line window, covers neither sideband, or the continuum is not positive.

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The equivalent width is:

    .. math::

        \mathrm{EW} = \int_{\lambda_0 - w}^{\lambda_0 + w}
        \frac{F(\lambda) - F_{\mathrm{cont}}}{F_{\mathrm{cont}}} \, d\lambda

    where :math:`F_{\mathrm{cont}}` is the wavelength-integrated mean over both
    sidebands,
    :math:`(\int_{\rm blue} F\,d\lambda + \int_{\rm red} F\,d\lambda)/
    (\Delta\lambda_{\rm blue} + \Delta\lambda_{\rm red})`. Every integral is a
    trapezoid integral over exactly its band with F interpolated at the band
    edges, so the result does not depend on the wavelength sampling.

    References
    ----------
    .. [1] Vollmann, K. & Eversberg, T., 2006, AN, 327, 862.
           Standard definition of spectroscopic equivalent width.
    """
    # The width is a ratio, so the overall flux scale cancels. Divide L_nu by its peak
    # before the C_AA / lambda**2 multiply: at galaxy scale (1e33 erg/s/Hz, 100 Angstrom)
    # the unscaled product (~6e47) overflows float32. A zero spectrum keeps scale 1.
    scale = jnp.max(jnp.abs(l_nu))
    scale = jnp.where(scale > 0.0, scale, 1.0)
    f_lambda = (l_nu / scale) * (C_AA / (wavelength_aa**2))

    blue_lo = line_center_aa - window_aa - continuum_width_aa
    blue_hi = line_center_aa - window_aa
    red_lo = line_center_aa + window_aa
    red_hi = line_center_aa + window_aa + continuum_width_aa

    i_blue, w_blue = band_integral(wavelength_aa, f_lambda, blue_lo, blue_hi)
    i_red, w_red = band_integral(wavelength_aa, f_lambda, red_lo, red_hi)
    f_cont = (i_blue + i_red) / jnp.maximum(w_blue + w_red, representable_denominator(1e-30))

    i_line, w_line = band_integral(
        wavelength_aa, f_lambda, line_center_aa - window_aa, line_center_aa + window_aa
    )
    # Undefined (NaN) off the grid or without a positive continuum (#4353).
    covered = (wavelength_aa[0] <= blue_hi) & (wavelength_aa[-1] >= red_lo)
    return jnp.where(covered, ratio_or_nan(i_line, f_cont) - w_line, jnp.nan)


# ── Rest-frame Photometry ──────────────────────────────────────────


def rest_frame_luminosity(
    wavelength_aa: jnp.ndarray,
    l_nu: jnp.ndarray,
    filter_wave_aa: jnp.ndarray,
    filter_trans: jnp.ndarray,
    convention: FilterConvention,
) -> float:
    r"""Synthetic rest-frame luminosity through a filter.

    Computes rest-frame photometry by convolving L_ν with a filter response,
    using the same bandpass weight as the observed-frame kernel so rest- and
    observed-frame photometry are consistent (matching DSPS ``calc_rest_flux``).

    Parameters
    ----------
    wavelength_aa : array_like, shape (n_wave,)
        Rest-frame wavelength grid in Ångstrom. [Å]
    l_nu : array_like, shape (n_wave,)
        Luminosity density L_ν. [erg s⁻¹ Hz⁻¹] or [Lsun Hz⁻¹]
    filter_wave_aa : array_like, shape (n_filter,)
        Filter wavelength grid in Ångstrom. [Å]
    filter_trans : array_like, shape (n_filter,)
        Filter transmission (normalized to peak = 1). [dimensionless]
    convention : FilterConvention, optional
        Bandpass weight. ``BESSELL`` (default) is photon-counting
        (:math:`w=1/\lambda`, matches DSPS ``calc_rest_flux``); ``ENERGY``
        is :math:`w=1/\lambda^2` (CIGALE).

    Returns
    -------
    float
        Synthetic luminosity. [Lsun] or [erg s⁻¹]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.
    ``convention`` is a static
    :class:`~tengri.utils.filter_convention.FilterConvention` and must be
    passed as a static argument under :func:`jax.jit` (e.g.
    ``static_argnames=['convention']``).

    The photometric luminosity is:

    .. math::

        L = \frac{\int T(\lambda) L_\nu(\lambda) w(\lambda) d\lambda}
                 {\int T(\lambda) w(\lambda) d\lambda}

    where T(λ) is the filter transmission and :math:`w(\lambda)` the bandpass
    weight (:math:`1/\lambda` for ``BESSELL``, :math:`1/\lambda^2` for
    ``ENERGY``).

    The filter is interpolated to the wavelength grid of the SED using
    linear interpolation with zero-padding outside the filter range.
    """
    # Interpolate filter to SED wavelength grid
    filter_trans_interp = jnp.interp(
        wavelength_aa,
        filter_wave_aa,
        filter_trans,
        left=0.0,
        right=0.0,
    )

    # Weighted average with bandpass weight w(lambda)
    weight = filter_trans_interp * _filter_weight(wavelength_aa, convention)
    numerator = jnp.trapezoid(weight * l_nu, wavelength_aa)
    denominator = jnp.trapezoid(weight, wavelength_aa)

    return jnp.where(denominator > 0.0, numerator / denominator, 0.0)


# ── Rest-frame Color ───────────────────────────────────────────────


def rest_frame_color(
    wavelength_aa: jnp.ndarray,
    l_nu: jnp.ndarray,
    filter1_wave_aa: jnp.ndarray,
    filter1_trans: jnp.ndarray,
    filter2_wave_aa: jnp.ndarray,
    filter2_trans: jnp.ndarray,
    *,
    convention: FilterConvention,
) -> float:
    r"""Rest-frame color from two filters (magnitude difference).

    Computes rest-frame photometric color as m1 - m2.

    Parameters
    ----------
    wavelength_aa : array_like, shape (n_wave,)
        Rest-frame wavelength grid in Ångstrom. [Å]
    l_nu : array_like, shape (n_wave,)
        Luminosity density L_ν. [erg s⁻¹ Hz⁻¹] or [Lsun Hz⁻¹]
    filter1_wave_aa : array_like, shape (n_f1,)
        First filter wavelength grid in Ångstrom. [Å]
    filter1_trans : array_like, shape (n_f1,)
        First filter transmission. [dimensionless]
    filter2_wave_aa : array_like, shape (n_f2,)
        Second filter wavelength grid in Ångstrom. [Å]
    filter2_trans : array_like, shape (n_f2,)
        Second filter transmission. [dimensionless]

    Returns
    -------
    float
        Color m1 - m2 (in AB magnitudes). [mag]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.
    ``convention`` is a static
    :class:`~tengri.utils.filter_convention.FilterConvention` and must be
    passed as a static argument under :func:`jax.jit` (e.g.
    ``static_argnames=['convention']``).

    The color is computed from the flux ratio:

    .. math::

        c = m_1 - m_2 = -2.5 \log_{10}(f_1 / f_2)

    where f1, f2 are synthetic fluxes through the two filters.

    If either flux is zero or negative (due to interpolation artifacts),
    the color is set to 0.
    """
    l1 = rest_frame_luminosity(
        wavelength_aa, l_nu, filter1_wave_aa, filter1_trans, convention=convention
    )
    l2 = rest_frame_luminosity(
        wavelength_aa, l_nu, filter2_wave_aa, filter2_trans, convention=convention
    )

    l1_safe = jnp.maximum(l1, 1e-40)
    l2_safe = jnp.maximum(l2, 1e-40)

    color = -2.5 * jnp.log10(l1_safe / l2_safe)

    return jnp.where(
        (l1 > 0.0) & (l2 > 0.0),
        color,
        0.0,
    )
