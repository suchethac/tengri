# SPDX-License-Identifier: BSD-3-Clause
"""Pure JAX functions for computing derived physical quantities from SEDs.

This module provides the computational primitives used by both the lazy
``Prediction`` object (for single-galaxy exploration) and the JIT-compatible
property catalog (:meth:`SEDModel.predict_properties`, for
population-level batch computation via ``jax.vmap``).

All functions are:

- **Pure**: no side effects, no mutation, no caching
- **JIT-compatible**: can be wrapped in ``jax.jit``
- **Differentiable**: gradients flow through all computations
- **Static-shape**: use ``jnp.where`` masks (not dynamic slicing)
  so array shapes are known at trace time

Physical conventions
--------------------

- SED units: erg/s/Hz (rest-frame luminosity L_ν)
- Wavelength: Angstrom (ascending order in ``ssp_wave``)
- Frequency: Hz (``ν = c / λ``, descending when λ is ascending)
- Luminosity integrals: ``L = -∫ L_ν dν`` (negative sign because ν
  is descending when integrated via ``jnp.trapezoid`` with ascending λ)
- Line luminosities: Lsun
- Time: years (ages), converted to Gyr for output where noted
- Mass: Msun

References
----------

- Balogh et al. 1999, ApJ, 527, 54: Dn4000 definition
- Wang et al. 2024, ApJ; modified Balmer break
- Bell 2003, ApJ, 586, 794: FIR-radio correlation
- Murphy et al. 2011, ApJ, 737, 67: radio-SFR calibration
- Condon 1992, ARA&A, 30, 575: thermal radio emission

"""

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from tengri.utils.break_windows import DN4000_BLUE_AA, DN4000_RED_AA
from tengri.utils.magnitudes import fnu_to_ab_mag, lnu_to_absolute_ab_mag
from tengri.utils.physics_constants import C_AA, L_SUN, PC_CM
from tengri.utils.scale import (
    LN10,
    log10_magnitude,
    pow10,
    ratio_or_nan,
    representable_denominator,
    representable_floor,
)

# Re-export for convenience
__all__ = [
    "C_AA",
    "L_SUN",
    "PC_CM",
]

# ── Key emission line wavelengths (rest-frame, Angstrom) ──────────

KEY_LINES = {
    "lya": (1215.67,),
    "civ_1549": (1548.20, 1550.78),
    "oii": (3727.09, 3729.88),
    "hbeta": (4862.68,),
    "oiii_4959": (4960.30,),
    "oiii_5007": (5008.24,),
    "nii_6548": (6549.86,),
    "halpha": (6564.61,),
    "nii_6584": (6585.28,),
    "sii_6717": (6718.29,),
    "sii_6731": (6732.67,),
}
"""Key emission lines for survey diagnostics.

Each value is a tuple of rest-frame wavelengths (Angstrom). For doublets
(e.g., [OII] 3726+3729), both components are listed and their luminosities
are summed by :func:`extract_line_luminosity`.
"""


# ── SFH-based quantities (no SED needed) ──────────────────────────


def _FLOOR() -> float:
    """The ``1e-50`` guard floor these quantities use, made representable (#1492).

    ``1e-50`` is below float32's smallest subnormal (1.4e-45), so every floor
    in this module was **exactly 0.0** in float32: ``log(0) = -inf``, and the
    UV-slope regression came back NaN where float64 returned a finite (wrong
    but survivable) number. ``representable_floor`` raises it to the working
    dtype's smallest normal; float64 keeps ``1e-50`` unchanged.
    """
    from tengri.utils.scale import representable_floor

    return representable_floor(1e-50)


def compute_mass_weighted_age(weights: jnp.ndarray, ssp_ages_yr: jnp.ndarray) -> jnp.ndarray:
    """Mass-weighted stellar age.

    Parameters
    ----------
    weights : array, shape (n_age,)
        CSP mass weights (Msun per SSP age bin), from
        :func:`~tengri.components.stellar.sps.dsps_wrapper.compute_csp_weights`.
    ssp_ages_yr : array, shape (n_age,)
        SSP isochrone ages in years (lookback time).

    Returns
    -------
    float
        Mass-weighted age in Gyr:
        ``Σ(w_i × age_i) / Σ(w_i) / 1e9``.
        NaN when ``Σ(w_i) == 0``; with no mass there is no mass-weighted age.

    Notes
    -----
    **JIT-compatible**: yes.

    Degenerate input returns NaN rather than 0.0 (#1404). A clamped denominator
    alone would yield a finite ``0.0`` here, which reads as "every star just
    formed"; a plausible-looking answer for a model with no stellar mass at all.
    """
    # Select the denominator BEFORE dividing, not the quotient after. The outer
    # ``where`` picks NaN on the degenerate branch but does not protect the
    # reverse pass: both branches are differentiated, the quotient's VJP carries
    # -num/den**2, and a 1e-30 denominator squares to exactly 0.0 in float32
    # (below tiny = 1.18e-38), so the discarded branch contributes 0 * inf = NaN
    # to the surviving one (#1860).
    total = jnp.sum(weights)
    ok = total > 1e-20
    safe_total = jnp.where(ok, total, 1.0)
    return jnp.where(ok, jnp.sum(weights * ssp_ages_yr) / safe_total / 1e9, jnp.nan)


def compute_mass_weighted_metallicity(
    weights: jnp.ndarray,
    ssp_ages_yr: jnp.ndarray,
    log_z: float,
    log_z_initial: float | None = None,
    log_z_final: float | None = None,
) -> jnp.ndarray:
    """Mass-weighted metallicity.

    .. warning::
        ``log_z_initial`` and ``log_z_final`` must be Python ``None``
        or concrete floats, not JAX traced values. The ``if None``
        branch is resolved at trace time, so this function is JIT-safe
        only when the evolving-Z flag is a static Python bool.

    For a single metallicity parameter, this is trivially ``log_z``.
    For evolving metallicity, Z varies linearly with lookback time:

    .. math::

        \\log Z(t) = \\log Z_{\\rm final}
            + (\\log Z_{\\rm initial} - \\log Z_{\\rm final}) \\times t/t_{\\max}

    The mass-weighted value is then ``log10(Σ(w_i × Z_i) / Σ(w_i))``,
    where ``Z_i = 10^{log_z_i}`` is the linear metallicity at each bin.

    Parameters
    ----------
    weights : array, shape (n_age,)
        CSP mass weights.
    ssp_ages_yr : array, shape (n_age,)
        SSP ages in years.
    log_z : float
        Single metallicity log10(Z) (used when not evolving).
    log_z_initial : float, optional
        Initial (oldest) metallicity log10(Z). If None, returns ``log_z``.
    log_z_final : float, optional
        Final (present-day) metallicity log10(Z).

    Returns
    -------
    float
        Mass-weighted metallicity in log10(Z).
    """
    if log_z_initial is None or log_z_final is None:
        return log_z

    t_max = jnp.max(ssp_ages_yr)
    t_frac = ssp_ages_yr / jnp.maximum(t_max, 1.0)
    log_z_per_bin = log_z_final + (log_z_initial - log_z_final) * t_frac
    z_linear = 10.0**log_z_per_bin
    total_w = jnp.sum(weights)
    # NaN, not 0.0, when there is no mass to weight by (#1404). Denominator
    # selected before the divide: see compute_mass_weighted_age for why the
    # outer ``where`` alone leaves the reverse pass NaN in float32 (#1860).
    ok = total_w > 1e-20
    safe_total_w = jnp.where(ok, total_w, 1.0)
    mean_z = jnp.where(ok, jnp.sum(weights * z_linear) / safe_total_w, jnp.nan)
    return jnp.log10(jnp.maximum(mean_z, 1e-30))


# ── SED-based quantities ──────────────────────────────────────────

#: log10 of the solar luminosity [dex re erg/s]. Folded into the bolometric
#: reductions so the erg/s value is never materialized (see _trapz_to_lsun).
LOG10_L_SUN: float = float(np.log10(L_SUN))


def derived_luminosity_lsun(
    derived: Mapping[str, Any], key: str, log_key: str, default: float = 0.0
) -> jnp.ndarray:
    r"""Read an erg/s ``state.derived`` key in :math:`L_\odot`, log companion first.

    The cross-component contract publishes its energy-balance luminosities in
    erg/s (``L_ir``, ``L_absorbed``) alongside a ``log10`` companion
    (``log_L_ir``). For a :math:`10^{10}\,M_\odot` galaxy the linear key is
    ~3.6e43 and is ``inf`` in float32, while the companion is ~43.6 dex and
    exact: and the attenuator computes the companion *first*
    (``L_ir = pow10(log_L_ir)``), so reading it is strictly closer to the
    source. Consumers that divided the linear key by :math:`L_\odot` returned
    ``inf`` for a ~9.5e9 :math:`L_\odot` answer that float32 holds easily
    (issue #1837).

    Parameters
    ----------
    derived : Mapping
        ``state.derived``.
    key : str
        Linear key name [erg/s], used only when the companion is absent.
    log_key : str
        ``log10`` companion key name [dex re erg/s].
    default : float, optional
        Value in erg/s when neither key is present. Default 0.0.

    Returns
    -------
    ndarray, shape ()
        The luminosity in :math:`L_\odot`. Exactly ``0.0`` when the companion
        is ``-inf`` (the "this term is exactly zero" sentinel).

    Notes
    -----
    **JIT/grad/vmap-compatible**: yes. The key presence test is a Python-level
    branch on a static dict, not a traced value.
    """
    log_value = derived.get(log_key)
    if log_value is not None:
        return pow10(jnp.asarray(log_value) - LOG10_L_SUN)
    return jnp.asarray(derived.get(key, default)) / L_SUN


def derived_weights_peak_relative(
    derived: Mapping[str, Any], key: str, log_key: str
) -> jnp.ndarray:
    r"""Per-bin weights from an erg/s ``state.derived`` array, rescaled by their peak.

    For weights used only inside :math:`\sum x_i w_i / \sum w_i`, any factor
    common to every bin cancels exactly, so the absolute scale is free to
    discard; and discarding it is what makes the mean computable in float32.
    ``L_age`` peaks at ~3.3e42 erg/s, so 85 of 93 bins are ``inf`` there and
    ``ssp_ages_yr * L_age`` overflows a second time on top (~1e10 x), while the
    weighted mean itself is of order 1 (issue #1837).

    Parameters
    ----------
    derived : Mapping
        ``state.derived``.
    key : str
        Linear per-bin key [erg/s], used only when the companion is absent.
    log_key : str
        ``log10`` companion key [dex re erg/s].

    Returns
    -------
    ndarray, shape (n_bin,)
        Weights in ``[0, 1]``, the brightest bin exactly ``1.0``. All-zero when
        every bin is dark.

    Notes
    -----
    **JIT/grad/vmap-compatible**: yes. ``-inf`` is the "this bin emits nothing"
    sentinel and powers back to exactly ``0.0``; an all-dark array leaves the
    peak non-finite, so the offset falls back to zero and every weight
    underflows to ``0.0`` exactly as the linear path did.
    """
    log_values = derived.get(log_key)
    if log_values is None:
        return jnp.asarray(derived[key])
    log_values = jnp.asarray(log_values)
    peak = jnp.max(log_values)
    peak = jnp.where(jnp.isfinite(peak), peak, 0.0)
    return pow10(log_values - peak)


def _trapz_to_lsun(integrand: jnp.ndarray, nu: jnp.ndarray) -> jnp.ndarray:
    r"""``-∫ integrand dν`` expressed in :math:`L_\odot`, range-safe in float32.

    .. math::

        L = \frac{-\int L_\nu\,d\nu}{L_\odot}

    where :math:`L_\nu` is the integrand [erg/s/Hz] and :math:`\nu` the frequency
    grid [Hz]. Computing that literally forms the erg/s value first (~1e43 for a
    1e10 Msun galaxy), which exceeds the float32 ceiling of 3.4e38 and returns
    ``inf``; even though the :math:`L_\odot` answer (~1e9) is perfectly
    representable. Factoring the integrand by its peak and folding
    :math:`1/L_\odot` into the same exponent keeps every intermediate in range
    (issue #1206).

    Parameters
    ----------
    integrand : array_like, shape (n_wave,)
        Rest-frame :math:`L_\nu` [erg/s/Hz]; may be signed.
    nu : array_like, shape (n_wave,)
        Frequency grid [Hz], descending when wavelength ascends.

    Returns
    -------
    ndarray, shape ()
        The integral in :math:`L_\odot`. Exactly ``0.0`` for an all-zero
        integrand.

    Notes
    -----
    **JIT/grad/vmap-compatible**: yes. Equal to the naive form to ~1e-14 relative
    in float64; finite in float32 whenever the :math:`L_\odot` result is.
    """
    # stop_gradient: pure factorization constant (#1436). The peak divides the
    # integrand and multiplies back through pow10(log10(peak)), so its derivative
    # contributions cancel analytically. Left free they are two autodiff paths that
    # cancel in float64 but not float32, leaving an uncancelled term.
    peak = jax.lax.stop_gradient(jnp.max(jnp.abs(integrand), initial=0.0))
    peak = jnp.where(peak > 0, peak, jnp.ones_like(peak))
    norm = -jnp.trapezoid(integrand / peak, nu)
    return norm * pow10(jnp.log10(peak) - LOG10_L_SUN)


def compute_bolometric_luminosity(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """Bolometric luminosity from the full SED.

    Integrates L_ν over all frequencies:

    .. math::

        L_{\\rm bol} = -\\int L_\\nu \\, d\\nu

    The negative sign arises because ν is descending when λ is ascending.

    Parameters
    ----------
    sed : array, shape (n_wave,)
        Rest-frame SED in erg/s/Hz.
    wave : array, shape (n_wave,)
        Wavelength grid in Angstrom (ascending).

    Returns
    -------
    float
        Bolometric luminosity in Lsun.
    """
    return _trapz_to_lsun(sed, C_AA / wave)


def compute_l_tir(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """Total infrared luminosity (8–1000 μm).

    Standard definition used in IRX-β studies and IR luminosity functions.

    Parameters
    ----------
    sed : array, shape (n_wave,)
        Rest-frame SED in erg/s/Hz.
    wave : array, shape (n_wave,)
        Wavelength grid in Angstrom.

    Returns
    -------
    float
        L_TIR in Lsun. Zero if no flux in the 8–1000 μm range.
    """
    mask = (wave >= 8.0e4) & (wave <= 1.0e7)  # 8-1000 μm in Angstrom
    sed_ir = jnp.where(mask, sed, 0.0)
    return jnp.maximum(_trapz_to_lsun(sed_ir, C_AA / wave), 0.0)


def _band_integral(f, wave, lo_aa, hi_aa, nu_unit=1.0):
    """Edge-exact trapezoid of ``f`` over frequency in the window, in units of ``nu_unit`` [Hz]."""
    nu = C_AA / wave
    nu_lo = C_AA / hi_aa
    nu_hi = C_AA / lo_aa
    nu_a, nu_b = nu[:-1], nu[1:]  # nu_a > nu_b: wave ascends
    f_a, f_b = f[:-1], f[1:]
    a = jnp.clip(nu_a, nu_lo, nu_hi)
    b = jnp.clip(nu_b, nu_lo, nu_hi)
    # A float32 rest grid spanning 10 A to 3e11 A repeats nodes at the long end
    # (nu_a == nu_b), where the slope is 0/0 and poisons the sum. Such a cell has
    # zero width after clipping, so it carries no weight; the double where keeps
    # the NaN out of the backward pass as well.
    dnu = nu_a - nu_b
    wide = dnu > 0.0
    slope = jnp.where(wide, (f_a - f_b) / jnp.where(wide, dnu, jnp.ones_like(dnu)), 0.0)
    f_at_a = f_b + slope * (a - nu_b)
    f_at_b = f_b + slope * (b - nu_b)
    return jnp.sum(0.5 * (f_at_a + f_at_b) * ((a - b) / nu_unit))


def band_luminosity_offset_and_factor(
    sed: jnp.ndarray, wave: jnp.ndarray, lo_aa: float, hi_aa: float
) -> tuple[float, jnp.ndarray]:
    r"""Band luminosity split as ``factor * 10**offset``, linear in the SED.

    .. math::

        L_{[\lambda_{\rm lo},\lambda_{\rm hi}]} = f \, 10^{o}, \qquad
        f = \int \frac{L_\nu}{10^{o}} \, d\nu, \quad o = 13

    The quadrature is that of :func:`log10_band_luminosity`. The factor is never
    passed through a logarithm, so its derivative survives where the SED is zero.

    Parameters
    ----------
    sed : array, shape (n_wave,)
        Rest-frame :math:`L_\nu` [erg/s/Hz].
    wave : array, shape (n_wave,)
        Rest wavelength grid, ascending [Angstrom].
    lo_aa, hi_aa : float
        Window edges [Angstrom], ``lo_aa < hi_aa``.

    Returns
    -------
    offset : float
        :math:`o` [dex], a constant.
    factor : ndarray, shape ()
        :math:`f` [erg/s]: of the order of the SED peak, so it is finite in float32.

    Notes
    -----
    **JIT/grad/vmap-compatible**: yes; the window is a static Python pair.
    """
    return 13.0, _band_integral(sed, wave, lo_aa, hi_aa, nu_unit=1.0e13)


def log10_band_luminosity(
    sed: jnp.ndarray, wave: jnp.ndarray, lo_aa: float, hi_aa: float
) -> jnp.ndarray:
    r"""log10 of the luminosity in a rest-wavelength window, edge-exact [dex re erg/s].

    .. math::

        L_{[\lambda_{\rm lo},\lambda_{\rm hi}]} =
        \int_{c/\lambda_{\rm hi}}^{c/\lambda_{\rm lo}} L_\nu \, d\nu

    The window edges need not sit on grid nodes: :math:`L_\nu` is taken linear in
    :math:`\nu` between nodes, every grid cell is clipped to the window, and the
    trapezoid rule is applied to the clipped cell. A window with its edges
    between two nodes therefore integrates exactly the requested band, where
    :func:`compute_l_tir` keeps or drops whole nodes.

    Parameters
    ----------
    sed : array, shape (n_wave,)
        Rest-frame :math:`L_\nu` [erg/s/Hz].
    wave : array, shape (n_wave,)
        Rest wavelength grid, ascending [Angstrom].
    lo_aa, hi_aa : float
        Window edges [Angstrom], ``lo_aa < hi_aa``.

    Returns
    -------
    ndarray, shape ()
        :math:`\log_{10}(L / {\rm erg\,s^{-1}})`; ``-inf`` when the window holds
        no positive flux. Formed from the peak-normalized integrand, so the
        ~1e43 erg/s value is never materialized (float32-safe, #1206). Repeated grid
        nodes (a float32 grid) are zero-width cells and carry no weight.

    Notes
    -----
    **JIT/grad/vmap-compatible**: yes; the window is a static Python pair.
    """
    peak = jax.lax.stop_gradient(jnp.max(jnp.abs(sed), initial=0.0))
    peak = jnp.where(peak > 0, peak, jnp.ones_like(peak))
    norm = _band_integral(sed / peak, wave, lo_aa, hi_aa)
    positive = norm > 0.0
    safe = jnp.where(positive, norm, jnp.ones_like(norm))
    log_l = jnp.log10(safe) + jnp.log10(peak)
    return jnp.where(positive, log_l, -jnp.inf)


def compute_l_dust_absorbed(
    sed_intrinsic: jnp.ndarray,
    sed_attenuated: jnp.ndarray,
    wave: jnp.ndarray,
    *,
    include_lyc: bool = False,
) -> jnp.ndarray:
    r"""Dust-absorbed luminosity.

    The energy removed from the stellar SED by dust attenuation:

    .. math::

        L_{\rm abs} = \int_{\lambda \ge \lambda_{\rm LyC}}
            (L_{\nu,\rm intrinsic} - L_{\nu,\rm attenuated}) \, d\nu

    This should equal L_TIR when ``dust_eta_balance = 1.0`` (strict
    energy balance).

    Physics convention (#922): Lyman-continuum photons
    (ionizing side of :data:`~tengri.components.lyc.LYMAN_LIMIT_AA`) ionize
    hydrogen rather than heat dust, so by default they are excluded from the
    integral -- the same edge applied by
    :func:`tengri.forward.energy_balance.bolometric_absorbed_log10`, the
    canonical single source of truth for this quantity, matching CIGALE.
    Both functions share :func:`tengri.forward.energy_balance.
    absorbed_integrand` for the per-node mask AND
    :func:`tengri.components.lyc.edge_trapezoid` for the edge-aware
    reduction, so the mask/quadrature cannot silently drift between the two
    public spellings.

    Parameters
    ----------
    sed_intrinsic : array, shape (n_wave,)
        Unattenuated stellar SED in erg/s/Hz.
    sed_attenuated : array, shape (n_wave,)
        Dust-attenuated stellar SED in erg/s/Hz.
    wave : array, shape (n_wave,)
        Wavelength grid in Angstrom.
    include_lyc : bool, optional
        If ``True``, integrate the full grid (no Lyman-continuum mask),
        recovering the pre-#922 unmasked total. No caller in ``src/`` needs
        this; it exists as an explicit opt-out rather than a second function,
        for a caller that genuinely wants the unmasked total (e.g. a
        precision test comparing against a frozen unmasked reference).
        Default ``False`` (masked, the energy-balance-consistent value).

    Returns
    -------
    float
        Dust-absorbed luminosity in Lsun.

    Notes
    -----
    Peak-factored the same way as :func:`_trapz_to_lsun` (float32-safe,
    #1206), but reduced through :func:`tengri.components.lyc.edge_trapezoid`
    instead of a plain ``jnp.trapezoid``: the grid cell straddling
    ``LYMAN_LIMIT_AA`` gets the step-model rectangle split rather than a
    linear ramp across it (one Lyman edge, module docstring of
    ``tengri.components.lyc``). ``edge_trapezoid`` is positively oriented
    (follows the sign of ``absorbed`` itself, not the grid orientation of
    ``nu``), so unlike :func:`_trapz_to_lsun`'s ``-jnp.trapezoid`` the sign
    here is NOT flipped before the final ``jnp.maximum(..., 0.0)`` clamp.
    """
    from tengri.components.lyc import LYMAN_LIMIT_AA, edge_trapezoid
    from tengri.forward.energy_balance import absorbed_integrand

    lyman_cutoff_aa = None if include_lyc else LYMAN_LIMIT_AA
    absorbed = absorbed_integrand(sed_intrinsic, sed_attenuated, wave, lyman_cutoff_aa)
    side = "all" if lyman_cutoff_aa is None else "nonionizing"
    edge_aa = LYMAN_LIMIT_AA if lyman_cutoff_aa is None else lyman_cutoff_aa
    # stop_gradient: pure factorization constant, mirrors _trapz_to_lsun.
    peak = jax.lax.stop_gradient(jnp.max(jnp.abs(absorbed), initial=0.0))
    safe_peak = jnp.where(peak > 0, peak, jnp.ones_like(peak))
    norm = edge_trapezoid(absorbed / safe_peak, wave, side=side, edge_aa=edge_aa)
    result = norm * pow10(jnp.log10(safe_peak) - LOG10_L_SUN)
    return jnp.maximum(result, 0.0)


def band_integral(wave, y, lam_lo, lam_hi):
    """Edge-inclusive trapezoid integral of ``y`` over exactly ``[lam_lo, lam_hi]``.

    ``y`` is interpolated linearly at the band bounds, so a partial pixel at either
    edge contributes its in-band fraction. Where the grid does not reach a bound,
    the integral covers only the grid's overlap with the band.

    Parameters
    ----------
    wave : array, shape (n_wave,)
        Wavelength in Angstrom (ascending).
    y : array, shape (n_wave,)
        Integrand sampled on ``wave``.
    lam_lo, lam_hi : float
        Band edges [Å].

    Returns
    -------
    integral : float
        :math:`\\int_{\\lambda_{lo}}^{\\lambda_{hi}} y\\,d\\lambda` over the covered band.
    width : float
        Covered band width :math:`\\int d\\lambda` [Å].

    Notes
    -----
    **JIT-compatible**: yes; static shapes. Pixels outside the band are clipped
    onto its bounds, where they have zero width.
    """
    y_lo = jnp.interp(lam_lo, wave, y)
    y_hi = jnp.interp(lam_hi, wave, y)
    xc = jnp.clip(wave, lam_lo, lam_hi)
    yc = jnp.where(wave < lam_lo, y_lo, jnp.where(wave > lam_hi, y_hi, y))
    return jnp.trapezoid(yc, xc), jnp.trapezoid(jnp.ones_like(xc), xc)


def _mean_flux_in_band(sed, wave, lam_lo, lam_hi):
    """Mean flux density in a wavelength band.

    Helper for spectral indices (Dn4000, Balmer break, FUV/NUV).
    Uses ``jnp.where`` masks to keep shapes static for JIT.

    Parameters
    ----------
    sed : array, shape (n_wave,)
        SED in erg/s/Hz.
    wave : array, shape (n_wave,)
        Wavelength in Angstrom (ascending).
    lam_lo, lam_hi : float
        Band edges in Angstrom.

    Returns
    -------
    float
        Mean L_ν in the band (erg/s/Hz).
    """
    # Edge-inclusive trapezoid mean: ∫ sed dλ / ∫ dλ over exactly [lam_lo, lam_hi]
    num, den = band_integral(wave, sed, lam_lo, lam_hi)
    # Return NaN if the band has no wavelength coverage (den ≈ 0). Denominator
    # selected before the divide: see compute_mass_weighted_age (#1860).
    ok = den > 1e-20
    return jnp.where(ok, num / jnp.where(ok, den, 1.0), jnp.nan)


def compute_dn4000(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """Narrow 4000 Å break index (Balogh et al. 1999).

    Defined as the ratio of mean f_ν in the red (4000–4100 Å) to blue
    (3850–3950 Å) windows, published in air and applied in vacuum
    (:mod:`tengri.utils.break_windows`):

    .. math::

        D_n(4000) = \\frac{\\langle f_\\nu \\rangle_{4000-4100}}
                          {\\langle f_\\nu \\rangle_{3850-3950}}

    Values range ~1.0 (young starbursts) to ~2.5 (old passive galaxies).

    Parameters
    ----------
    sed : array, shape (n_wave,)
        SED in erg/s/Hz.
    wave : array, shape (n_wave,)
        Wavelength in Angstrom.

    Returns
    -------
    float
        Dn4000 (dimensionless).
    """
    red = _mean_flux_in_band(sed, wave, *DN4000_RED_AA)
    blue = _mean_flux_in_band(sed, wave, *DN4000_BLUE_AA)
    # NaN for a blue band without flux; the divide is reverse-safe in float32 (#1860, #4353).
    return ratio_or_nan(red, blue)


def compute_balmer_break(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """Modified Balmer break (Wang et al. 2024).

    Optimized for high-redshift galaxies where the classical D4000
    (metal absorption) is weak. Uses a bluer window (3620–3720 Å)
    that captures the hydrogen bound-free discontinuity:

    .. math::

        BB = \\frac{\\langle f_\\nu \\rangle_{4000-4100}}
                   {\\langle f_\\nu \\rangle_{3620-3720}}

    Parameters
    ----------
    sed : array, shape (n_wave,)
        SED in erg/s/Hz.
    wave : array, shape (n_wave,)
        Wavelength in Angstrom.

    Returns
    -------
    float
        Balmer break strength (dimensionless).
    """
    red = _mean_flux_in_band(sed, wave, 4000.0, 4100.0)
    blue = _mean_flux_in_band(sed, wave, 3620.0, 3720.0)
    return ratio_or_nan(red, blue)


def compute_uv_slope_beta(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """UV spectral slope β from 1250–2600 Å.

    Fit to the power-law form ``f_λ ∝ λ^β``. Since the SED is in
    f_ν units, we fit ``ln(f_ν)`` vs ``ln(λ)`` and subtract 2:

    .. math::

        \\beta = \\frac{d \\ln f_\\nu}{d \\ln \\lambda} - 2

    Uses analytic weighted least-squares with a boolean mask as weights,
    keeping array shapes static for JIT.

    Parameters
    ----------
    sed : array, shape (n_wave,)
        SED in erg/s/Hz.
    wave : array, shape (n_wave,)
        Wavelength in Angstrom.

    Returns
    -------
    float
        UV slope β (typically -2.5 to 0 for star-forming galaxies).
    """
    mask = (wave >= 1250.0) & (wave <= 2600.0)
    w = mask.astype(sed.dtype)
    log_wave = jnp.log(jnp.maximum(wave, 1.0))
    log_fnu = jnp.log(jnp.maximum(sed, _FLOOR()))

    # Weighted linear regression: slope = (Σwxy - ΣwxΣwy/Σw) / (Σwx² - (Σwx)²/Σw)
    sw = jnp.sum(w)
    sx = jnp.sum(w * log_wave)
    sy = jnp.sum(w * log_fnu)
    sxx = jnp.sum(w * log_wave**2)
    sxy = jnp.sum(w * log_wave * log_fnu)

    # Three denominators, all previously floored at 1e-30: derivative-unsafe in
    # float32, where 1e-60 flushes to 0.0 and the quotient VJP divides by zero.
    # ``sw`` is selected before the divide (the trailing ``where`` guards the
    # value, not the reverse pass); ``denom`` can vanish on a genuinely
    # degenerate fit, so it takes a derivative-sized floor instead (#1860).
    ok = sw > 1.0
    safe_sw = jnp.where(ok, sw, 1.0)
    denom = sxx - sx**2 / safe_sw
    slope_fnu = (sxy - sx * sy / safe_sw) / jnp.maximum(denom, representable_denominator(1e-30))
    # NaN if no wavelength points in the 1250-2600 Å window, or no flux in it (#4353)
    ok = ok & jnp.any(mask & (sed > 0.0))
    return jnp.where(ok, slope_fnu - 2.0, jnp.nan)


def compute_fuv_flux(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """Mean flux density in the far-UV (1000–1700 Å).

    Traces star formation on ~10–30 Myr timescales, dominated by
    O- and B-type stars.

    Parameters
    ----------
    sed : array, shape (n_wave,)
        SED in erg/s/Hz.
    wave : array, shape (n_wave,)
        Wavelength in Angstrom.

    Returns
    -------
    float
        Mean f_ν in erg/s/Hz.
    """
    return _mean_flux_in_band(sed, wave, 1000.0, 1700.0)


def compute_nuv_flux(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """Mean flux density in the near-UV (1700–3200 Å).

    Traces star formation on ~30–100 Myr timescales, including
    contributions from early- to mid-B type stars.

    Parameters
    ----------
    sed : array, shape (n_wave,)
        SED in erg/s/Hz.
    wave : array, shape (n_wave,)
        Wavelength in Angstrom.

    Returns
    -------
    float
        Mean f_ν in erg/s/Hz.
    """
    return _mean_flux_in_band(sed, wave, 1700.0, 3200.0)


def compute_m_uv(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """Absolute UV magnitude at rest-frame 1500 Å.

    Standard quantity for UV luminosity functions. Computed as the
    mean f_ν in a 100 Å window around 1500 Å, converted to absolute
    AB magnitude assuming the SED is at 10 pc:

    .. math::

        M_{\\rm UV} = -2.5 \\log_{10}\\left(
            \\frac{\\langle L_\\nu \\rangle}{4\\pi (10\\,{\\rm pc})^2}
        \\right) - 48.6

    Parameters
    ----------
    sed : array, shape (n_wave,)
        SED in erg/s/Hz (rest-frame luminosity).
    wave : array, shape (n_wave,)
        Wavelength in Angstrom.

    Returns
    -------
    float
        M_UV in AB magnitudes.
    """
    l_nu = _mean_flux_in_band(sed, wave, 1450.0, 1550.0)
    return lnu_to_absolute_ab_mag(l_nu)


#: Calzetti, Kinney & Storchi-Bergmann 1994, ApJ 429, 582, Table 2: the ten
#: rest-frame windows that measure the UV continuum slope (the 2175 A bump and
#: Lya are excluded). ``(lo, hi)`` in Angstrom.
CALZETTI94_WINDOWS_AA: tuple[tuple[float, float], ...] = (
    (1268.0, 1284.0),
    (1309.0, 1316.0),
    (1342.0, 1371.0),
    (1407.0, 1515.0),
    (1562.0, 1583.0),
    (1677.0, 1740.0),
    (1760.0, 1833.0),
    (1866.0, 1890.0),
    (1930.0, 1950.0),
    (2400.0, 2580.0),
)

#: Rest-frame anchor of the UV luminosity [Angstrom].
UV_ANCHOR_AA: float = 1600.0

#: Minimum number of Calzetti-window grid points that can fix a power law.
_UV_MIN_FIT_POINTS: int = 2

#: Floor under ``L_nu`` before a log, made representable at the working dtype.
_LOG_L_NU_FLOOR: float = 1e-300


def _calzetti_window_mask(wave_np: np.ndarray) -> np.ndarray:
    """True where a grid point lies in one of the Calzetti 1994 UV windows."""
    in_window = np.zeros(wave_np.shape, dtype=bool)
    for lo, hi in CALZETTI94_WINDOWS_AA:
        in_window |= (wave_np >= lo) & (wave_np <= hi)
    return in_window


def _power_law_anchor_weights(lam_fit: np.ndarray) -> np.ndarray:
    """Weights ``c`` with ``log10 L_nu(1600) = c . log10 L_nu`` on the fit points.

    Unweighted least squares of ``log10 L_nu`` on ``log10 lambda``. The design
    depends only on the grid, so the weights are static and every gradient
    with respect to the SED is a fixed linear combination.
    """
    x = np.log10(lam_fit)
    design = np.stack([np.ones_like(x), x], axis=1)
    pseudo_inverse = np.linalg.solve(design.T @ design, design.T)
    anchor = np.array([1.0, np.log10(UV_ANCHOR_AA)])
    return anchor @ pseudo_inverse


def _uv_anchor_plan(wave):
    """Decide how ``L_nu(1600 A)`` is obtained from the grid, once per grid.

    Returns ``(mode, weights)``:

    - ``"in_grid"``: the grid spans 1600 A; plain linear interpolation.
    - ``"extrapolate"``: the grid stops short of 1600 A but has at least two
      Calzetti-window points; ``weights`` (full grid length) give
      ``log10 L_nu(1600)`` as a dot product with ``log10 L_nu``.
    - ``"edge"``: no UV information; the nearest edge value (the legacy clamp).
    - ``"traced"``: ``wave`` is a tracer, so coverage cannot be decided here.

    Warns for ``"extrapolate"`` and ``"edge"``.
    """
    if isinstance(wave, jax.core.Tracer):
        return "traced", None
    from tengri.config.exceptions import warn_measured

    wave_np = np.asarray(wave, dtype=np.float64)
    lo, hi = float(wave_np[0]), float(wave_np[-1])
    if lo <= UV_ANCHOR_AA <= hi:
        return "in_grid", None
    fit_idx = np.flatnonzero(_calzetti_window_mask(wave_np))
    if fit_idx.size < _UV_MIN_FIT_POINTS:
        warn_measured(
            f"SED grid [{lo:g}, {hi:g}] A does not span {UV_ANCHOR_AA:g} A and has "
            f"{fit_idx.size} point(s) in the Calzetti 1994 UV windows; L_nu(1600 A) "
            "falls back to the nearest edge value, which carries no UV information.",
            grid_min_aa=lo,
            grid_max_aa=hi,
            n_fit_points=float(fit_idx.size),
        )
        return "edge", None
    lam_fit = wave_np[fit_idx]
    weights = np.zeros(wave_np.shape, dtype=np.float64)
    weights[fit_idx] = _power_law_anchor_weights(lam_fit)
    warn_measured(
        f"SED grid [{lo:g}, {hi:g}] A does not span {UV_ANCHOR_AA:g} A; L_nu(1600 A) is "
        f"extrapolated along a power law fitted in log-log over {fit_idx.size} "
        f"Calzetti 1994 UV-window points in [{lam_fit.min():g}, {lam_fit.max():g}] A.",
        grid_min_aa=lo,
        grid_max_aa=hi,
        n_fit_points=float(fit_idx.size),
    )
    return "extrapolate", weights


def compute_uv_luminosity_1600(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    r"""Monochromatic UV luminosity :math:`\nu L_\nu` at rest-frame 1600 A [erg/s].

    Used in IRX-beta and ionizing efficiency calculations. Three cases, decided
    from the wavelength grid:

    - The grid spans 1600 A: linear interpolation, exact.
    - The grid stops short of 1600 A but has at least two points in the
      Calzetti 1994 UV windows: power-law UV extrapolation (see Notes).
      Warns.
    - Fewer than two window points: the nearest edge value, the legacy clamp.
      Warns. This is the only case with no better estimate.

    Parameters
    ----------
    sed : array_like, shape (n_wave,)
        SED in erg/s/Hz.
    wave : array_like, shape (n_wave,)
        Wavelength in Angstrom, ascending.

    Returns
    -------
    ndarray, shape ()
        :math:`\nu L_\nu` at 1600 A [erg/s]. Not float32-representable for a
        normal galaxy; prefer :func:`compute_log_uv_luminosity_1600` there.

    Warns
    -----
    UserWarning
        When the grid does not span 1600 A (see the cases above), naming the
        grid range and the method used. Emitted when ``wave`` is concrete;
        under a JAX trace no warning is raised, and the same three cases are
        selected from the traced grid (see Notes).

    Notes
    -----
    **Approximation: power-law UV extrapolation over the Calzetti 1994 windows.**
    Valid when the UV continuum is a power law between the covered window and
    1600 A. :math:`\log_{10} L_\nu` is fitted against :math:`\log_{10}\lambda` on
    the grid points in the Calzetti, Kinney & Storchi-Bergmann (1994, ApJ 429,
    582) windows, and the fitted line is evaluated at 1600 A. Its slope is
    :math:`\beta + 2` for :math:`L_\lambda \propto \lambda^\beta`. Only the
    covered portion is used. The fit weights depend only on the grid, so
    gradients with respect to the SED are finite and exact for the linear fit.

    **Coverage under a trace.** For a concrete ``wave`` the branch is taken in
    Python, so the unused branch is never traced. Under a JAX trace (a ``wave``
    threaded through ``jax.jit`` as an argument) the three cases are selected
    with ``jnp.where`` on the traced coverage, and the values match the
    concrete path: the in-grid interpolation where the grid spans 1600 A, the
    power-law extrapolation otherwise when two window points exist, and the
    nearest edge value otherwise. The power-law weights are the same weighted
    least-squares fit, written with masked sums so the shapes stay static.
    No branch divides by or takes the log of an unselected value, so the
    gradient is finite in every case. **A traced call cannot warn**: the
    coverage warnings of the concrete path are not emitted under a trace.

    **JIT/grad/vmap-compatible**: yes, concrete or traced ``wave``; float32
    safe for the log form (see :func:`compute_log_uv_luminosity_1600`).
    """
    mode, weights = _uv_anchor_plan(wave)
    nu_1600 = C_AA / 1600.0
    if mode == "traced":
        return nu_1600 * _traced_l_nu_1600(sed, wave)
    if mode == "extrapolate":
        log_l_nu = jnp.log10(jnp.maximum(sed, representable_floor(_LOG_L_NU_FLOOR)))
        l_nu_1600 = jnp.power(10.0, jnp.dot(weights, log_l_nu))
    elif mode == "edge":
        l_nu_1600 = jnp.interp(UV_ANCHOR_AA, wave, sed)
    else:
        l_nu_1600 = jnp.interp(UV_ANCHOR_AA, wave, sed, left=jnp.nan, right=jnp.nan)
    return nu_1600 * l_nu_1600


def _calzetti_window_mask_traced(wave: jnp.ndarray) -> jnp.ndarray:
    """True where a traced grid point lies in one of the Calzetti 1994 UV windows."""
    in_window = jnp.zeros(wave.shape, dtype=bool)
    for lo, hi in CALZETTI94_WINDOWS_AA:
        in_window = in_window | ((wave >= lo) & (wave <= hi))
    return in_window


def _traced_uv_candidates(sed: jnp.ndarray, wave: jnp.ndarray):
    """The traced-path candidates: ``(use_fit, log10_l_fit, l_edge_or_in_grid)``.

    ``use_fit`` is True where the grid stops short of 1600 A and has at least
    two Calzetti-window points. ``log10_l_fit`` is the power-law extrapolation
    in ``log10 L_nu`` (weighted least squares of ``log10 L_nu`` on
    ``log10 lambda`` over the window points, evaluated at 1600 A, with
    centered abscissae so the normal equations stay well conditioned).
    ``l_edge_or_in_grid`` is the clamped linear interpolation: the in-grid value
    where the grid spans 1600 A, and the nearest edge value otherwise.

    Every denominator is replaced by a safe value where it would be zero, and
    every log argument is floored, so all three are finite for any input.
    """
    spans = _grid_spans_1600(wave)
    fit = _calzetti_window_mask_traced(wave)
    n_fit = jnp.sum(fit)
    use_fit = (~spans) & (n_fit >= _UV_MIN_FIT_POINTS)
    n_safe = jnp.where(n_fit >= _UV_MIN_FIT_POINTS, n_fit, 1).astype(wave.dtype)
    x = jnp.where(fit, jnp.log10(jnp.where(fit, wave, 1.0)), 0.0)
    x_mean = jnp.sum(x) / n_safe
    u = jnp.where(fit, x - x_mean, 0.0)
    suu = jnp.sum(u * u)
    suu_safe = jnp.where(suu > 0.0, suu, 1.0)
    x0 = jnp.log10(jnp.asarray(UV_ANCHOR_AA, dtype=wave.dtype))
    weights = jnp.where(fit, 1.0 / n_safe + (x0 - x_mean) * u / suu_safe, 0.0)
    log_l_nu = jnp.log10(jnp.maximum(sed, representable_floor(_LOG_L_NU_FLOOR)))
    log_fit = jnp.dot(weights, log_l_nu)
    l_interp = jnp.interp(UV_ANCHOR_AA, wave, sed)
    return use_fit, log_fit, l_interp


def _traced_l_nu_1600(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """``L_nu(1600 A)`` under a trace: the traced selection of the three cases."""
    use_fit, log_fit, l_interp = _traced_uv_candidates(sed, wave)
    l_fit = pow10(jnp.where(use_fit, log_fit, 0.0))
    return jnp.where(use_fit, l_fit, l_interp)


#: ``log10(c / 1600 A)`` [dex re Hz]: the 1600 A pivot frequency, kept in the
#: exponent so ``nu L_nu`` is never materialized (see
#: :func:`compute_log_uv_luminosity_1600`).
LOG10_NU_1600: float = float(np.log10(C_AA / 1600.0))


def compute_log_uv_luminosity_1600(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    r"""``log10`` of the monochromatic UV luminosity at rest-frame 1600 A.

    .. math::

        \log_{10}\left(\frac{(\nu L_\nu)_{1600\,\mathrm{A}}}{\mathrm{erg/s}}\right)

    The range-safe companion to :func:`compute_uv_luminosity_1600`. That
    function returns :math:`\nu L_\nu` in erg/s, which is ~5e42 for a
    :math:`10^{10}\,M_\odot` galaxy and therefore **not representable in
    float32** at all: its ``inf`` then propagated into ``irx`` as ``NaN``, even
    though IRX itself is a dex ratio of order unity (issue #1837).

    The coverage cases (in grid, power-law extrapolation, edge fallback) are
    those of :func:`compute_uv_luminosity_1600`; the warnings and the
    approximation flag carry over unchanged.

    Parameters
    ----------
    sed : array_like, shape (n_wave,)
        Rest-frame :math:`L_\nu` [erg/s/Hz].
    wave : array_like, shape (n_wave,)
        Rest-frame wavelength grid [Angstrom], ascending.

    Returns
    -------
    ndarray, shape ()
        :math:`\log_{10}(\nu L_\nu)` [dex re erg/s]. ``-inf`` where the
        interpolated :math:`L_\nu` is exactly zero, following the
        :func:`~tengri.utils.scale.log10_magnitude` sentinel contract. Finite
        for every concrete grid: a grid with no UV information returns the
        nearest-edge value (with a warning), and a grid short of 1600 A returns
        the power-law extrapolation (with a warning).

    Warns
    -----
    UserWarning
        As for :func:`compute_uv_luminosity_1600`.

    Notes
    -----
    **Approximation: power-law UV extrapolation over the Calzetti 1994 windows**
    when the grid stops short of 1600 A; see :func:`compute_uv_luminosity_1600`.
    Valid when the UV continuum is a power law between the covered window and
    1600 A.

    **JIT/grad/vmap-compatible**: yes for a concrete or traced grid; under a
    trace the coverage cases are selected with ``jnp.where`` and no warning is
    raised (see :func:`compute_uv_luminosity_1600`). Equal to
    ``log10(compute_uv_luminosity_1600(...))`` to ~1e-15 relative in float64,
    and finite in float32 wherever :math:`L_\nu` itself is. The extrapolated
    branch takes the log of :math:`L_\nu` under a representable floor, so a
    zero :math:`L_\nu` at a fit point is finite (very negative), not ``-inf``.
    """
    mode, weights = _uv_anchor_plan(wave)
    if mode == "traced":
        return _traced_log_uv_1600(sed, wave)
    if mode == "extrapolate":
        log_l_nu = jnp.log10(jnp.maximum(sed, representable_floor(_LOG_L_NU_FLOOR)))
        return jnp.dot(weights, log_l_nu) + LOG10_NU_1600
    if mode == "edge":
        l_nu_1600 = jnp.interp(UV_ANCHOR_AA, wave, sed)
        return log10_magnitude(l_nu_1600) + LOG10_NU_1600
    l_nu_1600 = jnp.interp(UV_ANCHOR_AA, wave, sed, left=jnp.nan, right=jnp.nan)
    return log10_magnitude(l_nu_1600) + LOG10_NU_1600


def _traced_log_uv_1600(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """``log10(nu L_nu)`` at 1600 A under a trace: the traced selection of the three cases.

    The in-grid and edge cases share ``log10_magnitude`` of the clamped
    interpolation, so ``-inf`` for an exactly zero value is kept. The log is
    taken of a safe ``1.0`` where the power-law case is selected, so no branch
    carries an infinity into the gradient.
    """
    use_fit, log_fit, l_interp = _traced_uv_candidates(sed, wave)
    log_interp = log10_magnitude(jnp.where(use_fit, 1.0, l_interp))
    return jnp.where(use_fit, log_fit, log_interp) + LOG10_NU_1600


def _grid_spans_1600(wave: jnp.ndarray) -> jnp.ndarray:
    """True when the ascending ``wave`` grid covers the 1600 A anchor."""
    return (wave[0] <= 1600.0) & (wave[-1] >= 1600.0)


def compute_irx(
    l_tir_lsun: jnp.ndarray,
    l_uv_erg: jnp.ndarray | None = None,
    *,
    log_l_uv_erg: jnp.ndarray | None = None,
) -> jnp.ndarray:
    r"""Infrared excess :math:`\mathrm{IRX} = \log_{10}(L_\mathrm{TIR}/L_\mathrm{UV})`.

    .. math::

        \mathrm{IRX} = \log_{10}\left(\frac{L_\mathrm{TIR}}{L_\mathrm{UV}}\right)
                     = \log_{10} L_\mathrm{TIR}[L_\odot] + \log_{10} L_\odot
                       - \log_{10} L_\mathrm{UV}[\mathrm{erg/s}]

    Parameters
    ----------
    l_tir_lsun : array_like, shape ()
        Total IR luminosity [Lsun].
    l_uv_erg : array_like, shape (), optional
        UV luminosity :math:`\nu L_\nu` [erg/s]. Mutually exclusive with
        ``log_l_uv_erg``. **Not float32-representable** for a normal galaxy
        (~5e42 against a 3.4e38 ceiling); prefer the log form there.
    log_l_uv_erg : array_like, shape (), optional
        :math:`\log_{10}(\nu L_\nu / (\mathrm{erg/s}))` [dex], as returned by
        :func:`compute_log_uv_luminosity_1600`. The float32-safe route.

    Returns
    -------
    ndarray, shape ()
        IRX [dex].

    Raises
    ------
    TypeError
        If neither or both of ``l_uv_erg`` and ``log_l_uv_erg`` are given.

    Notes
    -----
    **JIT/grad/vmap-compatible**: yes.

    Evaluated as a difference of logarithms rather than a ratio. The previous
    form materialized ``l_tir_lsun * L_SUN`` (~7e41 erg/s), which overflows
    float32 on its own; so IRX was ``NaN`` there even when both inputs were
    finite, and even though IRX is a dex ratio of order unity (issue #1837).
    Clamping in the log domain is exactly equivalent to the previous linear
    clamp because ``log10`` is monotone:
    ``log10(max(x, f)) == max(log10(x), log10(f))``. float64 is unchanged to
    ~1e-15 absolute.
    """
    if (l_uv_erg is None) == (log_l_uv_erg is None):
        raise TypeError(
            "compute_irx requires exactly one of l_uv_erg (linear, erg/s) or "
            "log_l_uv_erg (dex). Pass log_l_uv_erg from "
            "compute_log_uv_luminosity_1600 for a float32-safe result."
        )
    log_floor = jnp.log10(jnp.asarray(_FLOOR()))
    log_l_tir_erg = jnp.maximum(log10_magnitude(l_tir_lsun) + LOG10_L_SUN, log_floor)
    if log_l_uv_erg is None:
        log_uv = jnp.maximum(log10_magnitude(l_uv_erg), log_floor)
    else:
        log_uv = jnp.maximum(jnp.asarray(log_l_uv_erg), log_floor)
    return log_l_tir_erg - log_uv


def compute_rest_uv_color(sed: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray:
    """Rest-frame U-V color from rectangular band approximations.

    Definition: the AB color between two rectangular top-hats on the rest-frame
    :math:`L_\\nu`, 3200–3900 Å (U) minus 5000–5800 Å (V). It is not FUV−NUV and
    not f_1500 − f_2300.

    Uses approximate Johnson U (3200–3900 Å) and V (5000–5800 Å)
    bands. Sufficient for UVJ classification; for precision photometry
    use ``model.predict(params).magnitudes()`` with loaded
    filter curves.

    Parameters
    ----------
    sed : array, shape (n_wave,)
        SED in erg/s/Hz.
    wave : array, shape (n_wave,)
        Wavelength in Angstrom.

    Returns
    -------
    float
        U - V in AB magnitudes.
    """
    f_u = _mean_flux_in_band(sed, wave, 3200.0, 3900.0)
    f_v = _mean_flux_in_band(sed, wave, 5000.0, 5800.0)
    mag_u = fnu_to_ab_mag(f_u)
    mag_v = fnu_to_ab_mag(f_v)
    return mag_u - mag_v


# ── Luminosity-weighted quantities (need per-bin SED info) ────────


#: Dynamic range demanded of the per-bin sum before a luminosity-weighted mean
#: is considered meaningful. A pure ratio, so it carries no units and survives
#: any rescaling of the bins.
_WEIGHT_SUM_REL_FLOOR = 1e-12


def _emits_enough_to_weight_by(l_per_bin: jnp.ndarray, l_total: jnp.ndarray) -> jnp.ndarray:
    """Is there enough light for ``sum(l * x) / sum(l)`` to mean anything?

    Scale-free by construction: compares the sum against the largest single
    bin, so it tests the *shape* of the distribution rather than its
    magnitude.

    This replaces a bare ``l_total > 1e-20``. That constant was chosen when
    :func:`_per_bin_luminosity_relative` returned erg/s; the helper now divides
    by the peak of ``ssp_flux_at_z`` and drops ``L_sun``, rescaling its output
    by ~3.8e18, so the threshold stopped being anchored to anything the moment
    the units moved under it. It kept passing because the live regime sits ~44
    decades clear of it either way: the constant did not change, its meaning
    did.

    Parameters
    ----------
    l_per_bin : array_like, shape (n_age,)
        Per-age-bin luminosity in any common units.
    l_total : array_like, scalar
        ``sum(l_per_bin)``, passed in because both callers already have it.

    Returns
    -------
    ndarray, shape (), bool
        True when a weighted mean is meaningful.

    Notes
    -----
    **JIT/grad/vmap-safe**: yes. Boolean output, so it carries no gradient; the
    callers pair it with a where-dummy denominator to keep theirs finite.
    """
    scale = jnp.max(jnp.abs(l_per_bin), initial=0.0)
    return l_total > _WEIGHT_SUM_REL_FLOOR * scale


def weighted_mean_or_nan(values: jnp.ndarray, weights: jnp.ndarray) -> jnp.ndarray:
    r"""Weighted mean ``sum(values * weights) / sum(weights)``, NaN when degenerate.

    Parameters
    ----------
    values : array_like, shape (n_bin,)
        Quantity to average, in any units.
    weights : array_like, shape (n_bin,)
        Non-negative weights in one common unit; only ratios matter.

    Returns
    -------
    ndarray, shape ()
        :math:`\frac{\sum_i values_i \, weights_i}{\sum_i weights_i}` when there
        is enough weight to average by, NaN otherwise. With no weight the
        quantity is undefined, and a clamped denominator would return a
        plausible-but-finite 0.0 that reads as a real measurement (#1404).

    Notes
    -----
    **JIT-compatible**: yes. The emptiness test is
    :func:`_emits_enough_to_weight_by`, which is scale-free, so rescaling the
    weights cannot flip the branch. The denominator is selected before the
    divide: ``jnp.where(live, total, 1.0)`` keeps the discarded branch's VJP
    finite instead of dividing by a squared 1e-30 floor (#1860), so
    ``jax.grad`` stays finite even on the all-zero branch.
    """
    total = jnp.sum(weights)
    live = _emits_enough_to_weight_by(weights, total)
    safe_total = jnp.where(live, total, 1.0)
    return jnp.where(live, jnp.sum(values * weights) / safe_total, jnp.nan)


def _per_bin_luminosity_relative(
    weights: jnp.ndarray, ssp_flux_at_z: jnp.ndarray, wave: jnp.ndarray
) -> jnp.ndarray:
    """Per-age-bin bolometric luminosity up to one common positive factor.

    The erg/s spelling this replaces multiplied by ``L_sun`` *inside* the
    vmapped body, forming ~1e41 per bin; above the float32 ceiling. Every
    consumer forms a luminosity-weighted *average* (``sum(l * x) / sum(l)``),
    where any common positive factor cancels exactly, so that value is never
    needed. Dropping the ``L_sun`` conversion and the overall peak is therefore
    behavior-preserving for the ratios and removes the overflow (issue #1206).

    Parameters
    ----------
    weights : array_like, shape (n_age,)
        CSP mass weights [Msun per bin].
    ssp_flux_at_z : array_like, shape (n_age, n_wave)
        Metallicity-interpolated SSP flux [Lsun/Hz/Msun].
    wave : array_like, shape (n_wave,)
        Wavelength grid [Angstrom].

    Returns
    -------
    ndarray, shape (n_age,)
        Per-bin luminosity in arbitrary (shared) units; ratios only.

    Notes
    -----
    **JIT/grad/vmap-compatible**: yes.
    """
    nu = C_AA / wave
    # stop_gradient: factorization constant (#1436). Unlike the other peak-factored
    # reductions this one never multiplies the peak back: but both consumers
    # (luminosity-weighted age and metallicity, the only two, and this helper is
    # private) divide by ``sum(l_per_bin)``, so ``(sum L_i a_i / p) / (sum L_j / p)``
    # is exactly p-independent and the peak's derivative is analytically zero.
    # That is what the "ratios only" contract above buys.
    #
    # The one regime where p would survive is the degenerate branch in those callers
    # (see ``_emits_enough_to_weight_by``). It cannot arise for a real galaxy: the
    # sum runs many decades above the largest bin's rounding: and that branch returns
    # NaN, which has no meaningful derivative either way.
    peak = jax.lax.stop_gradient(jnp.max(jnp.abs(ssp_flux_at_z), initial=0.0))
    peak = jnp.where(peak > 0, peak, jnp.ones_like(peak))

    def _lbol_one_bin(w_i, flux_i):
        return -jnp.trapezoid(w_i * (flux_i / peak), nu)

    return jax.vmap(_lbol_one_bin)(weights, ssp_flux_at_z)


def compute_luminosity_weighted_age(
    weights: jnp.ndarray,
    ssp_flux_at_z: jnp.ndarray,
    ssp_ages_yr: jnp.ndarray,
    wave: jnp.ndarray,
) -> jnp.ndarray:
    """Luminosity-weighted stellar age.

    Weights each SSP bin by its bolometric luminosity rather than its
    mass, giving a diagnostic biased toward the light-dominating
    population.

    Parameters
    ----------
    weights : array, shape (n_age,)
        CSP mass weights.
    ssp_flux_at_z : array, shape (n_age, n_wave)
        Metallicity-interpolated SSP flux.
    ssp_ages_yr : array, shape (n_age,)
        SSP ages in years.
    wave : array, shape (n_wave,)
        Wavelength in Angstrom.

    Returns
    -------
    float
        Luminosity-weighted age in Gyr.
    """
    l_per_bin = _per_bin_luminosity_relative(weights, ssp_flux_at_z, wave)
    l_total = jnp.sum(l_per_bin)
    live = _emits_enough_to_weight_by(l_per_bin, l_total)
    # NaN, not 0.0, when the population emits nothing to weight by (#1404).
    return jnp.where(
        live,
        jnp.sum(l_per_bin * ssp_ages_yr) / jnp.where(live, l_total, 1.0) / 1e9,
        jnp.nan,
    )


def compute_luminosity_weighted_metallicity(
    weights: jnp.ndarray,
    ssp_flux_at_z: jnp.ndarray,
    ssp_ages_yr: jnp.ndarray,
    wave: jnp.ndarray,
    log_z: float,
    log_z_initial: float | None = None,
    log_z_final: float | None = None,
) -> jnp.ndarray:
    """Luminosity-weighted metallicity.

    Parameters
    ----------
    weights : array, shape (n_age,)
        CSP mass weights.
    ssp_flux_at_z : array, shape (n_age, n_wave)
        Metallicity-interpolated SSP flux.
    ssp_ages_yr : array, shape (n_age,)
        SSP ages in years.
    wave : array, shape (n_wave,)
        Wavelength in Angstrom.
    log_z : float
        Single metallicity log10(Z).
    log_z_initial, log_z_final : float, optional
        For evolving metallicity.

    Returns
    -------
    float
        Luminosity-weighted metallicity in log10(Z).
    """
    if log_z_initial is None or log_z_final is None:
        return log_z

    l_per_bin = _per_bin_luminosity_relative(weights, ssp_flux_at_z, wave)
    l_total = jnp.sum(l_per_bin)

    t_max = jnp.max(ssp_ages_yr)
    t_frac = ssp_ages_yr / jnp.maximum(t_max, 1.0)
    log_z_per_bin = log_z_final + (log_z_initial - log_z_final) * t_frac
    z_linear = 10.0**log_z_per_bin

    live = _emits_enough_to_weight_by(l_per_bin, l_total)
    # NaN, not 0.0, when the population emits nothing to weight by (#1404).
    mean_z = jnp.where(
        live, jnp.sum(l_per_bin * z_linear) / jnp.where(live, l_total, 1.0), jnp.nan
    )
    return jnp.log10(jnp.maximum(mean_z, 1e-30))


# ── Emission line extraction ──────────────────────────────────────


#: Largest ``|Delta lambda|`` [Angstrom] at which a catalog line answers for a
#: requested one.
#:
#: The lookup is a nearest-wavelength ``argmin``, which always returns
#: *something*: on a catalog missing the requested line it returns a different
#: line's luminosity, with nothing to say so. Measured against the sparsest
#: catalog in the package, CB_19's ten lines: every genuine match is within
#: 1.92 A (the widest being [NII] 6584, which that file tabulated in air against a
#: vacuum target; CB_19's loader now converts it, leaving ~0.1 A) and every genuine
#: miss is at least 47.9 A away ([OIII] 4959, which
#: that catalog does not carry). 5 A separates the two populations with an
#: order of magnitude of margin on the miss side.
_CROSS_CATALOG_LINE_TOL_AA: float = 5.0


def _matched_line_indices(
    line_waves: jnp.ndarray, target_waves: tuple[float, ...]
) -> tuple[list[jnp.ndarray], list[jnp.ndarray], jnp.ndarray]:
    """Nearest catalog entry for each target, and whether it is close enough.

    Parameters
    ----------
    line_waves : array, shape (n_lines,)
        Catalog rest-frame wavelengths [Angstrom].
    target_waves : tuple of float
        Requested rest-frame wavelengths [Angstrom].

    Returns
    -------
    indices : list of ndarray
        Nearest catalog index per target, one scalar array each.
    keep : list of ndarray
        Per-target boolean: within :data:`_CROSS_CATALOG_LINE_TOL_AA` **and** not
        already counted under an earlier target.
    any_match : ndarray
        Boolean: at least one target found a catalog line within tolerance.

    Notes
    -----
    **JIT-compatible**: yes; ``target_waves`` is a Python tuple, so the loops
    unroll at trace time and only the comparisons are traced.

    De-duplication is what lets a blended catalog entry stay correct. CB_19
    carries [OII] as one 3727 A entry and C IV as one 1549 A entry, so both
    members of those doublets match the *same* index; summing the matches
    without de-duplicating would double the blend.
    """
    from tengri.observation.eline_marginalization import _match_to_catalog

    nearest, matched, _ = _match_to_catalog(
        jnp.asarray(target_waves), line_waves, _CROSS_CATALOG_LINE_TOL_AA
    )
    indices = [nearest[j] for j in range(len(target_waves))]
    within = [matched[j] for j in range(len(target_waves))]
    keep: list[jnp.ndarray] = []
    for j, idx in enumerate(indices):
        duplicate = jnp.zeros((), dtype=bool)
        for earlier in indices[:j]:
            duplicate = jnp.logical_or(duplicate, idx == earlier)
        keep.append(jnp.logical_and(within[j], jnp.logical_not(duplicate)))
    any_match = within[0]
    for flag in within[1:]:
        any_match = jnp.logical_or(any_match, flag)
    return indices, keep, any_match


def extract_line_luminosity(
    line_waves: jnp.ndarray, line_lums: jnp.ndarray, target_waves: tuple[float, ...]
) -> jnp.ndarray:
    """Extract emission line luminosity by wavelength matching.

    For doublets (multiple target wavelengths), the luminosities
    of all matched components are summed.

    Parameters
    ----------
    line_waves : array, shape (n_lines,)
        Rest-frame line wavelengths from nebular model.
    line_lums : array, shape (n_lines,)
        Line luminosities. **Unit-preserving**: this function indexes and sums,
        so the output carries whatever unit the input did. Its caller
        :func:`~tengri.forward.component_factory.state_to_emission_lines`
        passes ``state.derived["line_lums"]``, which is [erg/s].
    target_waves : tuple of float
        Target wavelength(s) in Angstrom. For doublets, pass both
        components (e.g., ``(3727.09, 3729.88)`` for [OII]).

    Returns
    -------
    float
        Total line luminosity, in the same unit as ``line_lums``. Returns NaN
        if ``line_waves`` is empty (no nebular model) **or** if no catalog
        line lies within :data:`_CROSS_CATALOG_LINE_TOL_AA` of any target.

    Notes
    -----
    This said "Lsun" on both sides until #1559, at which point the only caller
    had been passing erg/s for some time. Nothing computed the wrong answer
    (the function never converts), but the docstring was evidence for the belief
    that the published catalog was in Lsun, which is how three backends came to
    publish it that way.

    The match is nearest-wavelength, and an unconditional ``argmin`` always
    returns a value: on CB_19's ten-line catalog, which carries no [OIII] 4959,
    ``oiii_4959`` used to return the 5007 entry, so both members of the doublet
    came back bit-identical while the accessors read as two measurements
    (#2181). A target with no catalog line within tolerance now contributes
    nothing, and a request whose targets all miss returns NaN: the same signal
    this function already used for "no nebular model".
    """
    if line_waves.shape[0] == 0:
        return jnp.array(jnp.nan)

    indices, keep, any_match = _matched_line_indices(line_waves, target_waves)
    total = jnp.array(0.0)
    for idx, flag in zip(indices, keep):
        total = total + jnp.where(flag, line_lums[idx], 0.0)

    return jnp.where(any_match, total, jnp.nan)


def extract_log_line_luminosity(
    line_waves: jnp.ndarray, log_line_lums: jnp.ndarray, target_waves: tuple[float, ...]
) -> jnp.ndarray:
    r"""``log10`` of :func:`extract_line_luminosity`, without forming the linear value.

    The float32-safe companion. Line luminosities are ~1e40-1e42 erg/s, past
    float32's 3.4e38 ceiling, so the linear extraction is ``inf`` there and a
    ``log10`` taken afterwards inherits it; a log companion computed *after* the
    overflow is a no-op (#1534). This reads the upstream ``log_line_lums`` instead
    and never leaves the log domain.

    Parameters
    ----------
    line_waves : array, shape (n_lines,)
        Rest-frame line wavelengths [Angstrom].
    log_line_lums : array, shape (n_lines,)
        ``log10`` line luminosities [dex re erg/s]. **Unit-preserving in the same
        sense as the linear form**: the output is ``log10`` of whatever unit the
        input is the ``log10`` of.
    target_waves : tuple of float
        Target wavelength(s) [Angstrom]. For doublets, pass both components.

    Returns
    -------
    ndarray, scalar
        ``log10`` of the summed luminosity [dex]. NaN if ``line_waves`` is empty
        or no target matches a catalog line, matching the linear form.

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes; ``logsumexp`` is smooth, and a
    component that is exactly zero enters as ``-inf`` and drops out of the sum
    without producing NaN.

    .. math::

        \log_{10} \sum_k L_k = \frac{1}{\ln 10}\,
            \mathrm{logsumexp}_k\!\left(\ln 10 \cdot \log_{10} L_k\right)

    **The sum is the whole difficulty.** Doublets ([OII] 3727+3730, and the
    ``key_lines`` entries that pair components) sum their matched entries, and a
    sum is not a log-domain operation; taking the max, or adding the logs, would
    both be wrong. ``logsumexp`` is exact for it and is the same primitive
    ``_derive_cue_params_from_ssp`` uses for ``total_logqion``.

    For a single-wavelength target the sum has one term and this reduces to the
    stored value exactly, so the common case costs nothing in accuracy.
    """
    if line_waves.shape[0] == 0:
        return jnp.array(jnp.nan)

    # An unmatched or duplicated target enters as -inf, which is the additive
    # identity in the log domain and drops out of the sum exactly.
    indices, keep, any_match = _matched_line_indices(line_waves, target_waves)
    stacked = jnp.stack(
        [jnp.where(flag, log_line_lums[idx], -jnp.inf) for idx, flag in zip(indices, keep)]
    )
    return jnp.where(any_match, logsumexp(LN10 * stacked) / LN10, jnp.nan)


# ── Radio quantities (empirical scaling relations) ────────────────


def compute_l_radio_thermal(q_h: jnp.ndarray) -> jnp.ndarray:
    """Thermal (free-free) radio luminosity at 1.4 GHz from Q_H.

    Following Condon (1992), the thermal radio luminosity is:

    .. math::

        L_{\\rm th}(1.4\\,{\\rm GHz}) \\approx 5.5 \\times 10^{-28}
            \\times (T_e / 10^4)^{0.45} \\times Q_H

    assuming T_e = 10^4 K.

    Parameters
    ----------
    q_h : float
        Ionizing photon production rate in photons/s.

    Returns
    -------
    float
        Thermal radio luminosity at 1.4 GHz in erg/s/Hz.

    Notes
    -----
    **float64 only.** ``q_h`` is ~1e53-1e56 photons/s, past float32's 3.4e38
    ceiling at any physical ionizing rate; there is no in-range linear form
    to accept. Use :func:`compute_l_radio_thermal_from_log_qh` under float32
    (no ``src/`` caller reads this function today -- radio uses the
    ``_from_log_qh`` twin, #1206 §C).
    """
    return 5.5e-28 * q_h


def compute_l_radio_thermal_from_log_qh(log_q_h: jnp.ndarray) -> jnp.ndarray:
    r"""Thermal (free-free) radio luminosity at 1.4 GHz from :math:`\log_{10} Q_H`.

    Log-domain form of :func:`compute_l_radio_thermal`: folds the ~1e56 Q_H into the
    exponent so no float32-overflowing intermediate is materialized (#1206).

    .. math::

        \log_{10} L_{\rm th} = \log_{10} Q_H + \log_{10}(5.5\times10^{-28})

    Parameters
    ----------
    log_q_h : array_like, scalar
        log10 of the ionizing photon rate [dex re photons/s]; -inf for zero flux.

    Returns
    -------
    ndarray, shape ()
        Thermal 1.4 GHz luminosity [erg/s/Hz]; 0.0 when ``log_q_h`` is -inf.

    Notes
    -----
    JIT/grad/vmap-safe. Equals ``compute_l_radio_thermal(10**log_q_h)`` to ~1e-12 in
    float64 and stays finite in float32.
    """
    from tengri.utils.scale import pow10

    return pow10(log_q_h + jnp.log10(5.5e-28))


_TINY = 1e-30  # Floor for safe division (shared with radio/stellar components)


def compute_xi_ion_from_log_qh(
    log_q_h: jnp.ndarray, sed: jnp.ndarray, wave: jnp.ndarray
) -> jnp.ndarray:
    r"""Ionizing photon production efficiency :math:`\xi_{\rm ion}` [Hz/erg] from log10(Q_H).

    Computed in the log domain so the FUV luminosity density never materializes as a
    linear float32 intermediate (#1206). Units: photons/s over erg/s/Hz gives Hz/erg (#3543).

    .. math::

        \xi_{\rm ion} = \frac{Q_H}{L_{\nu,\rm FUV}}

    Parameters
    ----------
    log_q_h : array_like, scalar
        log10 ionizing photon rate [dex re photons/s].
    sed : array_like, shape (n_wave,)
        Rest-frame :math:`L_\nu` [erg/s/Hz] used to measure the FUV.
    wave : array_like, shape (n_wave,)
        Rest-frame wavelength grid [Angstrom].

    Returns
    -------
    ndarray, shape ()
        :math:`\xi_{\rm ion}` [Hz/erg]; float32-finite.
    """
    from tengri.utils.scale import pow10

    fuv = compute_fuv_flux(sed, wave)
    fuv_pos = fuv > 0
    log_l_nu_uv = jnp.where(fuv_pos, jnp.log10(jnp.where(fuv_pos, fuv, 1.0)), jnp.log10(_TINY))
    log_l_nu_uv = jnp.maximum(log_l_nu_uv, jnp.log10(_TINY))
    return pow10(log_q_h - log_l_nu_uv)


def compute_q_ir(l_tir_lsun: jnp.ndarray, l_1p4ghz: jnp.ndarray) -> jnp.ndarray:
    """FIR-radio correlation parameter q_TIR.

    .. math::

        q_{\\rm TIR} = \\log_{10}\\left(
            \\frac{L_{\\rm TIR}}{3.75 \\times 10^{12}\\,{\\rm W}}
        \\right) - \\log_{10}\\left(
            \\frac{L_{1.4}}{\\rm W\\,Hz^{-1}}
        \\right)

    Typical value: q_TIR ≈ 2.64 (Bell 2003).

    Parameters
    ----------
    l_tir_lsun : float
        Total IR luminosity in Lsun.
    l_1p4ghz : float
        1.4 GHz luminosity in erg/s/Hz.

    Returns
    -------
    float
        q_TIR (dimensionless).
    """
    # Log-space (#3361): the product l_tir_lsun * L_SUN overflows float32 above ~9e4 Lsun,
    # so both terms are formed as log10 and the floor is applied in log space
    # (log10 is monotone, so max(log x, log f) == log max(x, f)). Zero inputs take the
    # floor through where() so the unselected log branch carries no infinite derivative.
    log_floor = jnp.log10(_FLOOR())
    tir_pos = l_tir_lsun > 0
    radio_pos = l_1p4ghz > 0
    log_l_tir_w = jnp.where(
        tir_pos,
        jnp.log10(jnp.where(tir_pos, l_tir_lsun, 1.0)) + jnp.log10(L_SUN * 1e-7),
        -jnp.inf,
    )
    log_l_radio_w = jnp.where(
        radio_pos,
        jnp.log10(jnp.where(radio_pos, l_1p4ghz, 1.0)) + jnp.log10(1e-7),
        -jnp.inf,
    )
    return (
        jnp.maximum(log_l_tir_w, log_floor)
        - jnp.log10(3.75e12)
        - jnp.maximum(log_l_radio_w, log_floor)
    )
