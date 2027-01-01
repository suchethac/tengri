# SPDX-License-Identifier: BSD-3-Clause
r"""FeII forest blocks for the composable AGN pipeline.

One file, every FeII option: pick via ``agn={'feii': {'type': ...}}``.
Consolidated 2026-07 from boroson_green_feii + feii_blocks; registration
unchanged.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from tengri.components.agn._params import (
    DEFAULT_AGN_BLR_CF,
    DEFAULT_AGN_BLR_LINE_EFFICIENCY,
    DEFAULT_AGN_FE2_STRENGTH,
)
from tengri.components.agn.blocks._protocol import register_agn_block, register_line_energy
from tengri.components.agn.blr import _blr_log10_l_hbeta, _fe2_pseudo_continuum, _fe2_total_power
from tengri.utils.scale import ZERO_PEAK_PER_LUMINOSITY, apply_log10_scale

__all__ = [
    "boroson_green_feii_block",
    "boroson_green_feii_line_power",
]

DEFAULT_F_BOL_5100: float = 9.0


@register_agn_block(
    "feii",
    "boroson_green",
    citation="Boroson & Green 1992, ApJS, 80, 109",
    status="production",
    short_doc="Boroson & Green 1992 FeII pseudo-continuum template",
)
def boroson_green_feii_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_fe2_strength: float = DEFAULT_AGN_FE2_STRENGTH,
    agn_blr_fwhm_kms: float = 5000.0,
    agn_blr_f_bol: float = DEFAULT_F_BOL_5100,
    agn_blr_cf: float = DEFAULT_AGN_BLR_CF,
    agn_blr_line_efficiency: float = DEFAULT_AGN_BLR_LINE_EFFICIENCY,
    **_params,
) -> Array:
    r"""FeII pseudo-continuum block using Boroson & Green (1992) templates.

    Boroson & Green (1992) cataloged Fe II multiplet strengths in optical
    quasar spectra. This block delivers an Fe II pseudo-continuum (summed
    multiplets) interpolated to the input wavelength grid, broadened by
    the BLR velocity width, and normalized to H-beta luminosity. The H-beta
    luminosity is computed from the disc bolometric luminosity, BLR covering
    fraction, and line efficiency, mirroring the analytic BLR computation
    in ``compute_blr_sed``.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength [Å].
    agn_log_lbol : float
        Ignored (kept for protocol compatibility).
    l5100_disc : array, scalar
        :math:`\lambda L_\lambda(5100\,\mathrm{\AA})` of the disc [erg/s].
    agn_fe2_strength : float, optional
        :math:`R_{\rm Fe} = F({\rm FeII})/F({\rm H}\beta)`. Typical range
        0.5–2.0. Default ``0.0`` (FeII pseudo-continuum disabled).
    agn_blr_fwhm_kms : float, optional
        BLR velocity broadening FWHM [km/s] applied to the FeII template.
        Default ``5000``.
    agn_blr_f_bol : float, optional
        Bolometric correction :math:`L_{\rm bol}/\lambda L_\lambda(5100\,
        \mathrm{\AA})`. Default :data:`DEFAULT_F_BOL_5100`.
    agn_blr_cf : float, optional
        BLR covering fraction (0 to 1). Used to compute H-beta luminosity
        normalization. Default ``0.1``.
    agn_blr_line_efficiency : float, optional
        Fraction of intercepted luminosity re-emitted as broad emission lines.
        Used to compute H-beta luminosity normalization. Default ``0.08``.

    Returns
    -------
    L_lambda : ndarray, shape (n_wave,)
        FeII :math:`L_\lambda` [erg/s/Å].

    Notes
    -----
    **Traced FeII width**: the FeII broadening is evaluated by a band-limited synthesis that is
    valid for a width of 500 km/s or more. A concrete width (a Python or NumPy scalar, as every
    model build passes: the width is a block keyword, not a fit parameter) below 500 km/s takes
    the exact full-lattice convolution, with no lower limit. A *traced* width
    below 500 km/s cannot raise inside a trace and returns NaN for the FeII spectrum and
    power, rather than a silently low-passed spectrum, so the same value is finite eager
    and NaN under ``jax.jit``. Keep a traced width >= 500 km/s.

    **JIT-compatible**: yes.

    **Upstream**: Boroson & Green (1992) empirical FeII model, templated
    via PyQSOFit (Temple, Hewett & Banerji 2021).

    References
    ----------
    .. [1] Boroson, T. A., & Green, R. F. 1992, ApJS, 80, 109. The
       Emission-Line Properties of Low-Redshift Quasi-stellar Objects.
       Published 1992 September 1. https://doi.org/10.1086/191661
    .. [2] Krawczyk, C. M., et al. 2013, ApJS, 206, 4. Mean Spectral Energy
       Distributions and Bolometric Corrections for Luminous Quasars.
       arXiv:1304.5573. https://doi.org/10.1088/0067-0049/206/1/4
    .. [3] Temple, M. J., Hewett, P. C., & Banerji, M. 2021, MNRAS, 508,
       737. PyQSOFit: A Python-based spectral fitting code for quasars.
    """
    del agn_log_lbol  # normalization comes from l5100_disc
    wave_aa = jnp.asarray(wavelength)
    log10_l_disc_bol_erg = jnp.log10(jnp.asarray(l5100_disc) * agn_blr_f_bol)

    # Compute H-beta luminosity using the same normalization as compute_blr_sed.
    # This ensures FeII scales consistently with BLR emission lines.
    log10_l_hbeta = _blr_log10_l_hbeta(log10_l_disc_bol_erg)
    line_fraction = agn_blr_cf * agn_blr_line_efficiency

    # FeII L_lambda [1/Angstrom] per unit H-beta luminosity, scaled by
    # fe2_strength (the template's F_lambda shape is the L_lambda shape).
    fe2_spectrum = _fe2_pseudo_continuum(wave_aa, agn_blr_fwhm_kms, agn_fe2_strength)

    # Scale to absolute luminosity: L_lambda [erg/s/A] = L(H-beta) * spectrum.
    return apply_log10_scale(
        line_fraction * fe2_spectrum, log10_l_hbeta, zero_peak=ZERO_PEAK_PER_LUMINOSITY
    )


@register_line_energy("feii", "boroson_green")
def boroson_green_feii_line_power(
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_fe2_strength: float = DEFAULT_AGN_FE2_STRENGTH,
    agn_blr_fwhm_kms: float = 5000.0,
    agn_blr_f_bol: float = DEFAULT_F_BOL_5100,
    agn_blr_cf: float = DEFAULT_AGN_BLR_CF,
    agn_blr_line_efficiency: float = DEFAULT_AGN_BLR_LINE_EFFICIENCY,
    **_params,
) -> Array:
    r"""Bolometric power of :func:`boroson_green_feii_block` [erg/s].

    ``L_Hbeta`` times the integral of the broadened, R_Fe-normalized template, taken on
    the template's own internal grid, so no wavelength grid is involved.

    Parameters
    ----------
    agn_log_lbol : float
        Unused (the normalization is ``l5100_disc``).
    l5100_disc : array_like
        ``lambda L_lambda(5100 A)`` of the disc [erg/s].
    agn_fe2_strength, agn_blr_fwhm_kms, agn_blr_f_bol, agn_blr_cf, agn_blr_line_efficiency
        As for :func:`boroson_green_feii_block`.

    Returns
    -------
    ndarray
        ``int L_lambda d lambda`` [erg/s].

    Notes
    -----
    **Traced FeII width**: the FeII broadening is evaluated by a band-limited synthesis that is
    valid for a width of 500 km/s or more. A concrete width (a Python or NumPy scalar, as every
    model build passes: the width is a block keyword, not a fit parameter) below 500 km/s takes
    the exact full-lattice convolution, with no lower limit. A *traced* width
    below 500 km/s cannot raise inside a trace and returns NaN for the FeII spectrum and
    power, rather than a silently low-passed spectrum, so the same value is finite eager
    and NaN under ``jax.jit``. Keep a traced width >= 500 km/s.

    **JIT-compatible**: yes, pure ``jnp``; differentiable in all arguments.
    """
    del agn_log_lbol
    log10_l_disc_bol_erg = jnp.log10(jnp.asarray(l5100_disc) * agn_blr_f_bol)
    log10_l_hbeta = _blr_log10_l_hbeta(log10_l_disc_bol_erg)
    line_fraction = agn_blr_cf * agn_blr_line_efficiency
    return apply_log10_scale(
        line_fraction * _fe2_total_power(agn_blr_fwhm_kms, agn_fe2_strength),
        log10_l_hbeta,
        zero_peak=ZERO_PEAK_PER_LUMINOSITY,
    )
