# SPDX-License-Identifier: BSD-3-Clause
"""X-ray SED models: binaries, AGN corona, hot gas.

Predicts X-ray emission (0.1–10 keV, λ < 124 Å) from three physical components:

1. **X-ray binaries** (HMXB + LMXB): power-law + cutoff, SFR- and mass-dependent
2. **AGN corona**: power-law continuum with exponential high-energy cutoff,
   optionally tied to disc UV luminosity (self-consistent disc-corona coupling)
3. **Hot gas**: optional thermal bremsstrahlung from diffuse ISM/CGM

All functions are pure JAX, JIT-compatible, fully differentiable.

**Self-consistent disc-corona**: The function xray_agn_corona_from_disc computes
the X-ray photon index and normalization from disc UV luminosity using empirical
α_ox–L_2500 correlations (Just et al. 2007; Yang et al. 2022). This enforces
physical consistency between UV and X-ray SED components during inference.

**IRX-based X-ray (Lopez+2024)**: The function xray_agn_corona_lopez24 uses the
α_IRX parameter (12μm-to-X-ray ratio) instead of α_ox, which is more robust
for obscured and low-luminosity AGN where UV is unreliable.

**Design basis**: the same models as CIGALE's X-ray modules (Yang+2020,
Lopez+2024), implemented in JAX for gradient-based inference.
"""

from typing import Any

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammainc, gammaincc, gammaln

from tengri._deprecated import deprecated_alias
from tengri.utils.host_array import device_table, host_array
from tengri.utils.physics_constants import (
    C_AA as _C_AA,
    H_PLANCK as _H_PLANCK,
    KEV_TO_ERG as _KEV_TO_ERG,
    KEV_TO_HZ as _KEV_TO_HZ,
    Z_SUN as _Z_SUN,
)
from tengri.utils.scale import (
    apply_log10_scale as _apply_log10_scale,
    is_float32_arithmetic,
    log10_magnitude as _log10_magnitude,
    pow10 as _pow10,
    representable_floor,
    sub_sed_unit as _sub_sed_unit,
)


def _in_sed_unit(l_nu, sed_unit_log10: float):
    """``l_nu / 10**sed_unit_log10`` (#1388); ``l_nu`` itself, op-free, at unit 0.0."""
    return l_nu if sed_unit_log10 == 0.0 else _apply_log10_scale(l_nu, -sed_unit_log10)


#: Exponential cutoff of the HMXB and LMXB spectra [keV]. Yang et al. 2020
#: (MNRAS 491, 740, Sect. 2.2.2) fix ``E_cut`` = 100 keV for both X-ray-binary
#: populations (citing Zhang 1997 and Motta et al. 2009) and use the free ``E_cut``
#: for the AGN corona only; the cutoff is not a fitted parameter.
XRB_E_CUT_KEV = 100.0

#: Band of the total AGN corona luminosity (``agn_total``): the wavelength grid that
#: pcigale's yang20 module integrates, 1e-3 to 10**0.7 nm (about 0.25-1240 keV). The
#: corona it integrates is the unabsorbed power law, so ``agn_total`` is too; tengri
#: integrates ``L_nu`` against frequency over the same edges.
CORONA_TOTAL_BAND_NM = (1.0e-3, 10.0**0.7)
CORONA_TOTAL_BAND_KEV = (
    _H_PLANCK * _C_AA / (CORONA_TOTAL_BAND_NM[1] * 10.0 * _KEV_TO_ERG),
    _H_PLANCK * _C_AA / (CORONA_TOTAL_BAND_NM[0] * 10.0 * _KEV_TO_ERG),
)

# Yang+2020 reference inclination for the AGN corona. The α_ox(L_2500)
# relations predict the L_2keV seen at 30°; ``xray_anisotropy`` satisfies
# f(cos 30°) = 1, so a corona evaluated at this inclination emits exactly
# the α_ox-predicted L_2keV (X-CIGALE yang20.py convention; #980).
COS_INC_REF_30DEG = 0.8660254037844387  # cos(30°)

# ── Morrison & McCammon (1983) photoelectric cross-section, Table 2 ──
# σ(E) · E³ = c0 + c1·E + c2·E² with σ in 10⁻²⁴ cm² and E in keV.
# Fit valid for 0.030 ≤ E ≤ 10 keV; above 10 keV the cross-section is
# negligible (drops faster than E⁻³) and we return transmission = 1.
_MM83_E_EDGES = host_array(
    [
        0.030,
        0.100,
        0.284,
        0.400,
        0.532,
        0.707,
        0.867,
        1.303,
        1.840,
        2.471,
        3.210,
        4.038,
        7.111,
        8.331,
        10.000,
    ]
)
_MM83_C0 = host_array(
    [
        17.3,
        34.6,
        78.1,
        71.4,
        95.5,
        308.9,
        120.6,
        141.3,
        202.7,
        342.7,
        352.2,
        433.9,
        629.0,
        701.2,
    ]
)
_MM83_C1 = host_array(
    [
        608.1,
        267.9,
        18.8,
        66.8,
        145.8,
        -380.6,
        169.3,
        146.8,
        104.7,
        18.7,
        18.7,
        -2.4,
        30.9,
        25.2,
    ]
)
_MM83_C2 = host_array(
    [
        -2150.0,
        -476.1,
        4.3,
        -51.4,
        -61.1,
        294.0,
        -47.7,
        -31.5,
        -17.0,
        0.0,
        0.0,
        0.75,
        0.0,
        0.0,
    ]
)


def wabs_cross_section(E_keV: jnp.ndarray) -> jnp.ndarray:
    r"""Morrison & McCammon (1983) photoelectric cross-section per hydrogen atom.

    .. math::

        \sigma(E) = (c_0 + c_1 E + c_2 E^2)\,E^{-3} \times 10^{-24}\ {\rm cm^2}

    with :math:`E` in keV and the coefficients of Table 2 for the segment containing
    :math:`E` (0.03 to 10 keV). Above 10 keV the last segment is extrapolated.

    Parameters
    ----------
    E_keV : array_like, shape (n,)
        Photon energy [keV], at least 0.03.

    Returns
    -------
    ndarray, shape (n,)
        :math:`\sigma` [cm^2].

    Notes
    -----
    **JIT-compatible**: yes. The table is checked against two independent public
    implementations in ``tests/regression/bug/test_bug_2760_*``.

    References
    ----------
    .. [1] R. Morrison and D. McCammon, ApJ, 270, 119 (1983), Table 2.
       https://doi.org/10.1086/161102
    """
    E = jnp.asarray(E_keV)
    idx = jnp.clip(jnp.searchsorted(device_table(_MM83_E_EDGES), E, side="right") - 1, 0, 13)
    c0 = jnp.take(device_table(_MM83_C0), idx)
    c1 = jnp.take(device_table(_MM83_C1), idx)
    c2 = jnp.take(device_table(_MM83_C2), idx)
    return (c0 + c1 * E + c2 * E**2) / jnp.maximum(E, 1e-30) ** 3 * 1e-24


def wabs_transmission(E_keV: jnp.ndarray, log_nh: float) -> jnp.ndarray:
    r"""Photoelectric absorption transmission ``T(E) = exp(−σ(E)·N_H)``.

    Implements the Morrison & McCammon (1983) ``wabs`` cross-section
    via the published polynomial fit:

    .. math::

        \sigma(E)\,E^3 = c_0 + c_1\,E + c_2\,E^2
        \quad
        (\sigma \,\,\mathrm{in}\,\,10^{-24}\,\mathrm{cm}^2,\;
         E \,\,\mathrm{in}\,\,\mathrm{keV})

    The fit is valid for 0.030 ≤ E ≤ 10 keV. Outside that range the
    cross-section is negligible (E ≫ 10 keV) or outside the X-ray band
    we model (E ≪ 0.1 keV), so transmission is set to 1 there.

    Parameters
    ----------
    E_keV : array_like, shape (n,)
        Photon energy. [keV]
    log_nh : float
        Equivalent hydrogen column density. [log10(cm⁻²)]
        Typical AGN range: 20 (unobscured) → 24 (Compton-thick).

    Returns
    -------
    ndarray, shape (n,)
        Transmission ``T(E) ∈ [0, 1]``. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp`` primitives.

    **Gradient**: smooth with respect to ``log_nh`` (single ``exp``);
    bin-edge selection uses ``searchsorted`` which has zero gradient
    with respect to ``E_keV``: adequate because ``E_keV`` is the
    wavelength grid, not a free parameter.

    **Convention**: implements the XSPEC ``wabs`` model
    (Morrison & McCammon 1983). The newer ``tbabs`` model
    of Wilms et al. (2000) gives 10–30 % higher cross-sections in the
    soft band (below ~1 keV) due to updated metal abundances and
    grain/H2 treatment; we use ``wabs`` here because its closed-form
    polynomial fit is exactly differentiable and the systematic is well
    below typical N_H posterior uncertainty.

    References
    ----------
    .. [1] R. Morrison and D. McCammon, "Interstellar photoelectric absorption cross sections,
       0.03-10 keV," ApJ, 270, 119 (1983), Table 2. https://doi.org/10.1086/161102
    .. [2] J. Wilms, A. Allen and R. McCray, "On the absorption of X-rays
       in the interstellar medium," ApJ, 542, 914 (2000). arXiv:astro-ph/0008425.
    """
    E = jnp.asarray(E_keV)
    # Only the lower bound is enforced strictly; above 10 keV we let the
    # last bin extrapolate (σ ∝ E⁻³ asymptotically, so τ → 0 quickly and
    # T → 1 naturally). A hard upper cutoff would create a spurious
    # discontinuity at exactly E = 10 keV under floating round-trip.
    in_range = E >= 0.030
    tau = wabs_cross_section(E) * 10.0**log_nh
    return jnp.where(in_range, jnp.exp(-jnp.maximum(tau, 0.0)), 1.0)


def _wabs_sigma_1e22(E_keV: jnp.ndarray) -> jnp.ndarray:
    r"""Morrison & McCammon (1983) photoelectric cross section in units of 1e-22 cm^2.

    Same polynomial as :func:`wabs_transmission`, returned as the optical depth per
    unit N_H, ``sigma(E) / (1e-22 cm^2)``, so that ``tau = sigma_1e22 * N_H / 1e22``
    with no exponential. The exponential underflows in float32 for tau above ~90,
    which the optical-depth form avoids.

    Parameters
    ----------
    E_keV : array_like, shape (n,)
        Photon energy. [keV]

    Returns
    -------
    ndarray, shape (n,)
        Cross section ``sigma(E) / (1e-22 cm^2)``, zero below 0.030 keV. [dimensionless]

    Notes
    -----
    **JIT-compatible** and gradient-safe: the polynomial is evaluated at
    ``max(E, 0.03)`` so the unselected branch is finite. Valid for 0.030 <= E keV;
    above 10 keV the last-bin polynomial is extrapolated (as in
    :func:`wabs_transmission`).

    References
    ----------
    .. [1] R. Morrison and D. McCammon, "Interstellar photoelectric absorption cross sections,
       0.03-10 keV," ApJ, 270, 119 (1983), Table 2. https://doi.org/10.1086/161102
    """
    E = jnp.asarray(E_keV)
    in_range = E >= 0.030
    E_safe = jnp.maximum(E, 0.030)
    idx = jnp.clip(jnp.searchsorted(device_table(_MM83_E_EDGES), E_safe, side="right") - 1, 0, 13)
    c0 = jnp.take(device_table(_MM83_C0), idx)
    c1 = jnp.take(device_table(_MM83_C1), idx)
    c2 = jnp.take(device_table(_MM83_C2), idx)
    sigma_e3 = c0 + c1 * E_safe + c2 * E_safe**2  # 1e-24 cm^2 keV^3
    # 1e-24 cm^2 / (1e-22 cm^2) = 1e-2.
    sigma_1e22 = sigma_e3 / E_safe**3 * 1e-2
    return jnp.where(in_range, sigma_1e22, 0.0)


# Deprecated alias for backward compatibility
def tbabs_transmission(E_keV: jnp.ndarray, log_nh: float) -> jnp.ndarray:
    r"""Deprecated alias for :func:`wabs_transmission`.

    The photoelectric screen is the Morrison & McCammon (1983) wabs cross-section,
    not the Wilms+2000 tbabs. Will be removed in tengri v1.0.
    For differences, see :func:`wabs_transmission`.

    Emits Python's standard DeprecationWarning on invocation.
    """
    import warnings

    warnings.warn(
        "`tbabs_transmission` is deprecated and will be removed in tengri v1.0; "
        "use `wabs_transmission` instead. The implementation uses the wabs convention "
        "(Morrison & McCammon 1983), not Wilms et al. (2000) tbabs, which differs by "
        "10–30% at soft energies.",
        DeprecationWarning,
        stacklevel=2,
    )
    return wabs_transmission(E_keV, log_nh)


# Thomson scattering cross-section per hydrogen atom (one free electron).
# σ_T = 6.6524587e-25 cm² (NIST 2018). XSPEC ``cabs`` applies exactly this
# as exp(−σ_T·N_H), an energy-independent attenuation that captures
# Compton down-scattering of photons out of the line of sight.
_SIGMA_THOMSON_CM2 = 6.6524587e-25
# Thomson cross section in units of 1e-22 cm^2 (the pexrav branching unit, see
# ``pexrav_reflection``): 6.6524587e-25 cm^2 / 1e-22 cm^2.
_SIGMA_THOMSON_UNITS_1E22 = 6.6524587e-3


def compton_scattering_transmission(log_nh: float) -> float:
    r"""Energy-independent Compton (Thomson) attenuation ``exp(−σ_T·N_H)``.

    Matches XSPEC ``cabs``: photons removed from the line of sight by
    Thomson scattering off bound electrons in the absorber. Becomes the
    dominant suppression mechanism above the photoelectric edge once
    ``log_nh ≳ 24`` (Compton-thick regime).

    Parameters
    ----------
    log_nh : float
        Equivalent hydrogen column density. [log10(cm⁻²)]

    Returns
    -------
    float
        Transmission ``T ∈ [0, 1]``. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, single ``jnp.exp``.

    **Why this matters**: the photoelectric edge alone (Morrison &
    McCammon ``wabs``) underestimates the suppression of hard-band
    flux at log_nh ≥ 24. At log_nh = 24, σ_T·N_H ≈ 0.67, giving an
    extra factor exp(−0.67) ≈ 0.51 of attenuation that the
    photoelectric model misses entirely above ~10 keV.

    References
    ----------
    .. [1] C. Ricci et al., "The Close Environments of Accreting Massive
       Black Holes are Shaped by Radiative Feedback," Nature, 549, 488
       (2017). Underlying XSPEC spectral model used in obscured-AGN
       fits (Eq. B6 of Matsumoto+2026).
    .. [2] N. Matsumoto et al., "MIR Search for Luminous Heavily
       Obscured AGN at z > 3," ApJ submitted (2026), Appendix B.
    """
    tau_T = _SIGMA_THOMSON_CM2 * 10.0**log_nh
    return jnp.exp(-jnp.maximum(tau_T, 0.0))


# ── pexrav: cold-disc Compton reflection (Magdziarz & Zdziarski 1995) ──
# Cold disc surface column. Calibrates the photoelectric "ramp-up" of the
# reflection albedo: A(E) → 0 at E ≪ 1 keV (soft photons absorbed),
# A(E) → R at E ~ 30 keV (Compton-hump peak). N_disc = 1e24 cm⁻² gives
# τ_phabs(10 keV) ≈ 1, matching MZ95 Fig 1 where the albedo crosses 0.2
# around 10 keV. Represents the disc surface, not the LoS obscurer.
_PEXRAV_N_H_DISC_DEFAULT = 1.0e24

# Electron rest mass in keV. Sets the Klein-Nishina rolloff scale of
# the Compton kernel: g_KN(E) → 0 when E ≳ m_e c².
_M_E_C2_KEV = 511.0


def pexrav_reflection(
    wavelength: jnp.ndarray,
    l_primary: jnp.ndarray,
    R: float = 0.5,
    cos_inc: float = 0.5,
    n_h_disc: float = _PEXRAV_N_H_DISC_DEFAULT,
) -> jnp.ndarray:
    r"""Cold-disc Compton reflection (Magdziarz & Zdziarski 1995, pexrav).

    Computes the additive reflection component produced when the AGN
    corona's primary continuum reprocesses off the cold accretion disc.
    The spectral signature is the **Compton hump** peaking around
    30 keV, the feature that lets hard-X-ray surveys (NuSTAR,
    Swift/BAT) confirm an AGN even when the soft band is
    photoelectrically extinguished (Compton-thick, log N_H ≳ 24).

    Closed-form multiplicative approximation:

    .. math::

        L_\nu^{\rm refl}(E, \mu)
            = R \, \mu_{\rm fac}(\mu) \,
              g_{\rm phabs}(E) \, g_{\rm KN}(E) \,
              L_\nu^{\rm primary}(E)

    with

    .. math::

        g_{\rm phabs}(E) &= 1 - \exp\!\big[-\sigma_{\rm MM83}(E) \, N_H^{\rm disc}\big] \\
        g_{\rm KN}(E)    &= \max\!\big(\,1 - 2 x + \tfrac{5}{3} x^2,\; 0\big),
            \quad x = E / m_e c^2 \\
        \mu_{\rm fac}(\mu) &= (2 \mu + 1)/3

    Calibrated against MZ95 Fig. 1: the reflection albedo (= ratio of
    reflected to primary L_ν) rises from ~ 0 below 1 keV
    (photoelectric), peaks at A ≈ 0.45 around 30 keV for 60° viewing,
    and falls off above ~ 200 keV via Klein-Nishina. Reproduces the
    dominant spectral feature of pexrav without the full angle-dependent
    Green's-function convolution; the XSPEC ``pexrav`` would give an
    additional ~ 10–20 % shape difference in 50–100 keV that is below
    typical posterior uncertainty for SED fitting at z > 3.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Rest-frame wavelength grid. [Å]
    l_primary : array, shape (n_wave,)
        Primary AGN corona spectrum L_ν(E), the unabsorbed
        ``xray_agn_corona`` output before line-of-sight obscuration.
        [erg/s/Hz]
    R : float, optional
        Reflection covering fraction Ω/2π. Range 0–2; default 0.5
        (typical of luminous local AGN, Ricci+2017; Matsumoto+2026 use
        R = 0.5 in their pexrav fits). R = 0 disables reflection.
    cos_inc : float, optional
        Cosine of disc inclination angle. Default 0.5 (≈ 60°), the
        canonical mean inclination assumed in pexrav fits. Range 0–1.
    n_h_disc : float, optional
        Cold-disc surface column density. Default 1e24 cm⁻²; should
        rarely be changed (represents the disc, not the LoS obscurer).
        [cm⁻²]

    Returns
    -------
    array, shape (n_wave,)
        Reflected spectrum L_ν^refl(E). [erg/s/Hz]

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp`` primitives.

    **Approximation scope**: closed-form multiplicative model, not the
    full Green's-function convolution of MZ95 / XSPEC ``pexrav``.
    Reproduces the Compton-hump albedo to ~ 20 % across 5–100 keV;
    omits the 6.4 keV iron Kα line and weaker high-energy edges. For
    z ≥ 3 fits where the 6.4 keV line is redshifted to ≲ 1.6 keV and
    is unconstrained by the data, the approximation is adequate; for
    z < 1 or Fe-K studies, use a tabulated pexrav grid instead.

    **Usage**: combine additively with the primary corona, as in
    Ricci+2017 / Matsumoto+2026 Eq. B6:

    .. math::

        L_\nu^{\rm total}(E)
            = T_{\rm phabs}(E, N_H) T_{\rm cabs}(N_H) L_\nu^{\rm primary}(E)
            + L_\nu^{\rm refl}(E)
            + f_{\rm scat} L_\nu^{\rm primary}(E)

    The reflection is **not** line-of-sight absorbed (MZ95 treats the
    reflector as the absorber; the reflected photons emerge from the
    far side of the cold material with attenuation already baked into
    the Green's function).

    References
    ----------
    .. [1] P. Magdziarz and A. A. Zdziarski, "Angle-dependent Compton
       reflection of X-rays and gamma-rays," MNRAS, 273, 837 (1995).
       The XSPEC ``pexrav`` model.
       https://doi.org/10.1093/mnras/273.3.837
    .. [2] C. Ricci et al., "The Close Environments of Accreting Massive
       Black Holes are Shaped by Radiative Feedback," Nature, 549, 488
       (2017). R = 0.5 obscured-AGN spectral model adopted in
       Matsumoto+2026 Eq. B6.
    .. [3] A. P. Lightman and T. R. White, "Effects of cold matter in
       active galactic nuclei," ApJ, 335, 57 (1988). Original analytic
       cold-reflection treatment.
    """
    nu = _C_AA / wavelength
    E_keV = _H_PLANCK * nu / _KEV_TO_ERG

    # Photoelectric vs. Compton branching ratio at the disc surface.
    # A photon hitting the cold disc is either photoelectrically
    # absorbed (lost to reflection) or Compton-scattered (reflected).
    # The reflected fraction is σ_T / (σ_T + σ_phabs(E)):
    #   * E ≪ few keV: σ_phabs ≫ σ_T → branching → 0 (photoelectric
    #     suppression, the well-known soft-band cutoff of reflection
    #     spectra).
    #   * E ~ 10 keV: σ_phabs ≈ σ_T → branching ≈ 0.5 (crossover).
    #   * E ≫ 10 keV: σ_phabs falls as E⁻³ → branching → 1.
    # Recover σ_phabs(E) from the tbabs transmission at a moderate
    # column. Use log_nh = 22 (N_H = 1e22 cm⁻²): low enough that the
    # transmission stays well above float underflow, high enough that
    # −ln T is a faithful sample of σ over the full X-ray band.
    # Cross sections are carried in units of 1e-22 cm^2, so the branching sum is
    # O(1e-3..1e-2). In cm^2 the sum is ~1e-22 and its square (reverse-mode
    # backward pass) is ~1e-44, below the float32 range: the wavelength gradient
    # was NaN. The optical-depth form (no exp, no floor) also keeps the float32
    # forward value within round-off of float64 at E ~ 0.1-0.3 keV, where tau
    # reaches ~200 and exp(-tau) underflows.
    sigma_phabs_units = _wabs_sigma_1e22(E_keV)
    g_branching = _SIGMA_THOMSON_UNITS_1E22 / (_SIGMA_THOMSON_UNITS_1E22 + sigma_phabs_units)

    # Klein-Nishina rolloff for Compton single-scattering off cold
    # electrons. Taylor-expanded σ_KN/σ_T valid for x ≲ 1; hard cutoff
    # above x = 0.5 (E ≈ 256 keV) avoids the Taylor overshoot.
    x = E_keV / _M_E_C2_KEV
    g_kn = jnp.maximum(1.0 - 2.0 * x + (5.0 / 3.0) * x**2, 0.0)
    g_kn = jnp.where(x > 0.5, 0.0, g_kn)

    # Angle factor: (2μ+1)/3 normalizes to ~ 0.67 at the default
    # cos_inc = 0.5, matching MZ95 Fig. 1's 60° normalization.
    mu_factor = (2.0 * cos_inc + 1.0) / 3.0

    # n_h_disc is the cold disc surface column: currently absorbed
    # into the σ_phabs/σ_T branching ratio. Kept in the signature for
    # future calibration but does not affect the closed-form output;
    # log it so JAX trace-time use doesn't drop it as dead.
    _ = n_h_disc

    # X-ray band mask: reflection vanishes outside the X-ray range.
    in_band = wavelength < 124.0
    return jnp.where(in_band, R * mu_factor * g_branching * g_kn * l_primary, 0.0)


def _cutoff_powerlaw_band_norm(
    gamma: float,
    E_cut: float,
    E_ref: float,
    E_lo: float,
    E_hi: float,
    n_grid: int = 200,
) -> jnp.ndarray:
    r"""Band integral of a cutoff power law, in frequency, over ``[E_lo, E_hi]``.

    Evaluates :math:`\int_{\nu(E_{lo})}^{\nu(E_{hi})} (E/E_{ref})^{1-\Gamma}
    e^{-E/E_{cut}}\,d\nu` on a uniform ``n_grid``-point energy grid.

    Single definition of the XRB / hot-gas normalization convention (#1119).
    Three call sites previously carried this block inline; HMXB and LMXB over
    2-10 keV, hot gas over 0.5-2 keV: differing only in band edges and
    constants. Sharing it keeps the convention in one place; the arithmetic and
    its order are unchanged, so results are bit-identical to the inline form.

    Parameters
    ----------
    gamma : float
        Photon index :math:`\Gamma`.
    E_cut : float
        Exponential cutoff energy [keV].
    E_ref : float
        Reference energy for the power-law shape [keV].
    E_lo, E_hi : float
        Band edges [keV].
    n_grid : int, optional
        Trapezoid grid points. Default 200.

    Returns
    -------
    jnp.ndarray
        Band integral, floored at ``representable_floor(1e-60)`` so it is safe as a divisor.

    Notes
    -----
    **JIT-compatible**: yes. The floor is the same ``jnp.maximum(..., representable_floor(1e-60))``
    the inline sites used, so a degenerate spectrum still yields a finite
    divisor rather than a division by zero. ``1e-60`` is 0 in float32, hence
    the dtype-aware floor.
    """
    E_fine = jnp.linspace(E_lo, E_hi, n_grid)  # keV
    nu_fine = E_fine * _KEV_TO_HZ
    spec_fine = (E_fine / E_ref) ** (-gamma + 1) * jnp.exp(-E_fine / E_cut)
    return jnp.maximum(jnp.trapezoid(spec_fine, nu_fine), representable_floor(1e-60))


_LN2 = float(np.log(2.0))

_LOG10_KEV_TO_HZ = float(np.log10(_KEV_TO_HZ))
"""log10 of the keV -> Hz conversion; python float so float32 never forms a large linear."""


def _log10_cutoff_powerlaw_band_norm(
    gamma: float,
    E_cut: float,
    E_ref: float,
    E_lo: float,
    E_hi: float,
    n_grid: int = 200,
) -> jnp.ndarray:
    r"""log10 of :func:`_cutoff_powerlaw_band_norm` [dex re Hz], formed from the energy axis.

    The trapezoid runs over the keV grid (an O(1) integral) and the keV -> Hz
    factor is added in log space, so a caller dividing a ~1e44 erg/s luminosity
    by the band integral never forms the 1e17 linear in float32. Agrees with
    :func:`_cutoff_powerlaw_band_norm` to round-off (the trapezoid is linear in
    its abscissa).

    Parameters
    ----------
    gamma, E_cut, E_ref, E_lo, E_hi, n_grid
        As in :func:`_cutoff_powerlaw_band_norm`.

    Returns
    -------
    jnp.ndarray
        ``log10`` of the band integral in frequency [dex re Hz].

    Notes
    -----
    **JIT-compatible**: yes.
    """
    E_fine = jnp.linspace(E_lo, E_hi, n_grid)  # keV
    spec_fine = (E_fine / E_ref) ** (-gamma + 1) * jnp.exp(-E_fine / E_cut)
    band_keV = jnp.maximum(jnp.trapezoid(spec_fine, E_fine), representable_floor(1e-60))
    return jnp.log10(band_keV) + _LOG10_KEV_TO_HZ


def _band_wavelengths_and_frequencies(E_lo: float, E_hi: float, n_grid: int = 200):
    """Rest wavelengths [Angstrom] and frequencies [Hz] of a uniform keV grid.

    Wavelengths are built with the same constants the emitters use to recover
    ``E_keV`` from ``wavelength``, so an emitter evaluated on them sees exactly
    ``linspace(E_lo, E_hi, n_grid)`` keV.
    """
    E_fine = jnp.linspace(E_lo, E_hi, n_grid)  # keV
    lam = _C_AA * _H_PLANCK / (E_fine * _KEV_TO_ERG)
    return lam, _C_AA / lam


#: Bolometric correction at 3000 A from Shen et al. (2008) [1]_, applied at 2500 A as an
#: approximation: no paper gives a 2500 A value. Used with the frequency of 2500 A [Hz].
_BC_2500 = 5.15
_NU_2500_HZ = 1.199e15
_LOG10_BC_NU_2500 = float(np.log10(_BC_2500 * _NU_2500_HZ))


def l_2500_from_bolometric(log_l_bol: Any) -> jnp.ndarray:
    r"""Monochromatic :math:`L_\nu(2500\,\AA)` from the bolometric luminosity, in log space.

    The last-resort anchor of the AGN corona when no disc :math:`L_{2500}` is published:
    :math:`L_{2500} = L_{\rm bol} / (\mathrm{BC}_{2500}\,\nu_{2500})` with
    :math:`\mathrm{BC}_{2500} = 5.15` (Shen et al. 2008 [1]_, the 3000 A value, applied at
    2500 A as an approximation) and
    :math:`\nu_{2500} = 1.199\times10^{15}` Hz. Formed as
    ``pow10(log_l_bol - log10(BC * nu))``, so the ~1e44 erg/s bolometric luminosity is never
    written (it is ``inf`` in float32); the result, ~1e28 erg/s/Hz, is representable.

    Parameters
    ----------
    log_l_bol : array_like, scalar
        :math:`\log_{10}(L_{\rm bol}/\mathrm{erg\,s^{-1}})` [dex]; ``-inf`` for no AGN.

    Returns
    -------
    ndarray, scalar
        :math:`L_\nu(2500\,\AA)` [erg/s/Hz]; exactly 0 for ``-inf``.

    Notes
    -----
    **JIT/grad/vmap-safe**: yes.

    References
    ----------
    .. [1] Y. Shen, J. E. Greene, M. A. Strauss, G. T. Richards and D. P. Schneider,
       "Biases in Virial Black Hole Masses: An SDSS Perspective," ApJ, 680, 169 (2008).
       arXiv:0709.3098. The 5.15 is the 3000 A bolometric correction of the Richards et al.
       (2006) composite SED.
    """
    return _pow10(jnp.asarray(log_l_bol) - _LOG10_BC_NU_2500)


def corona_l_2500(l_2500_intrinsic: Any, l_2500_30deg: Any, log_l_agn_bol: Any) -> jnp.ndarray:
    r"""AGN UV anchor of the X-ray corona: intrinsic disc, else SKIRTOR, else bolometric.

    The one selection both X-ray components use (#3789). Priority: the composable AGN's
    un-reddened ``L_2500_intrinsic``; then the monolithic SKIRTOR ``L_2500_30deg``; then
    :func:`l_2500_from_bolometric` on ``log_l_agn_bol``. An absent source reads as zero
    (the base ``apply`` injects 0.0), and an absent ``log_l_agn_bol`` as ``-inf``, so a
    model with no AGN gives exactly zero corona.

    Parameters
    ----------
    l_2500_intrinsic : array_like, scalar
        Un-reddened disc :math:`L_\nu(2500\,\AA)` [erg/s/Hz]; 0 when unpublished.
    l_2500_30deg : array_like, scalar
        SKIRTOR 30-degree :math:`L_\nu(2500\,\AA)` [erg/s/Hz]; 0 when unpublished.
    log_l_agn_bol : array_like, scalar
        AGN bolometric luminosity [dex re erg/s]; ``-inf`` when there is no AGN.

    Returns
    -------
    ndarray, scalar
        Corona UV anchor :math:`L_\nu(2500\,\AA)` [erg/s/Hz].

    Notes
    -----
    **JIT/grad/vmap-safe**: yes, pure ``jnp.where`` selection.
    """
    intrinsic = jnp.asarray(l_2500_intrinsic)
    skirtor = jnp.asarray(l_2500_30deg)
    return jnp.where(
        intrinsic > 0.0,
        intrinsic,
        jnp.where(skirtor > 0.0, skirtor, l_2500_from_bolometric(log_l_agn_bol)),
    )


def metallicity_from_history(log_z_history: Any) -> jnp.ndarray | float:
    """Present-day absolute Z from a published ``log_metallicity_history``.

    The single definition of how the X-ray block turns the stellar component's
    metallicity history into the scalar Z the Fragos+2013 HMXB quartic wants.
    Both X-ray components call it, so the fallback and the index convention
    exist in exactly one place (#1755).

    Parameters
    ----------
    log_z_history : array_like, shape (n_grid,), or None, or scalar
        ``state.derived["log_metallicity_history"]``: absolute log10(Z) per SFH
        bin, index 0 being the present day. [dex]

        Two shapes mean "absent", because the two component base classes signal
        it differently: the bare-Protocol path leaves the key out of the dict
        entirely (``None`` here), while :class:`SEDModelComponent` substitutes a
        0-d ``jnp.asarray(0.0)`` for any declared-but-unpublished optional input.
        A real history is always 1-D, so rank alone separates them, and it must
        be checked, since ``10**0.0`` is Z = 1, a metallicity 70x solar that the
        quartic would happily evaluate.

    Returns
    -------
    ndarray or float, scalar
        Absolute metallicity as a mass fraction, or
        :data:`~tengri.utils.physics_constants.Z_SUN` when no history is
        published. []

    Notes
    -----
    **JIT-compatible**: yes. The absent-checks are on rank and on ``None``,
    both static under tracing; only the ``10**`` is traced.

    Why the present-day bin and not a mass-weighted mean: HMXBs are young
    systems (age < 100 Myr) tracing the instantaneous SFR, so the relevant
    metallicity is the one the currently-forming population was born with.
    This is the same reduction :mod:`tengri.components.nebular.component`
    applies for the gas-phase metallicity, and for the same reason.
    """
    if log_z_history is None:
        return _Z_SUN
    arr = jnp.asarray(log_z_history)
    if arr.ndim == 0:
        return _Z_SUN
    return jnp.power(10.0, arr[0])


def lmxb_stellar_age_gyr(
    age_weights_surviving: Any,
    age_weights: Any,
    ssp_ages_yr: Any,
) -> jnp.ndarray:
    r"""Mass-weighted stellar age for the LMXB relation [Gyr].

    The age in Fragos et al. 2013 (ApJL 776, L31, Eq. 4 [1]_) is the
    "mass-weighted mean stellar age of the population", and the LMXB luminosity
    multiplies the stellar mass the population holds now. Both therefore use the
    surviving mass: the age is weighted by the surviving mass per SSP age bin
    (``age_weights_surviving``), the quantity that sums to ``10**log_mstar``.
    Every X-ray component reads the age through this one function so that the
    age and the mass cannot drift apart again.

    .. math::

        t_\star = \frac{\sum_i w_i\, t_i}{\sum_i w_i}

    with :math:`w_i` the surviving mass [Msun] in SSP age bin :math:`i` and
    :math:`t_i` its age [Gyr].

    Parameters
    ----------
    age_weights_surviving : array_like, shape (n_age,) or scalar
        Surviving mass per SSP age bin [Msun]. A sum of zero means "not
        published" (a declared-but-unpublished optional input arrives as a 0-d
        zero), and the formed-mass weights stand in.
    age_weights : array_like, shape (n_age,) or scalar
        Formed mass per SSP age bin [Msun], the fallback.
    ssp_ages_yr : array_like, shape (n_age,)
        SSP age axis [yr].

    Returns
    -------
    ndarray, scalar
        Stellar age [Gyr]; 1.0 when neither set of weights sums above zero.

    Notes
    -----
    **JIT/grad/vmap-safe**: the denominator is selected before the division, so
    the reverse pass carries no ``0 * inf``.

    References
    ----------
    .. [1] T. Fragos et al., "Energy Feedback from X-ray Binaries in the Early
       Universe," ApJ, 776, L31 (2013). arXiv:1306.1405.
       https://doi.org/10.1088/2041-8205/776/2/L31
    """
    w_surviving = jnp.asarray(age_weights_surviving)
    w_formed = jnp.asarray(age_weights)
    weights = jnp.where(jnp.sum(w_surviving) > 0.0, w_surviving, w_formed)
    w_sum = jnp.sum(weights)
    live = w_sum > 0.0
    safe_sum = jnp.where(live, w_sum, 1.0)
    age = jnp.sum(weights * jnp.asarray(ssp_ages_yr)) / safe_sum / 1.0e9
    return jnp.where(live, age, 1.0)


_LOG_L_HOTGAS_PER_SFR = float(np.log10(8.3e38))
"""log10 of the hot-gas 0.5-2 keV luminosity per unit SFR [dex re erg/s/(Msun/yr)].

``L_0.5-2keV = 8.3e31 W * SFR`` (X-CIGALE yang20.py:204; the Mineo et al. 2012
hot-gas normalization), i.e. 8.3e38 erg/s, log10 = 38.919078.
Kept as a log10 constant: ``8.3e38`` is past the float32 ceiling.
"""


def _log_fragos_hmxb_per_sfr(metallicity_z: Any) -> Any:
    """log10 HMXB 2-10 keV luminosity per unit SFR, Fragos+2013 Eq. 3 [dex re erg/s]."""
    # In W units the leading constant is 33.28; +7.0 converts to erg/s (40.28).
    return (
        40.28
        - 62.12 * metallicity_z
        + 569.44 * metallicity_z**2
        - 1833.80 * metallicity_z**3
        + 1968.33 * metallicity_z**4
    )


def _log_fragos_lmxb_per_1e10(stellar_age_gyr: Any) -> Any:
    """log10 LMXB 2-10 keV luminosity per 1e10 Msun, Fragos+2013 Eq. 4 [dex re erg/s]."""
    log_t = jnp.log10(jnp.maximum(stellar_age_gyr, 1e-3))  # protect against log(0)
    return 40.276 - 1.503 * log_t - 0.423 * log_t**2 + 0.425 * log_t**3 + 0.136 * log_t**4


def xray_xrb_terms(
    wavelength: jnp.ndarray,
    sfr: float,
    stellar_mass: float,
    metallicity_z: float = _Z_SUN,
    stellar_age_gyr: float = 1.0,
    gamma_hmxb: float = 2.0,
    gamma_lmxb: float = 1.56,
    E_cut: float = XRB_E_CUT_KEV,
    log_L_hmxb_offset: float = 0.0,
    log_L_lmxb_offset: float = 0.0,
    sed_unit_log10: float = 0.0,
) -> dict[str, jnp.ndarray]:
    r"""Predict unsummed X-ray SED terms from accretion-powered binaries.

    Computes HMXB and LMXB X-ray emission as separate terms with different
    photon indices (Γ_HMXB = 2.0, Γ_LMXB = 1.56). Unlike :func:`xray_xrb`,
    returns the unsummed contributions so each can be precomputed independently
    at build time through broadband filters.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid in Å (rest-frame). [Å]
    sfr : float
        Star formation rate. [Msun/yr]
    stellar_mass : float
        Stellar mass. [Msun]
    metallicity_z : float, optional
        Metallicity (mass fraction, not log Z/Z_sun). Default:
        :data:`~tengri.utils.physics_constants.Z_SUN` = 0.0142, the project-wide
        solar (Asplund 2009). A *fallback* only: on the model path the X-ray
        component passes the galaxy's own present-day Z, read from the
        stellar-published ``log_metallicity_history`` (#1755). []
    stellar_age_gyr : float, optional
        Stellar age in Gyr. Default: 1.0. [Gyr]
    gamma_hmxb : float, optional
        HMXB photon index (Γ, where F_ν ∝ ν^{−Γ}). Default: 2.0.
    gamma_lmxb : float, optional
        LMXB photon index. Default: 1.56 (Yang et al. 2020 Sect. 2.2.2).
    E_cut : float, optional
        Exponential cutoff energy for both populations [keV]. Default:
        :data:`XRB_E_CUT_KEV` = 100 (Yang et al. 2020, Sect. 2.2.2). The model
        components leave it at the default.
    log_L_hmxb_offset : float, optional
        Departure from mean SFR relation (dex). Default: 0.0. [dex]
    log_L_lmxb_offset : float, optional
        Departure from mean stellar-mass relation (dex). Default: 0.0. [dex]
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed components are returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    dict with keys {"hmxb", "lmxb"}
        "hmxb" : ndarray, shape (n_wave,)
            High-mass X-ray binary spectral luminosity density. [erg/s/Hz]
        "lmxb" : ndarray, shape (n_wave,)
            Low-mass X-ray binary spectral luminosity density. [erg/s/Hz]

        Each value in erg/s/Hz, or ``L_nu / 10**sed_unit_log10`` when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    **Why separate terms**: Each binary population carries a distinct photon
    index (Γ_HMXB = 2.0, Γ_LMXB = 1.56), so their sum is **not** a single
    amplitude-times-fixed-shape product. Each term separately *is* rank-1 in
    wavelength. Precomputation at build time can therefore integrate each
    through the filters independently, then sum at evaluation time. The
    summed :func:`xray_xrb` must return bit-identical results to ``xray_xrb_terms()["hmxb"]
    + xray_xrb_terms()["lmxb"]``.

    **HMXB luminosity scaling** (Fragos et al. 2013, ApJL 776, L31, Eq. 3 [1]_):
        HMXBs are young binary systems (age < 100 Myr) with massive companions,
        so their population follows the instantaneous SFR. The luminosity
        depends strongly on metallicity Z (mass fraction):

        .. math::

            \log(L_X^{\mathrm{HMXB}}(2\text{–}10\,\mathrm{keV})/\mathrm{SFR}) =
                40.28 - 62.12Z + 569.44Z^2 - 1833.80Z^3 + 1968.33Z^4
                \quad [\mathrm{erg\,s^{-1}\,(M_\odot\,yr^{-1})^{-1}}]

        At the ``metallicity_z`` default: ``Z_SUN`` = 0.0142, the project-wide
        solar: this yields 3.22×10^39 erg/s per M_sun/yr SFR; at the older
        Z=0.02 convention it yields 1.78×10^39 (#1755). Both are pinned by
        ``test_xray_lehmer_hmxb_docstring_values``, so this number cannot
        drift from the equation above again.

        The relation is steep in Z, an 18x spread across
        ``met_logzsol`` ∈ [-1, +0.3]: so the value must track the galaxy, not
        a constant. It does: the component passes the present-day metallicity
        published by the stellar component. Before #1755 the key it read
        (``metallicity_z``) was published by nothing, so this term was frozen
        at the signature default and the fitted metallicity moved it not at all.

    **LMXB luminosity scaling** (Fragos et al. 2013, ApJL 776, L31, Eq. 4 [1]_):
        LMXBs are old systems (age > 1 Gyr), so their population traces
        stellar mass. The luminosity depends on stellar age t (Gyr):

        .. math::

            \log(L_X^{\mathrm{LMXB}}(2\text{–}10\,\mathrm{keV})/(10^{10}\,M_\odot)) =
                40.276 - 1.503\log t - 0.423(\log t)^2 + 0.425(\log t)^3 + 0.136(\log t)^4
                \quad [\mathrm{erg\,s^{-1}\,(10^{10}\,M_\odot)^{-1}}]

        At t=1 Gyr, this yields 1.9×10^30 erg/s per M_sun (10^40.276 erg/s per
        10^10 M_sun), consistent with Gilfanov 2004 [3]_.

        Here t is the *mass-weighted mean stellar age of the population* and
        M_star the stellar mass the population holds now, the surviving mass: the
        component weights the age by the same surviving mass it multiplies the
        luminosity by (Fragos et al. 2013, Eq. 4 and Sect. 3.2).

    **Spectral shape**: Both HMXB and LMXB are modeled as power-laws with
    a high-energy exponential cutoff (Yang et al. 2020 [5]_, Eq. 2):

        .. math::

            F_\nu \propto \nu^{-\Gamma} \exp(-h\nu / E_{\mathrm{cut}})

        :math:`E_{\mathrm{cut}}` is fixed at 100 keV for both populations
        (:data:`XRB_E_CUT_KEV`; Yang et al. 2020, Sect. 2.2.2, citing Zhang 1997
        and Motta et al. 2009), independent of the AGN corona's ``xray_E_cut``.

        Each term is masked independently and separately to zero outside the
        X-ray band (E > 0.1 keV, λ < 124 Å).

    References
    ----------
    .. [1] T. Fragos et al., "Energy Feedback from X-ray Binaries in the Early
       Universe," ApJ, 776, L31 (2013). arXiv:1306.1405.
       https://doi.org/10.1088/2041-8205/776/2/L31
    .. [2] H.-J. Grimm et al., "High-mass X-ray binaries as a star formation
       rate indicator in distant galaxies," MNRAS, 339, 793 (2003).
       https://doi.org/10.1046/j.1365-8711.2003.06224.x
    .. [3] M. Gilfanov, "Low-mass X-ray binaries as a stellar mass indicator
       for the host galaxy," MNRAS, 349, 146 (2004). arXiv:astro-ph/0309454.
       https://doi.org/10.1111/j.1365-2966.2004.07473.x
    .. [4] G. Yang et al., "Fitting AGN/galaxy X-ray-to-radio SEDs with
       CIGALE and improvement of the code," ApJ, 927, 192 (2022).
       https://doi.org/10.3847/1538-4357/ac4971
    .. [5] G. Yang et al., "X-CIGALE: fitting AGN/galaxy SEDs from X-ray to
       infrared," MNRAS, 491, 740 (2020). arXiv:2001.08263.
       https://doi.org/10.1093/mnras/stz3001
    """
    nu = _C_AA / wavelength
    E_keV = _H_PLANCK * nu / _KEV_TO_ERG  # convert to keV

    # Fragos+2013 Eq. 3 metallicity quartic for HMXB (yang20.py:207-214), and the
    # Fragos+2013 Eq. 4 age quartic for LMXB (yang20.py:216-224).
    # Yang+22 normalizes the LMXB *per 1e10 M_sun*, not per M_sun:
    #   L_LMXB = (M_star / 1e10) · 10^(quartic + 7)
    # NOT  10^(40.276 + ...) · M_star, which was off by 10^10 (the original
    # bug surfaced by the salvaged regression tests, see
    # tests/physics/test_xray_yang22_scalings.py).
    log_l_hmxb_per_sfr = _log_fragos_hmxb_per_sfr(metallicity_z)
    log_l_lmxb_per_1e10 = _log_fragos_lmxb_per_1e10(stellar_age_gyr)

    # Power-law with exponential cutoff: L_nu ∝ (E/E_ref)^{-Γ+1} * exp(-E/E_cut)
    # Normalize by integrating the spectral shape over the 2-10 keV reference band
    # (not by a single-point bandwidth, which gives ~2-3x error in absolute luminosity).
    E_ref = 5.0  # keV (reference for spectral shape evaluation)

    spec_hmxb = (E_keV / E_ref) ** (-gamma_hmxb + 1) * jnp.exp(-E_keV / E_cut)
    spec_lmxb = (E_keV / E_ref) ** (-gamma_lmxb + 1) * jnp.exp(-E_keV / E_cut)

    # Band integral of each spectral shape over 2-10 keV (see
    # :func:`_cutoff_powerlaw_band_norm`, the single definition of this
    # convention). ∫L_nu dnu = L_ref  → L_nu = L_ref * spec / ∫_band spec dnu
    band_int_hmxb = _cutoff_powerlaw_band_norm(gamma_hmxb, E_cut, E_ref, 2.0, 10.0)
    band_int_lmxb = _cutoff_powerlaw_band_norm(gamma_lmxb, E_cut, E_ref, 2.0, 10.0)

    # Float32 (#1206): the XRB normalizations ``10**40.28`` (HMXB) and
    # ``10**40.276`` (LMXB) already exceed the float32 maximum (3.4e38) before
    # SFR / M_star are applied, so ``L_*_ref`` is ``inf`` and ``inf * spec`` is
    # ``nan`` wherever the spectrum underflows: although the result ~1e22
    # erg/s/Hz is representable. Fold the band integral into the exponent so no
    # out-of-range intermediate forms. Float64 keeps the literal expressions.
    if is_float32_arithmetic(wavelength):
        L_nu_hmxb = (
            _pow10(
                _sub_sed_unit(
                    log_l_hmxb_per_sfr + log_L_hmxb_offset - jnp.log10(band_int_hmxb),
                    sed_unit_log10,
                )
            )
            * sfr
            * spec_hmxb
        )
        L_nu_lmxb = (
            _pow10(
                _sub_sed_unit(
                    log_l_lmxb_per_1e10 + log_L_lmxb_offset - jnp.log10(band_int_lmxb),
                    sed_unit_log10,
                )
            )
            * (stellar_mass / 1.0e10)
            * spec_lmxb
        )
    else:
        L_hmxb_ref = 10.0**log_l_hmxb_per_sfr * sfr * 10.0**log_L_hmxb_offset
        L_lmxb_ref = 10.0**log_l_lmxb_per_1e10 * (stellar_mass / 1.0e10) * 10.0**log_L_lmxb_offset
        L_nu_hmxb = _in_sed_unit(L_hmxb_ref / band_int_hmxb * spec_hmxb, sed_unit_log10)
        L_nu_lmxb = _in_sed_unit(L_lmxb_ref / band_int_lmxb * spec_lmxb, sed_unit_log10)

    # X-ray only (E > 0.1 keV = lambda < 124 A); mask each term independently
    xray_mask = wavelength < 124.0
    return {
        "hmxb": jnp.where(xray_mask, L_nu_hmxb, 0.0),
        "lmxb": jnp.where(xray_mask, L_nu_lmxb, 0.0),
    }


def xray_xrb(
    wavelength: jnp.ndarray,
    sfr: float,
    stellar_mass: float,
    metallicity_z: float = _Z_SUN,
    stellar_age_gyr: float = 1.0,
    gamma_hmxb: float = 2.0,
    gamma_lmxb: float = 1.56,
    E_cut: float = XRB_E_CUT_KEV,
    log_L_hmxb_offset: float = 0.0,
    log_L_lmxb_offset: float = 0.0,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""Predict X-ray SED from accretion-powered binaries.

    Computes the combined X-ray emission from high-mass (HMXB) and low-mass
    (LMXB) X-ray binary populations. HMXB luminosity scales with SFR and
    metallicity (Fragos et al. 2013). LMXB luminosity scales with stellar
    mass and age (Fragos et al. 2013). Both are modeled as power-laws
    with exponential cutoff.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid in Å (rest-frame). [Å]
    sfr : float
        Star formation rate. [Msun/yr]
    stellar_mass : float
        Stellar mass. [Msun]
    metallicity_z : float, optional
        Metallicity (mass fraction, not log Z/Z_sun). Default:
        :data:`~tengri.utils.physics_constants.Z_SUN` = 0.0142, the project-wide
        solar (Asplund 2009). A *fallback* only: on the model path the X-ray
        component passes the galaxy's own present-day Z, read from the
        stellar-published ``log_metallicity_history`` (#1755). []
    stellar_age_gyr : float, optional
        Stellar age in Gyr. Default: 1.0. [Gyr]
    gamma_hmxb : float, optional
        HMXB photon index (Γ, where F_ν ∝ ν^{−Γ}). Default: 2.0.
    gamma_lmxb : float, optional
        LMXB photon index. Default: 1.56 (Yang et al. 2020 Sect. 2.2.2).
    E_cut : float, optional
        Exponential cutoff energy for both populations [keV]. Default:
        :data:`XRB_E_CUT_KEV` = 100 (Yang et al. 2020, Sect. 2.2.2). The model
        components leave it at the default.
    log_L_hmxb_offset : float, optional
        Departure from mean SFR relation (dex). Allows scatter or evolution.
        Default: 0.0. [dex]
    log_L_lmxb_offset : float, optional
        Departure from mean stellar-mass relation (dex). Default: 0.0. [dex]
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density of X-ray binary populations.
        [erg/s/Hz], or ``L_nu / 10**sed_unit_log10`` when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    This function computes the sum of HMXB and LMXB contributions.
    Use :func:`xray_xrb_terms` to access the individual unsummed terms.

    **HMXB luminosity scaling** (Fragos et al. 2013, ApJL 776, L31, Eq. 3 [1]_):
        HMXBs are young binary systems (age < 100 Myr) with massive companions,
        so their population follows the instantaneous SFR. The luminosity
        depends strongly on metallicity Z (mass fraction):

        .. math::

            \log(L_X^{\mathrm{HMXB}}(2\text{–}10\,\mathrm{keV})/\mathrm{SFR}) =
                40.28 - 62.12Z + 569.44Z^2 - 1833.80Z^3 + 1968.33Z^4
                \quad [\mathrm{erg\,s^{-1}\,(M_\odot\,yr^{-1})^{-1}}]

        At the ``metallicity_z`` default: ``Z_SUN`` = 0.0142, the project-wide
        solar: this yields 3.22×10^39 erg/s per M_sun/yr SFR; at the older
        Z=0.02 convention it yields 1.78×10^39 (#1755). Both are pinned by
        ``test_xray_lehmer_hmxb_docstring_values``, so this number cannot
        drift from the equation above again.

        The relation is steep in Z, an 18x spread across
        ``met_logzsol`` ∈ [-1, +0.3]: so the value must track the galaxy, not
        a constant. It does: the component passes the present-day metallicity
        published by the stellar component. Before #1755 the key it read
        (``metallicity_z``) was published by nothing, so this term was frozen
        at the signature default and the fitted metallicity moved it not at all.

    **LMXB luminosity scaling** (Fragos et al. 2013, ApJL 776, L31, Eq. 4 [1]_):
        LMXBs are old systems (age > 1 Gyr), so their population traces
        stellar mass. The luminosity depends on stellar age t (Gyr):

        .. math::

            \log(L_X^{\mathrm{LMXB}}(2\text{–}10\,\mathrm{keV})/(10^{10}\,M_\odot)) =
                40.276 - 1.503\log t - 0.423(\log t)^2 + 0.425(\log t)^3 + 0.136(\log t)^4
                \quad [\mathrm{erg\,s^{-1}\,(10^{10}\,M_\odot)^{-1}}]

        At t=1 Gyr, this yields 1.9×10^30 erg/s per M_sun (10^40.276 erg/s per
        10^10 M_sun), consistent with Gilfanov 2004 [3]_.

        Here t is the *mass-weighted mean stellar age of the population* and
        M_star the stellar mass the population holds now, the surviving mass: the
        component weights the age by the same surviving mass it multiplies the
        luminosity by (Fragos et al. 2013, Eq. 4 and Sect. 3.2).

    **Spectral shape**: Both HMXB and LMXB are modeled as power-laws with
    a high-energy exponential cutoff (Yang et al. 2020 [5]_, Eq. 2):

        .. math::

            F_\nu \propto \nu^{-\Gamma} \exp(-h\nu / E_{\mathrm{cut}})

        :math:`E_{\mathrm{cut}}` is fixed at 100 keV for both populations
        (:data:`XRB_E_CUT_KEV`; Yang et al. 2020, Sect. 2.2.2, citing Zhang 1997
        and Motta et al. 2009). It is a property of the binaries, not of the
        AGN corona, so the model components never pass the corona's
        ``xray_E_cut`` here; ``E_cut`` exists for direct calls only.

    **Wavelength coverage**: the mask keeps E > 0.1 keV (λ < 124 Å) with no upper
    cut; above 10 keV the spectrum is shaped only by the 100 keV cutoff.

    **Offsets**: The log_L_*_offset parameters allow captured intrinsic
    scatter (e.g., redshift-dependent evolution) in hierarchical models.

    References
    ----------
    .. [1] T. Fragos et al., "Energy Feedback from X-ray Binaries in the Early
       Universe," ApJ, 776, L31 (2013). arXiv:1306.1405.
       https://doi.org/10.1088/2041-8205/776/2/L31
    .. [2] H.-J. Grimm et al., "High-mass X-ray binaries as a star formation
       rate indicator in distant galaxies," MNRAS, 339, 793 (2003).
       https://doi.org/10.1046/j.1365-8711.2003.06224.x
    .. [3] M. Gilfanov, "Low-mass X-ray binaries as a stellar mass indicator
       for the host galaxy," MNRAS, 349, 146 (2004). arXiv:astro-ph/0309454.
       https://doi.org/10.1111/j.1365-2966.2004.07473.x
    .. [4] G. Yang et al., "Fitting AGN/galaxy X-ray-to-radio SEDs with
       CIGALE and improvement of the code," ApJ, 927, 192 (2022).
       https://doi.org/10.3847/1538-4357/ac4971
    .. [5] G. Yang et al., "X-CIGALE: fitting AGN/galaxy SEDs from X-ray to
       infrared," MNRAS, 491, 740 (2020). arXiv:2001.08263.
       https://doi.org/10.1093/mnras/stz3001
    """
    t = xray_xrb_terms(
        wavelength,
        sfr,
        stellar_mass,
        metallicity_z=metallicity_z,
        stellar_age_gyr=stellar_age_gyr,
        gamma_hmxb=gamma_hmxb,
        gamma_lmxb=gamma_lmxb,
        E_cut=E_cut,
        log_L_hmxb_offset=log_L_hmxb_offset,
        log_L_lmxb_offset=log_L_lmxb_offset,
        sed_unit_log10=sed_unit_log10,
    )
    return t["hmxb"] + t["lmxb"]


ALPHA_OX_RELATIONS: tuple[str, ...] = (
    "just2007",
    "lusso_risaliti_2016",
)
"""Available empirical α_OX(L_2500) correlations.

* ``"just2007"``: Steffen et al. 2006 (AJ 131, 2826) relation, as quoted by Just et al.
  2007, ApJ 665, 1004, Eq. 2. CIGALE default (yang20.py:227). Derived from
  optically-bright AGN at low–intermediate luminosity.
* ``"lusso_risaliti_2016"``: derived from the L_2keV-L_2500 fit of Lusso & Risaliti
  2016, ApJ 819, 154 (743 quasars with E(B-V) <= 0.1, S/N > 5 and
  1.9 <= Gamma_X <= 2.8); the paper prints the gamma-beta fit, not an alpha_ox relation.
"""

# alpha_ox = log10(L_2keV / L_2500) / log10(nu_2keV / nu_2500) = 0.3838 log10(L_2keV / L_2500)
_ALPHA_OX_FACTOR = 0.3838
# Lusso & Risaliti 2016, ApJ 819, 154, table of the gamma-beta fits, sample with
# E(B-V) <= 0.1, S/N > 5, 1.9 <= Gamma_X <= 2.8 (743 quasars):
# log10 L_2keV = _LR16_GAMMA log10 L_2500 + _LR16_BETA.
_LR16_GAMMA = 0.642
_LR16_BETA = 6.965
_LR16_SLOPE = _ALPHA_OX_FACTOR * (_LR16_GAMMA - 1.0)
_LR16_INTERCEPT = _ALPHA_OX_FACTOR * _LR16_BETA

_ALPHA_OX_CALIB_RANGE: dict[str, tuple[float, float]] = {
    # Fitted log10(L_2500 / erg s^-1 Hz^-1) range for each α_OX correlation.
    # α_OX is clamped to these bounds (#861) so the anti-correlation is never
    # extrapolated into the unphysical regime where α_OX > 0 (L_2keV > L_2500).
    "just2007": (28.0, 33.0),  # Just+2007 optically-bright AGN
    "lusso_risaliti_2016": (27.0, 32.0),  # 743-quasar sample of the gamma-beta fit
}
"""Calibration ranges of the α_OX(L_2500) relations, log10(erg/s/Hz) (#861)."""


def alpha_ox_from_l2500(
    l_2500_erg_hz: float,
    relation: str = "just2007",
) -> float:
    r"""Compute alpha_ox from monochromatic 2500 A luminosity.

    Parameters
    ----------
    l_2500_erg_hz : float
        Monochromatic luminosity density at rest-frame 2500 A. [erg/s/Hz]
    relation : {"just2007", "lusso_risaliti_2016"}
        Which empirical α_OX(L_2500) correlation to use. Default
        ``"just2007"`` matches X-CIGALE (yang20.py:227).

    Returns
    -------
    float
        Optical-to-X-ray spectral index alpha_ox, the slope between 2500 A
        and 2 keV monochromatic fluxes. Typical AGN range: -2.0 to -1.0.
        [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function. The string ``relation``
    argument is a Python-level dispatch (not traced); pass it statically.

    **Steffen+2006, as quoted by Just+2007 [1]_ (Eq. 2):** derived from optically-bright
    AGN; valid for
    :math:`28 \lesssim \log_{10}(L_{2500}) \lesssim 33`.

    .. math::

        \alpha_{\mathrm{ox}} = -0.137 \, \log_{10}(L_{2500}) + 2.638

    **Lusso–Risaliti 2016 [2]_:** derived from the paper's own fit of the
    L_2keV-L_2500 relation for the sample with E(B-V) <= 0.1, S/N > 5 and
    1.9 <= :math:`\Gamma_X` <= 2.8 (743 quasars),
    :math:`\log_{10} L_{2\,\mathrm{keV}} = \gamma \log_{10} L_{2500} + \beta` with
    :math:`\gamma = 0.642` and :math:`\beta = 6.965`. The paper prints this
    :math:`\gamma`-:math:`\beta` fit and no :math:`\alpha_{\mathrm{ox}}` relation.
    With :math:`\alpha_{\mathrm{ox}} = 0.3838 \log_{10}(L_{2\,\mathrm{keV}}/L_{2500})`:

    .. math::

        \alpha_{\mathrm{ox}} = 0.3838\,(\gamma - 1)\,\log_{10}(L_{2500})
            + 0.3838\,\beta
            = -0.1374 \, \log_{10}(L_{2500}) + 2.6732

    More luminous AGN are X-ray weaker (steeper, more negative
    :math:`\alpha_{\mathrm{ox}}`). The two correlations differ by 0.023 in
    :math:`\alpha_{\mathrm{ox}}` at :math:`L_{2500} = 10^{30}` erg/s/Hz.

    ``"lusso_risaliti_2017"`` was removed (#3877): its coefficients have no
    published source, and passing it raises :class:`ValueError`.

    **Calibration-range clamp (#861).** The relations are anti-correlations, so
    :math:`\alpha_{\mathrm{ox}}` rises without bound as :math:`L_{2500}` falls
    and turns **positive** below :math:`\log_{10} L_{2500} \approx 19`: i.e.
    :math:`L_{2\,\mathrm{keV}} > L_{2500}`, an X-ray corona brighter than the
    disc that produced it, which pushes the total X-ray past :math:`L_{\rm bol}`.
    To avoid this unphysical extrapolation, :math:`\log_{10} L_{2500}` is clamped
    to each relation's fitted range (:data:`_ALPHA_OX_CALIB_RANGE`) before the
    slope is applied: below the range the boundary (faintest-calibrated)
    :math:`\alpha_{\mathrm{ox}}` is held, matching pcigale, which never
    extrapolates the relation (it takes a fixed ``alpha_ox`` bounded by
    ``max_dev_alpha_ox``).

    References
    ----------
    .. [1] Just, D. W. et al., 2007, ApJ, 665, 1004, Eq. 2, quoting Steffen et al. 2006,
       AJ, 131, 2826.
    .. [2] Lusso, E. & Risaliti, G., 2016, ApJ, 819, 154, table of the
       :math:`\gamma`-:math:`\beta` fits.
    """
    lo, hi = _ALPHA_OX_CALIB_RANGE.get(relation, (28.0, 33.0))
    log_l = jnp.clip(jnp.log10(l_2500_erg_hz), lo, hi)
    if relation == "just2007":
        return -0.137 * log_l + 2.638
    if relation == "lusso_risaliti_2016":
        return _LR16_SLOPE * log_l + _LR16_INTERCEPT
    if relation == "lusso_risaliti_2017":
        raise ValueError(
            "alpha_ox relation 'lusso_risaliti_2017' was removed because its coefficients "
            f"have no published source (#3877). Choose from {ALPHA_OX_RELATIONS}."
        )
    raise ValueError(f"Unknown alpha_ox relation {relation!r}. Choose from {ALPHA_OX_RELATIONS}.")


def xray_hotgas(
    wavelength: jnp.ndarray,
    sfr: float,
    gamma: float = 1.0,
    E_cut: float = 1.0,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""Predict X-ray SED from hot gas (diffuse ISM/CGM).

    Computes thermal X-ray emission from optically-thin hot plasma in the
    interstellar medium (ISM) and circumgalactic medium (CGM). The emission
    scales with SFR and is modeled as thermal bremsstrahlung.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength grid in Å (rest-frame). [Å]
    sfr : float
        Star formation rate. [Msun/yr]
    gamma : float, optional
        Photon index (Γ, where F_ν ∝ ν^{−Γ}). Default: 1.0 (thermal).
    E_cut : float, optional
        Exponential cutoff energy. Default: 1.0 keV (hot gas characteristic). [keV]
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    array, shape (n_wave,)
        Spectral luminosity density of hot gas X-ray emission.
        [erg/s/Hz], or ``L_nu / 10**sed_unit_log10`` when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    **Hot gas luminosity scaling** (Yang et al. 2020, MNRAS 491, 740;
    Yang et al. 2022, ApJ 927, 192; Mineo et al. 2012, ApJ 745, 181):
        Hot gas X-ray emission scales with SFR because star-forming regions
        heat the ISM through supernovae and winds:

        .. math::

            \log(L_X^{\mathrm{hot\,gas}}(0.5\text{–}2\,\mathrm{keV})/\mathrm{SFR}) = 38.92
                \quad [\mathrm{erg\,s^{-1}\,(M_\odot\,yr^{-1})^{-1}}]

        This gives L_X^{hot gas}(0.5–2 keV) ≈ 8.3×10^38 erg/s per M_sun/yr SFR.

    **Spectral shape**: Hot gas is modeled as thermal bremsstrahlung from
    optically-thin plasma (Γ = 1; free-free and free-bound emission):

        .. math::

            F_\nu \propto \nu^{-\Gamma} \exp(-h\nu / E_{\mathrm{cut}})

        Typical cutoff: E_cut ≈ 1 keV (plasma temperature ~ 10^7 K).

    **Wavelength coverage**: the calibration is the 0.5–2 keV (λ ≈ 6.2–24.8 Å)
        luminosity. The Γ = 1, E_cut = 1 keV spectrum is emitted for E > 0.1 keV
        (λ < 124 Å) with no upper cut. Relative to the in-band luminosity, the
        0.1–0.5 keV band adds 63% and the band above 2 keV adds 29%
        (∫ e^{−E} dE over each band), so the total is about 1.9 times the
        calibrated value.

    References
    ----------
    .. [1] G. Yang et al., "X-CIGALE: fitting AGN/galaxy SEDs from X-ray
       to infrared," MNRAS, 491, 740 (2020).
       https://doi.org/10.1093/mnras/stz3001
    .. [2] G. Yang et al., "Fitting AGN/galaxy X-ray-to-radio SEDs with
       CIGALE and improvement of the code," ApJ, 927, 192 (2022).
       https://doi.org/10.3847/1538-4357/ac4971
    .. [3] S. Mineo et al., "X-ray emission from star-forming galaxies - I. High-mass X-ray
       binaries," MNRAS, 419, 2095 (2012).
       https://doi.org/10.1111/j.1365-2966.2011.19862.x
    """
    nu = _C_AA / wavelength
    E_keV = _H_PLANCK * nu / _KEV_TO_ERG

    # Hot gas luminosity scaling (yang20.py:204)
    # L_0.5-2keV = 8.3e31 W * SFR. In erg/s: 8.3e38 = 10^38.919.
    # (yang20.py:204 shows L_hotgas_0p5to2keV = 8.3e31 * sfr)
    log_l_hotgas_per_sfr = _LOG_L_HOTGAS_PER_SFR

    # Thermal bremsstrahlung spectrum with exponential cutoff
    E_ref = 1.0  # keV (characteristic hot-gas energy)
    spec = (E_keV / E_ref) ** (-gamma + 1) * jnp.exp(-E_keV / E_cut)

    # Normalize by integrating spectral shape over 0.5-2 keV (see
    # :func:`_cutoff_powerlaw_band_norm`, the single definition of this
    # convention).
    band_int = _cutoff_powerlaw_band_norm(gamma, E_cut, E_ref, 0.5, 2.0)

    # Float32 (#1206): ``10**38.919 = 8.3e38`` already exceeds the float32
    # maximum (3.4e38) BEFORE ``sfr`` is applied, so ``L_hotgas_ref`` is ``inf``
    # and ``inf * spec`` is ``nan`` wherever the spectrum underflows to zero,
    # even though the result ``L_nu`` (~1e26 erg/s/Hz) is perfectly
    # representable. Divide the constant by the band integral in log space so no
    # out-of-range intermediate forms. Float64 keeps the literal expression.
    if is_float32_arithmetic(wavelength):
        L_nu = (
            _pow10(_sub_sed_unit(log_l_hotgas_per_sfr - jnp.log10(band_int), sed_unit_log10))
            * sfr
            * spec
        )
    else:
        L_hotgas_ref = 10.0**log_l_hotgas_per_sfr * sfr
        L_nu = _in_sed_unit(L_hotgas_ref / band_int * spec, sed_unit_log10)

    # Emitted for E > 0.1 keV (lambda < 124 A); the normalization fixes 0.5-2 keV only
    xray_mask = wavelength < 124.0
    return jnp.where(xray_mask, L_nu, 0.0)


def xray_anisotropy(
    l_x: jnp.ndarray,
    cos_inc: float,
    a1: float = 0.5,
    a2: float = 0.0,
) -> jnp.ndarray:
    r"""Apply viewing-angle anisotropy to X-ray luminosity (Yang+2022).

    Parameters
    ----------
    l_x : array_like, shape (n_wave,)
        Corona luminosity spectrum at the Yang+2020 30° reference
        inclination: i.e. the α_ox-predicted spectrum. [erg/s/Hz]
    cos_inc : float
        Cosine of inclination angle (1 = face-on, 0 = edge-on).
        [dimensionless]
    a1 : float, optional
        Linear anisotropy coefficient. Default 0.5. [dimensionless]
    a2 : float, optional
        Quadratic anisotropy coefficient. Default 0.0. [dimensionless]

    Returns
    -------
    ndarray, shape (n_wave,)
        Anisotropy-corrected L_X. [erg/s/Hz]

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.

    **Empirical correction** (Yang et al. 2022 [1]_): polynomial in
    :math:`\mu \equiv \cos\theta`, anchored at the 30° reference
    inclination where the α_ox(L_2500) relations are defined.

    The anisotropic luminosity is computed as (X-CIGALE yang20.py:231–235):

    .. math::

        f(\mu) = \frac{a_1\,\mu + a_2\,\mu^2 + (1 - a_1 - a_2)}{1 - 0.13397\,a_1 - 0.25\,a_2},
        \qquad
        L_X^{\rm obs} = f(\mu)\, L_X^{(30^\circ)}

    The denominator is the numerator evaluated at :math:`\mu = \cos 30^\circ`
    (:math:`0.13397 = 1 - \cos 30^\circ`, :math:`0.25 = 1 - \cos^2 30^\circ`),
    so :math:`f(\cos 30^\circ) = 1`: the input spectrum is interpreted as the
    30° (α_ox-anchored) corona, matching CIGALE's ``*_30deg`` bookkeeping.
    Face-on (:math:`\mu = 1`) is *brighter* than the anchor:
    :math:`f(1) \approx 1.072` at the default :math:`a_1 = 0.5,\, a_2 = 0`
    (the "intermediate" obscuration solution adopted in X-CIGALE). See #980
    for the parity audit that pinned this convention against CIGALE 2025.1.

    References
    ----------
    .. [1] Yang, G. et al., 2022, ApJ, 927, 192.
       CIGALE implementation: yang20.py:231–235.
    """
    numerator = a1 * cos_inc + a2 * cos_inc**2 + (1.0 - a1 - a2)
    # Denominator = numerator at μ = cos 30° (yang20.py:231–235): anchors
    # f(cos 30°) = 1 so the α_ox-derived L_2keV is the 30° value (#980).
    denominator = 1.0 - 0.13397 * a1 - 0.25 * a2
    factor = numerator / denominator
    return l_x * factor


def xray_agn_corona_from_disc(
    wavelength: jnp.ndarray,
    l_2500_erg_hz: float,
    cos_inc: float = COS_INC_REF_30DEG,
    delta_alpha_ox: float = 0.0,
    gamma: float = 1.8,
    E_cut: float = 300.0,
    apply_anisotropy: bool = True,
    a1: float = 0.5,
    a2: float = 0.0,
    log_nh: float = 20.0,
    alpha_ox_relation: str = "just2007",
    pexrav_R: float = 0.0,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    """Self-consistent AGN corona emission derived from disc UV luminosity.

    Computes alpha_ox from L_2500 via an empirical correlation (Just+2007
    by default; Lusso–Risaliti 2016 selectable), derives L_2keV, builds
    the X-ray power-law spectrum, and optionally applies viewing-angle
    anisotropy (Yang+2022).

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    l_2500_erg_hz : float
        Monochromatic luminosity density at 2500 A [erg/s/Hz].
    cos_inc : float
        Cosine of inclination (1 = face-on, 0 = edge-on). Default
        ``COS_INC_REF_30DEG``, the Yang+2020 anchor where the anisotropy
        factor is exactly 1 (#980).
    delta_alpha_ox : float
        Additive offset to the Just+2007 alpha_ox. Default 0.0.
    gamma : float
        Photon index. Default 1.8. Range: 1.4-2.4.
    E_cut : float
        Exponential cutoff energy [keV]. Default 300.
    apply_anisotropy : bool
        Whether to apply Yang+2022 viewing-angle correction.
    a1 : float
        Linear anisotropy coefficient. Default 0.5.
    a2 : float
        Quadratic anisotropy coefficient. Default 0.0.
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz], or ``L_nu / 10**sed_unit_log10``
        when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.
    """
    # alpha_ox from disc UV luminosity via the selected empirical correlation.
    # NaN guard for the L_2500=0 fallback (no AGN upstream): log10(0)=-inf
    # would propagate as 0 * inf = NaN through L_2keV below. Compute α_ox
    # from a tiny positive floor; the spectrum is masked back to 0 at the
    # end when l_2500_erg_hz ≤ 0.
    safe_l_2500 = jnp.maximum(l_2500_erg_hz, representable_floor(1e-300))
    alpha_ox = alpha_ox_from_l2500(safe_l_2500, relation=alpha_ox_relation) + delta_alpha_ox

    # Derive L_2keV from alpha_ox definition (yang20.py:227):
    #   alpha_ox = 0.3838 * log10(L_2keV / L_2500)
    #   => L_2keV = L_2500 * 10^(alpha_ox / 0.3838)
    # The divisor 0.3838 = 1 / log10(nu_2keV / nu_2500A) is the exact
    # frequency ratio between 2 keV (λ ≈ 6.2 Å) and 2500 Å.
    # #1388: the 2500 A anchor is a physical input; the corona is formed in the SED unit.
    l_2kev_erg_hz = _in_sed_unit(safe_l_2500 * 10.0 ** (alpha_ox / 0.3838), sed_unit_log10)

    # Build power-law spectrum with exponential cutoff
    nu = _C_AA / wavelength
    E_keV = _H_PLANCK * nu / _KEV_TO_ERG  # convert to keV
    E_ref = 2.0  # keV
    spec = (E_keV / E_ref) ** (-gamma + 1) * jnp.exp(-(E_keV - E_ref) / E_cut)

    # Normalize at 2 keV. ``l_2kev_erg_hz`` is already L_nu(2 keV) in erg/s/Hz
    # (alpha_ox is defined on monochromatic L_nu values, Tananbaum+1979), so
    # multiplying by the dimensionless ``spec`` (=1 at E=E_ref) gives L_nu(E).
    l_nu = l_2kev_erg_hz * spec

    # Ricci+2017 / Matsumoto+2026 Eq. B6: photoelectric + Compton
    # scattering applied to the primary continuum, plus a small
    # constant scattered fraction (defaulting to 1 %).
    l_intr = l_nu
    l_nu = (
        wabs_transmission(E_keV, log_nh) * compton_scattering_transmission(log_nh) * l_intr
        + 0.01 * l_intr
    )

    # Cold-disc Compton reflection (Magdziarz & Zdziarski 1995 pexrav).
    # Additive on top of the absorbed primary + scattered terms, using
    # the *unabsorbed* intrinsic continuum as the seed (MZ95 treats the
    # reflector as the absorber; reflection is not LoS-attenuated). The
    # contribution is gated by pexrav_R; default 0.0 = disabled.
    l_nu = l_nu + pexrav_reflection(wavelength, l_intr, R=pexrav_R, cos_inc=cos_inc)

    # X-ray mask (E > 0.1 keV => lambda < 124 A) AND mask to zero when
    # there is no AGN upstream (L_2500 ≤ 0). The safe_l_2500 floor above
    # keeps the math finite; this mask reverts the floor's effect on the
    # final spectrum so consumers see exactly zero, not 10^-300 noise.
    has_agn = l_2500_erg_hz > 0.0
    l_nu = jnp.where((wavelength < 124.0) & has_agn, l_nu, 0.0)

    # Optional anisotropy correction
    if apply_anisotropy:
        l_nu = xray_anisotropy(l_nu, cos_inc, a1=a1, a2=a2)

    return l_nu


def xray_agn_corona(
    wavelength: jnp.ndarray,
    l_2500_30deg_erg_hz: float,
    gamma: float = 1.8,
    E_cut: float = 300.0,
    delta_alpha_ox: float = 0.0,
    cos_inc: float = COS_INC_REF_30DEG,
    apply_anisotropy: bool = True,
    a1: float = 0.5,
    a2: float = 0.0,
    log_nh: float = 20.0,
    alpha_ox_relation: str = "just2007",
    pexrav_R: float = 0.0,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""X-ray emission from AGN corona (CIGALE / Yang+2020 canonical path).

    Self-consistent AGN corona emission derived from the disc UV luminosity
    at 30° intrinsic angle. This is the canonical path matching X-CIGALE
    (Yang+2020) and enforces physical consistency between UV and X-ray SEDs.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength grid in Å (rest-frame). [Å]
    l_2500_30deg_erg_hz : float
        Monochromatic luminosity density at 2500 Å from the AGN disc
        at 30° inclination angle (intrinsic). [erg/s/Hz]
    gamma : float, optional
        Photon index (Γ, where F_ν ∝ ν^{−Γ}). Default: 1.8. Range: 1.4–2.4.
    E_cut : float, optional
        Exponential cutoff energy. Default: 300 keV. [keV]
    delta_alpha_ox : float, optional
        Additive offset to the Just+2007 α_ox relation. Default: 0.0. [dex]
    cos_inc : float, optional
        Cosine of inclination angle (1 = face-on, 0 = edge-on). Default:
        ``COS_INC_REF_30DEG``, the Yang+2020 anchor, factor exactly 1 (#980). []
    apply_anisotropy : bool, optional
        Whether to apply Yang+2022 viewing-angle correction. Default: True.
    a1 : float, optional
        Linear anisotropy coefficient. Default: 0.5. []
    a2 : float, optional
        Quadratic anisotropy coefficient. Default: 0.0. []
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz], or ``L_nu / 10**sed_unit_log10``
        when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.

    **Physical basis** (Yang et al. 2020, MNRAS 491, 740, §2.2.1):
    The α_OX parameter (defined as the SED slope between 2500 Å and 2 keV)
    is the observationally-calibrated relation of Steffen et al. (2006), as quoted by
    Just et al. (2007, Eq. 2):

    .. math::

        \alpha_{\mathrm{OX}} = -0.137 \log_{10}(L_{2500}/[\mathrm{erg\,s^{-1}\,Hz^{-1}}])
            + 2.638

    The 2–10 keV luminosity then follows from the definition:

    .. math::

        \alpha_{\mathrm{OX}} = 0.3838 \log_{10}(L_{2\,\mathrm{keV}}/L_{2500})
            \quad \Rightarrow \quad
        L_{2\,\mathrm{keV}} = L_{2500} \times 10^{\alpha_{\mathrm{OX}}/0.3838}

    This driving from L_2500 (rather than L_bol) ensures consistency with
    the AGN disc model and avoids the ambiguity of bolometric corrections.

    **Anisotropy** (Yang et al. 2022, ApJ 927, 192):
    When apply_anisotropy=True, an inclination-dependent factor is applied:

    .. math::

        L_X(\theta) = L_X(0°) \times [a_1\cos\theta + a_2\cos^2\theta
            + (1 - a_1 - a_2)]

    Default (a1=0.5, a2=0.0) matches X-CIGALE's "intermediate" solution.

    References
    ----------
    .. [1] D. W. Just et al., "The X-Ray Properties of the Most Luminous Quasars from the Sloan
       Digital Sky Survey," ApJ, 665, 1004 (2007). The relation is the Steffen et al. (2006, AJ,
       131, 2826) fit, quoted as Eq. 2. https://doi.org/10.1086/519990
    .. [2] G. Yang et al., "X-CIGALE: fitting AGN/galaxy SEDs from X-ray
       to infrared," MNRAS, 491, 740 (2020).
       https://doi.org/10.1093/mnras/stz3001
    .. [3] G. Yang et al., "Fitting AGN/galaxy X-ray-to-radio SEDs with
       CIGALE and improvement of the code," ApJ, 927, 192 (2022).
       https://doi.org/10.3847/1538-4357/ac4971
    """
    return xray_agn_corona_from_disc(
        wavelength,
        l_2500_30deg_erg_hz,
        cos_inc=cos_inc,
        delta_alpha_ox=delta_alpha_ox,
        gamma=gamma,
        E_cut=E_cut,
        apply_anisotropy=apply_anisotropy,
        a1=a1,
        a2=a2,
        log_nh=log_nh,
        alpha_ox_relation=alpha_ox_relation,
        pexrav_R=pexrav_R,
        sed_unit_log10=sed_unit_log10,
    )


def _xray_agn_corona_bolometric(
    wavelength: jnp.ndarray,
    L_agn_bol: float,
    gamma: float = 1.8,
    E_cut: float = 300.0,
    alpha_ox: float = -1.4,
    log_nh: float = 20.0,
    scattered_frac: float = 0.01,
    log_L_agn_bol: float | None = None,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""**DEPRECATED**: AGN corona from bolometric luminosity (with N_H absorption).

    Use :func:`xray_agn_corona_from_disc` (which takes ``L_2500_30deg``
    directly) instead; that is the X-CIGALE-faithful path (Yang+2020
    yang20.py:227). This function converts from ``L_bol`` via the
    Shen+2008 bolometric correction (BC_2500 ≈ 5.15, the 3000 A value applied at 2500 A), which is
    ambiguous and inconsistent with the disc UV model.

    The N_H absorption + scattered-flux machinery from PR #325 is
    preserved here so that legacy callers keep working until the
    deprecation is removed:

    .. math::

        L_\nu(E) =
            T_{\rm phabs}(E, N_H)\,
            T_{\rm cabs}(N_H)\,
            L_\nu^{\rm intr}(E)
            + f_{\rm scat}\, L_\nu^{\rm intr}(E)

    where the line-of-sight absorber attenuates the primary continuum
    through photoelectric absorption (:func:`wabs_transmission`) and
    Compton down-scattering (:func:`compton_scattering_transmission`),
    while a constant fraction ``scattered_frac`` of the intrinsic
    spectrum reaches the observer via warm-electron scattering on
    scales beyond the obscurer (Ricci+2017; Matsumoto+2026 Eq. B6).

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_agn_bol : float
        AGN bolometric luminosity [erg/s].
    gamma : float
        Photon index. Default 1.8. Range: 1.4-2.4.
    E_cut : float
        Cutoff energy [keV]. Default 300.
    alpha_ox : float
        UV-to-X-ray slope. Default -1.4. Range: -2.0 to -1.0.
    log_nh : float
        Line-of-sight equivalent hydrogen column density. [log10(cm⁻²)]
        Default 20.0 (unobscured). Range 20.0 – 26.0.
    scattered_frac : float
        Fraction of the intrinsic continuum reaching the observer via
        warm-electron scattering on scales beyond the obscurer. [dimensionless]
        Default 0.01 (Ricci+2017, typical for type-2 AGN). Range 0.0 – 0.1.
        Set to 0 to disable.
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz], or ``L_nu / 10**sed_unit_log10``
        when the unit is on.
    """
    nu = _C_AA / wavelength
    E_keV = _H_PLANCK * nu / _KEV_TO_ERG

    # Monochromatic luminosity density at 2500 A in erg/s/Hz.
    # L_bol = BC_2500 * nu_2500 * L_nu(2500) => L_nu = L_bol / (BC * nu)
    # BC_2500 ~ 5.15 (Shen+2008 at 3000 A, applied at 2500 A), nu_2500 = c / 2500 A = 1.199e15 Hz
    if log_L_agn_bol is None:
        L_2500 = _in_sed_unit(L_agn_bol / (_BC_2500 * _NU_2500_HZ), sed_unit_log10)
    else:
        L_2500 = _pow10(
            _sub_sed_unit(log_L_agn_bol - jnp.log10(_BC_2500 * _NU_2500_HZ), sed_unit_log10)
        )

    # alpha_ox = 0.3838 * log10(L_2keV / L_2500A)
    # => L_2keV = L_2500 * 10^(alpha_ox / 0.3838)
    L_2keV = L_2500 * 10.0 ** (alpha_ox / 0.3838)

    # Power-law spectrum
    E_ref = 2.0  # keV
    spec = (E_keV / E_ref) ** (-gamma + 1) * jnp.exp(-(E_keV - E_ref) / E_cut)

    # Normalize at 2 keV. ``L_2keV`` is already L_nu(2 keV) in erg/s/Hz
    # (alpha_ox is defined on monochromatic L_nu values, Tananbaum+1979), so
    # multiplying by the dimensionless ``spec`` (= 1 at E = E_ref, cutoff included)
    # gives L_nu(E).
    L_intr = L_2keV * spec

    # Ricci+2017 / Matsumoto+2026 Eq. B6:
    #   primary = zphabs(N_H) × cabs(N_H) × intrinsic
    #   scattered = scattered_frac × intrinsic
    # Applied to the AGN corona only; XRBs and hot gas are outside the
    # torus line of sight and are unobscured by host N_H.
    T_phabs = wabs_transmission(E_keV, log_nh)
    T_cabs = compton_scattering_transmission(log_nh)
    L_nu = T_phabs * T_cabs * L_intr + scattered_frac * L_intr

    xray_mask = wavelength < 124.0
    return jnp.where(xray_mask, L_nu, 0.0)


def xray_total_terms(
    wavelength: jnp.ndarray,
    sfr: float = 1.0,
    stellar_mass: float = 1e10,
    metallicity_z: float = _Z_SUN,
    stellar_age_gyr: float = 1.0,
    l_2500_30deg: float = 0.0,
    gamma_hmxb: float = 2.0,
    gamma_lmxb: float = 1.56,
    gamma_agn: float = 1.8,
    E_cut: float = 300.0,
    delta_alpha_ox: float = 0.0,
    cos_inc: float = COS_INC_REF_30DEG,
    apply_anisotropy: bool = True,
    a1: float = 0.5,
    a2: float = 0.0,
    log_nh: float = 20.0,
    alpha_ox_relation: str = "just2007",
    pexrav_R: float = 0.0,
    log_L_hmxb_offset: float = 0.0,
    log_L_lmxb_offset: float = 0.0,
    sed_unit_log10: float = 0.0,
    **_kwargs,
) -> dict[str, jnp.ndarray]:
    """Unsummed X-ray SED terms: HMXB, LMXB, hot gas, AGN.

    Computes all four X-ray components as separate unsummed terms, enabling
    independent precomputation through broadband filters at build time. Unlike
    :func:`xray_total`, returns a dictionary with keys ``"hmxb"``, ``"lmxb"``,
    ``"hotgas"``, and ``"agn"``, each as a rank-1 spectral shape times amplitude.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength [Angstrom].
    sfr : float
        Star formation rate [Msun/yr]. Default: 1.0.
    stellar_mass : float
        Stellar mass [Msun]. Default: 1e10.
    metallicity_z : float
        Metallicity (mass fraction). Default:
        :data:`~tengri.utils.physics_constants.Z_SUN` = 0.0142, the project-wide
        solar (Asplund 2009). A *fallback* only: on the model path the X-ray
        component passes the galaxy's own present-day Z, read from the
        stellar-published ``log_metallicity_history`` (#1755). []
    stellar_age_gyr : float
        Stellar age in Gyr. Default: 1.0. [Gyr]
    l_2500_30deg : float
        AGN monochromatic luminosity at 2500 Å at 30° inclination [erg/s/Hz].
        Default: 0.0 (no AGN X-ray).
    gamma_hmxb : float
        HMXB photon index. Default: 2.0.
    gamma_lmxb : float
        LMXB photon index. Default: 1.56 (Yang et al. 2020 Sect. 2.2.2).
    gamma_agn : float
        AGN X-ray photon index. Default: 1.8.
    E_cut : float
        Exponential cutoff energy of the AGN corona [keV]. Default: 300. The
        HMXB and LMXB terms do not read it: they use the fixed
        :data:`XRB_E_CUT_KEV`.
    delta_alpha_ox : float
        Additive offset to Just+2007 α_ox relation [dex]. Default: 0.0.
    cos_inc : float
        Cosine of inclination angle (1 = face-on, 0 = edge-on). Default:
        ``COS_INC_REF_30DEG``, the Yang+2020 anchor, factor exactly 1 (#980). []
    apply_anisotropy : bool
        Whether to apply Yang+2022 viewing-angle correction. Default: True.
    a1 : float
        Linear anisotropy coefficient. Default: 0.5. []
    a2 : float
        Quadratic anisotropy coefficient. Default: 0.0. []
    log_nh : float
        Line-of-sight equivalent hydrogen column density [log10(cm⁻²)].
        Default: 20.0. Range: 20.0–26.0.
    alpha_ox_relation : str
        Empirical α_OX relation. Default: "just2007". Options: "just2007",
        "lusso_risaliti_2016".
    pexrav_R : float
        Cold-disc Compton reflection covering fraction. Default: 0.0 (disabled).
        [dimensionless]
    log_L_hmxb_offset : float
        Departure from expected HMXB log L_X [dex]. Default: 0.0. [dex]
    log_L_lmxb_offset : float
        Departure from expected LMXB log L_X [dex]. Default: 0.0. [dex]
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed components are returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    dict with keys {"hmxb", "lmxb", "hotgas", "agn"}
        Each value is ndarray, shape (n_wave,), units [erg/s/Hz], or
        ``L_nu / 10**sed_unit_log10`` when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.

    **Why separate terms**: HMXB and LMXB carry distinct photon indices
    (Γ_HMXB = 2.0, Γ_LMXB = 1.56), so their sum is not a single
    amplitude-times-fixed-shape product. Hot gas and AGN have different
    dependencies on physical parameters and spectral shapes. By returning
    unsummed terms, precompute mechanisms can integrate each through filters
    independently at build time, then sum at evaluation. The summed
    :func:`xray_total` must return bit-identical results to summing all
    four values from this dict.

    **Components**:

    - HMXB: Fragos+2013 metallicity quartic (Eq. 3), scaling with SFR
    - LMXB: Fragos+2013 age quartic (Eq. 4), scaling with M_star
    - Hot gas: Yang+2020, scaling with SFR
    - AGN corona: Just+2007 / Yang+2020, scaling with L_2500 and α_OX

    **XRB offsets** (``log_L_hmxb_offset``, ``log_L_lmxb_offset``):
    Multiplicative offsets in log space allowing intrinsic scatter or
    redshift-dependent evolution around the Fragos+2013 empirical relations.
    """
    xrb_terms = xray_xrb_terms(
        wavelength,
        sfr,
        stellar_mass,
        metallicity_z=metallicity_z,
        stellar_age_gyr=stellar_age_gyr,
        gamma_hmxb=gamma_hmxb,
        gamma_lmxb=gamma_lmxb,
        log_L_hmxb_offset=log_L_hmxb_offset,
        log_L_lmxb_offset=log_L_lmxb_offset,
        sed_unit_log10=sed_unit_log10,
    )
    hotgas = xray_hotgas(wavelength, sfr, gamma=1.0, E_cut=1.0, sed_unit_log10=sed_unit_log10)
    # AGN corona path uses the X-CIGALE driver (L_2500_30deg) with the
    # PR #325 line-of-sight absorber (log_nh -> tbabs × cabs + scattered floor).
    agn = xray_agn_corona(
        wavelength,
        l_2500_30deg,
        gamma=gamma_agn,
        E_cut=E_cut,
        delta_alpha_ox=delta_alpha_ox,
        cos_inc=cos_inc,
        apply_anisotropy=apply_anisotropy,
        a1=a1,
        a2=a2,
        log_nh=log_nh,
        alpha_ox_relation=alpha_ox_relation,
        pexrav_R=pexrav_R,
        sed_unit_log10=sed_unit_log10,
    )
    return {
        "hmxb": xrb_terms["hmxb"],
        "lmxb": xrb_terms["lmxb"],
        "hotgas": hotgas,
        "agn": agn,
    }


def xray_total(
    wavelength: jnp.ndarray,
    sfr: float = 1.0,
    stellar_mass: float = 1e10,
    metallicity_z: float = _Z_SUN,
    stellar_age_gyr: float = 1.0,
    l_2500_30deg: float = 0.0,
    gamma_hmxb: float = 2.0,
    gamma_lmxb: float = 1.56,
    gamma_agn: float = 1.8,
    E_cut: float = 300.0,
    delta_alpha_ox: float = 0.0,
    cos_inc: float = COS_INC_REF_30DEG,
    apply_anisotropy: bool = True,
    a1: float = 0.5,
    a2: float = 0.0,
    log_nh: float = 20.0,
    alpha_ox_relation: str = "just2007",
    pexrav_R: float = 0.0,
    log_L_hmxb_offset: float = 0.0,
    log_L_lmxb_offset: float = 0.0,
    sed_unit_log10: float = 0.0,
    **_kwargs,
) -> jnp.ndarray:
    """Total X-ray emission (HMXB + LMXB + hot gas + AGN corona).

    Combines X-ray binaries (HMXB and LMXB), diffuse hot gas, and AGN
    corona emission into a single SED. Implements Fragos et al. 2013
    (metallicity and age-dependent XRB scaling), Yang et al. 2020 (hot gas),
    and Just et al. 2007 / Yang et al. 2020 (AGN corona).

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength [Angstrom].
    sfr : float
        Star formation rate [Msun/yr]. Default: 1.0.
    stellar_mass : float
        Stellar mass [Msun]. Default: 1e10.
    metallicity_z : float
        Metallicity (mass fraction). Default:
        :data:`~tengri.utils.physics_constants.Z_SUN` = 0.0142, the project-wide
        solar (Asplund 2009). A *fallback* only: on the model path the X-ray
        component passes the galaxy's own present-day Z, read from the
        stellar-published ``log_metallicity_history`` (#1755). []
    stellar_age_gyr : float
        Stellar age in Gyr. Default: 1.0. [Gyr]
    l_2500_30deg : float
        AGN monochromatic luminosity at 2500 Å at 30° inclination [erg/s/Hz].
        Default: 0.0 (no AGN X-ray).
    gamma_hmxb : float
        HMXB photon index. Default: 2.0.
    gamma_lmxb : float
        LMXB photon index. Default: 1.56 (Yang et al. 2020 Sect. 2.2.2).
    gamma_agn : float
        AGN X-ray photon index. Default: 1.8.
    E_cut : float
        Exponential cutoff energy of the AGN corona [keV]. Default: 300. The
        HMXB and LMXB terms do not read it: they use the fixed
        :data:`XRB_E_CUT_KEV`.
    delta_alpha_ox : float
        Additive offset to Just+2007 α_ox relation [dex]. Default: 0.0.
    cos_inc : float
        Cosine of inclination angle (1 = face-on, 0 = edge-on). Default:
        ``COS_INC_REF_30DEG``, the Yang+2020 anchor, factor exactly 1 (#980). []
    apply_anisotropy : bool
        Whether to apply Yang+2022 viewing-angle correction. Default: True.
    a1 : float
        Linear anisotropy coefficient. Default: 0.5. []
    a2 : float
        Quadratic anisotropy coefficient. Default: 0.0. []
    log_nh : float
        Line-of-sight equivalent hydrogen column density [log10(cm⁻²)].
        Default: 20.0. Range: 20.0–26.0.
    alpha_ox_relation : str
        Empirical α_OX relation. Default: "just2007". Options: "just2007",
        "lusso_risaliti_2016".
    pexrav_R : float
        Cold-disc Compton reflection covering fraction. Default: 0.0 (disabled).
        [dimensionless]
    log_L_hmxb_offset : float
        Departure from expected HMXB log L_X [dex]. Default: 0.0. [dex]
    log_L_lmxb_offset : float
        Departure from expected LMXB log L_X [dex]. Default: 0.0. [dex]
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz], or ``L_nu / 10**sed_unit_log10``
        when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.

    This function returns the sum of all four X-ray components. Use
    :func:`xray_total_terms` to access the individual unsummed terms for
    precomputation.

    **Components**:

    - HMXB: Fragos+2013 metallicity quartic (Eq. 3), scaling with SFR
    - LMXB: Fragos+2013 age quartic (Eq. 4), scaling with M_star
    - Hot gas: Yang+2020, scaling with SFR
    - AGN corona: Just+2007 / Yang+2020, scaling with L_2500 and α_OX

    **XRB offsets** (``log_L_hmxb_offset``, ``log_L_lmxb_offset``):
    Multiplicative offsets in log space allowing intrinsic scatter or
    redshift-dependent evolution around the Fragos+2013 empirical relations.
    Implemented as additive terms in the log luminosity (Yang+2020 [1]_).
    """
    t = xray_total_terms(
        wavelength,
        sfr=sfr,
        stellar_mass=stellar_mass,
        metallicity_z=metallicity_z,
        stellar_age_gyr=stellar_age_gyr,
        l_2500_30deg=l_2500_30deg,
        gamma_hmxb=gamma_hmxb,
        gamma_lmxb=gamma_lmxb,
        gamma_agn=gamma_agn,
        E_cut=E_cut,
        delta_alpha_ox=delta_alpha_ox,
        cos_inc=cos_inc,
        apply_anisotropy=apply_anisotropy,
        a1=a1,
        a2=a2,
        log_nh=log_nh,
        alpha_ox_relation=alpha_ox_relation,
        pexrav_R=pexrav_R,
        log_L_hmxb_offset=log_L_hmxb_offset,
        log_L_lmxb_offset=log_L_lmxb_offset,
        sed_unit_log10=sed_unit_log10,
    )
    return t["hmxb"] + t["lmxb"] + t["hotgas"] + t["agn"]


# ── Lopez+2024 IRX-based X-ray (for low-luminosity AGN) ─────────


def xray_agn_corona_lopez24(
    wavelength: jnp.ndarray,
    log_l_12um_erg: float,
    alpha_irx: float = 0.3,
    gamma: float = 1.8,
    E_cut: float = 300.0,
    cos_inc: float = COS_INC_REF_30DEG,
    apply_anisotropy: bool = True,
    a1: float = 0.5,
    a2: float = 0.0,
    log_nh: float = 20.0,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""AGN corona X-ray emission from 12μm luminosity (Lopez et al. 2024).

    Uses the α_IRX parameter (ratio of 2–10 keV X-ray luminosity to nuclear
    12μm luminosity) to derive the X-ray luminosity. This approach is more
    robust than α_ox for obscured and low-luminosity AGN where UV emission
    is unreliable.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength grid in Angstrom (rest-frame). [Å]
    log_l_12um_erg : float
        ``log10`` of the nuclear νL_ν(12 μm) [dex re erg/s]; ``-inf`` means no
        AGN and the corona is exactly zero. Carried in log space because
        νL_ν(12 μm) ~ 1e45 erg/s is past the float32 ceiling.
    alpha_irx : float
        Log ratio of νL_ν(12μm) to 2–10 keV luminosity (Asmus+2015 convention,
        matching CIGALE ``lopez24``):
        α_IRX = log₁₀(νL_ν(12μm) / L_X(2–10 keV)). [dimensionless]
        Default: 0.3 (X-ray ≈ 0.5·νL_ν(12μm)). Typical range: 0.0–0.6.
    gamma : float
        X-ray photon index (Γ, where F_ν ∝ ν^{1−Γ}). [dimensionless]
        Default: 1.8. Typical range: 1.4–3.5.
    E_cut : float
        Exponential cutoff energy. [keV]
        Default: 300.0.
    cos_inc : float
        Cosine of inclination angle (1 = face-on, 0 = edge-on). [dimensionless]
        Default: 1.0.
    apply_anisotropy : bool
        Whether to apply Yang+2022 viewing-angle correction.
        Default: True.
    a1 : float
        Linear anisotropy coefficient. [dimensionless]
        Default: 0.5.
    a2 : float
        Quadratic anisotropy coefficient. [dimensionless]
        Default: 0.0.
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density. [erg/s/Hz], or ``L_nu / 10**sed_unit_log10``
        when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives.

    The α_IRX parameter connects the mid-IR and X-ray luminosities via
    the Asmus et al. (2015) / Gandhi et al. (2009) L_X–L_12μm relation:

    .. math::

        \alpha_{\rm IRX} = \log_{10}\!\left(
            \frac{\nu L_\nu(12\mu\rm m)}{L_X^{2\text{--}10\,\rm keV}}\right)

    The intrinsic 2–10 keV luminosity is:

    .. math::

        L_X^{2\text{--}10\,\rm keV} = \frac{\nu L_\nu(12\mu\rm m)}{10^{\alpha_{\rm IRX}}}

    The line-of-sight absorber and the 1 % scattered fraction then act on this
    intrinsic spectrum, so at :math:`\log N_H = 0` the emitted 2–10 keV
    luminosity is 1.01 times the expression above.

    The advantage over α_ox: 12μm emission is dominated by the torus and
    is relatively unaffected by obscuration (scatter ≈ 0.33 dex vs UV
    which can be absorbed by orders of magnitude). This makes α_IRX
    especially suitable for LLAGN and obscured Seyferts.

    **Reference**: Implements the CIGALE module for low-luminosity AGN (Lopez et al. 2024
    [1]_); validated against its output.

    References
    ----------
    .. [1] I. E. Lopez et al., "A CIGALE module tailored (not only) for
       low-luminosity active galactic nuclei," A&A, 692, A209 (2024).
       arXiv:2404.16938. https://doi.org/10.1051/0004-6361/202450510
    .. [2] P. Gandhi et al., "Resolving the mid-infrared cores of local
       Seyferts," A&A, 502, 457 (2009). arXiv:0902.2777.
       https://doi.org/10.1051/0004-6361/200811368
    .. [3] D. Asmus et al., "The subarcsecond mid-infrared view of local active galactic nuclei --
       II. The mid-infrared--X-ray correlation," MNRAS, 454, 766 (2015).
       https://doi.org/10.1093/mnras/stv1950
    .. [4] G. Yang et al., "Fitting AGN/galaxy X-ray-to-radio SEDs with
       CIGALE and improvement of the code," ApJ, 927, 192 (2022).
       https://doi.org/10.3847/1538-4357/ac4971
    """
    nu = _C_AA / wavelength
    E_keV = _H_PLANCK * nu / _KEV_TO_ERG

    # L_X(2-10 keV) = νL_ν(12μm) / 10^α_IRX (Asmus+2015 / Lopez+2024, matching
    # CIGALE lopez24.py:200: α_IRX = log10(νL_ν(12μm) / L_X(2-10 keV)), so the
    # X-ray sits *below* the 12 μm, at 0.5·νL_ν for the α_IRX = 0.3 default).
    # Everything stays in log10 until the per-Hz amplitude, which is ~1e26:
    # νL_ν ~ 1e45 erg/s and the band integral ~ 1e18 Hz are each fine in
    # float32 but their linear product and quotient are not.
    has_agn = ~jnp.isneginf(log_l_12um_erg)
    safe_log_l_12um = jnp.where(has_agn, log_l_12um_erg, 0.0)
    log_l_x_2_10 = safe_log_l_12um - alpha_irx

    # Power-law with exponential cutoff, normalized over 2-10 keV.
    E_ref = 5.0  # keV (mid-band reference)
    spec = (E_keV / E_ref) ** (-gamma + 1) * jnp.exp(-E_keV / E_cut)
    log_band_integral = _log10_cutoff_powerlaw_band_norm(gamma, E_cut, E_ref, 2.0, 10.0)

    l_nu = _pow10(_sub_sed_unit(log_l_x_2_10 - log_band_integral, sed_unit_log10)) * spec

    # Ricci+2017 / Matsumoto+2026 Eq. B6: photoelectric + Compton
    # scattering + 1 % scattered.
    l_intr = l_nu
    l_nu = (
        wabs_transmission(E_keV, log_nh) * compton_scattering_transmission(log_nh) * l_intr
        + 0.01 * l_intr
    )

    # X-ray mask (E > 0.1 keV => λ < 124 Å) and no corona without an AGN.
    l_nu = jnp.where((wavelength < 124.0) & has_agn, l_nu, 0.0)

    # Optional anisotropy correction (Yang+2022)
    if apply_anisotropy:
        l_nu = xray_anisotropy(l_nu, cos_inc, a1=a1, a2=a2)

    return l_nu


def xray_total_lopez24_terms(
    wavelength: jnp.ndarray,
    sfr: float = 1.0,
    stellar_mass: float = 1e10,
    stellar_age_gyr: float = 1.0,
    metallicity_z: float = _Z_SUN,
    log_l_12um_erg: float = -jnp.inf,
    alpha_irx: float = 0.3,
    gamma_hmxb: float = 2.0,
    gamma_lmxb: float = 1.56,
    gamma_agn: float = 1.8,
    E_cut: float = 300.0,
    log_nh: float = 20.0,
    log_L_hmxb_offset: float = 0.0,
    log_L_lmxb_offset: float = 0.0,
    sed_unit_log10: float = 0.0,
    **_kwargs,
) -> dict[str, jnp.ndarray]:
    r"""Unsummed X-ray SED terms using IRX-based AGN (Lopez+2024) + XRBs.

    Computes HMXB, LMXB, hot gas, and AGN corona terms as separate unsummed
    arrays, each enabling independent precomputation through broadband filters.
    Identical structure to :func:`xray_total_terms`, but using α_IRX(L_12μm)
    for AGN normalization instead of α_OX(L_2500).

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid in Angstrom. [Å]
    sfr : float
        Star formation rate. [Msun/yr]. Default: 1.0.
    stellar_mass : float
        Stellar mass. [Msun]. Default: 1e10.
    stellar_age_gyr : float
        Stellar age in Gyr. Default: 1.0. [Gyr]
    metallicity_z : float
        Metallicity (mass fraction). Default:
        :data:`~tengri.utils.physics_constants.Z_SUN` = 0.0142, the project-wide
        solar (Asplund 2009). A *fallback* only: on the model path the X-ray
        component passes the galaxy's own present-day Z, read from the
        stellar-published ``log_metallicity_history`` (#1755). []
    log_l_12um_erg : float
        ``log10`` of the nuclear νL_ν(12 μm) [dex re erg/s]. Default: ``-inf``
        (no AGN: the corona term is exactly zero).
    alpha_irx : float
        Log ratio of L_X to L_12μm. [dimensionless]
        Default: 0.3.
    gamma_hmxb : float
        HMXB photon index. Default: 2.0.
    gamma_lmxb : float
        LMXB photon index. Default: 1.56 (Yang et al. 2020 Sect. 2.2.2).
    gamma_agn : float
        AGN photon index. Default: 1.8.
    E_cut : float
        Exponential cutoff energy of the AGN corona. [keV] Default: 300. The
        HMXB and LMXB terms use the fixed :data:`XRB_E_CUT_KEV` instead.
    log_nh : float
        Line-of-sight hydrogen column density [log10(cm⁻²)].
        Default: 20.0.
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed components are returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    dict with keys {"hmxb", "lmxb", "hotgas", "agn"}
        Each value is ndarray, shape (n_wave,), units [erg/s/Hz], or
        ``L_nu / 10**sed_unit_log10`` when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.

    **Why separate terms**: HMXB and LMXB carry distinct photon indices,
    and the AGN component via α_IRX has independent parameter dependencies.
    By returning unsummed terms, precompute mechanisms can integrate each
    through filters at build time, then sum at evaluation. The summed
    :func:`xray_total_lopez24` must return bit-identical results to summing
    all four values from this dict.

    See :func:`xray_agn_corona_lopez24` for the α_IRX model details
    and :func:`xray_xrb_terms` for the XRB component structure.
    """
    # ``log_L_*_offset`` are named explicitly in this signature rather than left
    # to ``**_kwargs``: swallowed there they would be accepted and discarded, and
    # a fix to the yang20 call site alone would have looked wired while doing
    # nothing here (#1706).
    xrb_terms = xray_xrb_terms(
        wavelength,
        sfr=sfr,
        stellar_mass=stellar_mass,
        stellar_age_gyr=stellar_age_gyr,
        metallicity_z=metallicity_z,
        gamma_hmxb=gamma_hmxb,
        gamma_lmxb=gamma_lmxb,
        log_L_hmxb_offset=log_L_hmxb_offset,
        log_L_lmxb_offset=log_L_lmxb_offset,
        sed_unit_log10=sed_unit_log10,
    )
    # Hot gas (CIGALE lopez24: 8.3e31 × SFR), shared with the yang20 path.
    hotgas = xray_hotgas(wavelength, sfr, gamma=1.0, E_cut=1.0, sed_unit_log10=sed_unit_log10)
    agn = xray_agn_corona_lopez24(
        wavelength,
        log_l_12um_erg,
        alpha_irx,
        gamma_agn,
        E_cut,
        apply_anisotropy=False,
        log_nh=log_nh,
        sed_unit_log10=sed_unit_log10,
    )
    return {
        "hmxb": xrb_terms["hmxb"],
        "lmxb": xrb_terms["lmxb"],
        "hotgas": hotgas,
        "agn": agn,
    }


def xray_total_lopez24(
    wavelength: jnp.ndarray,
    sfr: float = 1.0,
    stellar_mass: float = 1e10,
    stellar_age_gyr: float = 1.0,
    metallicity_z: float = _Z_SUN,
    log_l_12um_erg: float = -jnp.inf,
    alpha_irx: float = 0.3,
    gamma_hmxb: float = 2.0,
    gamma_lmxb: float = 1.56,
    gamma_agn: float = 1.8,
    E_cut: float = 300.0,
    log_nh: float = 20.0,
    sed_unit_log10: float = 0.0,
    **_kwargs,
) -> jnp.ndarray:
    r"""Total X-ray emission using IRX-based AGN (Lopez+2024) + XRBs.

    Combines X-ray binary emission (HMXB + LMXB) with AGN corona emission
    derived from the 12μm luminosity via α_IRX.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid in Angstrom. [Å]
    sfr : float
        Star formation rate. [Msun/yr]. Default: 1.0.
    stellar_mass : float
        Stellar mass. [Msun]. Default: 1e10.
    stellar_age_gyr : float
        Stellar age in Gyr. Default: 1.0. [Gyr]
    metallicity_z : float
        Metallicity (mass fraction). Default:
        :data:`~tengri.utils.physics_constants.Z_SUN` = 0.0142, the project-wide
        solar (Asplund 2009). A *fallback* only: on the model path the X-ray
        component passes the galaxy's own present-day Z, read from the
        stellar-published ``log_metallicity_history`` (#1755). []
    log_l_12um_erg : float
        ``log10`` of the nuclear νL_ν(12 μm) [dex re erg/s]. Default: ``-inf``
        (no AGN: the corona term is exactly zero).
    alpha_irx : float
        Log ratio of L_X to L_12μm. [dimensionless]
        Default: 0.3.
    gamma_hmxb : float
        HMXB photon index. Default: 2.0.
    gamma_lmxb : float
        LMXB photon index. Default: 1.56 (Yang et al. 2020 Sect. 2.2.2).
    gamma_agn : float
        AGN photon index. Default: 1.8.
    E_cut : float
        Exponential cutoff energy of the AGN corona. [keV] Default: 300. The
        HMXB and LMXB terms use the fixed :data:`XRB_E_CUT_KEV` instead.
    log_nh : float
        Line-of-sight hydrogen column density [log10(cm⁻²)].
        Default: 20.0.
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density. [erg/s/Hz], or ``L_nu / 10**sed_unit_log10``
        when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.

    This function returns the sum of all X-ray components. Use
    :func:`xray_total_lopez24_terms` to access the individual unsummed terms
    for precomputation.

    See :func:`xray_agn_corona_lopez24` for the α_IRX model details
    and :func:`xray_xrb` for the XRB component.
    """
    t = xray_total_lopez24_terms(
        wavelength,
        sfr=sfr,
        stellar_mass=stellar_mass,
        stellar_age_gyr=stellar_age_gyr,
        metallicity_z=metallicity_z,
        log_l_12um_erg=log_l_12um_erg,
        alpha_irx=alpha_irx,
        gamma_hmxb=gamma_hmxb,
        gamma_lmxb=gamma_lmxb,
        gamma_agn=gamma_agn,
        E_cut=E_cut,
        log_nh=log_nh,
        sed_unit_log10=sed_unit_log10,
    )
    return t["hmxb"] + t["lmxb"] + t["hotgas"] + t["agn"]


# ── Band luminosities of the emitted terms ──


def _xrb_hotgas_log_band_luminosities(
    sfr: float,
    stellar_mass: float,
    metallicity_z: float,
    stellar_age_gyr: float,
    log_L_hmxb_offset: float,
    log_L_lmxb_offset: float,
) -> dict[str, jnp.ndarray]:
    r"""``log10`` band luminosities of the HMXB, LMXB and hot-gas terms [dex re erg/s].

    The emitters (:func:`xray_xrb_terms`, :func:`xray_hotgas`) form each amplitude
    as ``L_band / band_integral`` with ``L_band`` the Fragos+2013 / Yang+2020
    relation evaluated below, and ``band_integral`` the shape's integral over the
    same band (:func:`_cutoff_powerlaw_band_norm`). The band integral of the
    emitted spectrum is therefore ``L_band`` itself, and this returns it directly
    from the shared relation helpers, so the number cannot drift from the emitted
    spectrum.

    Returns
    -------
    dict of ndarray, scalar
        ``"hmxb"`` and ``"lmxb"`` over 2-10 keV, ``"hotgas"`` over 0.5-2 keV.
        ``-inf`` where the driver is exactly zero.
    """
    log_sfr = _log10_magnitude(jnp.asarray(sfr))
    log_mass_1e10 = _log10_magnitude(jnp.asarray(stellar_mass) / 1.0e10)
    return {
        "hmxb": _log_fragos_hmxb_per_sfr(metallicity_z) + log_L_hmxb_offset + log_sfr,
        "lmxb": _log_fragos_lmxb_per_1e10(stellar_age_gyr) + log_L_lmxb_offset + log_mass_1e10,
        "hotgas": _LOG_L_HOTGAS_PER_SFR + log_sfr,
    }


def _cutoff_power_integral_kev(E1, E2, gamma, E_cut) -> jnp.ndarray:
    r"""Closed form of :math:`\int_{E_1}^{E_2} E^{1-\Gamma} e^{-E/E_{\rm cut}}\,dE`.

    Returns the integral in keV^(2-Gamma).

    With :math:`s = 2-\Gamma`, :math:`x = E/E_{\rm cut}` and
    :math:`J(s) = \int_{x_1}^{x_2} x^{s-1} e^{-x}\,dx`, the integral is
    :math:`E_{\rm cut}^{s} J(s)`. For :math:`s > 0`
    :math:`J(s) = \Gamma(s)\,[P(s,x_2) - P(s,x_1)]` with the regularized lower
    incomplete gamma :math:`P`; the upper complement :math:`Q` is used when
    :math:`x_1 > s`, where the two :math:`P` values would cancel. For
    :math:`s \le 0` (:math:`\Gamma \ge 2`) integration by parts gives
    :math:`J(s) = \{[x^{s} e^{-x}]_{x_1}^{x_2} + J(s+1)\}/s` with :math:`s+1 \in (0, 1]`;
    the removable point :math:`s = 0` is the mean of the one-sided limits at
    :math:`\pm 10^{-6}`.

    Parameters
    ----------
    E1, E2 : float
        Integration limits [keV], ``0 < E1 < E2``.
    gamma : array_like, scalar
        Photon index :math:`\Gamma`, valid for ``1 < gamma < 3``. []
    E_cut : array_like, scalar
        Exponential cutoff energy [keV].

    Returns
    -------
    ndarray, scalar
        The integral [keV^(2-Gamma)].

    Notes
    -----
    **JIT/grad/vmap-safe**; float32-safe: the prefactors are formed as
    ``exp(gammaln(.))`` of order-one arguments, and the large frequency factor is
    applied by the caller. Replaces a 400-node quadrature, which resolved the integral
    only to 4e-5 dex. Agrees with a 4000-node Simpson rule to 1e-11 relative
    (``tests/components/xray/test_corona_band_closed_form.py``).
    """
    s = 2.0 - gamma
    x1 = E1 / E_cut
    x2 = E2 / E_cut

    def _j_pos(sp):
        # Gamma(sp) * [P(sp, x2) - P(sp, x1)], upper complements where x1 > sp.
        use_q = x1 > sp
        diff_p = gammainc(sp, x2) - gammainc(sp, x1)
        diff_q = gammaincc(sp, x1) - gammaincc(sp, x2)
        return jnp.exp(gammaln(sp)) * jnp.where(use_q, diff_q, diff_p)

    def _j(sv):
        # Valid for sv != 0; the s <= 0 branch divides by sv.
        s_pos = jnp.where(sv > 0.0, sv, sv + 1.0)
        boundary = x2**sv * jnp.exp(-x2) - x1**sv * jnp.exp(-x1)
        j_nonpos = (boundary + _j_pos(sv + 1.0)) / sv
        return jnp.where(sv > 0.0, _j_pos(s_pos), j_nonpos)

    # J(s) is entire in s (the limits are positive), so at the removable point s = 0
    # the mean of the two one-sided evaluations is exact to O(h^2) with h = 1e-6.
    near_zero = jnp.abs(s) < 1e-6
    s_plus = jnp.where(near_zero, 1e-6, s)
    s_minus = jnp.where(near_zero, -1e-6, s)
    j = jnp.where(near_zero, 0.5 * (_j(s_plus) + _j(s_minus)), _j(s))
    return jnp.power(E_cut, s) * j


def _intrinsic_corona_band_integral(
    E_lo: float, E_hi: float, gamma: jnp.ndarray, E_cut: jnp.ndarray
) -> jnp.ndarray:
    r"""Frequency integral [Hz] of the unabsorbed corona shape over ``[E_lo, E_hi]`` keV.

    The shape is :math:`(E/2)^{1-\Gamma} e^{-(E-2)/E_{\rm cut}}`, the corona of
    :func:`xray_agn_corona` before absorption, scattering, reflection and anisotropy,
    normalized to 1 at 2 keV. Its band integral is closed form (an incomplete gamma
    difference, :func:`_cutoff_power_integral_kev`), so it costs a few dozen flops per
    draw rather than a quadrature over the band.

    Parameters
    ----------
    E_lo, E_hi : float
        Band edges [keV].
    gamma : array_like, scalar
        Photon index :math:`\Gamma` [dimensionless].
    E_cut : array_like, scalar
        Exponential cutoff energy [keV].

    Returns
    -------
    ndarray, scalar
        :math:`\int \mathrm{shape}\,d\nu` over the band [Hz].

    Notes
    -----
    **JIT/grad/vmap-safe**; float32-safe: the integrand is O(1) and the frequency
    factor is the only large number, at ~1e18 Hz.
    """
    # (E/2)^{1-Gamma} exp(-(E-2)/E_cut) = 2^{Gamma-1} e^{2/E_cut} E^{1-Gamma} e^{-E/E_cut}.
    prefactor = jnp.exp((gamma - 1.0) * _LN2 + 2.0 / E_cut)
    return _KEV_TO_HZ * prefactor * _cutoff_power_integral_kev(E_lo, E_hi, gamma, E_cut)


def _corona_log_band_luminosity(
    emit,
    log_anchor: jnp.ndarray,
    has_agn: jnp.ndarray,
    *,
    E_lo: float = 2.0,
    E_hi: float = 10.0,
) -> jnp.ndarray:
    r"""``log10`` of an emitted corona's band luminosity, from the emitter itself.

    Evaluates the emitter ``emit(wavelength)`` on a uniform keV grid, divides out
    its amplitude ``10**log_anchor`` (so the integrand is O(1) and float32 never
    forms the ~1e44 erg/s product) and integrates over frequency. The corona's
    absorber, scattered fraction, reflection and anisotropy are inside ``emit``,
    so the result is the band integral of exactly what the SED carries.

    Parameters
    ----------
    emit : callable
        ``emit(wavelength) -> L_nu`` [erg/s/Hz], linear in ``10**log_anchor``.
    log_anchor : array_like, scalar
        ``log10`` of the amplitude that scales ``emit``'s output [dex].
    has_agn : array_like, scalar bool
        False where the corona is identically zero.
    E_lo, E_hi : float
        Band edges [keV].

    Returns
    -------
    ndarray, scalar
        ``log10`` band luminosity [dex re erg/s]; ``-inf`` without an AGN.
    """
    lam, nu = _band_wavelengths_and_frequencies(E_lo, E_hi)
    shape = emit(lam) / _pow10(log_anchor)
    integral = jnp.maximum(jnp.trapezoid(shape, nu), representable_floor(1e-60))
    return jnp.where(has_agn, log_anchor + jnp.log10(integral), -jnp.inf)


def xray_total_log_band_luminosities(
    sfr: float = 1.0,
    stellar_mass: float = 1e10,
    metallicity_z: float = _Z_SUN,
    stellar_age_gyr: float = 1.0,
    l_2500_30deg: float = 0.0,
    gamma_agn: float = 1.8,
    E_cut: float = 300.0,
    delta_alpha_ox: float = 0.0,
    cos_inc: float = COS_INC_REF_30DEG,
    apply_anisotropy: bool = True,
    a1: float = 0.5,
    a2: float = 0.0,
    log_nh: float = 20.0,
    alpha_ox_relation: str = "just2007",
    pexrav_R: float = 0.0,
    log_L_hmxb_offset: float = 0.0,
    log_L_lmxb_offset: float = 0.0,
    **_kwargs,
) -> dict[str, jnp.ndarray]:
    r"""``log10`` band luminosities of the terms :func:`xray_total_terms` emits.

    One definition of what each emitted term integrates to: HMXB and LMXB over
    2-10 keV, hot gas over 0.5-2 keV and the AGN corona over 2-10 keV. The
    arguments are those of :func:`xray_total_terms`; the registered X-ray
    properties are read from this, so they cannot describe a different galaxy
    from the emitted spectrum.

    Parameters
    ----------
    sfr : float
        SFR averaged over the last 100 Myr [Msun/yr] (as in pcigale yang20; Yang+2022,
        Sect. 3.3).
    stellar_mass : float
        Surviving stellar mass [Msun].
    metallicity_z : float
        Present-day metallicity (mass fraction). []
    stellar_age_gyr : float
        Mass-weighted stellar age [Gyr].
    l_2500_30deg : float
        Disc L_nu at 2500 Å seen at 30 degrees [erg/s/Hz]; 0 means no AGN.
    gamma_agn, E_cut, delta_alpha_ox, cos_inc, apply_anisotropy, a1, a2, log_nh
    alpha_ox_relation, pexrav_R
        Corona shape and amplitude controls, as in :func:`xray_agn_corona`.
    log_L_hmxb_offset, log_L_lmxb_offset : float
        Departures from the Fragos+2013 relations [dex].

    Returns
    -------
    dict of ndarray, scalar
        ``{"hmxb", "lmxb", "hotgas", "agn", "agn_total", "lnu_2kev_30deg"}``
        [dex re erg/s]; ``lnu_2kev_30deg`` is in [dex re erg/s/Hz]. ``agn`` is the
        corona over 2-10 keV, ``agn_total`` over :data:`CORONA_TOTAL_BAND_KEV`.
        ``-inf`` for a term whose driver is exactly zero.

    Notes
    -----
    **JIT/grad/vmap-safe**; float32-safe (no linear erg/s intermediate). The
    corona is integrated on a 200-point keV grid, the resolution the XRB band
    norms use, through :func:`xray_agn_corona` itself.
    """
    out = _xrb_hotgas_log_band_luminosities(
        sfr, stellar_mass, metallicity_z, stellar_age_gyr, log_L_hmxb_offset, log_L_lmxb_offset
    )
    l_2500 = jnp.asarray(l_2500_30deg)
    has_agn = l_2500 > 0.0
    safe_l_2500 = jnp.where(has_agn, l_2500, 1.0)
    alpha_ox = alpha_ox_from_l2500(safe_l_2500, relation=alpha_ox_relation) + delta_alpha_ox
    log_l_2kev = jnp.log10(safe_l_2500) + alpha_ox / 0.3838

    def emit(lam):
        return xray_agn_corona(
            lam,
            safe_l_2500,
            gamma=gamma_agn,
            E_cut=E_cut,
            delta_alpha_ox=delta_alpha_ox,
            cos_inc=cos_inc,
            apply_anisotropy=apply_anisotropy,
            a1=a1,
            a2=a2,
            log_nh=log_nh,
            alpha_ox_relation=alpha_ox_relation,
            pexrav_R=pexrav_R,
        )

    return {
        **out,
        "agn": _corona_log_band_luminosity(emit, log_l_2kev, has_agn),
        # The unabsorbed corona over the total band, as CIGALE's yang20 integrates it:
        # L_nu(2 keV) x anisotropy x the shape's band integral.
        "agn_total": jnp.where(
            has_agn,
            log_l_2kev
            + jnp.log10(
                xray_anisotropy(1.0, cos_inc, a1=a1, a2=a2)
                * _intrinsic_corona_band_integral(*CORONA_TOTAL_BAND_KEV, gamma_agn, E_cut)
            ),
            -jnp.inf,
        ),
        # The 30-degree anchor: the intrinsic L_nu(2 keV) that alpha_ox sets, before
        # absorption and before the anisotropy factor (which is 1 at 30 degrees).
        "lnu_2kev_30deg": jnp.where(has_agn, log_l_2kev, -jnp.inf),
    }


def xray_total_lopez24_log_band_luminosities(
    sfr: float = 1.0,
    stellar_mass: float = 1e10,
    stellar_age_gyr: float = 1.0,
    metallicity_z: float = _Z_SUN,
    log_l_12um_erg: float = -jnp.inf,
    alpha_irx: float = 0.3,
    gamma_agn: float = 1.8,
    E_cut: float = 300.0,
    log_nh: float = 20.0,
    log_L_hmxb_offset: float = 0.0,
    log_L_lmxb_offset: float = 0.0,
    **_kwargs,
) -> dict[str, jnp.ndarray]:
    r"""``log10`` band luminosities of the terms :func:`xray_total_lopez24_terms` emits.

    The ``lopez24`` counterpart of :func:`xray_total_log_band_luminosities`: the
    corona is integrated through :func:`xray_agn_corona_lopez24` (no anisotropy,
    as on the emitted path), so at :math:`\log N_H = 0` it is
    :math:`1.01\,\nu L_\nu(12\,\mu{\rm m}) / 10^{\alpha_{\rm IRX}}`.

    Parameters
    ----------
    sfr, stellar_mass, stellar_age_gyr, metallicity_z
        As in :func:`xray_total_log_band_luminosities`.
    log_l_12um_erg : float
        ``log10`` of the nuclear νL_ν(12 μm) [dex re erg/s]; ``-inf`` for no AGN.
    alpha_irx, gamma_agn, E_cut, log_nh
        As in :func:`xray_agn_corona_lopez24`.
    log_L_hmxb_offset, log_L_lmxb_offset : float
        Departures from the Fragos+2013 relations [dex].

    Returns
    -------
    dict of ndarray, scalar
        ``{"hmxb", "lmxb", "hotgas", "agn"}`` [dex re erg/s].

    Notes
    -----
    **JIT/grad/vmap-safe**; float32-safe.
    """
    out = _xrb_hotgas_log_band_luminosities(
        sfr, stellar_mass, metallicity_z, stellar_age_gyr, log_L_hmxb_offset, log_L_lmxb_offset
    )
    log_l_12um = jnp.asarray(log_l_12um_erg)
    has_agn = ~jnp.isneginf(log_l_12um)
    safe_log_l_12um = jnp.where(has_agn, log_l_12um, 0.0)
    log_amplitude = (
        safe_log_l_12um
        - alpha_irx
        - _log10_cutoff_powerlaw_band_norm(gamma_agn, E_cut, 5.0, 2.0, 10.0)
    )

    def emit(lam):
        return xray_agn_corona_lopez24(
            lam,
            safe_log_l_12um,
            alpha_irx,
            gamma_agn,
            E_cut,
            apply_anisotropy=False,
            log_nh=log_nh,
        )

    return {
        **out,
        "agn": _corona_log_band_luminosity(emit, log_amplitude, has_agn),
        # lopez24 sets the 2-10 keV intrinsic luminosity, L_X = nu L_nu(12 um) / 10**alpha_irx,
        # and the unabsorbed shape carries it to the total band.
        "agn_total": jnp.where(
            has_agn,
            safe_log_l_12um
            - alpha_irx
            + jnp.log10(
                _intrinsic_corona_band_integral(*CORONA_TOTAL_BAND_KEV, gamma_agn, E_cut)
                / _intrinsic_corona_band_integral(2.0, 10.0, gamma_agn, E_cut)
            ),
            -jnp.inf,
        ),
        # lopez24 anchors the corona at 12 um, not at L_2500: there is no alpha_ox
        # 2 keV anchor to report, so the key is -inf under this corona.
        "lnu_2kev_30deg": jnp.full_like(log_amplitude, -jnp.inf),
    }


# ── Deprecation shims ──


# Deprecated: old bolometric-normalization path for xray_agn_corona
# Use xray_agn_corona_from_disc (which takes l_2500_30deg) instead
xray_agn_corona_bolometric = deprecated_alias(
    _xray_agn_corona_bolometric,
    old_name="xray_agn_corona_bolometric",
    new_name="xray_agn_corona_from_disc",
    drop_version="1.0",
)
