# SPDX-License-Identifier: BSD-3-Clause
"""Radio SED models: synchrotron + free-free + AGN jets.

Predicts radio emission (mm–cm wavelengths) from three physical components:

1. **Star-forming synchrotron** (supernova remnants): scaled via FIR–radio
   correlation (FIRRC) with optional mass and redshift evolution
2. **Thermal free-free** (HII regions): bremsstrahlung, temperature-dependent
3. **AGN radio** (jets/lobes): parameterized by radio-loudness R

All functions are pure JAX, JIT-compatible, and fully differentiable.

**SFR→radio conversion modes** (select via sfr_mode parameter):

- ``"bell2003"``: Fixed FIRRC q_IR = 2.64 (Bell 2003). Default, no evolution.
  ``q_ir`` is Bell's **total** 1.4 GHz calibration (Eq. 1: synchrotron plus
  thermal, about 10 % of it thermal at 1.4 GHz). With the sf ``freefree`` switch
  unset the synchrotron term is ``(1 - f_th)`` of the calibrated total, ``f_th``
  being the Murphy+2011 free-free share at 1.4 GHz (0.1335 at q = 2.64, T_e = 1e4 K),
  and the thermal term comes from this block's Murphy term, or from the nebular
  continuum when the nebular backend carries free-free. With a nebular backend the
  1.4 GHz total equals the calibration to within the difference between that
  backend's free-free share and ``f_th``. ``freefree=False`` calibrates the
  non-thermal term alone (CIGALE's convention): the synchrotron carries the whole
  ``q_ir`` total, no thermal term is added here, and a nebular free-free continuum
  adds to it.
- ``"bell2003_split"``: AGNFITTER-RX parity mode (Martinez-Ramirez+2024, Sec 3):
  the Bell (2003) total L(1.4 GHz) split 90%/10% into a non-thermal
  (alpha=0.75, Baan & Klockner 2006) / thermal (alpha=0.10, Dale & Helou 2002;
  Condon 1992) pair via :func:`radio_sfr_bell2003_split`. It is also a total-q
  construction, with a fixed thermal fraction and its own two slopes, so it takes
  no separate free-free term.
- ``"delvecchio2021"``: Mass + redshift-dependent FIRRC at 1.4 GHz (Delvecchio+2021).
  Correlation params exposed as arguments for hierarchical priors.
- ``"mccheyne2022"``: Mass + redshift-dependent FIRRC at 150 MHz (McCheyne+2022).
  Same architecture as Delvecchio2021.

**IR window of ``L_IR``**: the q relations are written for different infrared
luminosities: Helou et al. (1985) [1]_ on the far-infrared band 42.5-122.5 um,
Bell (2003) [2]_ and Delvecchio et al. (2021) on the total infrared 8-1000 um.
The kernels here take ``L_ir`` as an argument and do not choose; the radio
component integrates the dust-emission SED over the window set by the ``ir_window``
config field (``"total"``, ``"tir"``, ``"fir"``; unset, the window of the selected
model's own paper, ``"tir"`` for the four q-based models) before calling them.

.. [1] G. Helou, B. T. Soifer and M. Rowan-Robinson, "Thermal infrared and
   nonthermal radio: Remarkable correlation in disks of galaxies," ApJ, 298, L7
   (1985). https://doi.org/10.1086/184556
.. [2] E. F. Bell, "Estimating Star Formation Rates from Infrared and Radio
   Luminosities: The Origin of the Radio-Infrared Correlation," ApJ, 586, 794
   (2003). https://doi.org/10.1086/367829

**Synchrotron suppression**: Low-mass galaxies have reduced non-thermal fraction
(Bell 2003), encoded via the suppression function that scales luminosity by
n(L) = 0.9 × (L/L*)^0.3 below threshold L* = 3e28 erg/s/Hz.

**Wavelength range**: the star-formation synchrotron power law runs down to
λ = 100 μm (ν = 3 THz), the short edge of pcigale's radio module
(``np.logspace(5, 11, 1000)`` nm), and is zero shortward. There it is a
negligible fraction of the dust emission and sits outside the L_IR windows,
which are integrated from the dust-emission SED, not this block. The thermal
free-free (Murphy+2011) and the split mode's thermal law share the same 100 μm
edge: both are optically thin power laws with no break at 1 mm, and the overlap
with the nebular continuum is gated by ``include_freefree`` and
``freefree_wave_min`` (component config), not by this edge. The AGN jet terms have
no floor (#1071): the aging cutoff governs them. Radio-only modes skip optical/IR
computation entirely.
"""

import math

import jax.numpy as jnp

from tengri.components.radio._params import PARAMS as _RADIO_PARAMS
from tengri.protocols.component import declared_default
from tengri.utils.physics_constants import C_AA as _C_AA
from tengri.utils.scale import (
    apply_log10_scale as _apply_log10_scale,
    pow10 as _pow10,
    sub_sed_unit as _sub_sed_unit,
)

# Short-wavelength edge of the star-formation radio block, synchrotron and thermal
# free-free alike (100 um = 1e6 Angstrom = 3 THz): the first node of pcigale's radio
# module, ``np.logspace(5, 11, 1000)`` nm (sed_modules/radio.py). Neither power law has
# a physical break at 1 mm, and the former 1 mm edge dropped 1.3 % of the CIGALE SED at
# 1 mm and 0.7 % at 850 um. Inclusive, so the edge node itself is kept. The overlap with
# the nebular continuum is gated elsewhere (``include_freefree``, ``freefree_wave_min``).
_RADIO_WAVE_MIN_AA: float = 1.0e6

# Murphy+2011 Eq. 11 free-free calibration constant [erg/s/Hz per (M☉/yr) at 1 GHz, Te=1e4 K]
# Derivation: SFR/(M☉/yr) = 4.6e-28 × (Te/1e4)^{-0.45} × (ν/GHz)^{0.1} × L_ν[erg/s/Hz]
# → L_ν[erg/s/Hz] = SFR × (Te/1e4)^{0.45} × (ν/GHz)^{-0.1} / 4.6e-28
# At 1.4 GHz, Te=1e4: 2.174e27 × (1.4)^{-0.1} ≈ 2.10e27 erg/s/Hz per M☉/yr
_C_FF: float = 1.0 / 4.6e-28  # ≈ 2.174e27

# log10 of the FIRRC divisor: used by the float32-safe branches (#1206) that
# form the (representable) radio luminosity directly from ``log10(L_IR)`` so
# the ~1e43 erg/s linear ``L_IR`` never materializes (it overflows float32
# max, 3.4e38, poisoning ``inf / finite → inf``).
_LOG10_FIRRC_CONST: float = math.log10(3.75e12)  # bell/delvecchio/mccheyne norm

# Declared default from _params.py: the Bell-2003 family and the radio_total*
# dispatchers share this single registry value (Condon 1992, 0.8).
_ALPHA_SF_DEFAULT: float = declared_default(_RADIO_PARAMS, "radio_alpha_sf")

# Declared default from _params.py: AGN radio loudness (radio-quiet default)
_LOUDNESS_DEFAULT: float = declared_default(_RADIO_PARAMS, "radio_loudness")

# Delvecchio+2021 and McCheyne+2022 each cite their OWN spectral index from
# their own paper rather than the registry default above -- a single shared
# constant would silently overwrite one calibration's cited value with the
# other's. Declared once each, not as bare literals in the signatures below.
# Delvecchio+2021 Sect. 3.3 and Appendix B.1: rest 1.4 GHz conversion with
# alpha = -0.75 +/- 0.1 (sign: S ∝ nu^alpha, here S ∝ nu^-0.75)
_ALPHA_SF_DELVECCHIO2021: float = 0.75
_ALPHA_SF_MCCHEYNE2022: float = 0.60  # McCheyne+2022 Table 3: alpha_150^325 = -0.60, S ∝ nu^-0.60
# Pivot of the McCheyne+2022 joint (redshift and mass) fit, Sect. 5.2 (log M* [Msun]).
_LOG_MSTAR_PIVOT_MCCHEYNE2022: float = 10.45

# Reference (calibration) frequencies: each SF relation is anchored at the
# frequency its survey was calibrated at, so these are per-relation
# constants, not a single shared value, and the AGN jet has its own separate
# reference frequency.
_NU_REF_BELL2003_HZ: float = 1.4e9  # Bell (2003) calibration frequency
# CIGALE's anchor: its radio module normalizes the star-formation synchrotron at
# lambda = 21 cm exactly (``2.1e8`` nm), i.e. c / 0.21 m = 1.42758 GHz. Bell (2003)
# and Yun et al. (2001) define q at 1.4 GHz; Helou et al. (1985) at 1.49 GHz.
NU_REF_21CM_HZ: float = 299_792_458.0 / 0.21
_NU_REF_DELVECCHIO2021_HZ: float = 1.4e9  # Delvecchio+2021 Eq. 1 (1.4 GHz total radio)
_NU_REF_MCCHEYNE2022_HZ: float = 1.5e8  # McCheyne+2022 (150 MHz)
_NU_REF_AGN_HZ: float = 5.0e9  # AGN radio reference frequency [Hz] (5 GHz)

# AGNFITTER-RX (Martinez-Ramirez+2024, A&A 688 A46, Sec 3, p.3) parity mode:
# the Bell (2003) total L(1.4 GHz) split into a 90% non-thermal / 10%
# thermal pair. Declared once, cited, and reused by
# :func:`radio_sfr_bell2003_split` -- NOT the same numbers as this module's
# default ``_ALPHA_SF_DEFAULT`` (0.8, Condon 1992) or ``radio_freefree``'s
# Murphy+2011 normalization (thermal share 13.4 % of the Bell total at q = 2.64).
_F_THERMAL_AGNFITTER: float = 0.10  # thermal fraction of the Bell(2003) total
_ALPHA_NONTHERMAL_AGNFITTER: float = 0.75  # Baan & Klockner (2006)
_ALPHA_THERMAL_AGNFITTER: float = 0.10  # Dale & Helou (2002); Condon (1992)

# L_IR [erg/s] -> SFR [Msun/yr] calibration. Originally introduced for
# upstream AGNfitter-rX's generic derived-SFR reporting utility
# (MODEL_AGNfitter.py:1434-1449, ``sfr_IR``, used for REPORTING an
# already-fit galaxy's SFR via :func:`sfr_from_lir`), and -- as of a
# fix-round citation audit (2026-09) -- ALSO used internally by
# :func:`radio_freefree` to build the free-free term of the radio SED
# itself. The constant 3.88e-44 is Murphy et al. (2011, ApJ 737, 67) Eq. 4
# -- their own Starburst99-derived total-infrared (8-1000 um) SFR
# calibration for a Kroupa (2001) IMF -- NOT Kennicutt (1998), whose
# published TIR-SFR constant is 4.5e-44 (Salpeter 1955 IMF, 0.1-100 Msun);
# an earlier version of this module attributed 3.88e-44 to Kennicutt (1998)
# in error.
#
# Before the 2026-09 audit, :func:`radio_freefree` used a SEPARATE, uncited
# constant (``_SFR_IR_KENNICUTT = 1.73e10 * L_SUN``, labeled "Kennicutt+1998")
# whose provenance could not be confirmed against any of the three published
# L_IR-SFR calibrations checked: Kennicutt (1998) implies an L_IR threshold
# of 5.805e9 Lsun per Msun/yr (1/4.5e-44/L_SUN); Murphy et al. (2011) implies
# 6.733e9 Lsun (1/3.88e-44/L_SUN); Bell (2003, ApJ 586, 794, Eq. 4,
# SFR = 1.72e-10 x L_IR[Lsun]) implies 5.814e9 Lsun. The removed constant's
# 1.73e10 Lsun threshold is 2.6-3x higher than all three -- consistent with
# it being Bell (2003)'s own coefficient (1.72e-10) miscopied with the
# exponent sign inverted (1.72e-10 -> 1.72e+10) rather than correctly
# inverted (1 / 1.72e-10 = 5.81e9). :func:`radio_freefree` now uses this
# module's single cited Murphy+2011 constant instead, which raises its
# free-free normalization by a factor of
# (3.88e-44 * L_SUN) / (1 / 1.73e10) ~ 2.5695x (see that function's
# docstring for the updated worked example and
# ``tests/components/agn/test_radio.py::TestFreeFree`` for the pinned
# regression value).
_SFR_FROM_LIR_MURPHY2011: float = 3.88e-44  # Msun/yr per erg/s (Murphy+2011 Eq. 4)
# log10 form (float32-safe, see _LOG10_FIRRC_CONST's comment above): used
# internally by radio_freefree.
_LOG10_SFR_FROM_LIR_MURPHY2011: float = math.log10(_SFR_FROM_LIR_MURPHY2011)


def radio_sfr_bell2003(
    wavelength: jnp.ndarray,
    L_ir: float,
    q_ir: float = 2.64,
    alpha_sf: float = _ALPHA_SF_DEFAULT,
    nu_ref: float = _NU_REF_BELL2003_HZ,
    *,
    log_L_ir: float | None = None,
    thermal_ref: float = 0.0,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""Star-forming synchrotron via fixed scalar FIRRC (Bell 2003).

    ``q_ir`` is Bell's **total** 1.4 GHz calibration (Bell 2003 [1]_ Eq. 1: the
    ratio of the 8-1000 um luminosity to the total, synchrotron plus thermal,
    1.4 GHz luminosity; Sect. 4 puts about 10 % of that total in thermal emission).
    The calibrated total at ``nu_ref`` is

    .. math::

        L^{\rm tot}_{\nu_{\rm ref}} = \frac{L_{\rm IR}}{3.75 \times 10^{12}
        \times 10^{q_{\rm IR}}}

    and the synchrotron term is what is left of it once the thermal term that
    the caller adds separately is taken out,

    .. math::

        L_\nu(\text{radio}) = \left(L^{\rm tot}_{\nu_{\rm ref}} -
        L^{\rm th}_{\nu_{\rm ref}}\right) \left(\frac{\nu}{\nu_{\rm ref}}
        \right)^{-\alpha}

    so that synchrotron plus thermal equals the calibration at ``nu_ref``
    whether or not a thermal term is added. With ``thermal_ref = 0`` (a
    stand-alone call, or a thermal term supplied elsewhere such as the nebular
    continuum) the synchrotron term carries the whole calibrated total.

    Available as the ``sfr_mode="bell2003"`` option in ``radio_total``.
    Equivalent to the former ``radio_star_forming`` function.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_ir : float
        Total absorbed dust power ``L_absorbed * eta`` [erg/s]: the quantity the
        dust components publish as ``L_ir``. Bell's TIR is the 8-1000 um band, which
        holds 0.944 (DL14) and 0.958 (Casey 2012) of that power for the default
        delayed-tau galaxy (integral of the dust-emission SED over the model grid,
        575 and 819 nodes in the band); this call does not resolve the difference.
        The radio component passes the band luminosity here instead, ``ir_window="tir"``
        being the default of the q-based models (Bell 2003 [1]_; Helou et al. 1985,
        ApJ 298, L7 use 42.5-122.5 um).
    q_ir : float
        FIR-radio correlation parameter for the total 1.4 GHz luminosity.
        Default 2.64 (Bell 2003, z=0).
    alpha_sf : float
        Synchrotron spectral index (S_ν ∝ ν^{-α}). Default 0.8.
    nu_ref : float
        Reference frequency [Hz]. Default 1.4 GHz.
    thermal_ref : float
        Thermal (free-free) luminosity density already carried by a separate
        term at ``nu_ref`` [erg/s/Hz]. Default 0.0. Must stay below the
        calibrated total: for ``q_ir`` above :func:`radio_q_total_limit` (3.5145 at
        T_e = 1e4 K) the Murphy thermal term exceeds it and the difference changes
        sign; ``SEDModel.build`` refuses a ``radio_q_ir`` support that reaches it.
    sed_unit_log10 : float, keyword-only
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

    References
    ----------
    .. [1] E. F. Bell, "Estimating Star Formation Rates from Infrared and
       Radio Luminosities: The Origin of the Radio-Infrared Correlation,"
       ApJ, 586, 794 (2003). https://doi.org/10.1086/367829
       bibcode: 2003ApJ...586..794B
    """
    nu = _C_AA / wavelength
    if log_L_ir is None:
        L_tot_ref = L_ir / (3.75e12 * 10.0**q_ir)  # erg/s/Hz at nu_ref
        if sed_unit_log10 != 0.0:
            L_tot_ref = _apply_log10_scale(L_tot_ref, -sed_unit_log10)
    else:
        # float32-safe (#1206): the ~1e28 erg/s/Hz radio luminosity is fully
        # representable: only the linear ``L_IR`` (~1e43) overflows. Form the
        # quotient straight from ``log10(L_IR)`` so ``L_IR`` never materializes.
        L_tot_ref = _pow10(_sub_sed_unit(log_L_ir - _LOG10_FIRRC_CONST - q_ir, sed_unit_log10))
    L_ref = L_tot_ref - thermal_ref  # q calibrates the total (Bell 2003 Eq. 1)
    L_nu = L_ref * (nu / nu_ref) ** (-alpha_sf)
    return jnp.where(wavelength >= _RADIO_WAVE_MIN_AA, L_nu, 0.0)


# Backward-compatible alias
radio_star_forming = radio_sfr_bell2003


def radio_sfr_bell2003_split(
    wavelength: jnp.ndarray,
    L_ir: float,
    q_ir: float = 2.64,
    f_thermal: float = _F_THERMAL_AGNFITTER,
    alpha_nonthermal: float = _ALPHA_NONTHERMAL_AGNFITTER,
    alpha_thermal: float = _ALPHA_THERMAL_AGNFITTER,
    nu_ref: float = _NU_REF_BELL2003_HZ,
    *,
    log_L_ir: float | None = None,
    include_thermal: bool = True,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""AGNFITTER-RX parity mode: Bell (2003) total split 90%/10%.

    Reproduces AGNFITTER-RX's host-galaxy radio construction (Martinez-
    Ramirez+2024, Sec 3, p.3): the Bell (2003) IR-radio correlation gives
    the TOTAL (synchrotron + thermal) L(1.4 GHz), which is then split into
    a 90% non-thermal / 10% thermal pair with the paper's own slopes.
    The pipeline's ``sfr_mode="bell2003_split"`` calls this function.

    .. math::

        L_{1.4\,{\rm GHz}}^{\rm tot} = \frac{L_{\rm IR}}
        {3.75 \times 10^{12} \times 10^{q_{\rm IR}}}

        L_\nu = L_{1.4\,{\rm GHz}}^{\rm tot} \left[
        (1 - f_{\rm th}) \left(\frac{\nu}{\nu_{\rm ref}}\right)^{-\alpha_{\rm nt}}
        + f_{\rm th} \left(\frac{\nu}{\nu_{\rm ref}}\right)^{-\alpha_{\rm th}}
        \right]

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_ir : float
        Total absorbed dust power ``L_absorbed * eta`` [erg/s].
    q_ir : float
        FIR-radio correlation parameter for the COMBINED total. Default 2.64
        (Bell 2003, z=0).
    f_thermal : float
        Thermal fraction of the total L(1.4 GHz). Default 0.10 (AGNFITTER-RX).
    alpha_nonthermal : float
        Non-thermal (synchrotron) spectral index (S_nu ~ nu^-alpha). Default
        0.75 (Baan & Klockner 2006, as adopted by AGNFITTER-RX).
    alpha_thermal : float
        Thermal (free-free) spectral index. Default 0.10 (Dale & Helou 2002;
        Condon 1992, as adopted by AGNFITTER-RX).
    nu_ref : float
        Reference frequency [Hz]. Default 1.4 GHz.
    include_thermal : bool
        Keep the ``f_thermal`` thermal power law (default). ``False`` returns the
        ``(1 - f_thermal)`` synchrotron term alone, for a model whose nebular
        continuum already supplies the free-free: one owner per physical process,
        so the thermal emission is not counted twice (#2764).
    sed_unit_log10 : float, keyword-only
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

    References
    ----------
    .. [1] E. F. Bell, "Estimating Star Formation Rates from Infrared and
       Radio Luminosities: The Origin of the Radio-Infrared Correlation,"
       ApJ, 586, 794 (2003). https://doi.org/10.1086/367829
       bibcode: 2003ApJ...586..794B
    .. [2] W. A. Baan and H. R. Klockner, "Radio properties of FIR-megamaser
       nuclei," A&A, 449, 559 (2006). https://doi.org/10.1051/0004-6361:20042331
       bibcode: 2006A&A...449..559B
    .. [3] D. A. Dale and G. Helou, "The Infrared Spectral Energy
       Distribution of Normal Star-forming Galaxies: Calibration at
       Far-Infrared and Submillimeter Wavelengths," ApJ, 576, 159 (2002).
       https://doi.org/10.1086/341632 bibcode: 2002ApJ...576..159D
    .. [4] J. J. Condon, "Radio Emission from Normal Galaxies," ARA&A, 30,
       575 (1992). https://doi.org/10.1146/annurev.aa.30.090192.003043
       bibcode: 1992ARA&A..30..575C
    .. [5] L. N. Martinez-Ramirez, et al., "AGNFITTER-RX: Modeling the
       radio-to-X-ray spectral energy distributions of AGNs," A&A 688, A46
       (2024). doi:10.1051/0004-6361/202449329. arXiv:2405.12111.
    """
    nu = _C_AA / wavelength
    L_tot_ref = _bell2003_total_at_nu_ref(L_ir, q_ir, log_L_ir, sed_unit_log10=sed_unit_log10)
    thermal = f_thermal * (nu / nu_ref) ** (-alpha_thermal) if include_thermal else 0.0
    L_nu = L_tot_ref * ((1.0 - f_thermal) * (nu / nu_ref) ** (-alpha_nonthermal) + thermal)
    return jnp.where(wavelength >= _RADIO_WAVE_MIN_AA, L_nu, 0.0)


def radio_sfr_bell2003_split_thermal(
    wavelength: jnp.ndarray,
    L_ir: float,
    q_ir: float = 2.64,
    f_thermal: float = _F_THERMAL_AGNFITTER,
    alpha_thermal: float = _ALPHA_THERMAL_AGNFITTER,
    nu_ref: float = _NU_REF_BELL2003_HZ,
    *,
    log_L_ir: float | None = None,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""The thermal power law of :func:`radio_sfr_bell2003_split`, on its own.

    The same Bell (2003) total and the same cut as the split, with only its
    ``f_thermal`` power law kept. The radio block windows this term at the SSP grid
    edge when the SSP already holds the thermal continuum (#2962), so it is exposed
    apart from the synchrotron share.

    .. math::

        L_\nu^{\rm th} = f_{\rm th}\, L_{1.4\,{\rm GHz}}^{\rm tot}
        \left(\frac{\nu}{\nu_{\rm ref}}\right)^{-\alpha_{\rm th}}

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_ir : float
        Total absorbed dust power ``L_absorbed * eta`` [erg/s].
    q_ir : float
        FIR-radio correlation parameter for the total. Default 2.64 (Bell 2003, z=0).
    f_thermal : float
        Thermal fraction of the total L(1.4 GHz). Default 0.10 (AGNFITTER-RX).
    alpha_thermal : float
        Thermal spectral index. Default 0.10 (Dale & Helou 2002; Condon 1992).
    nu_ref : float
        Reference frequency [Hz]. Default 1.4 GHz.
    log_L_ir : float, optional
        ``log10(L_ir / [erg/s])``, the float32-safe companion of ``L_ir`` (#1206).
    sed_unit_log10 : float, keyword-only
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    ndarray, shape (n_wave,)
        Thermal spectral luminosity density [erg/s/Hz], or ``L_nu / 10**sed_unit_log10``
        when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function. Adding it to
    :func:`radio_sfr_bell2003_split` with ``include_thermal=False`` reproduces the
    split with its thermal law, to round-off.
    """
    nu = _C_AA / wavelength
    L_tot_ref = _bell2003_total_at_nu_ref(L_ir, q_ir, log_L_ir, sed_unit_log10=sed_unit_log10)
    thermal = f_thermal * (nu / nu_ref) ** (-alpha_thermal)
    return jnp.where(wavelength >= _RADIO_WAVE_MIN_AA, L_tot_ref * thermal, 0.0)


def _bell2003_total_at_nu_ref(
    L_ir: float, q_ir: float, log_L_ir: float | None, sed_unit_log10: float = 0.0
) -> jnp.ndarray:
    """Bell (2003) total L(1.4 GHz) [erg/s/Hz] for the split's FIR-radio relation.

    Returned as ``L_nu / 10**sed_unit_log10`` when the SED unit is on (#1388).
    """
    if log_L_ir is None:
        L_tot = L_ir / (3.75e12 * 10.0**q_ir)  # erg/s/Hz at nu_ref
        if sed_unit_log10 != 0.0:
            L_tot = _apply_log10_scale(L_tot, -sed_unit_log10)
        return L_tot
    # float32-safe (#1206): see radio_sfr_bell2003 for the same pattern.
    return _pow10(_sub_sed_unit(log_L_ir - _LOG10_FIRRC_CONST - q_ir, sed_unit_log10))


def sfr_from_lir(
    L_ir_erg_s: jnp.ndarray,
    calibration: str = "murphy2011",
) -> jnp.ndarray:
    r"""Derived star formation rate from total infrared luminosity.

    Reproduces AGNFITTER-RX's ``sfr_IR`` reporting utility
    (``MODEL_AGNfitter.py:1434-1449``): used to REPORT a fitted galaxy's
    derived SFR, distinct from (and not used by) the FIR-radio correlation
    functions in this module that build the radio SED itself.

    .. math::

        {\rm SFR} = C \, L_{\rm IR}

    Parameters
    ----------
    L_ir_erg_s : array_like
        Total infrared luminosity (8-1000 um) [erg/s].
    calibration : str
        - ``"murphy2011"`` (default, and the only option): :math:`C =
          3.88 \times 10^{-44}` Msun/yr per erg/s -- Murphy et al. (2011)
          Eq. 4, their own Starburst99-derived total-infrared SFR
          calibration for a Kroupa (2001) IMF, and AGNFITTER-RX's own
          ``sfr_IR`` constant (verified against ``MODEL_AGNfitter.py``
          directly, not from memory). An earlier version of this function
          named this constant ``"kennicutt1998"`` in error: Kennicutt
          (1998)'s own published total-infrared SFR constant is
          :math:`4.5 \times 10^{-44}` (Salpeter 1955 IMF), a different
          number. No ``"kennicutt1998"`` option is offered. This is the
          same constant :func:`radio_freefree` now uses internally to build
          its free-free term (a fix-round 2026-09 citation audit replaced
          that function's previous, uncited normalization with this one --
          see ``_SFR_FROM_LIR_MURPHY2011``'s module-level comment for the
          measured effect on ``radio_freefree``'s output).

    Returns
    -------
    ndarray
        SFR [Msun/yr].

    Raises
    ------
    ValueError
        If ``calibration`` is not ``"murphy2011"``.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.

    References
    ----------
    .. [1] E. Murphy et al., "Calibrating Extinction-Free Star Formation
       Rate Diagnostics with 33 GHz Free-Free Emission in NGC 6946," ApJ,
       737, 67 (2011), Eq. 4. https://doi.org/10.1088/0004-637X/737/2/67
       bibcode: 2011ApJ...737...67M
    .. [2] R. C. Kennicutt, Jr., "Star Formation in Galaxies Along the
       Hubble Sequence," ARA&A, 36, 189 (1998).
       https://doi.org/10.1146/annurev.astro.36.1.189
       bibcode: 1998ARA&A..36..189K
    .. [3] L. N. Martinez-Ramirez, et al., "AGNFITTER-RX: Modeling the
       radio-to-X-ray spectral energy distributions of AGNs," A&A 688, A46
       (2024). doi:10.1051/0004-6361/202449329. arXiv:2405.12111.
    """
    L_ir_erg_s = jnp.asarray(L_ir_erg_s)
    if calibration == "murphy2011":
        return _SFR_FROM_LIR_MURPHY2011 * L_ir_erg_s
    raise ValueError(f"Unknown calibration {calibration!r}. Choose 'murphy2011'.")


#: Calibrated domain of each total-q relation, and its pivot and sign. Outside the domain the
#: relation is held at the nearest edge (see :func:`firrc_total_q`); it is not extrapolated.
#: ``mass`` is (low, high) in log10(M*/Msun), ``None`` for an open side; ``z`` is (low, high).
FIRRC_TOTAL_Q_DOMAIN: dict[str, dict] = {
    # Delvecchio+2021 Sect. 2: 0.1 < z < 4.5 and 10^8 < M* < 10^12 (the fit sample).
    "delvecchio2021": {
        "pivot": 10.0,
        "sign": -1.0,  # q = q0 (1+z)^zs - (log M* - 10) m
        "mass": (8.0, 12.0),
        "z": (0.1, 4.5),
        "nu_ref": _NU_REF_DELVECCHIO2021_HZ,
    },
    # McCheyne+2022 Sect. 5.2 joint fit: M* > 10^10.45 and z < 0.4 (no upper mass bound).
    "mccheyne2022": {
        "pivot": _LOG_MSTAR_PIVOT_MCCHEYNE2022,
        "sign": 1.0,  # q = q0 (1+z)^zs + m (log M* - 10.45)
        "mass": (10.45, None),
        "z": (0.0, 0.4),
        "nu_ref": _NU_REF_MCCHEYNE2022_HZ,
    },
}


def firrc_total_q(
    mode: str,
    q0,
    mass_slope,
    z_slope,
    log_mstar,
    redshift,
):
    r"""Total-calibrated q of a mass- and redshift-dependent FIRRC mode, on its domain.

    .. math::

        q = q_0 (1+z)^{z_{\rm slope}} + s\, m_{\rm slope}\, (\log M_\star - p)

    with pivot :math:`p` and sign :math:`s` from :data:`FIRRC_TOTAL_Q_DOMAIN`. The arguments
    are held at the sample edge outside the calibrated domain, ``jnp.clip``, so the relation
    is never extrapolated: ``q`` is constant in ``log M*`` below the mass edge and in ``z``
    beyond the redshift edges, and the gradient with respect to them is zero there. The same
    function evaluates the forward model and the build-time refusal, so they cannot drift.

    Parameters
    ----------
    mode : str
        ``"delvecchio2021"`` or ``"mccheyne2022"``.
    q0, mass_slope, z_slope : float or array
        The FIRRC parameters.
    log_mstar : float or array
        log10(M* / Msun).
    redshift : float or array
        Redshift.

    Returns
    -------
    float or array
        q, dimensionless.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.

    **Approximation flag:** q is held at the sample edge outside the calibrated domain
    (Delvecchio+2021 Sect. 2: 8 < log M* < 12, 0.1 < z < 4.5; McCheyne+2022 Sect. 5.2:
    log M* > 10.45, z < 0.4). The relation is not extrapolated there.
    """
    dom = FIRRC_TOTAL_Q_DOMAIN[mode]
    lo, hi = dom["mass"]
    m = jnp.maximum(log_mstar, lo) if hi is None else jnp.clip(log_mstar, lo, hi)
    z_lo, z_hi = dom["z"]
    z = jnp.clip(redshift, z_lo, z_hi)
    return q0 * (1.0 + z) ** z_slope + dom["sign"] * mass_slope * (m - dom["pivot"])


def radio_sfr_delvecchio2021(
    wavelength: jnp.ndarray,
    L_ir: float,
    log_mstar: float,
    redshift: float,
    q0: float = 2.646,
    mass_slope: float = 0.148,
    z_slope: float = -0.023,
    alpha_sf: float = _ALPHA_SF_DELVECCHIO2021,
    nu_ref: float = _NU_REF_DELVECCHIO2021_HZ,
    *,
    log_L_ir: float | None = None,
    thermal_ref: float = 0.0,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""Star-forming synchrotron from the Delvecchio+2021 total-radio FIRRC at 1.4 GHz.

    Implements the multi-parametric fit of the IR-radio ratio as a function of stellar
    mass and redshift, Delvecchio et al. (2021) Eq. 5 [1]_, fitted to the AGN-corrected
    total 1.4 GHz luminosity of >400 000 star-forming COSMOS galaxies at 0.1 < z < 4.5:

    .. math::

        q(M_\star, z) = q_0 \, (1+z)^{z_{\rm slope}}
        - (\log M_\star/M_\odot - 10) \times m_{\rm slope}

    with the calibration of Eq. 1 of the same paper,
    :math:`q = \log[L_{\rm IR}/(3.75\times10^{12}\,{\rm Hz})] - \log L_{1.4\,{\rm GHz}}`.
    The calibrated total at the reference frequency is therefore

    .. math::

        L^{\rm tot}_{\nu_{\rm ref}} = \frac{L_{\rm IR}}{3.75\times10^{12}\,{\rm Hz}
        \times 10^{q(M_\star, z)}}

    and the synchrotron term is the calibrated total minus the thermal term that the
    caller supplies at the same frequency (``thermal_ref``), so that synchrotron plus
    thermal equals the calibration at ``nu_ref``. The spectral shape is
    :math:`L_\nu \propto \nu^{-\alpha}`.

    The defaults are the paper's best-fit values, :math:`q_0 = 2.646 \pm 0.024`,
    :math:`z_{\rm slope} = -0.023 \pm 0.008`, :math:`m_{\rm slope} = 0.148 \pm 0.013`
    (Delvecchio+2021 Eq. 5, verified against the arXiv body text). The fit is the
    total-radio relation: no Bell (2003) n(L) factor is applied, because q(M_\star, z)
    already carries the mass and luminosity dependence that n(L) would correct for.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_ir : float
        Total absorbed dust power ``L_absorbed * eta`` [erg/s]. The paper's L_IR is the
        rest 8-1000 um luminosity; the two agree to the 0.94-0.96 band fraction noted in
        :func:`radio_sfr_bell2003`.
    log_mstar : float
        log10(M★ / M⊙). Fit sample: the M⋆-selected bins of the paper (8 to 12).
    redshift : float
        Galaxy redshift [dimensionless]. Fit sample: 0.1 < z < 4.5.
    q0 : float
        FIRRC normalization at log(M★)=10, z=0 [dimensionless]. Default 2.646.
    mass_slope : float
        Coefficient of -(log M★ - 10) [dex^-1]. Default 0.148 (massive galaxies have a
        lower q, hence more radio per unit IR).
    z_slope : float
        Power-law exponent on (1+z) [dimensionless]. Default -0.023.
    alpha_sf : float
        Synchrotron spectral index, S ∝ nu^-alpha [dimensionless]. Default 0.75, the
        paper's alpha = -0.75 +/- 0.1 for the 1.4 GHz conversion (Delvecchio+2021 Sect. 3.3).
    nu_ref : float
        Reference frequency [Hz]. Default 1.4 GHz (calibration frequency).
    log_L_ir : float or None, keyword only
        ``log10(L_ir)`` for the float32-safe path (#1206).
    thermal_ref : float, keyword only
        Thermal (free-free) luminosity density at ``nu_ref`` [erg/s/Hz] carried by a
        separate term, subtracted from the calibrated total. Default 0.0 (stand-alone:
        the synchrotron term carries the whole calibrated total).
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

    Approximation of the Delvecchio et al. (2021) Eq. 5 fit: the redshift dependence is
    the power law the paper reports, valid over 0.1 < z < 4.5 and 8 < log M* < 12 (the
    paper's M*-selected sample).
    Outside that range the fit is an extrapolation. The fit is the AGN-corrected median
    total-radio relation; its scatter (about 0.2 dex) is not modeled.

    The "total at nu_ref" construction and the thermal subtraction follow the
    #2590 convention used by the Bell (2003) modes (see
    :func:`radio_sfr_bell2003`); this function consumes the same ``thermal_ref`` argument.

    With the nebular backend supplying a free-free continuum, the radio block still removes
    the Murphy share ``f_th`` of the calibrated total, so the summed SED at ``nu_ref`` is
    the calibration times ``1 - f_th`` plus the nebular free-free, which differs from
    ``f_th`` by the backend's own share. The residual is the modeling choice documented
    for the Bell modes; it is not a fit.

    References
    ----------
    .. [1] I. Delvecchio et al., "The infrared-radio correlation of star-forming galaxies
       is strongly M*-dependent but nearly redshift-invariant since z ~ 4", A&A, 647, A123
       (2021). arXiv:2010.05510. https://doi.org/10.1051/0004-6361/202039647
    """
    nu = _C_AA / wavelength

    # Mass- and redshift-dependent q (Delvecchio+2021 Eq. 5, total 1.4 GHz)
    q_ir = firrc_total_q("delvecchio2021", q0, mass_slope, z_slope, log_mstar, redshift)

    # Calibrated total at nu_ref (Eq. 1). float32-safe (#1206): form from
    # log10(L_IR) when supplied so the ~1e43 linear L_IR never materializes.
    if log_L_ir is None:
        L_tot = L_ir / (3.75e12 * 10.0**q_ir)  # erg/s/Hz
        if sed_unit_log10 != 0.0:
            L_tot = _apply_log10_scale(L_tot, -sed_unit_log10)
    else:
        L_tot = _pow10(_sub_sed_unit(log_L_ir - _LOG10_FIRRC_CONST - q_ir, sed_unit_log10))
    L_ref = L_tot - thermal_ref

    L_nu = L_ref * (nu / nu_ref) ** (-alpha_sf)
    return jnp.where(wavelength >= _RADIO_WAVE_MIN_AA, L_nu, 0.0)


def radio_sfr_mccheyne2022(
    wavelength: jnp.ndarray,
    L_ir: float,
    log_mstar: float,
    redshift: float,
    q0: float = 1.98,
    mass_slope: float = -0.22,
    z_slope: float = 0.02,
    alpha_sf: float = _ALPHA_SF_MCCHEYNE2022,
    nu_ref: float = _NU_REF_MCCHEYNE2022_HZ,
    *,
    log_L_ir: float | None = None,
    thermal_ref: float = 0.0,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""Star-forming synchrotron from the McCheyne+2022 total-radio FIRRC at 150 MHz.

    Implements the joint redshift and stellar-mass fit of McCheyne et al. (2022) [1]_,
    Sect. 5.2, for the far-infrared radio correlation at 150 MHz, with the TIR (8-1000 um)
    luminosity as the IR input:

    .. math::

        q_{\rm TIR}(z, M_\star) = q_0 \, (1+z)^{z_{\rm slope}}
        + m_{\rm slope} \, (\log M_\star/M_\odot - 10.45)

    with :math:`q_0 = 1.98`, :math:`z_{\rm slope} = 0.02`, :math:`m_{\rm slope} = -0.22`.
    The definition is Eq. 4 of the paper, :math:`q_{\rm TIR} = \log[L_{\rm TIR}/
    (3.75\times10^{12}\,{\rm Hz})] - \log L_{150\,{\rm MHz}}`, so the calibrated total at
    150 MHz is

    .. math::

        L^{\rm tot}_{\nu_{\rm ref}} = \frac{L_{\rm IR}}{3.75\times10^{12}\,{\rm Hz}
        \times 10^{q_{\rm TIR}(z, M_\star)}}

    The synchrotron term is that total minus the thermal term supplied at ``nu_ref``
    (``thermal_ref``), with spectral shape :math:`L_\nu \propto \nu^{-\alpha}` and
    :math:`\alpha = 0.60`, the paper's :math:`\alpha_{150}^{325} = -0.60` (its Table 3,
    which the 150 MHz luminosities assume).

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_ir : float
        Total infrared luminosity, 8-1000 um [erg/s]. The dust component's ``L_absorbed * eta``
        is used as the input (see :func:`radio_sfr_bell2003` for the band fraction).
    log_mstar : float
        log10(M★ / M⊙). Joint-fit validity: M★ > 10^10.45.
    redshift : float
        Galaxy redshift [dimensionless]. Joint-fit validity: z < 0.4.
    q0 : float
        q_TIR at log M★ = 10.45 and z = 0 [dimensionless]. Default 1.98 (+/- 0.02).
    mass_slope : float
        Coefficient of (log M★ - 10.45) in q [dex^-1]. Default -0.22 (+/- 0.03).
    z_slope : float
        Power-law exponent on (1+z) [dimensionless]. Default 0.02 (+/- 0.04).
    alpha_sf : float
        Synchrotron spectral index in S ∝ nu^-alpha [dimensionless]. Default 0.60
        (McCheyne+2022 Table 3).
    nu_ref : float
        Reference frequency [Hz]. Default 150 MHz.
    log_L_ir : float or None, keyword only
        ``log10(L_ir)`` for the float32-safe path (#1206).
    thermal_ref : float, keyword only
        Thermal (free-free) luminosity density at ``nu_ref`` [erg/s/Hz] carried by a
        separate term, subtracted from the calibrated total. Default 0.0.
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
    **JIT-compatible**: yes, pure JAX function, in the array arguments;
    ``sed_unit_log10`` must be a static Python float (it selects a branch).

    Approximation: the joint fit is a linear-in-log M★ and power-law-in-(1+z) model, valid
    over M★ > 10^10.45 and z < 0.4 (the sample of the fit). Outside it the function is an
    extrapolation. The fit is the total TIR-to-150 MHz relation, so the thermal subtraction
    and the spectral index above apply as for the Delvecchio mode.

    The coefficients are the paper's joint-fit values, read from the paper's text (Sect. 5.2,
    Eq. 4). The one-variable forms in the abstract (q_TIR(M★) = 2.00 - 0.22 (log M★ - 10.05)
    for z < 0.4; q_TIR(z) = 1.94 (1+z)^-0.04 for z < 1) are separate fits and are not mixed
    here.

    The same residual as for :func:`radio_sfr_delvecchio2021` applies when a nebular
    free-free continuum is present.

    References
    ----------
    .. [1] I. McCheyne et al., "The LOFAR Two-metre Sky Survey Deep fields. The mass
       dependence of the far-infrared radio correlation at 150MHz using deblended Herschel
       fluxes", A&A, 662, A100 (2022). https://doi.org/10.1051/0004-6361/202141307
    """
    nu = _C_AA / wavelength

    # Mass- and redshift-dependent q at 150 MHz (McCheyne+2022, total)
    q_ir = firrc_total_q("mccheyne2022", q0, mass_slope, z_slope, log_mstar, redshift)

    # Calibrated total at nu_ref. float32-safe (#1206): form from log10(L_IR)
    # when supplied so the ~1e43 linear L_IR never materializes.
    if log_L_ir is None:
        L_tot = L_ir / (3.75e12 * 10.0**q_ir)  # erg/s/Hz
        if sed_unit_log10 != 0.0:
            L_tot = _apply_log10_scale(L_tot, -sed_unit_log10)
    else:
        L_tot = _pow10(_sub_sed_unit(log_L_ir - _LOG10_FIRRC_CONST - q_ir, sed_unit_log10))
    L_ref = L_tot - thermal_ref

    L_nu = L_ref * (nu / nu_ref) ** (-alpha_sf)
    return jnp.where(wavelength >= _RADIO_WAVE_MIN_AA, L_nu, 0.0)


def radio_freefree(
    wavelength: jnp.ndarray,
    L_ir: float,
    T_e: float = 1e4,
    alpha_ff: float = -0.1,
    *,
    log_L_ir: float | None = None,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    """Thermal free-free (bremsstrahlung) emission from HII regions.

    Traces instantaneous SFR via the Murphy+2011 IR-SFR calibration (Eq. 4)
    and the Murphy+2011 radio-SFR relation (Eq. 11).  At 1.4 GHz a typical
    star-forming galaxy contributes ~5-15% of its total radio flux from
    free-free, depending on the FIRRC calibration used for the synchrotron
    component.

    .. math::

        L_\\nu^{\\rm ff} = C_{\\rm ff} \\, (T_e / 10^4\\,{\\rm K})^{0.45}
        \\left(\\frac{\\nu}{\\rm GHz}\\right)^{\\alpha_{\\rm ff}}
        \\frac{L_{\\rm IR}}{L_{\\rm IR,\\odot}}

    where :math:`C_{\\rm ff} = 1 / (4.6 \\times 10^{-28})
    \\approx 2.174 \\times 10^{27}` erg/s/Hz per M☉/yr at 1 GHz (this is
    ``_C_FF`` in the source, unaffected by this fix) and
    :math:`L_{\\rm IR,\\odot} = 6.733 \\times 10^{9}` Lsun (Murphy et al.
    2011, Eq. 4: :math:`1 / (3.88 \\times 10^{-44}\\,{\\rm erg^{-1}\\,s}) /
    L_\\odot`). A fix-round (2026-09) citation audit replaced this
    function's previous normalization (an uncited
    :math:`1.73 \\times 10^{10}` Lsun, labeled "Kennicutt+1998", that could
    not be independently confirmed against Kennicutt 1998, Murphy et al.
    2011, or Bell 2003) with this one; see ``_SFR_FROM_LIR_MURPHY2011``'s
    module-level comment for the full before/after arithmetic. The change
    raises this function's output by a factor of ~2.5695x at fixed
    ``L_ir``.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_ir : float
        Total absorbed dust power ``L_absorbed * eta`` [erg/s].
    T_e : float
        Electron temperature [K]. Default 1e4.
        Prior suggestion: LogUniform(5e3, 2e4).
    alpha_ff : float
        Free-free spectral index (L_ν ∝ ν^{α_ff}). Default −0.1 (nearly flat).
        Prior suggestion: Uniform(−0.15, 0.0).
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

    Calibration check: at 1.4 GHz, Te=1e4 K, L_IR=1e10 Lsun
    (SFR = 3.88e-44 x 1e10 x 3.828e33 erg/s ≈ 1.485 M☉/yr, Murphy+2011 Eq. 4):
    L_ff ≈ 2.102e27 erg/s/Hz per M☉/yr × 1.485 ≈ 3.122e27 erg/s/Hz
    (≈ 8.156e-7 Lsun/Hz; Murphy+2011 Table 1 order-of-magnitude consistent).

    References
    ----------

    - Murphy et al. 2011, ApJ, 737, 67 (Eq. 4, Eq. 11)
    - Condon 1992, ARA&A, 30, 575

    """
    nu = _C_AA / wavelength  # Hz
    nu_ghz = nu / 1.0e9  # GHz
    # float32-safe (#1206): form the SFR straight from log10(L_IR) when supplied
    # so the ~1e43 linear L_IR (inf in float32) never materializes.
    if log_L_ir is None:
        sfr = L_ir * _SFR_FROM_LIR_MURPHY2011  # M☉/yr
    else:
        sfr = _pow10(log_L_ir + _LOG10_SFR_FROM_LIR_MURPHY2011)  # M☉/yr
    # Murphy+2011 Eq. 11 inverted; (T_e/1e4)^0.45 factor from ionized gas physics
    L_nu = _C_FF * (T_e / 1.0e4) ** 0.45 * nu_ghz**alpha_ff * sfr
    if sed_unit_log10 != 0.0:
        L_nu = _apply_log10_scale(L_nu, -sed_unit_log10)
    return jnp.where(wavelength >= _RADIO_WAVE_MIN_AA, L_nu, 0.0)


def radio_q_total_limit(
    T_e: float = 1e4,
    alpha_ff: float = -0.1,
    nu_ref: float = _NU_REF_BELL2003_HZ,
) -> float:
    r"""Largest ``q_ir`` for which the total-calibrated synchrotron term stays non-negative.

    With ``q_ir`` calibrating the total luminosity at ``nu_ref`` (Bell 2003 [1]_ Eq. 1 at
    1.4 GHz; Delvecchio+2021 and McCheyne+2022 at their own reference frequencies), the
    synchrotron term is the total minus the Murphy+2011 [2]_ free-free luminosity at
    ``nu_ref``, and both scale with ``L_ir``. It vanishes at

    .. math::

        q_\ast = -\log_{10}\left[3.75\times10^{12}\,
        \frac{3.88\times10^{-44}}{4.6\times10^{-28}}
        \left(\frac{T_e}{10^4\,{\rm K}}\right)^{0.45}
        \left(\frac{\nu_{\rm ref}}{1\,{\rm GHz}}\right)^{\alpha_{\rm ff}}\right]

    (3.5145 at 1.4 GHz for ``T_e`` = 1e4 K, ``alpha_ff`` = -0.1) and is negative for
    larger q.

    Parameters
    ----------
    T_e : float
        Electron temperature [K].
    alpha_ff : float
        Free-free spectral index (L_nu ∝ nu^alpha_ff).
    nu_ref : float
        Calibration frequency [Hz]. Default 1.4 GHz (Bell 2003).

    Returns
    -------
    float
        ``q_*`` [dimensionless].

    Notes
    -----
    **JIT-compatible**: no, plain Python floats (build-time validation).

    References
    ----------
    .. [1] E. F. Bell, ApJ, 586, 794 (2003). https://doi.org/10.1086/367829
    .. [2] E. J. Murphy et al., ApJ, 737, 67 (2011), Eqs. 4 and 11.
       https://doi.org/10.1088/0004-637X/737/2/67
    """
    ff_per_lir = _SFR_FROM_LIR_MURPHY2011 * _C_FF * (T_e / 1.0e4) ** 0.45
    ff_per_lir *= (nu_ref / 1.0e9) ** alpha_ff
    return -math.log10(3.75e12 * ff_per_lir)


def _thermal_at_nu_ref(
    nu_ref: float,
    L_ir: float,
    T_e: float,
    alpha_ff: float,
    log_L_ir: float | None,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    """Murphy+2011 free-free luminosity density at ``nu_ref`` [erg/s/Hz].

    Returned as ``L_nu / 10**sed_unit_log10`` when the SED unit is on (#1388), so it
    can be subtracted from a same-unit calibrated total.
    """
    return radio_freefree(
        jnp.asarray(_C_AA / nu_ref),
        L_ir,
        T_e,
        alpha_ff,
        log_L_ir=log_L_ir,
        sed_unit_log10=sed_unit_log10,
    )


def _dispatch_sfr(
    wavelength: jnp.ndarray,
    L_ir: float,
    sfr_mode: str,
    q_ir: float,
    alpha_sf: float,
    log_mstar: float,
    redshift: float,
    q0: float | None,
    mass_slope: float | None,
    z_slope: float | None,
    log_L_ir: float | None = None,
    q_is_total: bool = False,
    sf_nu_ref: float = _NU_REF_BELL2003_HZ,
    split_thermal: bool = True,
    T_e: float = 1e4,
    alpha_ff: float = -0.1,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    """Dispatch SFR synchrotron component by mode (private helper).

    Eliminates duplicated ``if/elif sfr_mode`` blocks in ``radio_total`` and
    ``radio_total_dpl``.  Only the FIRRC normalization (Layer 1) differs between
    modes; the spectral shape machinery (Layer 3) is shared inside each wrapper.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_ir : float
        IR luminosity [erg/s].
    sfr_mode : str
        One of ``"none"``, ``"bell2003"``, ``"bell2003_split"``,
        ``"delvecchio2021"``, ``"mccheyne2022"``. Default ``"bell2003"``.
    q_ir : float
        Fixed q_IR (bell2003/bell2003_split modes only) [dimensionless].
    alpha_sf : float
        Synchrotron spectral index [dimensionless].
    log_mstar : float
        log10(M★/M⊙) [dex].
    redshift : float
        Galaxy redshift [dimensionless].
    q0 : float or None
        FIRRC normalization override; None uses mode default.
    mass_slope : float or None
        Mass slope override; None uses mode default.
    z_slope : float or None
        Redshift slope override; None uses mode default.
    log_L_ir : float or None
        ``log10(L_ir)`` for the float32-safe path.
    split_thermal : bool
        ``bell2003_split`` only: keep the split's own 10 % thermal law (default). ``False``
        drops it when the nebular continuum already carries the free-free (#2764).
    sf_nu_ref : float
        Frequency [Hz] at which ``q_ir`` anchors the ``bell2003`` synchrotron.
        Default 1.4 GHz (Bell 2003). CIGALE anchors at 21 cm, ``NU_REF_21CM_HZ``.
    q_is_total : bool
        Whether ``q_ir`` of the Bell mode calibrates the TOTAL 1.4 GHz luminosity
        (Bell 2003 Eq. 1). Then the synchrotron term is ``(1 - f_th)`` of the
        calibrated total, with ``f_th`` the Murphy+2011 free-free share at 1.4 GHz,
        whichever component supplies the thermal term (the radio block's own, or
        the nebular continuum). With ``False`` the synchrotron term carries the
        whole ``q_ir`` total (a non-thermal calibration, as in CIGALE).
    T_e, alpha_ff : float
        Free-free electron temperature [K] and spectral index of that term.
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    array, shape (n_wave,)
        L_nu [erg/s/Hz], or ``L_nu / 10**sed_unit_log10`` when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.

    ``"bell2003_split"`` is the AGNFITTER-RX construction: a fixed 90/10 split of the
    same total with its own slopes, so it takes no thermal subtraction.
    ``"delvecchio2021"`` and ``"mccheyne2022"`` are total-radio calibrations at their own
    reference frequency (1.4 GHz and 150 MHz). With ``q_is_total`` the Murphy+2011
    free-free term at that frequency is subtracted from the calibrated total, exactly as
    for the Bell modes, and no n(L) factor is applied.
    """
    if sfr_mode == "none":
        return jnp.zeros_like(wavelength)
    elif sfr_mode == "bell2003_split":
        # alpha_sf is unused here: the split mode's two spectral indices
        # (alpha_nonthermal=0.75, alpha_thermal=0.10) are AGNFITTER-RX's own
        # fixed convention, not this module's tunable alpha_sf knob.
        return radio_sfr_bell2003_split(
            wavelength,
            L_ir,
            q_ir,
            log_L_ir=log_L_ir,
            include_thermal=split_thermal,
            sed_unit_log10=sed_unit_log10,
        )
    elif sfr_mode == "bell2003":
        thermal_ref = (
            _thermal_at_nu_ref(
                sf_nu_ref, L_ir, T_e, alpha_ff, log_L_ir, sed_unit_log10=sed_unit_log10
            )
            if q_is_total
            else 0.0
        )
        return radio_sfr_bell2003(
            wavelength,
            L_ir,
            q_ir,
            alpha_sf,
            sf_nu_ref,
            log_L_ir=log_L_ir,
            thermal_ref=thermal_ref,
            sed_unit_log10=sed_unit_log10,
        )
    elif sfr_mode in ("delvecchio2021", "mccheyne2022"):
        kw = {}
        if q0 is not None:
            kw["q0"] = q0
        if mass_slope is not None:
            kw["mass_slope"] = mass_slope
        if z_slope is not None:
            kw["z_slope"] = z_slope
        fn, nu_ref_mode = (
            (radio_sfr_delvecchio2021, _NU_REF_DELVECCHIO2021_HZ)
            if sfr_mode == "delvecchio2021"
            else (radio_sfr_mccheyne2022, _NU_REF_MCCHEYNE2022_HZ)
        )
        thermal_ref = (
            _thermal_at_nu_ref(
                nu_ref_mode, L_ir, T_e, alpha_ff, log_L_ir, sed_unit_log10=sed_unit_log10
            )
            if q_is_total
            else 0.0
        )
        return fn(
            wavelength,
            L_ir,
            log_mstar,
            redshift,
            log_L_ir=log_L_ir,
            thermal_ref=thermal_ref,
            sed_unit_log10=sed_unit_log10,
            **kw,
        )
    else:
        raise ValueError(
            f"Unknown sfr_mode {sfr_mode!r}. Choose 'none', 'bell2003', "
            "'bell2003_split', 'delvecchio2021', or 'mccheyne2022'."
        )


# Hopkins, Richards & Hernquist (2007, ApJ 654, 731; arXiv astro-ph/0605678) Eq. (bolcorr):
# L_bol / L_B = c1 (L_bol / 1e10 L_sun)^k1 + c2 (L_bol / 1e10 L_sun)^k2, with
# (c1, k1, c2, k2) = (6.25, -0.37, 9.00, -0.012) for the B band. Their L_sun = 3.9e33 erg/s
# (tengri's own L_sun is not used here). The paper states this double power law approximates
# its tabulated corrections; it is applied without a luminosity clamp, so extrapolation
# beyond the paper's luminosity range is not flagged.
_HOPKINS07_BC_B_COEFFS: tuple[float, float, float, float] = (6.25, -0.37, 9.00, -0.012)
_HOPKINS07_LREF_ERG_S: float = 1e10 * 3.9e33
_LOG10_HOPKINS07_LREF: float = math.log10(_HOPKINS07_LREF_ERG_S)
_NU_B_HZ: float = _C_AA / 4400.0  # B-band frequency [Hz], c / 4400 A
_LN10: float = math.log(10.0)


def _b_band_fallback_l_nu(
    L_agn_bol: jnp.ndarray | float,
    log_L_agn_bol: jnp.ndarray | float | None,
    *,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    """Return L_nu(4400 A) [erg/s/Hz] from L_bol via the Hopkins+2007 B-band correction.

    Parameters
    ----------
    L_agn_bol : array_like or float [erg/s]
        AGN bolometric luminosity. Used only when ``log_L_agn_bol`` is None.
    log_L_agn_bol : array_like, float or None [dex re erg/s]
        log10 of the bolometric luminosity; the float32-safe path (#1206).
    sed_unit_log10 : float, keyword-only
        log10 of the internal SED unit (#1388). The formed luminosity is returned as
        ``L_nu / 10**sed_unit_log10`` (hat units); ``0.0`` is bit-identical.

    Returns
    -------
    ndarray [erg/s/Hz]
        ``L_bol / (BC_B(L_bol) * nu_B)``, zero where ``L_bol`` is zero, or
        ``L_nu / 10**sed_unit_log10`` when the SED unit is on.

    Notes
    -----
    **JIT-compatible**: yes. The log path forms ``BC_B`` as a log-sum-exp of the two power
    terms, so no linear luminosity is materialized. Both paths replace ``L = 0`` by a safe
    value before the power law (``BC_B`` diverges there because ``k1 < 0``), so the
    gradient stays finite.
    """
    c1, k1, c2, k2 = _HOPKINS07_BC_B_COEFFS
    if log_L_agn_bol is None:
        L_bol = jnp.asarray(L_agn_bol)
        positive = L_bol > 0.0
        x = jnp.where(positive, L_bol, _HOPKINS07_LREF_ERG_S) / _HOPKINS07_LREF_ERG_S
        bc_b = c1 * x**k1 + c2 * x**k2
        L_nu = jnp.where(positive, L_bol / (bc_b * _NU_B_HZ), 0.0)
        if sed_unit_log10 != 0.0:
            L_nu = _apply_log10_scale(L_nu, -sed_unit_log10)
        return L_nu
    log_L = jnp.asarray(log_L_agn_bol)
    nonzero = log_L != -jnp.inf
    log_L = jnp.where(nonzero, log_L, _LOG10_HOPKINS07_LREF)
    lx = log_L - _LOG10_HOPKINS07_LREF
    # log10(BC_B) = log10(c1 x^k1 + c2 x^k2), evaluated as a log-sum-exp.
    log_bc_b = (
        jnp.logaddexp((math.log10(c1) + k1 * lx) * _LN10, (math.log10(c2) + k2 * lx) * _LN10)
        / _LN10
    )
    return jnp.where(
        nonzero,
        _pow10(_sub_sed_unit(log_L - log_bc_b - math.log10(_NU_B_HZ), sed_unit_log10)),
        0.0,
    )


def radio_agn(
    wavelength: jnp.ndarray,
    L_agn_bol: float,
    radio_loudness: float = _LOUDNESS_DEFAULT,
    alpha_agn: float = 0.7,
    nu_ref: float = _NU_REF_AGN_HZ,
    l_bband: float = 0.0,
    log_nu_cut: float = 13.0,
    *,
    log_L_agn_bol: float | None = None,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    r"""Radio emission from AGN jets/lobes (single power law with aging cutoff).

    .. math::

        L_\nu(\mathrm{radio}) = R\, L_{5\,\mathrm{GHz}}\,
            \left(\frac{\nu}{5\,\mathrm{GHz}}\right)^{-\alpha}
            \exp\!\left(-\frac{\nu}{\nu_{\mathrm{cut}}}\right)

    The radio-loudness parameter R = log10(L_5GHz / L_B) where L_B is
    the B-band luminosity. R > 1 = radio-loud, R < 1 = radio-quiet.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_agn_bol : float
        AGN bolometric luminosity [erg/s].
    radio_loudness : float
        log10(L_5GHz / L_B). Default 0 (radio-quiet). Range: -2 to 5.
    alpha_agn : float
        AGN radio spectral index. Default 0.7.
    nu_ref : float
        Reference frequency [Hz]. Default 5 GHz.
    l_bband : float
        AGN intrinsic disc B-band (4400 A) monochromatic luminosity [erg/s/Hz].
        When > 0, used directly instead of deriving from L_agn_bol bolometric
        correction. Default 0.0 (uses L_bol correction).
    log_nu_cut : float
        log10 of the synchrotron-aging cutoff frequency [Hz]. Default 13.0
        (10 THz), matching AGNfitter-rX's SPL jet ``exp(-nu/1e13)``.
    sed_unit_log10 : float, keyword-only
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units); ``0.0`` (float64, or when the unit is off) is bit-identical.
        ``l_bband``, a physical input from another component, is converted with
        it so both branches of the loudness anchor carry the same unit.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz], or ``L_nu / 10**sed_unit_log10``
        when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.

    The high-frequency rolloff is governed by the physical synchrotron-aging
    cutoff (``log_nu_cut``, default 10 THz), NOT by an arbitrary wavelength
    floor: an AGN jet extends well into the sub-mm/IR (AGNfitter-rX carries it
    to 10^15 Hz; 10^18.5 Hz for blazars). The star-formation radio
    (:func:`radio_sfr_bell2003`) has a 100 um edge. Matches the AGNfitter-rX
    ``AGN_RAD`` nRADdata==1 SPL convention.
    """
    nu = _C_AA / wavelength

    # Monochromatic luminosity density at B-band (4400 A) in erg/s/Hz. When l_bband is
    # provided (disc-derived), use it directly; else derive it from L_bol via the B-band
    # bolometric correction (see _b_band_fallback_l_nu).
    L_B_fallback = _b_band_fallback_l_nu(L_agn_bol, log_L_agn_bol, sed_unit_log10=sed_unit_log10)
    if sed_unit_log10 != 0.0:
        # #1388: l_bband is a physical input; convert it with the formed fallback so
        # both loudness-anchor branches carry the same unit. Static branch: the
        # float64 graph is unchanged at unit 0.0.
        l_bband = _apply_log10_scale(jnp.asarray(l_bband), -sed_unit_log10)
    L_B = jnp.where(l_bband > 0.0, l_bband, L_B_fallback)  # erg/s/Hz

    # L_5GHz from radio-loudness definition
    L_5GHz = L_B * 10.0**radio_loudness  # erg/s/Hz

    # Power-law from nu_ref with a synchrotron-aging exponential cutoff. The
    # cutoff (not a hard wavelength floor) is what physically truncates the
    # jet at high frequency, so the jet extends smoothly into the sub-mm
    # instead of dropping to zero at 300 GHz (1 mm).
    # Form the exponent as nu * 10^-log_nu_cut, never nu / 10^log_nu_cut: in
    # float32 10^log_nu_cut overflows at log_nu_cut >~ 38.5, and the reverse
    # pass through the quotient is then 0 * inf = nan (#1206).
    return L_5GHz * (nu / nu_ref) ** (-alpha_agn) * jnp.exp(-nu * 10.0 ** (-log_nu_cut))


def radio_agn_dpl(
    wavelength: jnp.ndarray,
    L_agn_bol: float,
    radio_loudness: float = _LOUDNESS_DEFAULT,
    alpha1: float = -0.75,
    alpha2: float = -0.1,
    log_nu_t: float = 10.0,
    log_nu_cut: float = 13.0,
    nu_ref: float = _NU_REF_AGN_HZ,
    l_bband: float = 0.0,
    *,
    log_L_agn_bol: float | None = None,
    sed_unit_log10: float = 0.0,
) -> jnp.ndarray:
    """Double power-law AGN radio emission (AGNfitter-rx).

    Implements the broken power-law model from Martinez-Ramirez+2024 (Eq. (2))
    with an optically-thick low-frequency regime, an optically-thin steep
    high-frequency regime, and a synchrotron aging exponential cutoff.

    .. math::

        L_\\nu = L_{5\\mathrm{GHz}} \\left(\\frac{\\nu}{\\nu_t}\\right)^{\\alpha_1}
        \\left[1 - \\exp\\left(-\\left(\\frac{\\nu_t}{\\nu}\\right)^{\\alpha_1 - \\alpha_2}
        \\right)\\right] \\exp\\left(-\\frac{\\nu}{\\nu_{\\mathrm{cut}}}\\right)

    Parameters
    ----------
    wavelength : array (n_wave,)
        Wavelength in Angstrom.
    L_agn_bol : float
        AGN bolometric luminosity in erg/s.
    radio_loudness : float
        log10(L_5GHz / L_B). Default 0 (radio-quiet). Range: [-2, 5].
    alpha1 : float
        Optically thin (steep) spectral slope. Default -0.75. Range: [-1, 1]
        (Martinez-Ramirez+2024, Table 1: alpha1, synchrotron aged).
    alpha2 : float
        Optically thick (flat/inverted) spectral slope. Default -0.1.
        Range: [-1, 0] (Martinez-Ramirez+2024, Table 1: alpha2,
        self-absorbed).
    log_nu_t : float
        log10(transition frequency / Hz). Default 10.0. Range: [7, 13].
    log_nu_cut : float
        log10(synchrotron aging cutoff frequency / Hz). Default 13.0.
    nu_ref : float
        Reference frequency for L_5GHz normalization. Default 5 GHz.
    l_bband : float
        AGN intrinsic disc B-band (4400 A) monochromatic luminosity [erg/s/Hz].
        When > 0, used directly instead of deriving from L_agn_bol bolometric
        correction. Default 0.0 (uses L_bol correction).
    sed_unit_log10 : float, keyword-only
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed luminosity is returned as ``L_nu / 10**sed_unit_log10`` (hat
        units); ``0.0`` is bit-identical. ``l_bband`` is converted with it, as in
        :func:`radio_agn`.

    Returns
    -------
    array (n_wave,)
        L_nu in erg/s/Hz, or ``L_nu / 10**sed_unit_log10`` when the unit is on.

    Notes
    -----
    At frequencies well below nu_t the spectrum flattens to ~nu^alpha2
    (self-absorbed synchrotron). Above nu_t the spectrum steepens to ~nu^alpha1
    (optically thin synchrotron). The exponential cutoff at nu_cut models
    synchrotron aging losses.
    """
    nu = _C_AA / wavelength  # Hz

    # B-band luminosity density (same as radio_agn): disc-derived when l_bband > 0,
    # else the Hopkins+2007 B-band bolometric-correction fallback.
    L_B_fallback = _b_band_fallback_l_nu(L_agn_bol, log_L_agn_bol, sed_unit_log10=sed_unit_log10)
    if sed_unit_log10 != 0.0:
        # #1388: see radio_agn.
        l_bband = _apply_log10_scale(jnp.asarray(l_bband), -sed_unit_log10)
    L_B = jnp.where(l_bband > 0.0, l_bband, L_B_fallback)  # erg/s/Hz

    # L_5GHz from radio-loudness definition
    L_5GHz = L_B * 10.0**radio_loudness  # erg/s/Hz

    nu_t = 10.0**log_nu_t
    inv_nu_cut = 10.0 ** (-log_nu_cut)  # float32-safe: see radio_agn

    # Double power-law (Martinez-Ramirez+2024 Eq. (2))
    def _dpl_shape(freq):
        """Compute double power-law spectral shape with turnover and cutoff."""
        ratio = freq / nu_t
        thick_thin = jnp.power(ratio, alpha1)
        turnover = 1.0 - jnp.exp(-jnp.power(nu_t / freq, alpha1 - alpha2))
        cutoff = jnp.exp(-freq * inv_nu_cut)
        return thick_thin * turnover * cutoff

    shape = _dpl_shape(nu)
    shape_ref = _dpl_shape(nu_ref)
    # Guard against shape_ref ~ 0 (should not happen for physical params)
    shape_ref_safe = jnp.where(shape_ref > 0.0, shape_ref, 1.0)
    L_nu = L_5GHz * shape / shape_ref_safe

    # No 1 mm hard floor for the AGN jet: the synchrotron-aging exponential
    # cutoff (nu_cut in _dpl_shape) is the physical high-frequency truncation,
    # so the jet extends smoothly into the sub-mm/IR instead of dropping to
    # zero at 300 GHz. AGNfitter-rX carries this jet to 10^15 Hz.
    return L_nu


def radio_total_terms(
    wavelength: jnp.ndarray,
    L_ir: float = 0.0,
    L_agn_bol: float = 0.0,
    q_ir: float = 2.64,
    alpha_sf: float = _ALPHA_SF_DEFAULT,
    radio_loudness: float = _LOUDNESS_DEFAULT,
    alpha_agn: float = 0.7,
    sfr_mode: str = "bell2003",
    log_mstar: float = 10.0,
    redshift: float = 0.0,
    q0: float | None = None,
    mass_slope: float | None = None,
    z_slope: float | None = None,
    include_freefree: bool = True,
    T_e: float = 1e4,
    alpha_ff: float = -0.1,
    l_bband: float = 0.0,
    log_L_ir: float | None = None,
    log_L_agn_bol: float | None = None,
    log_nu_cut: float = 13.0,
    q_is_total: bool | None = None,
    sf_nu_ref: float = _NU_REF_BELL2003_HZ,
    split_thermal: bool = True,
    sed_unit_log10: float = 0.0,
    **_kwargs,
) -> dict[str, jnp.ndarray]:
    """Decompose radio emission into additive terms for precomputation.

    Returns the three additive components of total radio emission separately:
    star-forming synchrotron, thermal free-free, and AGN power-law. Each term
    is rank-1 in wavelength (a scalar amplitude times a fixed spectral shape
    given shape parameters), enabling build-time precomputation of their
    individual filter integrals. At runtime, the cost collapses to three
    scalar multiplications per passband.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_ir : float
        Total absorbed dust power ``L_absorbed * eta`` [erg/s] for star-forming and
        free-free components.
    L_agn_bol : float
        AGN bolometric luminosity [erg/s] for AGN component.
    q_ir : float
        FIR-radio correlation parameter (bell2003 mode only) [dimensionless].
        Default 2.64.
    alpha_sf : float
        Synchrotron spectral index [dimensionless]. Default 0.8.
    radio_loudness : float
        AGN radio-loudness log10(L_5GHz / L_B) [dimensionless]. Default 0.0.
    alpha_agn : float
        AGN radio spectral index [dimensionless]. Default 0.7.
    sfr_mode : str
        Star formation radio physics model. One of:

        - ``"bell2003"`` (default): fixed q_IR, no mass/z dependence.
        - ``"delvecchio2021"``: mass+z dependent FIRRC at 1.4 GHz.
        - ``"mccheyne2022"``: mass+z dependent FIRRC at 150 MHz.

    log_mstar : float
        log10(M★ / M⊙). Used by delvecchio2021 and mccheyne2022 modes.
        Default 10.0.
    redshift : float
        Galaxy redshift. Used by delvecchio2021 and mccheyne2022 modes.
        Default 0.0.
    q0 : float or None
        FIRRC normalization override; None uses the mode's literature default.
    mass_slope : float or None
        Mass slope override; None uses the mode's literature default.
    z_slope : float or None
        Redshift slope override; None uses the mode's literature default.
    include_freefree : bool
        Include thermal free-free (bremsstrahlung) component. Default True.
    split_thermal : bool
        ``bell2003_split`` only: keep the split's own 10 % thermal law (default). ``False``
        drops it when the nebular continuum already carries the free-free (#2764).
    sf_nu_ref : float
        Frequency [Hz] at which ``q_ir`` anchors the ``bell2003`` synchrotron.
        Default 1.4 GHz (Bell 2003). CIGALE anchors at 21 cm, ``NU_REF_21CM_HZ``.
    q_is_total : bool or None
        Whether ``q_ir`` (Bell mode) calibrates the total 1.4 GHz luminosity, so the
        synchrotron term gives up the Murphy+2011 thermal share. ``None`` (default)
        follows ``include_freefree``.
    T_e : float
        Electron temperature [K] for free-free component. Default 1e4.
    alpha_ff : float
        Free-free spectral index (L_ν ∝ ν^{α}) [dimensionless].
        Default -0.1.
    l_bband : float
        AGN intrinsic disc B-band (4400 A) monochromatic luminosity
        [erg/s/Hz]. When > 0, used directly in radio_agn instead of deriving
        from L_agn_bol bolometric correction. Default 0.0 (uses L_bol
        correction).
    log_nu_cut : float
        log10 of the synchrotron-aging cutoff frequency [Hz]. Default 13.0
        (10 THz), matching AGNfitter-rX's SPL jet ``exp(-nu/1e13)``.
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed components are returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    dict[str, ndarray]
        Dictionary with three keys:

        - ``"sf"`` : array, shape (n_wave,); star-forming synchrotron [erg/s/Hz]
        - ``"ff"`` : array, shape (n_wave,); thermal free-free [erg/s/Hz]
        - ``"agn"`` : array, shape (n_wave,); AGN radio [erg/s/Hz]

        Each value in erg/s/Hz, or ``L_nu / 10**sed_unit_log10`` when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function. **Grad/vmap compatible**: yes.

    Each term is rank-1 in wavelength: a scalar amplitude times a fixed
    spectral shape (parameterized by fixed shape parameters like α or T_e).
    This factorization enables build-time computation of ∫ term(λ) × R_filter(λ) dλ
    for each filter R and term, collapsing runtime cost to one scalar per
    filter per component. Combined with WavePrecomp, this eliminates the
    dominant wavelength-loop bottleneck.

    When ``include_freefree=False``, the ``"ff"`` key contains an all-zero array
    (shape-matched to wavelength) to maintain array structure for summing.
    """
    sf = _dispatch_sfr(
        wavelength,
        L_ir,
        sfr_mode,
        q_ir,
        alpha_sf,
        log_mstar,
        redshift,
        q0,
        mass_slope,
        z_slope,
        log_L_ir=log_L_ir,
        q_is_total=include_freefree if q_is_total is None else q_is_total,
        sf_nu_ref=sf_nu_ref,
        split_thermal=split_thermal,
        T_e=T_e,
        alpha_ff=alpha_ff,
        sed_unit_log10=sed_unit_log10,
    )
    agn = radio_agn(
        wavelength,
        L_agn_bol,
        radio_loudness,
        alpha_agn,
        l_bband=l_bband,
        log_nu_cut=log_nu_cut,
        log_L_agn_bol=log_L_agn_bol,
        sed_unit_log10=sed_unit_log10,
    )
    ff = (
        radio_freefree(
            wavelength, L_ir, T_e, alpha_ff, log_L_ir=log_L_ir, sed_unit_log10=sed_unit_log10
        )
        if include_freefree
        else jnp.zeros_like(wavelength)
    )
    return {"sf": sf, "ff": ff, "agn": agn}


def radio_total(
    wavelength: jnp.ndarray,
    L_ir: float = 0.0,
    L_agn_bol: float = 0.0,
    q_ir: float = 2.64,
    alpha_sf: float = _ALPHA_SF_DEFAULT,
    radio_loudness: float = _LOUDNESS_DEFAULT,
    alpha_agn: float = 0.7,
    sfr_mode: str = "bell2003",
    log_mstar: float = 10.0,
    redshift: float = 0.0,
    q0: float | None = None,
    mass_slope: float | None = None,
    z_slope: float | None = None,
    include_freefree: bool = True,
    T_e: float = 1e4,
    alpha_ff: float = -0.1,
    l_bband: float = 0.0,
    log_nu_cut: float = 13.0,
    q_is_total: bool | None = None,
    sf_nu_ref: float = _NU_REF_BELL2003_HZ,
    split_thermal: bool = True,
    log_L_ir: float | None = None,
    log_L_agn_bol: float | None = None,
    sed_unit_log10: float = 0.0,
    **_kwargs,
) -> jnp.ndarray:
    """Total radio emission (star-forming synchrotron + optional free-free + AGN power-law).

    Parameters
    ----------
    wavelength : array (n_wave,)
        Wavelength in Angstrom.
    L_ir : float
        Total absorbed dust power ``L_absorbed * eta`` [erg/s] for SF component.
    L_agn_bol : float
        AGN bolometric luminosity (erg/s) for AGN component.
    q_ir : float
        FIR-radio correlation parameter (bell2003 mode only).
    alpha_sf : float
        SF synchrotron spectral index. Default 0.8 in bell2003 mode; the
        Delvecchio/McCheyne modes default to 0.7 internally.
    radio_loudness : float
        AGN radio-loudness log10(L_5GHz/L_B).
    alpha_agn : float
        AGN radio spectral index.
    sfr_mode : str
        Which SFR physics model to use. One of:

        - ``"bell2003"`` (default): fixed q_IR, no mass/z dependence.
        - ``"delvecchio2021"``: mass+z dependent FIRRC at 1.4 GHz.
        - ``"mccheyne2022"``: mass+z dependent FIRRC at 150 MHz.

    log_mstar : float
        log10(M★/M⊙). Used by delvecchio2021 and mccheyne2022 modes.
    redshift : float
        Galaxy redshift. Used by delvecchio2021 and mccheyne2022 modes.
    q0 : float or None
        FIRRC normalization override. None uses the mode's literature default.
    mass_slope : float or None
        Mass slope override. None uses the mode's literature default.
    z_slope : float or None
        Redshift slope override. None uses the mode's literature default.
    include_freefree : bool
        Add thermal free-free component (Murphy+2011). Default False.
    split_thermal : bool
        ``bell2003_split`` only: keep the split's own 10 % thermal law (default). ``False``
        drops it when the nebular continuum already carries the free-free (#2764).
    sf_nu_ref : float
        Frequency [Hz] at which ``q_ir`` anchors the ``bell2003`` synchrotron.
        Default 1.4 GHz (Bell 2003). CIGALE anchors at 21 cm, ``NU_REF_21CM_HZ``.
    q_is_total : bool or None
        Whether ``q_ir`` (Bell mode) calibrates the total 1.4 GHz luminosity, so the
        synchrotron term gives up the Murphy+2011 thermal share. ``None`` (default)
        follows ``include_freefree``.
    T_e : float
        Electron temperature [K] for free-free component. Default 1e4.
    alpha_ff : float
        Free-free spectral index (L_ν ∝ ν^{α}). Default -0.1.
    l_bband : float
        AGN intrinsic disc B-band (4400 A) monochromatic luminosity [erg/s/Hz].
        When > 0, used directly in radio_agn instead of deriving from L_agn_bol
        bolometric correction. Default 0.0 (uses L_bol correction).
    log_nu_cut : float
        log10 of the synchrotron-aging cutoff frequency [Hz]. Default 13.0
        (10 THz), matching AGNfitter-rX's SPL jet ``exp(-nu/1e13)``.
    log_L_ir, log_L_agn_bol : float or None
        ``log10`` of ``L_ir`` and ``L_agn_bol`` [dex re erg/s]. When given, the kernels form the
        representable ~1e28 erg/s/Hz radio luminosity from them by ``pow10`` and the linear
        erg/s values (~1e44, ``inf`` in float32) are not used. ``None`` keeps the linear path.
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
    t = radio_total_terms(
        wavelength,
        L_ir,
        L_agn_bol,
        q_ir,
        alpha_sf,
        radio_loudness,
        alpha_agn,
        sfr_mode,
        log_mstar,
        redshift,
        q0,
        mass_slope,
        z_slope,
        include_freefree,
        T_e,
        alpha_ff,
        l_bband,
        log_nu_cut=log_nu_cut,
        q_is_total=q_is_total,
        sf_nu_ref=sf_nu_ref,
        split_thermal=split_thermal,
        log_L_ir=log_L_ir,
        log_L_agn_bol=log_L_agn_bol,
        sed_unit_log10=sed_unit_log10,
    )
    return t["sf"] + t["ff"] + t["agn"]


def radio_total_dpl_terms(
    wavelength: jnp.ndarray,
    L_ir: float = 0.0,
    L_agn_bol: float = 0.0,
    q_ir: float = 2.64,
    alpha_sf: float = _ALPHA_SF_DEFAULT,
    radio_loudness: float = _LOUDNESS_DEFAULT,
    alpha1: float = -0.75,
    alpha2: float = -0.1,
    log_nu_t: float = 10.0,
    log_nu_cut: float = 13.0,
    sfr_mode: str = "bell2003",
    log_mstar: float = 10.0,
    redshift: float = 0.0,
    q0: float | None = None,
    mass_slope: float | None = None,
    z_slope: float | None = None,
    include_freefree: bool = True,
    T_e: float = 1e4,
    alpha_ff: float = -0.1,
    l_bband: float = 0.0,
    log_L_ir: float | None = None,
    log_L_agn_bol: float | None = None,
    q_is_total: bool | None = None,
    sf_nu_ref: float = _NU_REF_BELL2003_HZ,
    split_thermal: bool = True,
    sed_unit_log10: float = 0.0,
    **_kwargs,
) -> dict[str, jnp.ndarray]:
    """Decompose AGN double power-law radio emission into additive terms.

    Returns the three additive components of total radio emission with an
    AGNfitter-rx double power-law AGN model separately: star-forming
    synchrotron, thermal free-free, and AGN double power-law. Each term is
    rank-1 in wavelength (a scalar amplitude times a fixed spectral shape given
    shape parameters), enabling build-time precomputation of their individual
    filter integrals.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    L_ir : float
        Total absorbed dust power ``L_absorbed * eta`` [erg/s] for star-forming and
        free-free components.
    L_agn_bol : float
        AGN bolometric luminosity [erg/s] for AGN component.
    q_ir : float
        FIR-radio correlation parameter (bell2003 mode only) [dimensionless].
        Default 2.64.
    alpha_sf : float
        Synchrotron spectral index [dimensionless]. Default 0.8.
    radio_loudness : float
        AGN radio-loudness log10(L_5GHz / L_B) [dimensionless]. Default 0.0.
    alpha1 : float
        AGN optically thin (steep) spectral slope [dimensionless].
        Default -0.75.
    alpha2 : float
        AGN optically thick (flat/inverted) spectral slope [dimensionless].
        Default -0.1.
    log_nu_t : float
        log10(AGN spectral break frequency / Hz) [dimensionless].
        Default 10.0.
    log_nu_cut : float
        log10(synchrotron aging cutoff frequency / Hz) [dimensionless].
        Default 13.0.
    sfr_mode : str
        Star formation radio physics model. One of:

        - ``"bell2003"`` (default): fixed q_IR, no mass/z dependence.
        - ``"delvecchio2021"``: mass+z dependent FIRRC at 1.4 GHz.
        - ``"mccheyne2022"``: mass+z dependent FIRRC at 150 MHz.

    log_mstar : float
        log10(M★ / M⊙). Used by delvecchio2021 and mccheyne2022 modes.
        Default 10.0.
    redshift : float
        Galaxy redshift. Used by delvecchio2021 and mccheyne2022 modes.
        Default 0.0.
    q0 : float or None
        FIRRC normalization override; None uses the mode's literature default.
    mass_slope : float or None
        Mass slope override; None uses the mode's literature default.
    z_slope : float or None
        Redshift slope override; None uses the mode's literature default.
    include_freefree : bool
        Include thermal free-free (bremsstrahlung) component. Default True.
    split_thermal : bool
        ``bell2003_split`` only: keep the split's own 10 % thermal law (default). ``False``
        drops it when the nebular continuum already carries the free-free (#2764).
    sf_nu_ref : float
        Frequency [Hz] at which ``q_ir`` anchors the ``bell2003`` synchrotron.
        Default 1.4 GHz (Bell 2003). CIGALE anchors at 21 cm, ``NU_REF_21CM_HZ``.
    q_is_total : bool or None
        Whether ``q_ir`` (Bell mode) calibrates the total 1.4 GHz luminosity, so the
        synchrotron term gives up the Murphy+2011 thermal share. ``None`` (default)
        follows ``include_freefree``.
    T_e : float
        Electron temperature [K] for free-free component. Default 1e4.
    alpha_ff : float
        Free-free spectral index (L_ν ∝ ν^{α}) [dimensionless].
        Default -0.1.
    l_bband : float
        AGN intrinsic disc B-band (4400 A) monochromatic luminosity
        [erg/s/Hz]. When > 0, used directly in radio_agn_dpl instead of
        deriving from L_agn_bol bolometric correction. Default 0.0 (uses
        L_bol correction).
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed components are returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    dict[str, ndarray]
        Dictionary with three keys:

        - ``"sf"`` : array, shape (n_wave,); star-forming synchrotron [erg/s/Hz]
        - ``"ff"`` : array, shape (n_wave,); thermal free-free [erg/s/Hz]
        - ``"agn"`` : array, shape (n_wave,); AGN double power-law [erg/s/Hz]

        Each value in erg/s/Hz, or ``L_nu / 10**sed_unit_log10`` when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function. **Grad/vmap compatible**: yes.

    Each term is rank-1 in wavelength: a scalar amplitude times a fixed
    spectral shape (parameterized by fixed shape parameters). This enables
    build-time computation of ∫ term(λ) × R_filter(λ) dλ for each filter R
    and term, collapsing runtime cost to one scalar per filter per component.

    When ``include_freefree=False``, the ``"ff"`` key contains an all-zero array
    (shape-matched to wavelength) to maintain array structure for summing.
    """
    sf = _dispatch_sfr(
        wavelength,
        L_ir,
        sfr_mode,
        q_ir,
        alpha_sf,
        log_mstar,
        redshift,
        q0,
        mass_slope,
        z_slope,
        log_L_ir=log_L_ir,
        q_is_total=include_freefree if q_is_total is None else q_is_total,
        sf_nu_ref=sf_nu_ref,
        split_thermal=split_thermal,
        T_e=T_e,
        alpha_ff=alpha_ff,
        sed_unit_log10=sed_unit_log10,
    )
    agn = radio_agn_dpl(
        wavelength,
        L_agn_bol,
        radio_loudness,
        alpha1,
        alpha2,
        log_nu_t,
        log_nu_cut,
        l_bband=l_bband,
        log_L_agn_bol=log_L_agn_bol,
        sed_unit_log10=sed_unit_log10,
    )
    ff = (
        radio_freefree(
            wavelength, L_ir, T_e, alpha_ff, log_L_ir=log_L_ir, sed_unit_log10=sed_unit_log10
        )
        if include_freefree
        else jnp.zeros_like(wavelength)
    )
    return {"sf": sf, "ff": ff, "agn": agn}


def radio_total_dpl(
    wavelength: jnp.ndarray,
    L_ir: float = 0.0,
    L_agn_bol: float = 0.0,
    q_ir: float = 2.64,
    alpha_sf: float = _ALPHA_SF_DEFAULT,
    radio_loudness: float = _LOUDNESS_DEFAULT,
    alpha1: float = -0.75,
    alpha2: float = -0.1,
    log_nu_t: float = 10.0,
    log_nu_cut: float = 13.0,
    sfr_mode: str = "bell2003",
    log_mstar: float = 10.0,
    redshift: float = 0.0,
    q0: float | None = None,
    mass_slope: float | None = None,
    z_slope: float | None = None,
    include_freefree: bool = True,
    T_e: float = 1e4,
    alpha_ff: float = -0.1,
    l_bband: float = 0.0,
    q_is_total: bool | None = None,
    sf_nu_ref: float = _NU_REF_BELL2003_HZ,
    split_thermal: bool = True,
    log_L_ir: float | None = None,
    log_L_agn_bol: float | None = None,
    sed_unit_log10: float = 0.0,
    **_kwargs,
) -> jnp.ndarray:
    """Total radio emission: star-forming + optional free-free + AGN double power-law.

    Combines the SFR component (dispatched by ``sfr_mode``) with the optional
    thermal free-free component and the AGNfitter-rx double power-law AGN component.

    Parameters
    ----------
    wavelength : array (n_wave,)
        Wavelength in Angstrom.
    L_ir : float
        Total absorbed dust power ``L_absorbed * eta`` [erg/s] for SF component.
    L_agn_bol : float
        AGN bolometric luminosity (erg/s) for AGN component.
    q_ir : float
        FIR-radio correlation parameter (bell2003 mode only).
    alpha_sf : float
        SF synchrotron spectral index.
    radio_loudness : float
        AGN radio-loudness log10(L_5GHz/L_B).
    alpha1 : float
        Optically thin spectral slope.
    alpha2 : float
        Optically thick spectral slope.
    log_nu_t : float
        log10(transition frequency / Hz).
    log_nu_cut : float
        log10(synchrotron aging cutoff frequency / Hz).
    sfr_mode : str
        SFR physics model. See ``radio_total`` for options.
    log_mstar : float
        log10(M★/M⊙). Used by delvecchio2021 and mccheyne2022 modes.
    redshift : float
        Galaxy redshift. Used by delvecchio2021 and mccheyne2022 modes.
    q0 : float or None
        FIRRC normalization override.
    mass_slope : float or None
        Mass slope override.
    z_slope : float or None
        Redshift slope override.
    include_freefree : bool
        Add thermal free-free component (Murphy+2011). Default False.
    split_thermal : bool
        ``bell2003_split`` only: keep the split's own 10 % thermal law (default). ``False``
        drops it when the nebular continuum already carries the free-free (#2764).
    sf_nu_ref : float
        Frequency [Hz] at which ``q_ir`` anchors the ``bell2003`` synchrotron.
        Default 1.4 GHz (Bell 2003). CIGALE anchors at 21 cm, ``NU_REF_21CM_HZ``.
    q_is_total : bool or None
        Whether ``q_ir`` (Bell mode) calibrates the total 1.4 GHz luminosity, so the
        synchrotron term gives up the Murphy+2011 thermal share. ``None`` (default)
        follows ``include_freefree``.
    T_e : float
        Electron temperature [K] for free-free component. Default 1e4.
    alpha_ff : float
        Free-free spectral index. Default -0.1.
    l_bband : float
        AGN intrinsic disc B-band (4400 A) monochromatic luminosity [erg/s/Hz].
        When > 0, used directly in radio_agn_dpl instead of deriving from
        L_agn_bol bolometric correction. Default 0.0 (uses L_bol correction).
    log_L_ir, log_L_agn_bol : float or None
        ``log10`` of ``L_ir`` and ``L_agn_bol`` [dex re erg/s]; see :func:`radio_total`.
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
    t = radio_total_dpl_terms(
        wavelength,
        L_ir,
        L_agn_bol,
        q_ir,
        alpha_sf,
        radio_loudness,
        alpha1,
        alpha2,
        log_nu_t,
        log_nu_cut,
        sfr_mode,
        log_mstar,
        redshift,
        q0,
        mass_slope,
        z_slope,
        include_freefree,
        T_e,
        alpha_ff,
        l_bband,
        q_is_total=q_is_total,
        sf_nu_ref=sf_nu_ref,
        split_thermal=split_thermal,
        log_L_ir=log_L_ir,
        log_L_agn_bol=log_L_agn_bol,
        sed_unit_log10=sed_unit_log10,
    )
    return t["sf"] + t["ff"] + t["agn"]


def compute_radio_components(
    wavelength: jnp.ndarray,
    L_ir: float = 0.0,
    L_agn_bol: float = 0.0,
    q_ir: float = 2.64,
    alpha_sf: float = _ALPHA_SF_DEFAULT,
    radio_loudness: float = _LOUDNESS_DEFAULT,
    alpha_agn: float = 0.7,
    sfr_mode: str = "bell2003",
    log_mstar: float = 10.0,
    redshift: float = 0.0,
    q0: float | None = None,
    mass_slope: float | None = None,
    z_slope: float | None = None,
    include_freefree: bool = True,
    T_e: float = 1e4,
    alpha_ff: float = -0.1,
    l_bband: float = 0.0,
    log_nu_cut: float = 13.0,
    q_is_total: bool | None = None,
    sf_nu_ref: float = _NU_REF_BELL2003_HZ,
    split_thermal: bool = True,
    sed_unit_log10: float = 0.0,
    **_kwargs,
) -> dict:
    """Decompose total radio emission into physical components.

    Returns a dict with individual component SEDs and their sum. Useful for
    visualizing the relative contribution of synchrotron, free-free, and AGN,
    and for computing thermal fractions (f_ff = freefree / total).

    Parameters
    ----------
    wavelength : array (n_wave,)
        Wavelength in Angstrom.
    L_ir : float
        Total absorbed dust power ``L_absorbed * eta`` [erg/s].
    L_agn_bol : float
        AGN bolometric luminosity (erg/s).
    q_ir : float
        FIR-radio q_IR (bell2003 mode only).
    alpha_sf : float
        Synchrotron spectral index.
    radio_loudness : float
        AGN radio-loudness log10(L_5GHz/L_B).
    alpha_agn : float
        AGN spectral index.
    sfr_mode : str
        SFR physics mode. See ``radio_total`` for options.
    log_mstar : float
        log10(M★/M⊙).
    redshift : float
        Galaxy redshift.
    q0, mass_slope, z_slope : float or None
        FIRRC parameter overrides.
    include_freefree : bool
        Include free-free component. Default True (diagnostic function).
    split_thermal : bool
        ``bell2003_split`` only: keep the split's own 10 % thermal law (default). ``False``
        drops it when the nebular continuum already carries the free-free (#2764).
    sf_nu_ref : float
        Frequency [Hz] at which ``q_ir`` anchors the ``bell2003`` synchrotron.
        Default 1.4 GHz (Bell 2003). CIGALE anchors at 21 cm, ``NU_REF_21CM_HZ``.
    q_is_total : bool or None
        Whether ``q_ir`` (Bell mode) calibrates the total 1.4 GHz luminosity, so the
        synchrotron term gives up the Murphy+2011 thermal share. ``None`` (default)
        follows ``include_freefree``.
    T_e : float
        Electron temperature for free-free. Default 1e4 K.
    alpha_ff : float
        Free-free spectral index. Default -0.1.
    l_bband : float
        AGN intrinsic disc B-band (4400 A) monochromatic luminosity [erg/s/Hz].
        When > 0, used directly in radio_agn instead of deriving from L_agn_bol
        bolometric correction. Default 0.0 (uses L_bol correction).
    log_nu_cut : float
        log10 of the synchrotron-aging cutoff frequency [Hz]. Default 13.0
        (10 THz), matching AGNfitter-rX's SPL jet ``exp(-nu/1e13)``.
    sed_unit_log10 : float, optional
        log10 of the internal SED unit (#1388): ``ForwardState.sed_unit_log10``.
        The formed components are returned as ``L_nu / 10**sed_unit_log10`` (hat
        units). ``0.0`` (float64, or when the unit is off) is bit-identical to the
        un-scaled result.

    Returns
    -------
    dict with keys:
        ``"synchrotron"`` : array (n_wave,); SFR synchrotron L_nu [erg/s/Hz]
        ``"freefree"`` : array (n_wave,): thermal free-free L_nu [erg/s/Hz]
        ``"agn"`` : array (n_wave,); AGN radio L_nu [erg/s/Hz]
        ``"total"`` : array (n_wave,): sum of above [erg/s/Hz]

        Each value in erg/s/Hz, or ``L_nu / 10**sed_unit_log10`` when the unit is on.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.
    """
    synchrotron = _dispatch_sfr(
        wavelength,
        L_ir,
        sfr_mode,
        q_ir,
        alpha_sf,
        log_mstar,
        redshift,
        q0,
        mass_slope,
        z_slope,
        q_is_total=include_freefree if q_is_total is None else q_is_total,
        sf_nu_ref=sf_nu_ref,
        split_thermal=split_thermal,
        T_e=T_e,
        alpha_ff=alpha_ff,
        sed_unit_log10=sed_unit_log10,
    )
    agn = radio_agn(
        wavelength,
        L_agn_bol,
        radio_loudness,
        alpha_agn,
        l_bband=l_bband,
        log_nu_cut=log_nu_cut,
        sed_unit_log10=sed_unit_log10,
    )
    ff = (
        radio_freefree(wavelength, L_ir, T_e, alpha_ff, sed_unit_log10=sed_unit_log10)
        if include_freefree
        else jnp.zeros_like(wavelength)
    )
    total = synchrotron + ff + agn
    return {"synchrotron": synchrotron, "freefree": ff, "agn": agn, "total": total}


def radio_pl(
    wavelength: jnp.ndarray,
    A: float,
    alpha: float,
    nu_ref: float = 1.4e9,
) -> jnp.ndarray:
    r"""PL model: S_nu = A (nu/nu_ref)^alpha.

    Dey+2024 Table 2 shape ``PL``, referenced to ``nu0 = 1.4 GHz``.

    .. math::

        S_\nu = A \left(\frac{\nu}{\nu_0}\right)^\alpha

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    A : float
        Normalization amplitude [erg/s/Hz].
    alpha : float
        Synchrotron spectral index (S_\nu \propto \nu^{-\alpha}).
    nu_ref : float
        Reference frequency [Hz]. Default 1.4e9 (1.4 GHz).

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.
    """
    nu = _C_AA / wavelength
    return A * (nu / nu_ref) ** alpha


def radio_sfg_nc(
    wavelength: jnp.ndarray,
    A: float,
    alpha: float,
    B: float,
    nu_ref: float = 1.4e9,
) -> jnp.ndarray:
    r"""SFG NC model: synchrotron + free-free, no curvature.

    Dey+2024 Table 2 shape ``SFG NC``, referenced to ``nu0 = 1.4 GHz``.

    .. math::

        S_\nu = A \left(\frac{\nu}{\nu_0}\right)^\alpha + B \left(\frac{\nu}{\nu_0}\right)^{-0.1}

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    A : float
        Synchrotron normalization amplitude [erg/s/Hz].
    alpha : float
        Synchrotron spectral index (S_\nu \propto \nu^{-\alpha}).
    B : float
        Free-free normalization amplitude [erg/s/Hz].
    nu_ref : float
        Reference frequency [Hz]. Default 1.4e9 (1.4 GHz).

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.
    """
    nu = _C_AA / wavelength
    return A * (nu / nu_ref) ** alpha + B * (nu / nu_ref) ** (-0.1)


def radio_sfg_c(
    wavelength: jnp.ndarray,
    A: float,
    alpha: float,
    B: float,
    nu_t: float,
    nu_ref: float = 1.4e9,
) -> jnp.ndarray:
    r"""SFG C model: one FFA-screened component.

    Dey+2024 Table 2 shape ``SFG C``, referenced to ``nu0 = 1.4 GHz``.

    .. math::

        S_\nu = (1 - e^{-\tau_\nu}) \left[B + A \left(\frac{\nu}{\nu_t}\right)^{0.1+\alpha}\right] \left(\frac{\nu}{\nu_t}\right)^2,\n        \tau_\nu = \left(\frac{\nu}{\nu_t}\right)^{-2.1}

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    A : float
        Synchrotron normalization amplitude [erg/s/Hz].
    alpha : float
        Synchrotron spectral index (S_\nu \propto \nu^{-\alpha}).
    B : float
        Free-free normalization amplitude [erg/s/Hz].
    nu_t : float
        Turnover frequency where ``tau_nu = 1`` [Hz]. Default 1.5e9 (1.5 GHz). Example: 1.5e9.
    nu_ref : float
        Reference frequency [Hz]. Default 1.4e9 (1.4 GHz). Example: 1.5e9 for 1.5 GHz.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.
    The optical depth convention follows Condon 1992: ``tau_nu = (nu/nu_t)^{-2.1}``.
    At ``nu = nu_t``, ``tau_nu = 1`` and the FFA factor ``(1-e^{-1}) \approx 0.632``.
    """
    nu = _C_AA / wavelength
    tau_nu = (nu / nu_t) ** (-2.1)
    return (1.0 - jnp.exp(-tau_nu)) * (B + A * (nu / nu_t) ** (0.1 + alpha)) * (nu / nu_t) ** 2


def radio_sfg_nc2(
    wavelength: jnp.ndarray,
    A: float,
    alpha1: float,
    B: float,
    C: float,
    alpha2: float,
    D: float,
    nu_ref: float = 1.4e9,
) -> jnp.ndarray:
    r"""SFG NC2 model: two components, no curvature.

    Dey+2024 Table 2 shape ``SFG NC2``, referenced to ``nu0 = 1.4 GHz``.

    .. math::

        S_\nu = A \left(\frac{\nu}{\nu_0}\right)^{\alpha_1} + B \left(\frac{\nu}{\nu_0}\right)^{-0.1} + C \left(\frac{\nu}{\nu_0}\right)^{\alpha_2} + D \left(\frac{\nu}{\nu_0}\right)^{-0.1}

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    A : float
        First synchrotron normalization amplitude [erg/s/Hz].
    alpha1 : float
        First synchrotron spectral index (S_\nu \propto \nu^{-\alpha_1}).
    B : float
        First free-free normalization amplitude [erg/s/Hz].
    C : float
        Second synchrotron normalization amplitude [erg/s/Hz].
    alpha2 : float
        Second synchrotron spectral index (S_\nu \propto \nu^{-\alpha_2}).
    D : float
        Second free-free normalization amplitude [erg/s/Hz].
    nu_ref : float
        Reference frequency [Hz]. Default 1.4e9 (1.4 GHz).

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.
    """
    nu = _C_AA / wavelength
    return (
        A * (nu / nu_ref) ** alpha1
        + B * (nu / nu_ref) ** (-0.1)
        + C * (nu / nu_ref) ** alpha2
        + D * (nu / nu_ref) ** (-0.1)
    )


def radio_c2(
    wavelength: jnp.ndarray,
    A: float,
    alpha1: float,
    B: float,
    C: float,
    alpha2: float,
    D: float,
    nu_t1: float,
    nu_t2: float,
    nu_ref: float = 1.4e9,
) -> jnp.ndarray:
    r"""C2 model: full two-component FFA model.

    Dey+2024 Table 2 shape ``C2``, referenced to ``nu0 = 1.4 GHz``.

    .. math::

        S_\nu = \left[1 - e^{-\tau_{\nu,1}}\right] \left[A \left(\frac{\nu}{\nu_{t,1}}\right)^{0.1+\alpha_1}\right] \left(\frac{\nu}{\nu_{t,1}}\right)^2 + \left[1 - e^{-\tau_{\nu,2}}\right] \left[C \left(\frac{\nu}{\nu_{t,2}}\right)^{0.1+\alpha_2}\right] \left(\frac{\nu}{\nu_{t,2}}\right)^2\n        + \text{free-free terms}

    where ``\tau_{\nu,i} = (\nu/\nu_{t,i})^{-2.1}`` for ``i=1,2``.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    A : float
        First synchrotron normalization amplitude [erg/s/Hz].
    alpha1 : float
        First synchrotron spectral index.
    B : float
        First free-free normalization amplitude [erg/s/Hz].
    C : float
        Second synchrotron normalization amplitude [erg/s/Hz].
    alpha2 : float
        Second synchrotron spectral index.
    D : float
        Second free-free normalization amplitude [erg/s/Hz].
    nu_t1 : float
        First turnover frequency [Hz] where ``tau_nu = 1``. Default 1.5e9 (1.5 GHz). Example: 1.5e9.
    nu_t2 : float
        Second turnover frequency [Hz] where ``tau_nu = 1``. Default 3.0e9 (3.0 GHz). Example: 3.0e9.
    nu_ref : float
        Reference frequency [Hz]. Default 1.4e9 (1.4 GHz). Example: 1.5e9 for 1.5 GHz.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.
    The full C2 model includes two FFA-screened components with independent
    turnover frequencies and spectral indices.
    """
    nu = _C_AA / wavelength
    tau1 = (nu / nu_t1) ** (-2.1)
    tau2 = (nu / nu_t2) ** (-2.1)
    comp1 = (1.0 - jnp.exp(-tau1)) * A * (nu / nu_t1) ** (0.1 + alpha1) * (nu / nu_t1) ** 2
    comp2 = (1.0 - jnp.exp(-tau2)) * C * (nu / nu_t2) ** (0.1 + alpha2) * (nu / nu_t2) ** 2
    ff1 = B * (nu / nu_ref) ** (-0.1)
    ff2 = D * (nu / nu_ref) ** (-0.1)
    return comp1 + comp2 + ff1 + ff2


def radio_c2_1sa(
    wavelength: jnp.ndarray,
    A: float,
    alpha: float,
    B: float,
    nu_t: float,
    nu_ref: float = 1.4e9,
) -> jnp.ndarray:
    r"""C2 1SA model: reduced two-component with shared alpha and one turnover.

    Dey+2024 Table 2 shape ``C2 1SA``, referenced to ``nu0 = 1.4 GHz``.

    .. math::

        S_\nu = (1 - e^{-\tau_\nu}) \left[A \left(\frac{\nu}{\nu_t}\right)^{0.1+\alpha}\right] \left(\frac{\nu}{\nu_t}\right)^2 + B \left(\frac{\nu}{\nu_0}\right)^{-0.1}

    where ``\tau_\nu = (\nu/\nu_t)^{-2.1}``.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    A : float
        Synchrotron normalization amplitude [erg/s/Hz].
    alpha : float
        Synchrotron spectral index (S_\nu \propto \nu^{-\alpha}).
    B : float
        Free-free normalization amplitude [erg/s/Hz].
    nu_t : float
        Turnover frequency where ``tau_nu = 1`` [Hz]. Default 1.5e9 (1.5 GHz). Example: 1.5e9.
    nu_ref : float
        Reference frequency [Hz]. Default 1.4e9 (1.4 GHz). Example: 1.5e9 for 1.5 GHz.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.
    The ``C2 1SA`` variant has one synchrotron component with amplitude ``A``,
    one FFA turnover at frequency ``nu_t``, and a free-free component ``B``.
    """
    nu = _C_AA / wavelength
    tau_nu = (nu / nu_t) ** (-2.1)
    synch = A * (nu / nu_t) ** (0.1 + alpha) * (nu / nu_t) ** 2
    ff = B * (nu / nu_ref) ** (-0.1)
    return (1.0 - jnp.exp(-tau_nu)) * synch + ff


def radio_c2_1san(
    wavelength: jnp.ndarray,
    A: float,
    alpha: float,
    B: float,
    C: float,
    nu_t: float,
    nu_ref: float = 1.4e9,
) -> jnp.ndarray:
    r"""C2 1SAN model: one synchrotron, one FFA, shared alpha, two FFA components.

    Dey+2024 Table 2 shape ``C2 1SAN``, referenced to ``nu0 = 1.4 GHz``.

    .. math::

        S_\nu = (1 - e^{-\tau_\nu}) \left[A \left(\frac{\nu}{\nu_t}\right)^{0.1+\alpha}\right] \left(\frac{\nu}{\nu_t}\right)^2 + B_1 \left(\frac{\nu}{\nu_0}\right)^{-0.1} + B_2 \left(\frac{\nu}{\nu_0}\right)^{-0.1}

    where ``\tau_\nu = (\nu/\nu_t)^{-2.1}``.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    A : float
        Synchrotron normalization amplitude [erg/s/Hz].
    alpha : float
        Synchrotron spectral index (S_\nu \propto \nu^{-\alpha}).
    B : float
        First free-free normalization amplitude [erg/s/Hz].
    C : float
        Second free-free amplitude [erg/s/Hz].
    nu_t : float
        Turnover frequency where ``tau_nu = 1`` [Hz]. Default 1.5e9 (1.5 GHz). Example: 1.5e9.
    nu_ref : float
        Reference frequency [Hz]. Default 1.4e9 (1.4 GHz). Example: 1.5e9 for 1.5 GHz.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.
    The ``C2 1SAN`` variant has one synchrotron component, one FFA turnover,
    and two free-free components sharing the same alpha.
    """
    nu = _C_AA / wavelength
    tau_nu = (nu / nu_t) ** (-2.1)
    synch_ffa = (1.0 - jnp.exp(-tau_nu)) * A * (nu / nu_t) ** (0.1 + alpha) * (nu / nu_t) ** 2
    ff_total = B * (nu / nu_ref) ** (-0.1) + C * (nu / nu_ref) ** (-0.1)
    return synch_ffa + ff_total


def radio_c2_1sanan2(
    wavelength: jnp.ndarray,
    A: float,
    alpha: float,
    B: float,
    C: float,
    D: float,
    nu_t: float,
    nu_ref: float = 1.4e9,
) -> jnp.ndarray:
    r"""C2 1SAN2 model: one synchrotron, one FFA, shared alpha, two FFA components.

    Dey+2024 Table 2 shape ``C2 1SAN2``, referenced to ``nu0 = 1.4 GHz``.

    .. math::

        S_\nu = (1 - e^{-\tau_\nu}) \left[A \left(\frac{\nu}{\nu_t}\right)^{0.1+\alpha}\right] \left(\frac{\nu}{\nu_t}\right)^2 + B_1 \left(\frac{\nu}{\nu_0}\right)^{-0.1} + B_2 \left(\frac{\nu}{\nu_0}\right)^{-0.1}

    where ``\tau_\nu = (\nu/\nu_t)^{-2.1}``.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength [Angstrom].
    A : float
        Synchrotron normalization amplitude [erg/s/Hz].
    alpha : float
        Synchrotron spectral index (S_\nu \propto \nu^{-\alpha}).
    B : float
        First free-free normalization amplitude [erg/s/Hz].
    C : float
        Second free-free amplitude [erg/s/Hz].
    D : float
        Third free-free amplitude [erg/s/Hz].
    nu_t : float
        Turnover frequency where ``tau_nu = 1`` [Hz]. Default 1.5e9 (1.5 GHz). Example: 1.5e9.
    nu_ref : float
        Reference frequency [Hz]. Default 1.4e9 (1.4 GHz). Example: 1.5e9 for 1.5 GHz.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, pure JAX function.
    The ``C2 1SAN2`` variant has one synchrotron component, one FFA turnover,
    and multiple free-free components.
    """
    nu = _C_AA / wavelength
    tau_nu = (nu / nu_t) ** (-2.1)
    synch_ffa = (1.0 - jnp.exp(-tau_nu)) * A * (nu / nu_t) ** (0.1 + alpha) * (nu / nu_t) ** 2
    ff_total = (
        B * (nu / nu_ref) ** (-0.1) + C * (nu / nu_ref) ** (-0.1) + D * (nu / nu_ref) ** (-0.1)
    )
    return synch_ffa + ff_total
