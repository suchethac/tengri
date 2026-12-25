# SPDX-License-Identifier: BSD-3-Clause
"""Dust attenuation model for tengri.

This module provides a generalized two-component dust attenuation framework
(Charlot & Fall 2000) with pluggable attenuation curves and clumpy dust
geometry (f_obscuration, Lower 2022).

Structure
---------
Two physical components with independent attenuation curves:

- **Birth cloud**: affects young stars (age < t_birth), optical depth tau_v1
- **Diffuse ISM**: affects all stars, optical depth tau_v2

The wavelength dependence k(lambda) is pluggable per component::

    tau(lambda, age) = w(age) * tau_v1 * k_bc(lambda) + tau_v2 * k_diff(lambda)
    transmission = f_obs + (1 - f_obs) * exp(-tau)

where w(age) is a smooth sigmoid transition at t_birth.

Available Attenuation Curves
----------------------------

- **power_law**: (lambda/5500)^n, original Charlot & Fall (2000)
- **calzetti**: Calzetti et al. (2000) starburst polynomial, R_V=4.05
- **leitherer02**: Leitherer et al. (2002) UV extension of Calzetti (970-1800 A)
- **kriek_conroy**: Calzetti + UV bump + slope delta, the Prospector default
- **noll09**: Noll et al. (2009) modified Calzetti+L02: (base+bump)*slope
- **salim_sbl18**: Salim+2018 modified Calzetti+L02: base*slope+bump
- **smc**: Pei (1992, ApJ 395 130) SMC Bar, steep UV, no 2175A bump
- **cardelli**: Cardelli et al. (1989) MW curve with free R_V
- **li08**: Li et al. (2008) Eq. (1) four-coefficient curve (continuum + FUV rise + 2175 Å bump)
- **salim**: Salim et al. (2018) modified Calzetti (= DSPS default)
- **tea**: Faucher & Blanton (2024) THEMIS Effective Attenuation, Eq. 3 (power law + skewed UV bump)
- **narayanan_z**: Narayanan et al. (2018) redshift-dependent Kriek-Conroy (MUFASA RT)
- **conroy2010**: Conroy+2010 CCM89 with scalable 2175 Å bump (FSPS dust_type=1)
- **vw07_bc**: Wild+2007 birth cloud power-law (n=-1.3)
- **vw07_diff**: Wild+2007 diffuse ISM power-law (n=-0.7)

Dust Geometries (Witt & Gordon 2000)
-------------------------------------

- **wg00_shell**: Foreground screen, standard exp(-tau*k)
- **wg00_cloudy**: Homogeneous dust-star mix (slab), grayer than screen
- **wg00_dusty**: Clumpy two-phase medium (Natta & Panagia 1984), grayest

References
----------

- Calzetti et al. 2000, ApJ, 533, 682
- Cardelli et al. 1989, ApJ, 345, 245
- Charlot & Fall 2000, ApJ, 539, 718
- Conroy, Schiminovich & Blanton 2010, ApJ, 718, 184
- Gordon et al. 2003, ApJ, 594, 279
- Faucher & Blanton 2024, ApJ, 977, 164 (arXiv:2401.11007)
- Hobson & Padman 1993, MNRAS, 264, 161
- Kriek & Conroy 2013, ApJL, 775, L16
- Leitherer et al. 2002, ApJS, 140, 303
- Li et al. 2008, ApJ, 685, 1046
- Lower et al. 2022, ApJ, 931, 14
- Narayanan et al. 2018, ApJ, 869, 70
- Natta & Panagia 1984, ApJ, 287, 228
- Noll et al. 2009, A&A, 507, 1793
- Salim, Boquien & Lee 2018, ApJ, 859, 11
- Wild et al. 2007, MNRAS, 381, 543
- Witt & Gordon 2000, ApJ, 528, 799
- Zacharegkas et al. 2025, arXiv:2506.19919

"""

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf as _erf

from tengri._deprecated import renamed_kwarg as renamed_kwarg
from tengri.components.dust._params import (
    CONROY2010_BUMP_STRENGTH_DEFAULT,
    DEFAULT_DUST_BUMP_GAMMA,
    DEFAULT_DUST_BUMP_STRENGTH,
    DEFAULT_DUST_BUMP_X0,
    DEFAULT_DUST_C1,
    DEFAULT_DUST_C2,
    DEFAULT_DUST_C3,
    DEFAULT_DUST_C4,
    DEFAULT_DUST_DELTA,
    DEFAULT_DUST_RV,
    DEFAULT_DUST_SLOPE,
    DEFAULT_DUST_TAU_V,
    KRIEK_CONROY_BUMP_STRENGTH_DEFAULT,
)
from tengri.components.dust.laws._registry import (
    DUST_LAWS as DUST_LAWS,
    DustLawRegistryEntry as DustLawRegistryEntry,
    _calzetti_kprime_unnormalized as _calzetti_kprime_unnormalized,
    _calzetti_l02_kprime as _calzetti_l02_kprime,
    _drude_profile as _drude_profile,
    law_kwarg_names as law_kwarg_names,
    register_dust_law as register_dust_law,
    reject_unread_law_kwargs as reject_unread_law_kwargs,
    resolve_dust_law as resolve_dust_law,
    select_law_kwargs as select_law_kwargs,
)
from tengri.config.exceptions import RemovedNameError
from tengri.utils.host_array import device_table, host_array
from tengri.utils.physics_constants import V_BAND_ANGSTROM

#: ``list_laws`` was the headline dust-law lister; :func:`tengri.list_dust_laws`
#: is the one lister for this catalog and its ``fn`` column holds the callables.
_REMOVED_NAMES = frozenset({"list_laws"})


def __getattr__(name: str):
    if name in _REMOVED_NAMES:
        raise RemovedNameError(
            f"tengri.components.dust.attenuation.{name} was removed in tengri #3547. Use "
            "tengri.list_dust_laws() instead: its 'fn' column holds each law's callable, "
            "so tengri.list_dust_laws().to_dict('fn') is the mapping list_laws() returned."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ── Attenuation curves ────────────────────────────────────────────


@register_dust_law(
    "power_law",
    citation="Charlot & Fall 2000 (ApJ 539, 718)",
    short_doc="Generic power-law attenuation",
)
@renamed_kwarg("n_slope", "dust_slope")
def power_law(
    wavelength: jnp.ndarray,
    dust_slope: float = DEFAULT_DUST_SLOPE,
    dust_bump_strength: float = DEFAULT_DUST_BUMP_STRENGTH,
    dust_bump_x0: float = DEFAULT_DUST_BUMP_X0,
    dust_bump_gamma: float = DEFAULT_DUST_BUMP_GAMMA,
) -> jnp.ndarray:
    r"""Power-law dust attenuation curve following Charlot & Fall (2000), with an optional UV bump.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    dust_slope : float, optional
        Power-law slope. Default: -0.7 (standard Charlot & Fall). [dimensionless]
    dust_bump_strength : float, optional
        Amplitude of the Drude UV bump relative to the power law. [dimensionless]
        Default: 0.0 (no bump), which returns the bare power law.
    dust_bump_x0 : float, optional
        Central wavelength of the UV bump. [μm] Default: 0.2175.
    dust_bump_gamma : float, optional
        FWHM of the UV bump. [μm] Default: 0.035.

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), where k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The unnormalized curve is the Charlot & Fall power law plus a Drude bump, in the
    functional form of CIGALE's ``dustatt_powerlaw`` module [2]_, with the bump
    amplitude :math:`E_b` written as ``dust_bump_strength``:

    .. math::

        a(\lambda) = \left(\frac{\lambda}{5500 \, \text{\AA}}\right)^n
        + E_b \, D(\lambda; \lambda_0, \gamma)

    where :math:`n` is ``dust_slope``, :math:`D` is the Drude profile
    :math:`(\lambda\gamma)^2 / [(\lambda^2 - \lambda_0^2)^2 + (\lambda\gamma)^2]`,
    and :math:`\lambda_0`, :math:`\gamma` are ``dust_bump_x0`` and ``dust_bump_gamma``.
    The returned curve is normalized so that :math:`k(\lambda) = a(\lambda)/a(5500 \, \text{\AA})`,
    which keeps :math:`\tau_V` the optical depth at 5500 Å. The normalization is a
    scalar, so the bump's shape is unchanged.

    With ``dust_bump_strength = 0`` the bump term is exactly zero and the normalization
    divides by one, so the result is the bare power law bit for bit.

    References
    ----------
    .. [1] S. Charlot and S. M. Fall, "A Simple Model for the Absorption of Starlight by
       Dust in Galaxies," ApJ, 539, 718 (2000).
       https://doi.org/10.1086/309250
    .. [2] Boquien, M. et al. 2019, "CIGALE: a python Code Investigating GALaxy Emission",
       A&A 622, A103, arXiv:1811.03094, doi:10.1051/0004-6361/201834156. The power law
       with a UV bump is the pcigale ``dustatt_powerlaw`` module (``alambda_av``,
       ``uv_bump``), which this curve reproduces up to the normalization above.
    """
    wave_um = wavelength / 1e4
    power = (wavelength / V_BAND_ANGSTROM) ** dust_slope
    bump_scale = dust_bump_strength * _drude_profile(
        wave_um, x0=dust_bump_x0, gamma=dust_bump_gamma
    )
    bump_v = dust_bump_strength * _drude_profile(
        jnp.asarray(V_BAND_ANGSTROM / 1e4), x0=dust_bump_x0, gamma=dust_bump_gamma
    )
    return (power + bump_scale) / (1.0 + bump_v)


@register_dust_law(
    "vw07_bc",
    citation="Wild et al. 2007 (MNRAS 381, 543)",
    short_doc="Wild+07 birth cloud (n=-1.3, steep UV)",
)
def vw07_bc(
    wavelength: jnp.ndarray,
) -> jnp.ndarray:
    r"""Wild+2007 birth cloud: power-law with n = -1.3 (steep UV).

    Steeper than the diffuse ISM curve, reflecting the denser dust
    geometry around young stellar populations.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), where k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The attenuation is:

    .. math::

        k(\lambda) = \left(\frac{\lambda}{5500 \, \text{\AA}}\right)^{-1.3}

    :math:`n = -1.3` is the Charlot & Fall (2000) [2]_ birth-cloud slope and is
    a constant OF this law, not a parameter of it: the signature declares no
    ``dust_slope``, so ``dust_attenuation={'law': 'vw07_bc', 'slope': ...}`` raises
    rather than being accepted and discarded (#2185). Use ``power_law``, which
    is the same curve with the slope free.

    References
    ----------
    .. [1] V. Wild, G. Kauffmann, T. Heckman, S. Charlot, G. Lemson,
       J. Brinchmann, T. Reichard, and A. Pasquali, "Bursty stellar populations
       and obscured active galactic nuclei in galaxy bulges," MNRAS, 381, 543
       (2007). https://doi.org/10.1111/j.1365-2966.2007.12256.x

    .. [2] S. Charlot and S. M. Fall, "A Simple Model for the Absorption of
       Starlight by Dust in Galaxies," ApJ, 539, 718 (2000).
       https://doi.org/10.1086/309250
    """
    return (wavelength / V_BAND_ANGSTROM) ** (-1.3)


@register_dust_law(
    "vw07_diff",
    citation="Wild et al. 2007 (MNRAS 381, 543)",
    short_doc="Wild+07 diffuse ISM (n=-0.7, standard)",
)
def vw07_diff(
    wavelength: jnp.ndarray,
) -> jnp.ndarray:
    r"""Wild+2007 diffuse ISM: power-law with n = -0.7 (standard CF00).

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), where k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The attenuation is:

    .. math::

        k(\lambda) = \left(\frac{\lambda}{5500 \, \text{\AA}}\right)^{-0.7}

    :math:`n = -0.7` is the Charlot & Fall (2000) [2]_ effective absorption
    curve and is a constant OF this law, not a parameter of it: the signature
    declares no ``dust_slope``, so
    ``dust_attenuation={'law': 'vw07_diff', 'slope': ...}`` raises rather than
    being accepted and discarded (#2185). Use ``power_law``, which is the same
    curve with the slope free and the same -0.7 default.

    References
    ----------
    .. [1] V. Wild, G. Kauffmann, T. Heckman, S. Charlot, G. Lemson,
       J. Brinchmann, T. Reichard, and A. Pasquali, "Bursty stellar populations
       and obscured active galactic nuclei in galaxy bulges," MNRAS, 381, 543
       (2007). https://doi.org/10.1111/j.1365-2966.2007.12256.x

    .. [2] S. Charlot and S. M. Fall, "A Simple Model for the Absorption of
       Starlight by Dust in Galaxies," ApJ, 539, 718 (2000).
       https://doi.org/10.1086/309250
    """
    return (wavelength / V_BAND_ANGSTROM) ** (-0.7)


# ── Chevallard+2013 optical-depth-dependent ISM curve ─────────────

_C13_NV_AMPLITUDE = 2.8
_C13_NV_SQRT_COEFF = 3.0
_C13_B_INTERCEPT = 0.3
_C13_B_SLOPE = 0.05
_C13_LAMBDA_MIN_UM = 0.1
_C13_LAMBDA_MAX_UM = 2.5
_C13_PIVOT_UM = 0.55


@register_dust_law(
    "chevallard13",
    citation="Chevallard et al. 2013 (MNRAS 432, 2061)",
    short_doc="Chevallard+13 optical-depth-dependent diffuse ISM curve",
    diffuse_only=True,
)
def chevallard13(
    wavelength: jnp.ndarray,
    tau_v: float = DEFAULT_DUST_TAU_V,
) -> jnp.ndarray:
    r"""Chevallard+2013 quasi-universal diffuse-ISM attenuation curve.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,) [Angstrom]
        Wavelength grid.
    tau_v : float [dimensionless]
        Diffuse-ISM V-band optical depth :math:`\hat\tau_V^{\rm ISM}` of the
        screen the curve is applied to. Default 1.0, so the registry's
        one-argument sweeps evaluate the curve at tau_V = 1.

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve :math:`k(\lambda, \tau_V)`, where
        :math:`k(5500\,\text{\AA}) = 1` for every :math:`\tau_V`. [dimensionless]
        The attenuation optical depth of the screen is
        :math:`\hat\tau_\lambda = \tau_V \, k(\lambda, \tau_V)`; the screen
        multiplies by its own depth.

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    **Gradient-safe**: yes (:math:`\sqrt{\tau_V}` is floored at
    :math:`10^{-10}`, so the gradient with respect to :math:`\tau_V` is finite at
    :math:`\tau_V = 0`).

    **Approximation**: the index is held at its 0.1 and 2.5 µm values outside the
    range fitted by Chevallard et al. (2013) [1]_.

    The curve is set by the V-band index :math:`n_V(\tau_V)` and a
    wavelength-dependent index :math:`n(\lambda, \tau_V)`:

    .. math::

        n_V(\tau_V) = \frac{2.8}{1 + 3\sqrt{\tau_V}}, \qquad
        b(\tau_V) = 0.3 - 0.05\,\tau_V

    .. math::

        n(\lambda, \tau_V) = n_V(\tau_V) + b(\tau_V)\,(\lambda/\mu\text{m} - 0.55)

    .. math::

        k(\lambda, \tau_V) = \left(\frac{\lambda}{5500\,\text{\AA}}\right)^{-n(\lambda, \tau_V)}

    Here :math:`\lambda` is the wavelength in Å, and :math:`\tau_V` is the
    dimensionless V-band optical depth. This is Eqs. 9-11 of Chevallard et al.
    (2013) [1]_, restated as Eqs. 2.11-2.14 of Chevallard & Charlot (2016) [2]_.
    The fit is valid for :math:`0.1 \le \lambda \le 2.5\,\mu\text{m}`; the
    index :math:`n` uses :math:`\lambda` clipped to that range.

    This law needs the depth of the screen it is applied to (``tau_v``). The
    screens offer their own diffuse-ISM V-band depth through ``offer_screen_depth``:
    the two-component interval transmissions, the energy-balance LUT (evaluated per
    node at that node's own depth), and the nebular and line channels, including the
    nebular dust-grid builder, all pass the diffuse screen's ``tau_V``, so ``tau_v``
    here is always the diffuse screen's depth. The law is accepted as ``law_diff``
    only (#3178).

    Implements the ``ccww13_universal`` attenuation option of BEAGLE (Chevallard
    & Charlot 2016 [2]_), as published; validated against the equations.

    References
    ----------
    .. [1] J. Chevallard, S. Charlot, B. Wandelt, and V. Wild, "Insights into the
       content and spatial distribution of dust from the integrated spectral
       properties of galaxies," MNRAS, 432, 2061 (2013).
       https://doi.org/10.1093/mnras/stt523 (arXiv:1303.6631)

    .. [2] J. Chevallard and S. Charlot, "Modelling and interpreting spectral
       energy distributions of galaxies with BEAGLE," MNRAS, 462, 1415 (2016).
       https://doi.org/10.1093/mnras/stw1756 (arXiv:1603.03037)
    """
    sqrt_tau = jnp.sqrt(jnp.maximum(tau_v, 1e-10))
    n_v = _C13_NV_AMPLITUDE / (1.0 + _C13_NV_SQRT_COEFF * sqrt_tau)
    b = _C13_B_INTERCEPT - _C13_B_SLOPE * tau_v
    lam_um = jnp.clip(wavelength / 1.0e4, _C13_LAMBDA_MIN_UM, _C13_LAMBDA_MAX_UM)
    n = n_v + b * (lam_um - _C13_PIVOT_UM)
    return (wavelength / V_BAND_ANGSTROM) ** (-n)


@register_dust_law(
    "calzetti",
    citation="Calzetti et al. 2000 (ApJ 533, 682)",
    short_doc="Calzetti et al. starburst attenuation (R_V=4.05)",
)
def calzetti(
    wavelength: jnp.ndarray,
) -> jnp.ndarray:
    r"""Calzetti et al. (2000) starburst attenuation curve.

    R_V = 4.05 (fixed). Valid: 0.12 - 2.2 μm. Widely used for star-forming
    galaxies.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), where k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    Uses piecewise polynomials in :math:`x = 1/\lambda` [μm⁻¹]:

    .. math::

        k'(\lambda) = \begin{cases}
        2.659(-2.156 + 1.509x - 0.198x^2 + 0.011x^3) + R_V & \lambda < 0.63 \, \mu{\rm m} \\
        2.659(-1.857 + 1.040x) + R_V & \lambda \geq 0.63 \, \mu{\rm m}
        \end{cases}

    then normalized: :math:`k(\lambda) = k'(\lambda) / R_V` with :math:`R_V = 4.05`.

    :math:`R_V = 4.05 \pm 0.80` is the value Calzetti et al. (2000) [1]_ measure
    for the starburst sample, and the piecewise polynomial above is fitted at it,
    so R_V is a constant OF this law rather than a parameter of it. The signature
    declares no ``dust_Rv``, so
    ``dust_attenuation={'law': 'calzetti', 'Rv': ...}`` raises rather than being
    accepted and discarded (#2185). Use ``cardelli`` or ``conroy2010`` for a free
    R_V.

    References
    ----------
    .. [1] S. Calzetti et al., "The Dust Content and Opacity of Actively
       Star-forming Galaxies," ApJ, 533, 682 (2000).
       https://doi.org/10.1086/308692 bibcode: 2000ApJ...533..682C
    """
    wave_um = wavelength / 1e4
    x = 1.0 / wave_um

    k_ir = 2.659 * (-1.857 + 1.040 * x)
    k_uv = 2.659 * (-2.156 + 1.509 * x - 0.198 * x**2 + 0.011 * x**3)

    rv = 4.05
    k_prime = jnp.where(wave_um >= 0.63, k_ir, k_uv)
    # Polynomial is extrapolated through the FUV (< 1200 Å) to keep the
    # dust attenuation defined across the full SED range: users
    # modeling galaxies where Lyman-continuum dust attenuation matters
    # need the curve there. (CIGALE's ``a_vs_ebv`` clips at 912 Å on
    # the assumption that H ionization handles those photons separately;
    # tengri leaves the choice to the user.)
    k = (k_prime + rv) / rv
    # Normalize by k(5500) to ensure k(5500) = 1.0 (#1731: pre-fix value 0.999479)
    # Compute k(5500): at 5500 Å (0.55 μm), use UV formula (< 0.63)
    x_5500 = 1.0 / 0.55
    k_uv_5500 = 2.659 * (-2.156 + 1.509 * x_5500 - 0.198 * x_5500**2 + 0.011 * x_5500**3)
    k_5500 = (k_uv_5500 + rv) / rv
    return jnp.clip(k / k_5500, 0.0)


@register_dust_law(
    "reddy15",
    citation="Reddy et al. 2015 (ApJ 806, 259)",
    short_doc="Reddy et al. MOSDEF attenuation (R_V=2.505)",
)
def reddy15(
    wavelength: jnp.ndarray,
) -> jnp.ndarray:
    r"""Reddy et al. (2015) MOSDEF dust attenuation curve.

    High-redshift (z~1.4-2.6) attenuation curve derived from MOSDEF galaxies
    using Balmer decrements. R_V = 2.505 (lower than Calzetti). Valid:
    0.15 - 2.85 μm. Similar to SMC at long wavelengths.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), where k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    Uses piecewise polynomials in :math:`x = 1/\lambda` [μm⁻¹]:

    .. math::

        k(\lambda) = \begin{cases}
        -5.726 + 4.004 x - 0.525 x^2 + 0.029 x^3 + R_V & 0.15 \leq \lambda < 0.60 \, \mu{\rm m} \\
        -2.672 - 0.010 x + 1.532 x^2 - 0.412 x^3 - 0.0362 + R_V & 0.60 \leq \lambda \leq 2.85 \, \mu{\rm m}
        \end{cases}

    then normalized: :math:`k(\lambda) = k(\lambda) / R_V` with :math:`R_V = 2.505`.
    The normalization ensures :math:`k(5500 \, \text{\AA}) = 1`.

    The red-branch polynomial carries an additive −0.036221981 that is not in Reddy
    et al. (2015) Eq. 8; it makes the two published branches meet at 0.6 μm (the
    unmodified branches differ by 0.0362 there). FSPS dust_type=6 applies the same
    constant. For λ < 1500 Å, the blue branch value is held constant rather than
    extrapolated.

    **Approximation**: The polynomial form is valid over 0.15–2.85 μm. Extrapolation
    beyond this range follows the functional form but is not empirically constrained
    (Reddy et al. 2015, Section 3.6.1). Below 1500 Å the curve is held at its
    1500 Å value rather than extrapolated.

    References
    ----------
    .. [1] N. A. Reddy, M. Kriek, A. E. Shapley, W. R. Freeman, B. Siana,
       A. L. Coil, B. Mobasher, S. H. Price, R. L. Sanders, and I. Shivaei,
       "The MOSDEF Survey: Measurements of Balmer Decrements and the Dust
       Attenuation Curve at Redshifts z ~ 1.4–2.6," ApJ, 806, 259 (2015).
       arXiv:1504.02782. https://doi.org/10.1088/0004-637X/806/2/259
    """
    wave_um = wavelength / 1e4
    x = 1.0 / wave_um

    # Low-wavelength segment (0.15 <= lambda < 0.60 um)
    k_low = -5.726 + 4.004 * x - 0.525 * x**2 + 0.029 * x**3

    # High-wavelength segment (0.60 <= lambda <= 2.85 um)
    # Include continuity offset -0.036221981 on the red branch
    k_high = -2.672 - 0.010 * x + 1.532 * x**2 - 0.412 * x**3 - 0.036221981

    rv = 2.505
    # Hold blue branch constant at x = 1/0.15 (1500 Å) for wave_um < 0.15
    x_anchor = 1.0 / 0.15
    k_low_anchor = -5.726 + 4.004 * x_anchor - 0.525 * x_anchor**2 + 0.029 * x_anchor**3
    k_low_held = jnp.where(wave_um < 0.15, k_low_anchor, k_low)

    k_prime = jnp.where(wave_um < 0.60, k_low_held, k_high) + rv
    k = k_prime / rv
    # Normalize by k(5500) to ensure k(5500) = 1.0 (#1731: pre-fix value 0.997113)
    # Compute k(5500): at 5500 Å (0.55 μm), use low-wavelength segment (< 0.60)
    x_5500 = 1.0 / 0.55
    k_5500_unnorm = -5.726 + 4.004 * x_5500 - 0.525 * x_5500**2 + 0.029 * x_5500**3
    k_5500 = (k_5500_unnorm + rv) / rv
    return jnp.clip(k / k_5500, 0.0)


@register_dust_law(
    "kriek_conroy",
    citation="Kriek & Conroy 2013 (ApJL 775, L16)",
    short_doc="Kriek & Conroy modified Calzetti + bump + slope",
)
def kriek_conroy(
    wavelength: jnp.ndarray,
    dust_bump_strength: float = KRIEK_CONROY_BUMP_STRENGTH_DEFAULT,
    dust_delta: float = DEFAULT_DUST_DELTA,
) -> jnp.ndarray:
    r"""Kriek & Conroy (2013) modified Calzetti + UV bump + slope delta.

    Default attenuation law in Prospector, applied there through FSPS
    (``dust_type=4``). Reproduces FSPS' construction: a Calzetti baseline
    tilted by a power law in :math:`\lambda`, plus a 2175 Å Drude bump
    whose amplitude is **coupled to the slope** via Kriek & Conroy (2013)
    Eqn 3, with the bump divided by :math:`R_V = 4.05`.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    dust_bump_strength : float
        Multiplier on the KC13-derived bump amplitude
        :math:`E_b = 0.85 - 1.9\,\delta`. [dimensionless] Default: 1.0,
        which reproduces FSPS ``dust_type=4`` exactly; set to 0.0 to
        remove the bump, or scale to weaken/strengthen it.
    dust_delta : float
        Power-law slope modification :math:`\delta`. [dimensionless]
        Default: 0.0. Steeper (more negative) :math:`\delta` gives a
        stronger bump, per KC13 Eqn 3.

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), where k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    Following FSPS ``attn_curve.f90`` (``dust_type=4``), the unnormalized
    curve is:

    .. math::

        k'(\lambda) = \left[ k_{\rm Calz}(\lambda)
        + \frac{E_b}{R_V}\,D(\lambda; \lambda_0 = 2175\,\text{\AA}) \right]
        \left(\frac{\lambda}{5500\,\text{\AA}}\right)^{\delta},
        \qquad E_b = 0.85 - 1.9\,\delta

    with :math:`R_V = 4.05`, :math:`k_{\rm Calz}` the Calzetti et al.
    (2000) curve, and :math:`D` the unit-peak Drude profile. The result
    is renormalized to :math:`k(5500\,\text{\AA}) = 1`. The
    ``dust_bump_strength`` multiplier scales :math:`E_b`.

    **Upstream**: follows the FSPS ``dust_type=4`` branch (Conroy, Gunn &
    White 2009); the slope–bump coupling is Kriek & Conroy (2013) Eqn 3.

    References
    ----------
    .. [1] M. Kriek and C. Conroy, "The Dust Attenuation Law in Distant Galaxies:
       Evidence for Variation with Spectral Type," ApJL, 775, L16 (2013).
       https://doi.org/10.1088/2041-8205/775/1/L16
    .. [2] C. Conroy, J. E. Gunn, M. White, "The Propagation of
       Uncertainties in Stellar Population Synthesis Modeling. I.,"
       ApJ, 699, 486 (2009). https://doi.org/10.1088/0004-637X/699/1/486
    """
    R_V = 4.05
    wave_um = wavelength / 1e4
    e_b = dust_bump_strength * (0.85 - 1.9 * dust_delta)  # KC13 Eqn 3

    # Use unnormalized Calzetti base to avoid double normalization (#1731).
    # _calzetti_kprime_unnormalized returns k'(λ) without R_V or k(5500) normalization.
    k_calz_kprime = _calzetti_kprime_unnormalized(wavelength)
    k_calz = k_calz_kprime / R_V
    slope_mod = (wavelength / V_BAND_ANGSTROM) ** dust_delta
    k_unnorm = (k_calz + e_b * _drude_profile(wave_um) / R_V) * slope_mod

    # Normalize to k(5500 Å) = 1 (slope_mod = 1 at V band).
    v_band_um = V_BAND_ANGSTROM / 1e4
    k_calz_kprime_v = _calzetti_kprime_unnormalized(jnp.array([V_BAND_ANGSTROM]))[0]
    k_calz_v = k_calz_kprime_v / R_V
    bump_v = e_b * _drude_profile(jnp.array([v_band_um]))[0] / R_V
    k_at_v = k_calz_v + bump_v

    k = k_unnorm / k_at_v
    return jnp.clip(k, 0.0)


def _pei92_curve(
    wavelength: jnp.ndarray,
    lam_i: jnp.ndarray,
    a_i: jnp.ndarray,
    b_i: jnp.ndarray,
    n_i: jnp.ndarray,
    R_V: float,
) -> jnp.ndarray:
    r"""Pei (1992, ApJ, 395, 130) generalized Drude profile sum.

    Computes A(lambda)/A(V) normalized to k(5500 A) = 1. Fully continuous,
    no piecewise boundaries. Used for SMC and LMC extinction curves.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    lam_i : array_like, shape (n_components,)
        Central wavelengths (in μm) of Drude components. [μm]
    a_i : array_like, shape (n_components,)
        Amplitudes of Drude components. [dimensionless]
    b_i : array_like, shape (n_components,)
        Denominatornormalization coefficients. [dimensionless]
    n_i : array_like, shape (n_components,)
        Power-law exponents for profile broadening. [dimensionless]
    R_V : float
        Total-to-selective extinction ratio. [dimensionless]

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized extinction curve k(λ). [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The extinction function is:

    .. math::

        \xi(\lambda) = \sum_i \frac{a_i}{(\lambda/\lambda_i)^{n_i} + (\lambda_i/\lambda)^{n_i} + b_i}

    Normalized by :math:`\xi(V) / R_V` where V = 5500 Å.

    References
    ----------
    .. [1] Y. C. Pei, "Interstellar Dust from the Milky Way to the Magellanic Clouds,"
       ApJ, 395, 130 (1992).
       https://doi.org/10.1086/171637
    """
    wave_um = wavelength / 1e4  # (n_wave,)
    # xi(lambda) = sum_i a_i / ((lam/lam_i)^n_i + (lam_i/lam)^n_i + b_i)
    #
    # The Drude component axis is TRAILING, so the reduction is axis=-1 and this
    # holds for a wavelength grid of any rank. Spelling it the other way round
    # (``wave_um[None, :]`` against ``lam_i[:, None]``) pins the input to rank 1:
    # it works on the exact path, which passes a 1-D grid, and raises under
    # WavePrecomp, which evaluates the curve on a (sub-band, age, filter) grid
    # where the 6-component axis collides with the filter axis. Every other
    # attenuation law is elementwise in wavelength and so broadcast at any rank;
    # only the Pei-92 pair sums over a component axis, which is why smc and lmc
    # alone were unusable on the path every fitter resolves approx="auto" to.
    ratio = wave_um[..., None] / lam_i  # (..., n_components)
    denom = ratio**n_i + ratio ** (-n_i) + b_i
    xi = jnp.sum(a_i / denom, axis=-1)  # (...)

    # Pei 1992 Drude sum gives extinction proportional to tau(lambda).
    # A(lambda)/A(V) = xi(lambda) / xi(V). Normalize to k(5500 A) = 1.
    wave_v = 0.55  # um
    ratio_v = wave_v / lam_i
    xi_v = jnp.sum(a_i / (ratio_v**n_i + ratio_v ** (-n_i) + b_i))
    return jnp.clip(xi / xi_v, 0.0)


# Pei 1992 Table 4: SMC Bar (6 components, R_V = 2.93, no 2175 A bump)
_SMC_LAM = host_array([0.042, 0.08, 0.22, 9.7, 18.0, 25.0])
_SMC_A = host_array([185.0, 27.0, 0.005, 0.010, 0.012, 0.030])
_SMC_B = host_array([90.0, 5.50, -1.95, -1.95, -1.80, 0.00])
_SMC_N = host_array([2.0, 4.0, 2.0, 2.0, 2.0, 2.0])
_SMC_RV = 2.93

# Pei 1992 Table 4: LMC (6 components, R_V = 3.16, weak 2175 A bump)
_LMC_LAM = host_array([0.046, 0.08, 0.22, 9.7, 18.0, 25.0])
_LMC_A = host_array([175.0, 19.0, 0.023, 0.005, 0.006, 0.020])
_LMC_B = host_array([90.0, 5.50, -1.95, -1.95, -1.80, 0.00])
_LMC_N = host_array([2.0, 4.5, 2.0, 2.0, 2.0, 2.0])
_LMC_RV = 3.16


@register_dust_law(
    "smc",
    citation="Pei 1992 (ApJ 395, 130) SMC Bar",
    short_doc="SMC extinction (Pei 1992, no 2175 bump)",
)
def smc(
    wavelength: jnp.ndarray,
) -> jnp.ndarray:
    """SMC Bar extinction curve (Pei 1992, ApJ, 395, 130).

    Steep UV rise, NO 2175 Å bump. Common at high redshift. R_V = 2.93.
    Uses generalized Drude profile sum: fully continuous, no piecewise
    boundaries.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized extinction curve k(λ). [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    From Pei (1992) Table 4: Small Magellanic Cloud Bar parameters,
    6 Drude components with R_V = 2.93 (relatively gray).

    References
    ----------
    Y. C. Pei, "Interstellar Dust from the Milky Way to the Magellanic Clouds,"
    ApJ, 395, 130 (1992).
    """
    return _pei92_curve(
        wavelength,
        device_table(_SMC_LAM),
        device_table(_SMC_A),
        device_table(_SMC_B),
        device_table(_SMC_N),
        _SMC_RV,
    )


@register_dust_law(
    "lmc", citation="Pei 1992 (ApJ 395, 130) LMC", short_doc="LMC extinction (Pei 1992, weak bump)"
)
def lmc(
    wavelength: jnp.ndarray,
) -> jnp.ndarray:
    """LMC average extinction curve (Pei 1992, ApJ, 395, 130).

    Weak 2175 Å bump, intermediate between MW and SMC. R_V = 3.16.
    Uses generalized Drude profile sum: fully continuous.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized extinction curve k(λ). [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    From Pei (1992) Table 4: Large Magellanic Cloud average parameters,
    6 Drude components with R_V = 3.16. Shows weak 2175 Å bump feature.

    References
    ----------
    Y. C. Pei, "Interstellar Dust from the Milky Way to the Magellanic Clouds,"
    ApJ, 395, 130 (1992).
    """
    return _pei92_curve(
        wavelength,
        device_table(_LMC_LAM),
        device_table(_LMC_A),
        device_table(_LMC_B),
        device_table(_LMC_N),
        _LMC_RV,
    )


@register_dust_law(
    "prevot_smc",
    citation="Prevot et al. 1984 (A&A 132, 389)",
    short_doc="Prevot et al. SMC extinction for AGN",
)
def prevot_smc(
    wavelength: jnp.ndarray,
) -> jnp.ndarray:
    r"""Prevot et al. (1984) SMC extinction law for AGN obscuration.

    Analytic SMC extinction curve from the UV to near-infrared, used in
    AGNfitter for AGN disc reddening. The analytic Prevot+1984 fit
    :math:`k_{\rm raw}(\lambda) = 1.39\,\lambda_{\mu m}^{-1.2} - 0.38`
    evaluates to :math:`k_{\rm raw}(0.55\,\mu m) \approx 2.468` at V; this
    function returns the V-band-normalized *shape*
    :math:`k(\lambda) = k_{\rm raw}(\lambda)/k_{\rm raw}(V)` (so ``k(V)=1``),
    matching the convention used by ``cardelli`` and the rest of the
    ``components.dust.attenuation`` registry. The measured SMC ratio
    :math:`R_V = 2.72` (Prevot+1984) is applied *separately* by
    :func:`tengri.components.agn.reddening.redden_disc` as
    :math:`A(\lambda) = k(\lambda)\,R_V\,E(B-V)`. AGNfitter's ``BBBred_Prevot``
    instead applies the bare :math:`k_{\rm raw}` (its ``function_prevot``
    declares ``RV=2.72`` but does not use the argument), so its effective
    ratio is 2.468 and its ``EBVbbb`` maps onto tengri's as
    :math:`E(B-V)_{\rm tengri} \approx E(B-V)_{\rm AGNfitter} / 1.102`.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]

    Returns
    -------
    ndarray, shape (n_wave,)
        Extinction curve :math:`k(\lambda) = A(\lambda)/A(V)` normalized
        to ``k(5500 A) = 1``. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    .. math::

        k_{\rm raw}(\lambda) = 1.39 \, \lambda_{\mu m}^{-1.2} - 0.38,
        \qquad
        k(\lambda) = k_{\rm raw}(\lambda) / k_{\rm raw}(0.55\,\mu m)

    where :math:`\lambda_{\mu m}` is wavelength in micrometers and
    :math:`k_{\rm raw}(0.55) \approx 2.468`.

    For wavelengths below 62 Å, reddening is ramped to zero using a smooth
    sigmoid (no hard discontinuity) to suppress extinction in the X-ray regime
    where dust is ineffective.

    **Gradient-compatible**: yes, enables optimization of extinction parameters.

    References
    ----------
    .. [1] M. Prevot et al., "The Ultraviolet Extinction Curve in the Small
       Magellanic Cloud from 1200 Å to 3200 Å," A&A, 132, 389 (1984).
    .. [2] G. Calistro Rivera et al., "AGNfitter: A Bayesian MCMC Approach to Fitting
       Spectral Energy Distributions of AGNs," ApJ, 833, 98 (2016).
       https://doi.org/10.3847/1538-4357/833/1/98
    """
    # Convert wavelength from Å to μm
    wavelength_um = wavelength / 1e4
    # Raw Prevot+1984 form: A(lambda)/E(B-V) with lambda in μm. The
    # published fit is only calibrated for 1200–3200 Å (UV); beyond
    # ~5–10 μm the analytic form goes negative because of the constant
    # offset (k_raw → -0.38 as λ → ∞). Clamp to zero to enforce the
    # physical constraint k(λ) ≥ 0: extrapolation past the calibrated
    # range gets no attenuation rather than negative attenuation, in
    # keeping with how Synthesizer extrapolates the Calzetti grid.
    k_raw = jnp.maximum(1.39 * jnp.power(wavelength_um, -1.2) - 0.38, 0.0)
    # Normalize to k(V) = 1 (V band = 5500 Å = 0.55 μm) so that
    # the result is A(lambda)/A(V), matching tengri's dust-law convention.
    k_v_raw = 1.39 * (0.55) ** (-1.2) - 0.38  # ≈ 2.4683
    k_norm = k_raw / k_v_raw

    # Suppress extinction for lambda < 62 A (X-ray regime, E > 200 eV)
    # where dust is ineffective. Use a smooth sigmoid ramp to avoid discontinuities.
    # Sigmoid: f(x) = 1 / (1 + exp(-slope * (x - x_0)))
    # At x = 62 A: f = 0.5 (half suppression)
    # At x = 20 A: f ~ 0 (full suppression)
    # At x = 100 A: f ~ 1 (no suppression)
    lambda_xray_edge = 62.0  # Å
    sigmoid_slope = 0.5  # steeper transition for more aggressive ramp-down
    ramp_factor = 1.0 / (1.0 + jnp.exp(-sigmoid_slope * (wavelength - lambda_xray_edge)))

    return k_norm * ramp_factor


#: Fitzpatrick (1999) Table 3 anchor wavelengths [Angstrom], IR to UV. The lambda = infinity
#: anchor (x = 0) is fixed at zero extinction, so it is prepended to these eight.
_F99_ANCHOR_WAVE_A = (26500.0, 12200.0, 6000.0, 5470.0, 4670.0, 4110.0, 2700.0, 2600.0)
#: Fitzpatrick (1999) Table 3 IR anchors at R_V = 3.1, A(lambda)/E(B-V); scaled by R_V/3.1.
_F99_IR_ANCHOR_VALUES = (0.265, 0.829)
#: Fitzpatrick (1999) Eq. (2) bump parameters, Appendix values: x0 and gamma in 1/um, c3, c4.
_F99_X0 = 4.596
_F99_GAMMA = 0.99
_F99_C3 = 3.23
_F99_C4 = 0.41
#: Fitzpatrick & Massa (1990) Eq. (4) far-UV onset [1/um] and quadratic and cubic coefficients.
_FM90_X_FUV = 5.9
_FM90_FUV_QUAD = 0.5392
_FM90_FUV_CUBIC = 0.05644
#: x = 1/lambda [1/um] at 2700 Angstrom: the spline/FM90 joint. FM90 is used for x at or above it.
_F99_X_JOINT = 1.0e4 / 2700.0


def _natural_spline_curvature_operator(x_knots: np.ndarray) -> np.ndarray:
    """Return the (n, n) matrix mapping knot values to natural-spline second derivatives."""
    n = x_knots.shape[0]
    h = np.diff(x_knots)
    lhs = np.zeros((n, n))
    rhs = np.zeros((n, n))
    lhs[0, 0] = 1.0
    lhs[-1, -1] = 1.0
    for i in range(1, n - 1):
        lhs[i, i - 1] = h[i - 1]
        lhs[i, i] = 2.0 * (h[i - 1] + h[i])
        lhs[i, i + 1] = h[i]
        rhs[i, i - 1] = 6.0 / h[i - 1]
        rhs[i, i] = -6.0 / h[i - 1] - 6.0 / h[i]
        rhs[i, i + 1] = 6.0 / h[i]
    return np.linalg.solve(lhs, rhs)


_F99_KNOT_X = np.concatenate([[0.0], 1.0e4 / np.asarray(_F99_ANCHOR_WAVE_A)])
_F99_CURVATURE_OPERATOR = _natural_spline_curvature_operator(_F99_KNOT_X)


def _fm90_uv_extinction(x: jnp.ndarray, rv: jnp.ndarray) -> jnp.ndarray:
    """Return A(lambda)/E(B-V) from the FM90 form, Eqs. (2)-(4), at x [1/um]."""
    c2 = -0.824 + 4.717 / rv
    c1 = 2.030 - 3.007 * c2
    drude = x**2 / ((x**2 - _F99_X0**2) ** 2 + (x * _F99_GAMMA) ** 2)
    y_fuv = jnp.where(x >= _FM90_X_FUV, x - _FM90_X_FUV, 0.0)
    far_uv = _FM90_FUV_QUAD * y_fuv**2 + _FM90_FUV_CUBIC * y_fuv**3
    return c1 + c2 * x + _F99_C3 * drude + _F99_C4 * far_uv + rv


def _fitzpatrick99_anchors(rv: jnp.ndarray) -> jnp.ndarray:
    """Return the nine spline values A(lambda)/E(B-V) for R_V, shape (9,)."""
    zero = jnp.zeros_like(rv)
    ir_scale = rv / 3.1
    uv = _fm90_uv_extinction(jnp.asarray(1.0e4 / np.asarray(_F99_ANCHOR_WAVE_A[-2:])), rv)
    return jnp.stack(
        [
            zero,
            _F99_IR_ANCHOR_VALUES[0] * ir_scale,
            _F99_IR_ANCHOR_VALUES[1] * ir_scale,
            -0.426 + 1.0044 * rv,
            -0.050 + 1.0016 * rv,
            0.701 + 1.0016 * rv,
            1.208 + 1.0032 * rv - 0.00033 * rv**2,
            uv[0],
            uv[1],
        ]
    )


def _natural_spline_eval(
    x: jnp.ndarray, values: jnp.ndarray, curvature: jnp.ndarray
) -> jnp.ndarray:
    """Evaluate the fixed-knot natural cubic spline at x [1/um]."""
    n = _F99_KNOT_X.shape[0]
    knots = device_table(_F99_KNOT_X)
    idx = jnp.clip(jnp.searchsorted(knots, x, side="right") - 1, 0, n - 2)
    x_lo = knots[idx]
    h = knots[idx + 1] - x_lo
    a = (knots[idx + 1] - x) / h
    b = (x - x_lo) / h
    return (
        a * values[idx]
        + b * values[idx + 1]
        + ((a**3 - a) * curvature[idx] + (b**3 - b) * curvature[idx + 1]) * h**2 / 6.0
    )


def fitzpatrick99_unnormalized(
    wave_obs: jnp.ndarray, dust_Rv: float = DEFAULT_DUST_RV
) -> jnp.ndarray:
    r"""Fitzpatrick (1999) Milky Way extinction law in the paper's own convention.

    Returns :math:`A(\lambda)/A(V)` with :math:`A(V) = R_V\,E(B-V)` taken from the
    paper's spline, without renormalizing at 5500 Angstrom. The foreground screen
    uses this form, so its transmission is the tabulated :math:`A(\lambda)/E(B-V)`
    times :math:`E(B-V)`. The registered dust law :func:`fitzpatrick99` divides
    this curve by its own value at 5500 Angstrom.

    Optical and infrared from a natural cubic spline through the paper's
    anchor points; ultraviolet (lambda at or below 2700 Angstrom) from the
    Fitzpatrick & Massa (1990) parameterization. Both branches meet at 2700
    Angstrom.

    Parameters
    ----------
    wave_obs : array_like, shape (n_wave,)
        Observed wavelength grid. [Angstrom]
    dust_Rv : float
        Total-to-selective extinction ratio R_V = A(V)/E(B-V). [dimensionless]
        Default: 3.1.

    Returns
    -------
    ndarray, shape (n_wave,)
        Extinction curve A(lambda)/A(V) = (E(lambda-V)/E(B-V) + R_V) / R_V.
        [dimensionless]. Table 3 of Fitzpatrick (1999) gives A(lambda)/E(B-V), so
        the tabulated values equal this output multiplied by R_V.

    Notes
    -----
    The returned curve follows

    .. math::

        \frac{A(\lambda)}{A(V)} = \frac{E(\lambda - V)/E(B-V) + R_V}{R_V},
        \qquad
        \frac{E(\lambda - V)}{E(B-V)} = c_1 + c_2 x + c_3 D(x) + c_4 F(x)

    for :math:`x \ge 1/0.27\,\mu\mathrm{m}^{-1}`, with the Drude profile
    :math:`D(x) = x^2 / [(x^2 - x_0^2)^2 + x^2 \gamma^2]` and the far-UV term
    :math:`F(x) = 0.5392\,(x - 5.9)^2 + 0.05644\,(x - 5.9)^3` for
    :math:`x \ge 5.9\,\mu\mathrm{m}^{-1}` (zero below). Here
    :math:`x = 10^4/\lambda` [:math:`\mu\mathrm{m}^{-1}`] with :math:`\lambda`
    in Angstrom, :math:`R_V` is dimensionless,
    :math:`c_2 = -0.824 + 4.717/R_V` and :math:`c_1 = 2.030 - 3.007\,c_2`
    are dimensionless, :math:`x_0 = 4.596\,\mu\mathrm{m}^{-1}` and
    :math:`\gamma = 0.99\,\mu\mathrm{m}^{-1}` are the bump center and width, and
    :math:`c_3 = 3.23`, :math:`c_4 = 0.41` are the bump and far-UV strengths.
    At longer wavelengths the natural cubic spline in :math:`x` through the
    nine anchors replaces the expression.

    **JIT-compatible**: yes, fixed knots and jnp primitives. The spline
    curvature matrix is computed once on the host at import.
    **Gradient-safe**: yes; both branches are finite for every wavelength in
    the optical to far-UV range, and the gradient with respect to ``dust_Rv``
    is nonzero.
    **Vmap-safe**: yes, no Python branching on traced values.

    The optical and infrared anchors follow Table 3 at R_V = 3.1, and Table 4
    gives the R_V dependence of the optical anchors. The infrared anchors
    scale with R_V / 3.1. The 2700 and 2600 Angstrom anchors are the FM90
    curve. The spline uses natural boundary conditions, which the paper does
    not specify.

    The far-UV term F(x) is FM90 Eq. (4) as printed. None of the tabulated
    anchors lies at x >= 5.9 1/um, so the tables do not test its coefficients.
    The paper's mean values are x0 = 4.596 1/um, gamma = 0.99 1/um, c3 = 3.23
    and c4 = 0.41; c2 and c1 follow from R_V through Eqs. (A1)-(A2).

    Use with the Schlafly & Finkbeiner (2011) recalibration of the
    Schlegel et al. (1998) dust map by multiplying the map E(B-V) by 0.86
    before it enters this law. This function applies the E(B-V) it is given.

    References
    ----------
    .. [1] E. L. Fitzpatrick, "Correcting for the Effects of Interstellar
       Extinction," PASP, 111, 63 (1999). https://doi.org/10.1086/316293
    .. [2] E. L. Fitzpatrick and D. Massa, "An Analysis of the Shapes of
       Ultraviolet Extinction Curves. III - an Atlas of Ultraviolet Extinction
       Curves," ApJS, 72, 163 (1990). https://doi.org/10.1086/191413
    """
    rv = jnp.asarray(dust_Rv)
    x = 1.0 / (jnp.asarray(wave_obs) / 1.0e4)
    anchors = _fitzpatrick99_anchors(rv)
    curvature = device_table(_F99_CURVATURE_OPERATOR) @ anchors
    spline = _natural_spline_eval(x, anchors, curvature)
    uv = _fm90_uv_extinction(x, rv)
    a_ebv = jnp.where(x >= _F99_X_JOINT, uv, spline)
    return a_ebv / rv


@register_dust_law(
    "fitzpatrick99",
    citation="Fitzpatrick 1999 (PASP 111, 63) MW extinction",
    short_doc="Fitzpatrick (1999) Milky Way extinction curve, R_V = 3.1 default; FM90 UV + optical/IR spline",
)
def fitzpatrick99(wavelength: jnp.ndarray, dust_Rv: float = DEFAULT_DUST_RV) -> jnp.ndarray:
    r"""Fitzpatrick (1999) Milky Way extinction curve, normalized to k(5500 A) = 1.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Observed wavelength grid. [Angstrom]
    dust_Rv : float
        Total-to-selective extinction ratio R_V. [dimensionless]
        Default: 3.1.

    Returns
    -------
    ndarray, shape (n_wave,)
        Extinction curve k(lambda) = A(lambda)/A(5500 A), normalized so that
        k(5500 A) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes, with respect to ``wavelength``
    and ``dust_Rv``. **Vmap-safe**: yes.

    Divides :func:`fitzpatrick99_unnormalized` by its own value at 5500 Angstrom,
    which is the V-band convention every registered dust law follows (cardelli
    normalizes the same way). The foreground screen does not use this form.
    """
    k_lambda = fitzpatrick99_unnormalized(wavelength, dust_Rv)
    k_v = fitzpatrick99_unnormalized(jnp.asarray([V_BAND_ANGSTROM]), dust_Rv)[0]
    return k_lambda / k_v


def _ccm89_far_uv_ab(x: jnp.ndarray, x_cap: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""CCM89 far-UV cubic polynomial a(x), b(x), held constant beyond ``x_cap``.

    Shared by :func:`cardelli` and :func:`conroy2010`, which declare different
    domains for the SAME Cardelli, Clayton & Mathis (1989) far-UV cubic: the
    two must never carry independent copies of this polynomial, or they could
    silently drift apart. Evaluates the polynomial for
    :math:`8.0 \le x \le {\tt x\_cap}` (clipping the input, not the output,
    so the value is held constant for :math:`x > {\tt x\_cap}`).

    Parameters
    ----------
    x : array_like, shape (n_wave,)
        :math:`1/\lambda` [μm⁻¹].
    x_cap : float
        Upper bound of the polynomial's domain; the curve is held constant
        beyond it. ``cardelli`` uses 10.0 (CCM89's own fitted range);
        ``conroy2010`` uses 12.0 (FSPS's ``attn_curve.f90`` extrapolation).

    Returns
    -------
    tuple of ndarray, shape (n_wave,)
        ``(a_fuv, b_fuv)``.

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.
    """
    y_fuv = jnp.clip(x, 8.0, x_cap) - 8.0
    a_fuv = -1.073 - 0.628 * y_fuv + 0.137 * y_fuv**2 - 0.070 * y_fuv**3
    b_fuv = 13.670 + 4.257 * y_fuv - 0.420 * y_fuv**2 + 0.374 * y_fuv**3
    return a_fuv, b_fuv


@register_dust_law(
    "cardelli",
    citation="Cardelli et al. 1989 (ApJ 345, 245) MW extinction",
    short_doc="Cardelli et al. MW extinction (parameterized R_V)",
)
def cardelli(
    wavelength: jnp.ndarray,
    dust_Rv: float = DEFAULT_DUST_RV,
) -> jnp.ndarray:
    r"""Cardelli, Clayton & Mathis (1989) MW extinction with free R_V.

    Detailed piecewise fit to Milky Way extinction spanning UV to IR.
    R_V parameterization allows flexibility for different dust types.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    dust_Rv : float
        Total-to-selective extinction ratio. [dimensionless] Default: 3.1.

    Returns
    -------
    ndarray, shape (n_wave,)
        Extinction curve A(λ)/A(V) normalized to k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    Uses piecewise polynomials in infrared, optical, UV, and far-UV regimes.
    Parameterized by :math:`x = 1/\lambda` [μm⁻¹] with :math:`a(x)` and :math:`b(x)`
    coefficients fitted to extinction curves.

    Held constant for :math:`x > 10\,\mu\mathrm{m}^{-1}` (:math:`\lambda <
    1000` Å): this stops at CCM89's own fitted far-UV domain, unlike
    :func:`conroy2010`, which extrapolates the same polynomial to
    :math:`x=12` to match FSPS's ``attn_curve.f90`` exactly.

    References
    ----------
    .. [1] D. E. Cardelli, G. C. Clayton, and J. S. Mathis, "The Relationship
       between Infrared, Optical, and Ultraviolet Extinction," ApJ, 345, 245 (1989).
       https://doi.org/10.1086/167900
    """
    wave_um = wavelength / 1e4
    x = 1.0 / wave_um

    # IR: 0.3 <= x <= 1.1
    a_ir = 0.574 * x**1.61
    b_ir = -0.527 * x**1.61

    # Optical: 1.1 <= x <= 3.3
    y = x - 1.82
    a_opt = (
        1.0
        + 0.17699 * y
        - 0.50447 * y**2
        - 0.02427 * y**3
        + 0.72085 * y**4
        + 0.01979 * y**5
        - 0.77530 * y**6
        + 0.32999 * y**7
    )
    b_opt = (
        1.41338 * y
        + 2.28305 * y**2
        + 1.07233 * y**3
        - 5.38434 * y**4
        - 0.62251 * y**5
        + 5.30260 * y**6
        - 2.09002 * y**7
    )

    # UV: 3.3 <= x <= 8.0
    f_a = jnp.where(x >= 5.9, -0.04473 * (x - 5.9) ** 2 - 0.009779 * (x - 5.9) ** 3, 0.0)
    f_b = jnp.where(x >= 5.9, 0.2130 * (x - 5.9) ** 2 + 0.1207 * (x - 5.9) ** 3, 0.0)
    a_uv = 1.752 - 0.316 * x - 0.104 / ((x - 4.67) ** 2 + 0.341) + f_a
    b_uv = -3.090 + 1.825 * x + 1.206 / ((x - 4.62) ** 2 + 0.263) + f_b

    # Far-UV: 8.0 <= x <= 10.0 (CCM89 Table 4), held constant beyond x=10 --
    # tengri stops at CCM89's own fitted domain, matching the community-standard
    # `dust_extinction` package (CCM89's declared x_range is [0.3, 10.0]) and
    # CCM89 (1989) itself, which fits the far-UV branch for 8 <= x <= 10 only.
    a_fuv, b_fuv = _ccm89_far_uv_ab(x, 10.0)

    a = jnp.where(
        x < 1.1,
        a_ir,
        jnp.where(x < 3.3, a_opt, jnp.where(x < 8.0, a_uv, a_fuv)),
    )
    b = jnp.where(
        x < 1.1,
        b_ir,
        jnp.where(x < 3.3, b_opt, jnp.where(x < 8.0, b_uv, b_fuv)),
    )

    k = a + b / dust_Rv
    # Normalize by k(5500) to ensure k(5500) = 1.0 (#1731: pre-fix default dust_Rv=3.1 value 0.998850)
    # Compute k(5500) for the current dust_Rv value
    x_5500 = 1.0 / 0.55  # 5500 Å = 0.55 μm
    a_5500 = 1.0 + 0.17699 * (x_5500 - 1.82) - 0.50447 * (x_5500 - 1.82) ** 2
    b_5500 = 1.41338 * (x_5500 - 1.82) + 2.28305 * (x_5500 - 1.82) ** 2
    k_5500 = a_5500 + b_5500 / dust_Rv
    return jnp.clip(k / k_5500, 0.0)


@register_dust_law(
    "li08",
    citation="Li et al. 2008 (ApJ 685, 1046)",
    short_doc="Li et al. analytical flexible attenuation curve",
)
def li08(
    wavelength: jnp.ndarray,
    dust_c1: float = DEFAULT_DUST_C1,
    dust_c2: float = DEFAULT_DUST_C2,
    dust_c3: float = DEFAULT_DUST_C3,
    dust_c4: float = DEFAULT_DUST_C4,
) -> jnp.ndarray:
    """Li et al. (2008) analytical dust attenuation/extinction curve.

    A flexible 4-parameter analytical model that can reproduce MW, LMC,
    SMC, and Calzetti-like curves through a single functional form.
    The three terms represent a UV/optical continuum, a far-UV rise,
    and the 2175 Angstrom UV bump respectively.

    The normalized attenuation is (Li et al. 2008, Eq. 1)::

        A_lam/A_V = c1 / [(lam/0.08)^c2 + (0.08/lam)^c2 + c3]
                  + 233 * [1 - c1/(6.88^c2 + 0.145^c2 + c3) - c4/4.60]
                    / [(lam/0.046)^2 + (0.046/lam)^2 + 90]
                  + c4 / [(lam/0.2175)^2 + (0.2175/lam)^2 - 1.95]

    where lam is the wavelength in micron and c1-c4 are dimensionless.

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength grid in Angstrom.
    dust_c1 : float
        Continuum amplitude. Controls overall UV-optical shape. Default 14.4
        is the Li et al. (2008) Table 1 Milky Way (R_V=3.1) value.
    dust_c2 : float
        Continuum curvature. Higher values produce steeper UV rises. Default
        6.52 is the Li et al. (2008) Table 1 Milky Way (R_V=3.1) value.
    dust_c3 : float
        Continuum offset. Shifts the overall curve level. Default 2.04 is
        the Li et al. (2008) Table 1 Milky Way (R_V=3.1) value.
    dust_c4 : float
        UV bump amplitude at 2175 Angstrom. Set to 0 for bump-free. Default
        0.0519 is the Li et al. (2008) Table 1 Milky Way (R_V=3.1) value.

    Returns
    -------
    array, shape (n_wave,)
        Attenuation curve k(lambda), normalized to k(5500 A) = 1.

    Notes
    -----
    Templates for common curves (Li et al. 2008, Table 1):

    - **Calzetti**: c1=44.9, c2=7.56, c3=61.2, c4=0.0
    - **SMC**: c1=38.7, c2=3.83, c3=6.34, c4=0.0
    - **Milky Way (R_V=3.1)**: c1=14.4, c2=6.52, c3=2.04, c4=0.0519 (the default)
    - **LMC**: c1=4.47, c2=2.39, c3=-0.988, c4=0.0221

    References
    ----------
    Li, A., Liang, S. L., Kann, D. A., et al. 2008, ApJ, 685, 1046, Table 1
    """
    lam = wavelength / 1e4  # Angstrom -> micron

    # Term 1: UV/optical continuum
    t1 = dust_c1 / ((lam / 0.08) ** dust_c2 + (0.08 / lam) ** dust_c2 + dust_c3)

    # Normalization constant for term 2 (ensures A_V continuity)
    norm_c1 = dust_c1 / (6.88**dust_c2 + 0.145**dust_c2 + dust_c3)
    norm_c4 = dust_c4 / 4.60

    # Term 2: Far-UV rise
    t2 = 233.0 * (1.0 - norm_c1 - norm_c4) / ((lam / 0.046) ** 2 + (0.046 / lam) ** 2 + 90.0)

    # Term 3: 2175 Angstrom UV bump
    t3 = dust_c4 / ((lam / 0.2175) ** 2 + (0.2175 / lam) ** 2 - 1.95)

    a_lam_over_av = t1 + t2 + t3

    # Evaluate at V-band (5500 A = 0.55 um) for normalization to k(5500)=1
    lam_v = 0.55
    t1_v = dust_c1 / ((lam_v / 0.08) ** dust_c2 + (0.08 / lam_v) ** dust_c2 + dust_c3)
    t2_v = 233.0 * (1.0 - norm_c1 - norm_c4) / ((lam_v / 0.046) ** 2 + (0.046 / lam_v) ** 2 + 90.0)
    t3_v = dust_c4 / ((lam_v / 0.2175) ** 2 + (0.2175 / lam_v) ** 2 - 1.95)
    a_v_over_av = t1_v + t2_v + t3_v

    # Return k(lambda) = A_lambda/A_V normalized so k(5500 A) = 1
    return jnp.clip(a_lam_over_av / a_v_over_av, 0.0)


@register_dust_law(
    "salim",
    citation="Salim et al. 2018 (ApJ 859, 11)",
    short_doc="Salim et al. modified Calzetti (DSPS default)",
)
def salim(
    wavelength: jnp.ndarray,
    dust_bump_strength: float = DEFAULT_DUST_BUMP_STRENGTH,
    dust_delta: float = DEFAULT_DUST_DELTA,
) -> jnp.ndarray:
    """Salim et al. (2018) modified Calzetti law (DSPS/Zacharegkas+2025 default).

    Same functional form as :func:`kriek_conroy`; aliased here as the default
    Zacharegkas+2025 diffuse ISM attenuation law.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelengths. [Angstrom]
    dust_bump_strength : float
        Amplitude of the 2175 Angstrom UV bump. [dimensionless]
    dust_delta : float
        Power-law tilt relative to Calzetti slope. [dimensionless]

    Returns
    -------
    ndarray, shape (n_wave,)
        Attenuation curve k(lambda) normalized to k(5500 A) = 1.
        [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, uses only jnp primitives.

    **Gradient-safe**: yes, differentiable everywhere.

    This is the default attenuation law in DSPS and Zacharegkas+2025
    simulations. It combines Calzetti et al. (2000) optical/NIR continuum
    with Leitherer et al. (2002) UV extension, plus a variable 2175 Å bump
    and power-law tilt.
    """
    return kriek_conroy(
        wavelength,
        dust_bump_strength=dust_bump_strength,
        dust_delta=dust_delta,
    )


@register_dust_law(
    "leitherer02",
    citation="Leitherer et al. 2002 (ApJS 140, 303)",
    short_doc="Leitherer et al. UV starburst attenuation",
)
def leitherer02(
    wavelength: jnp.ndarray,
) -> jnp.ndarray:
    r"""Leitherer et al. (2002) UV starburst attenuation curve.

    Far-UV extension of the Calzetti (2000) law, valid 970-1800 Å.
    Uses R_V = 4.05 (same as Calzetti). For wavelengths outside the
    L02 range, falls back to Calzetti (2000).

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]

    Returns
    -------
    ndarray, shape (n_wave,)
        Attenuation curve k(λ), normalized to k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The reddening curve k'(λ) = A(λ)/E(B−V) follows:

    .. math::

        k'(\lambda) = 5.472 + 0.671x - 9.218 \times 10^{-3} x^2 + 2.620 \times 10^{-3} x^3

    where :math:`x = 1/\lambda` [μm⁻¹], valid for 970–1800 Å (0.097–0.18 μm).
    The final k(λ) = k'(λ) / R_V with R_V = 4.05.

    References
    ----------
    .. [1] C. Leitherer et al., "Global Far-Ultraviolet (912–1800 Å) Properties of
       Star-forming Galaxies," ApJS, 140, 303 (2002).
       https://doi.org/10.1086/342486
    """
    wave_um = wavelength / 1e4
    x = 1.0 / wave_um
    rv = 4.05

    # L02 polynomial (valid 0.097-0.18 um)
    k_l02 = 5.472 + 0.671 * x - 9.218e-3 * x**2 + 2.620e-3 * x**3

    # Calzetti UV polynomial (valid 0.12-0.63 um)
    k_uv = 2.659 * (-2.156 + 1.509 * x - 0.198 * x**2 + 0.011 * x**3) + rv

    # Calzetti IR polynomial (valid 0.63-2.2 um)
    k_ir = 2.659 * (-1.857 + 1.040 * x) + rv

    # Use L02 up to 1800 Å (full L02 range), Calzetti above.
    # Compare in Å (exact for clean integers) rather than wave_um <= 0.18:
    # the latter is platform-dependent at the boundary because 1800/1e4 is
    # not exactly representable in float64.
    k_calz = jnp.where(wave_um >= 0.63, k_ir, k_uv)
    k_prime = jnp.where(wavelength <= 1800.0, k_l02, k_calz)

    # The L02 polynomial is extended through the FUV to keep dust
    # attenuation defined across the full UV grid. CIGALE clips at
    # 912 Å on the assumption that H ionization handles Lyman-continuum
    # photons separately; tengri leaves the choice to the user.
    k = k_prime / rv
    # Normalize by k(5500) to ensure k(5500) = 1.0 (#1731: pre-fix value 0.999479)
    # Compute k(5500): at 5500 Å (0.55 μm), use UV formula (< 0.63)
    x_5500 = 1.0 / 0.55
    k_uv_5500 = 2.659 * (-2.156 + 1.509 * x_5500 - 0.198 * x_5500**2 + 0.011 * x_5500**3) + rv
    k_5500 = k_uv_5500 / rv
    return jnp.clip(k / k_5500, 0.0)


@register_dust_law(
    "noll09",
    citation="Noll et al. 2009 (A&A 507, 1793)",
    short_doc="Noll et al. modified Calzetti + L02 + bump + slope",
)
def noll09(
    wavelength: jnp.ndarray,
    dust_bump_strength: float = DEFAULT_DUST_BUMP_STRENGTH,
    dust_delta: float = DEFAULT_DUST_DELTA,
    dust_bump_x0: float = DEFAULT_DUST_BUMP_X0,
    dust_bump_gamma: float = DEFAULT_DUST_BUMP_GAMMA,
) -> jnp.ndarray:
    r"""Noll et al. (2009) modified Calzetti + L02 with UV bump + slope delta.

    This is the ``N09`` model from the ``dust_attenuation`` package.
    Uses Leitherer (2002) for λ < 1800 Å (0.18 µm) and Calzetti (2000) above.
    The modification order is: **(base + bump) × power_law**.

    This differs from ``kriek_conroy`` which does NOT use L02 and applies
    the bump AFTER the slope: ``base × power_law + bump``.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    dust_bump_strength : float
        Amplitude of 2175 Å UV bump (E_b). [dimensionless] Default: 0.0 (no bump).
    dust_delta : float
        Power-law slope modification. [dimensionless] Default: 0.0 (pure Calzetti+L02).
    dust_bump_x0 : float
        Central wavelength of UV bump. [μm] Default: 0.2175.
    dust_bump_gamma : float
        FWHM of UV bump. [μm] Default: 0.035.

    Returns
    -------
    ndarray, shape (n_wave,)
        Attenuation curve k(λ) = k'(λ) / R_V with R_V = 4.05. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The attenuation is:

    .. math::

        k(\lambda) = [k_{\rm L02+C00}(\lambda) + E_b D(\lambda; \lambda_0, \gamma)]
        \times \left(\frac{\lambda}{5500 \, \text{\AA}}\right)^\delta / R_V

    Normalization follows the ``dust_attenuation`` package convention: k(λ) = k'(λ)/R_V
    where R_V = 4.05 is fixed. This means k(V) is NOT exactly 1.0 when bump or slope
    modifications are applied.

    References
    ----------
    .. [1] S. Noll, D. Burgarella, E. Giovannoli, et al., "Analysis of galaxy
       spectral energy distributions from far-UV to far-IR with CIGALE: studying
       a SINGS test sample," A&A, 507, 1793 (2009).
       https://doi.org/10.1051/0004-6361/200912497
    """
    wave_um = wavelength / 1e4
    rv = 4.05

    # Base k'(lambda) = A(lambda)/E(B-V): L02 below 0.18 um, Calzetti above
    k_base = _calzetti_l02_kprime(wavelength)

    # UV bump (Drude profile)
    bump = dust_bump_strength * _drude_profile(wave_um, x0=dust_bump_x0, gamma=dust_bump_gamma)

    # Power law slope modification: (lambda / 0.55 um)^delta
    slope_mod = (wave_um / 0.55) ** dust_delta

    # N09 order: (base + bump) * slope_mod
    k_prime = (k_base + bump) * slope_mod

    # Normalize by fixed Rv (package convention, NOT by k_prime(V))
    k = k_prime / rv
    # Normalize by k(5500) to ensure k(5500) = 1.0 (#1731: pre-fix value 0.999479)
    # Compute k(5500): k_base(5500) uses UV formula since 5500 Å < 0.63 μm
    wave_5500 = jnp.asarray(5500.0)
    k_base_5500 = _calzetti_l02_kprime(wave_5500)
    bump_5500 = dust_bump_strength * _drude_profile(
        jnp.asarray(0.55), x0=dust_bump_x0, gamma=dust_bump_gamma
    )
    k_prime_5500 = (k_base_5500 + bump_5500) * 1.0  # slope_mod(5500) = 1 for any dust_delta
    k_5500 = k_prime_5500 / rv
    return jnp.clip(k / k_5500, 0.0)


def _sbl18_rv_mod(dust_delta: float, rv_cal: float = 4.05) -> float:
    r"""Delta-dependent R_V modifier for Salim, Boquien & Lee (2018) Eq. 4.

    This computes R_V,mod(δ), the effective total-to-selective extinction ratio for
    the modified Calzetti curve when a power-law slope modification δ is applied.
    The formula is specific to SBL18 and must not be reused for kriek_conroy or
    noll09, which fix R_V = R_V,Cal by their own papers and have no R_V,mod concept.

    Parameters
    ----------
    dust_delta : float
        Power-law slope modification exponent δ. [dimensionless]
    rv_cal : float, optional
        Calzetti R_V reference value. Default: 4.05 (Calzetti 2000).
        [dimensionless]

    Returns
    -------
    float
        R_V,mod(δ), the delta-dependent total-to-selective extinction ratio.
        [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The formula implements Eq. 4 of Salim, Boquien & Lee (2018):

    .. math::

        R_{V,\rm mod} = \frac{R_{V,\rm Cal}}{(R_{V,\rm Cal} + 1)
        \left(\frac{4400}{5500}\right)^\delta - R_{V,\rm Cal}}

    At δ = 0, this reduces to R_V,mod = R_V,Cal (the unmodified case).
    For δ ≠ 0, R_V,mod differs from R_V,Cal and must be used to normalize the UV
    bump term separately from the tilted base curve.

    References
    ----------
    .. [1] S. Salim, M. Boquien, and J. C. Lee, "Dust Attenuation Curves in the
       Local Universe: Demographics and New Laws for Star-forming Galaxies and
       High-redshift Analogs," ApJ, 859, 11 (2018). arXiv:1804.05850.
       https://doi.org/10.3847/1538-4357/aabf3c
    """
    # Eq. 4: R_V,mod = R_V,Cal / [(R_V,Cal + 1) * (4400/5500)^δ - R_V,Cal]
    wl_ratio_pow_delta = (4400.0 / 5500.0) ** dust_delta
    denominator = (rv_cal + 1.0) * wl_ratio_pow_delta - rv_cal
    return rv_cal / denominator


@register_dust_law(
    "salim_sbl18",
    citation="Salim et al. 2018 (ApJ 859, 11)",
    short_doc="Salim, Boquien & Lee modified Calzetti + L02",
)
def salim_sbl18(
    wavelength: jnp.ndarray,
    dust_bump_strength: float = DEFAULT_DUST_BUMP_STRENGTH,
    dust_delta: float = DEFAULT_DUST_DELTA,
    dust_bump_x0: float = DEFAULT_DUST_BUMP_X0,
    dust_bump_gamma: float = DEFAULT_DUST_BUMP_GAMMA,
) -> jnp.ndarray:
    r"""Salim, Boquien & Lee (2018) modified Calzetti + L02 with UV bump + slope.

    This is the ``SBL18`` model from the ``dust_attenuation`` package.
    Uses Leitherer (2002) for λ < 1800 Å (0.18 µm) and Calzetti (2000) above.
    The modification order is: **(base × power_law) + bump**.

    This differs from ``noll09`` and ``kriek_conroy``, which both apply:
    ``(base + bump) × power_law``. The SBL18 order applies the power-law tilt
    to the base curve only, then adds the untilted UV bump.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    dust_bump_strength : float
        Amplitude of 2175 Å UV bump (E_b). [dimensionless] Default: 0.0 (no bump).
    dust_delta : float
        Power-law slope modification. [dimensionless] Default: 0.0 (pure Calzetti+L02).
    dust_bump_x0 : float
        Central wavelength of UV bump. [μm] Default: 0.2175.
    dust_bump_gamma : float
        FWHM of UV bump. [μm] Default: 0.035.

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), with k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, implementation is safe under ``jax.jit`` and
    ``jax.grad`` via tracer dispatch.

    **Normalization:** The UV bump and tilted base are normalized by different
    divisors: R_V,Cal for the tilted base, and R_V,mod(δ) (Eq. 4) for the bump.
    This implements Salim, Boquien & Lee (2018) Eq. 3, correcting the pre-v0.12
    CIGALE method described in footnote 7, which used a single fixed R_V for
    both terms.

    The attenuation is built from Eq. 3 and Eq. 4. Eq. 3 gives k_mod before
    the k(5500) normalization:

    .. math::

        k_{\rm mod}(\lambda) = k_{\rm L02+C00}(\lambda)
        \left(\frac{R_{V,\rm mod}}{R_{V,\rm Cal}}\right)
        \left(\frac{\lambda}{5500 \, \text{\AA}}\right)^\delta
        + E_b D(\lambda; \lambda_0, \gamma)

    where the slope modification exponent is δ, and

    .. math::

        R_{V,\rm mod} = \frac{R_{V,\rm Cal}}{(R_{V,\rm Cal} + 1)
        \left(\frac{4400}{5500}\right)^\delta - R_{V,\rm Cal}}

    with R_V,Cal = 4.05 (Calzetti 2000). Dividing Eq. 3 by R_V,mod gives the form
    the code evaluates, ``k' = k_base * slope / R_V,Cal + bump / R_V,mod``: the
    R_V,mod factor on the tilted base cancels, leaving R_V,Cal as its divisor,
    while the bump keeps R_V,mod. The result is then divided by k'(5500) so that
    k(5500 Å) = 1.

    **Validity**: R_V,mod is well-defined for δ < 0.989; the denominator in Eq. 4
    passes through zero near δ ≈ 0.989. The declared prior Uniform(-1.0, 0.4) is safe.

    References
    ----------
    .. [1] S. Salim, M. Boquien, and J. C. Lee, "Dust Attenuation Curves in the
       Local Universe: Demographics and New Laws for Star-forming Galaxies and
       High-redshift Analogs," ApJ, 859, 11 (2018). arXiv:1804.05850.
       https://doi.org/10.3847/1538-4357/aabf3c
    """
    wave_um = wavelength / 1e4
    rv = 4.05
    rv_mod = _sbl18_rv_mod(dust_delta, rv_cal=rv)

    # Base k'(lambda): L02 below 0.18 um, Calzetti above
    k_base = _calzetti_l02_kprime(wavelength)

    # UV bump (Drude profile)
    bump = dust_bump_strength * _drude_profile(wave_um, x0=dust_bump_x0, gamma=dust_bump_gamma)

    # Power law slope modification
    slope_mod = (wave_um / 0.55) ** dust_delta

    # SBL18 order (Eq. 3): normalize tilted base by R_V,Cal and bump by R_V,mod(δ)
    k_prime = k_base * slope_mod / rv + bump / rv_mod

    # Normalize by k(5500) to ensure k(5500) = 1.0 (#1731: pre-fix value 0.999479)
    # Compute k(5500): k_base(5500) uses UV formula since 5500 Å < 0.63 μm
    wave_5500 = jnp.asarray(5500.0)
    k_base_5500 = _calzetti_l02_kprime(wave_5500)
    bump_5500 = dust_bump_strength * _drude_profile(
        jnp.asarray(0.55), x0=dust_bump_x0, gamma=dust_bump_gamma
    )
    k_prime_5500 = (
        k_base_5500 * 1.0 / rv + bump_5500 / rv_mod
    )  # slope_mod(5500) = 1 for any dust_delta
    return jnp.clip(k_prime / k_prime_5500, 0.0)


#: TEA bump-skewness constant :math:`s_{\rm UV}` (Faucher & Blanton 2024, Eq. 3).
_TEA_S_UV = 6.95


@register_dust_law(
    "tea",
    citation="Faucher & Blanton 2024 (ApJ 977, 164), Eq. 3",
    short_doc="THEMIS Effective Attenuation: power law plus skewed UV bump (NIHAO-SKIRT)",
)
def tea(
    wavelength: jnp.ndarray,
    *,
    dust_tea_slope: float,
    dust_tea_bump: float,
) -> jnp.ndarray:
    r"""THEMIS Effective Attenuation (TEA) curve of Faucher & Blanton (2024).

    Eq. 3 of the paper divided by :math:`A_V`, which is the overall scale (the
    attenuation optical depth the dust model multiplies this curve by). Both
    parameters are required: TEA has no default curve.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    dust_tea_slope : float
        Power-law slope :math:`p` (the paper's prior is :math:`[-5, 0]`).
        [dimensionless]
    dust_tea_bump : float
        UV-bump strength in units of the overall scale, :math:`b_{\rm UV}/A_V`.
        [dimensionless]

    Returns
    -------
    ndarray, shape (n_wave,)
        :math:`k(\lambda) = A_\lambda / A_V`. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    Implements Eq. 3 of Faucher & Blanton (2024) [1]_:

    .. math::

        \frac{A_\lambda}{A_V} = \left(\frac{\lambda}{5500\,{\rm \AA}}\right)^{p}
        + \frac{b_{\rm UV}}{A_V}\left\{\left[1 + {\rm erf}(s_{\rm UV} f_1)\right]
        \left(1 + (6 f_1)^2\right)^{-3/2}
        - \frac{1}{4}\left(\frac{f_2^5}{f_2^4 + 1} - f_2\right)\right\},

    with :math:`f_1 = \log_{10}\lambda - 3.312`, :math:`f_2 = 16(\log_{10}\lambda - 3.285)`,
    :math:`\lambda` in Å and :math:`s_{\rm UV} = 6.95`. :math:`A_V` is the V-band
    attenuation of the power-law term alone, so :math:`k(5500\,{\rm \AA}) = 1` only
    when the bump is off; the bump term extends redward of 5500 Å.

    The last term is written with :math:`-f_2`. The equation as typeset in
    arXiv:2401.11007v1 has :math:`+f_2`, which makes the term grow without bound
    (negative attenuation redward of the bump). The paper's description of that term
    (attenuation added to the bump and removed just blueward of it) and its figure of
    TEA curves (A_V = 1, p = -0.8, b_UV = 1: peak 3.40 near log10(lambda) = 3.335,
    0.65 at 10^4 Å, all curves meeting at 10^3 Å) are reproduced only by
    :math:`-f_2`, which this implements.

    References
    ----------
    .. [1] N. Faucher and M. R. Blanton, "A Dust Attenuation Model Inspired by the
       NIHAO-SKIRT-Catalog," ApJ, 977, 164 (2024). arXiv:2401.11007.
       https://doi.org/10.3847/1538-4357/ad9334
    """
    log_lam = jnp.log10(wavelength)
    f1 = log_lam - 3.312
    f2 = 16.0 * (log_lam - 3.285)
    bump = (1.0 + _erf(_TEA_S_UV * f1)) * (1.0 + (6.0 * f1) ** 2) ** -1.5 - 0.25 * (
        f2**5 / (f2**4 + 1.0) - f2
    )
    return (wavelength / 5500.0) ** dust_tea_slope + dust_tea_bump * bump


# The three tables below are the output of
# ``scripts/fit_narayanan2018_medians.py``, which fits the Kriek & Conroy
# (2013) form to ``data/attenuation/narayanan2018_median_curves.dat`` -- the
# Narayanan et al. (2018) published medians, repackaged with attribution. Rerun
# that script to reproduce every digit; it also writes
# ``data/attenuation/narayanan2018_kc13_fits.json``, which
# ``tests/regression/bug/test_bug_2199_narayanan_z_redshift.py`` reads back to
# check this hand-copy against it.

#: Redshifts at which Narayanan et al. (2018) publish a median attenuation curve.
_NARAYANAN_Z_NODES = host_array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

#: Kriek & Conroy (2013) slope :math:`\delta` fitted to each published median.
#: Full precision, so that this table and the JSON the script writes are the
#: same numbers and a golden pinned against either holds against both.
_NARAYANAN_DELTA = host_array(
    [
        -0.5555790140809852,
        -0.2910618326689639,
        -0.4655455976558615,
        -0.38570378510780945,
        -0.32995141823672564,
        0.13785066855951653,
        0.07950863548914745,
    ]
)

#: Multiplier on the KC13 bump amplitude fitted to each published median. The
#: implied :math:`E_b = m\,(0.85 - 1.9\,\delta)` is 6.36, 2.77, 5.08, 5.36,
#: 5.37, 1.98, 1.96 at z = 0 to 6.
_NARAYANAN_BUMP_STRENGTH = host_array(
    [
        3.336277843127103,
        1.9767528352381496,
        2.926977165512936,
        3.389079602445048,
        3.6339238083055148,
        3.3729209110204086,
        2.809597222823232,
    ]
)


@register_dust_law(
    "narayanan_z",
    citation="Narayanan et al. 2018 (ApJ 869, 70)",
    short_doc="Narayanan et al. z-dependent attenuation (MUFASA)",
)
def narayanan_z(
    wavelength: jnp.ndarray,
    redshift: float = 0.0,
) -> jnp.ndarray:
    r"""Narayanan+2018 redshift-dependent attenuation.

    Evaluates the Kriek & Conroy (2013) curve [2]_ at slope and bump values
    interpolated in redshift from a table fitted to the median attenuation
    curves Narayanan et al. (2018) [1]_ publish for their 25 Mpc MUFASA
    cosmological radiative-transfer run. The curve gets grayer with redshift,
    which is the trend the paper reports in its Section 5.1.

    Redshift is the **only** knob. This law *is* the published median at z; a
    slope or bump of your own is a different model, and it is
    :func:`kriek_conroy`, which takes exactly those two parameters. The grammar
    refuses ``dust_delta`` and ``dust_bump_strength`` on this law and says so.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    redshift : float
        Galaxy redshift. [dimensionless] Default: 0.0. Supplied by the model,
        not by the ``dust_attenuation`` group.

    Returns
    -------
    ndarray, shape (n_wave,)
        Attenuation curve k(λ), normalized to k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    **Gradient-safe**: yes, and continuous in ``redshift``: the table is read
    with ``jnp.interp``, which is piecewise linear. The gradient is
    **identically zero above z = 6 and below z = 0**, where the end node is
    held rather than extrapolated, so a photometric-redshift fit that wanders
    past z = 6 gets no curve-shape information from this law there; and it is
    discontinuous in the second derivative at the seven integer nodes.

    .. math::

        k(\lambda, z) = k_{\rm KC13}\bigl(\lambda;\ \delta(z),\ m(z)\bigr),

    where :math:`\delta(z)` and :math:`m(z)` are linear interpolations of the
    module tables ``_NARAYANAN_DELTA`` and ``_NARAYANAN_BUMP_STRENGTH`` in
    :math:`z` [dimensionless], :math:`k_{\rm KC13}` is :func:`kriek_conroy`,
    and :math:`m` multiplies that curve's bump amplitude
    :math:`E_b = 0.85 - 1.9\,\delta`. Outside :math:`0 \le z \le 6` the table
    is held at its end node rather than extrapolated.

    **Approximation**: the Kriek & Conroy form fitted to published median
    curves, not a formula the paper states. Narayanan et al. (2018) give the
    redshift dependence as median curves (their Figure 9) and publish them at
    the data URL below; ``scripts/fit_narayanan2018_medians.py`` fits three
    parameters per redshift (:math:`\delta`, the bump multiplier and a
    normalization) to the repackaged copy at
    ``data/attenuation/narayanan2018_median_curves.dat``, and every number in
    the tables above comes from that fit. Residual rms over the fit window
    1250 Å to 1 μm is 0.018, 0.024, 0.014, 0.011, 0.012, 0.019 and 0.010 at
    z = 0 to 6, against curves of order unity there, so the form reproduces the
    medians to a few percent and no better. Valid over
    :math:`0 \le z \le 6` and 1250 Å to 1 μm; blueward of 1250 Å the Calzetti
    (2000) baseline the KC13 form tilts is itself an extrapolation, and the
    fit excludes that region.

    The published curves are normalized by the 3000 Å optical depth rather than
    by A_V, so each fit carries a free normalization; that factor is *not*
    applied here, because this function returns k(5500 Å) = 1 like every other
    registered law and the overall depth is the model's ``dust_tau_v``.

    References
    ----------
    .. [1] D. Narayanan, C. Conroy, R. Davé, B. D. Johnson and G. Popping,
       "A Theory for the Variation of Dust Attenuation Laws in Galaxies,"
       ApJ, 869, 70 (2018). arXiv:1805.06905.
       https://doi.org/10.3847/1538-4357/aaed25
       Median curves: https://bitbucket.org/desika/narayanan_attenuation_laws/
    .. [2] M. Kriek and C. Conroy, "The Dust Attenuation Law in Distant
       Galaxies: Evidence for Variation with Spectral Type," ApJL, 775, L16
       (2013). https://doi.org/10.1088/2041-8205/775/1/L16
    """
    # ``jnp.interp`` holds the end node outside the tabulated range, which is
    # the clip to 0 <= z <= 6 the fit range calls for; no separate clip.
    z = jnp.asarray(redshift)
    delta_z = jnp.interp(z, device_table(_NARAYANAN_Z_NODES), device_table(_NARAYANAN_DELTA))
    bump_z = jnp.interp(
        z, device_table(_NARAYANAN_Z_NODES), device_table(_NARAYANAN_BUMP_STRENGTH)
    )
    return kriek_conroy(wavelength, dust_delta=delta_z, dust_bump_strength=bump_z)


#: Redshifts where ``narayanan_z``'s curve changes slope (the table nodes). A
#: build-time table over redshift puts a node on each, so the interpolant between
#: nodes sees only the smooth part. See :func:`law_redshift_breakpoints`.
narayanan_z.redshift_breakpoints = tuple(float(z) for z in _NARAYANAN_Z_NODES)


@register_dust_law(
    "conroy2010",
    citation="Conroy, Schiminovich & Blanton 2010 (ApJ 718, 184)",
    short_doc="Conroy+10 CCM89 with scalable 2175 Å bump (FSPS dust_type=1)",
)
def conroy2010(
    wavelength: jnp.ndarray,
    dust_Rv: float = DEFAULT_DUST_RV,
    dust_bump_strength: float = CONROY2010_BUMP_STRENGTH_DEFAULT,
) -> jnp.ndarray:
    r"""Conroy+2010 CCM89 attenuation with scalable 2175 Å bump (FSPS dust_type=1).

    Cardelli, Clayton & Mathis (1989) Milky Way extinction curve with the 2175 Å UV
    bump amplitude scaled by a free parameter. This matches FSPS's dust_type=1 when
    ``dust_bump_strength=1.0`` (full CCM89 bump) and allows weakening or removing the
    bump by setting ``dust_bump_strength < 1.0``.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    dust_Rv : float
        Total-to-selective extinction ratio. [dimensionless] Default: 3.1.
    dust_bump_strength : float
        Scaling factor for the 2175 Å UV bump amplitude. 1.0 = unmodified CCM89,
        0.0 = no bump. [dimensionless] Default: 1.0.

    Returns
    -------
    ndarray, shape (n_wave,)
        Extinction curve A(λ)/A(V) normalized to k(5500 Å) = 1. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    **Near-identity at full strength:** At ``dust_bump_strength=1.0`` (the default)
    this recovers the unmodified Cardelli, Clayton & Mathis (1989) Drude/polynomial
    coefficients, but is **not** bit-identical to :func:`cardelli`: FSPS's
    ``attn_curve.f90`` (dust_type=1) applies the near-UV continuity correction
    below unconditionally, including at ``dust_bump_strength=1``, where the CCM89
    optical polynomial and near-UV Drude profile already fail to meet exactly at
    :math:`x=3.3\,\mu\mathrm{m}^{-1}` (:math:`k_{\rm opt}(3.3) - k_{\rm uv}(3.3)
    = -1.80\times 10^{-4}` at :math:`R_V=3.1`). :func:`cardelli` has no such
    correction, so the two curves differ by up to :math:`\sim 2\times 10^{-4}`
    (relative :math:`\sim 1\times 10^{-4}`) near :math:`x=3.3\,\mu\mathrm{m}^{-1}`,
    even at ``dust_bump_strength=1.0``. This reproduces FSPS's published behavior
    deliberately (attn_curve.f90 applies ``hack`` for every ``uvb``, not only
    ``uvb != 1``).

    The UV branch (3.3 ≤ x ≤ 8 μm⁻¹) of CCM89 is modified by scaling the two
    Drude profile coefficients:

    .. math::

        a(x) = 1.752 - 0.316x - 0.104 \cdot s/((x-4.67)^2+0.341) + F_a(x)

        b(x) = -3.090 + 1.825x + 1.206 \cdot s/((x-4.62)^2+0.263) + F_b(x)

    where :math:`s = {\tt dust\_bump\_strength}` scales only the Drude bump terms
    (0.104 and 1.206), leaving the polynomial continuum and far-UV corrections unchanged.
    At :math:`s=1`, this recovers the exact CCM89 extinction law. At :math:`s=0`,
    the 2175 Å feature is suppressed while the overall UV slope remains CCM89-like.

    **Continuity correction and its residual steps for** :math:`s \neq 1`: the
    near-UV/optical junction correction (``hack`` in ``attn_curve.f90``) is defined
    on the near-UV segment :math:`3.3 \le x < 5.9\,\mu\mathrm{m}^{-1}` only; the
    adjoining mid-UV segment (:math:`5.9 \le x < 8.0\,\mu\mathrm{m}^{-1}`) carries
    no such term in FSPS. Two residual discontinuities are therefore properties of
    the published FSPS dust_type=1 form for :math:`s \neq 1`, reproduced here
    deliberately rather than smoothed away:

    - At :math:`x=5.9\,\mu\mathrm{m}^{-1}`: a step of size
      :math:`(3.3/5.9)^6 \cdot \Delta \approx 0.0306\,\Delta`, where
      :math:`\Delta = k_{\rm opt}(3.3) - k_{\rm uv}(3.3; s)` is the same
      near-UV/optical mismatch corrected at :math:`x=3.3`.
    - At :math:`x=8\,\mu\mathrm{m}^{-1}`: the far-UV polynomial (CCM89 Table 4)
      carries no bump-strength scaling of its own (an implicit :math:`s=1`
      continuation), so its junction with the scaled mid-UV segment also steps;
      :math:`\approx 0.7\%` of :math:`k` for :math:`s=0` at :math:`R_V=3.1`.

    **Far-UV domain (x > 10):** unlike :func:`cardelli`, which stops at CCM89's
    own fitted range, this evaluates the far-UV cubic out to
    :math:`x=12\,\mu\mathrm{m}^{-1}` (:math:`\lambda \approx 833` Å) before
    holding it constant, matching FSPS's ``attn_curve.f90`` (``mwdindex(6)``)
    exactly; the two curves therefore differ below 1000 Å even at bump
    strength 1.

    References
    ----------
    .. [1] D. E. Cardelli, G. C. Clayton, and J. S. Mathis, "The Relationship
       between Infrared, Optical, and Ultraviolet Extinction," ApJ, 345, 245 (1989).
       https://doi.org/10.1086/167900

    .. [2] C. Conroy, D. Schiminovich, and M. R. Blanton, "Dust Attenuation in
       Disk-dominated Galaxies: Evidence for the 2175 Å Dust Feature," ApJ, 718,
       184 (2010). arXiv:1003.2202.
       https://doi.org/10.1088/0004-637X/718/1/184
    """
    wave_um = wavelength / 1e4
    x = 1.0 / wave_um

    # IR: 0.3 <= x <= 1.1
    a_ir = 0.574 * x**1.61
    b_ir = -0.527 * x**1.61

    # Optical: 1.1 <= x <= 3.3
    y = x - 1.82
    a_opt = (
        1.0
        + 0.17699 * y
        - 0.50447 * y**2
        - 0.02427 * y**3
        + 0.72085 * y**4
        + 0.01979 * y**5
        - 0.77530 * y**6
        + 0.32999 * y**7
    )
    b_opt = (
        1.41338 * y
        + 2.28305 * y**2
        + 1.07233 * y**3
        - 5.38434 * y**4
        - 0.62251 * y**5
        + 5.30260 * y**6
        - 2.09002 * y**7
    )

    # UV: 3.3 <= x <= 8.0 with scaled bump strength
    # FSPS continuity hack (attn_curve.f90 lines 61-76): applies a correction term
    # on the near-UV segment only (3.3 <= x < 5.9, tmp(mwdindex(4):mwdindex(3)))
    # to smooth the discontinuity caused by variable UVB strength. The Drude
    # profile's amplitude scales with dust_bump_strength, creating a step at the
    # optical/UV boundary when bump_strength != 1.0. This correction vanishes at
    # the boundary (x=3.3); the mid-UV segment (5.9 <= x < 8.0) carries no such
    # term in FSPS, so a residual step of size (3.3/5.9)^6 * hack_amplitude
    # remains at x=5.9 for bump_strength != 1.0 -- this is the published FSPS
    # dust_type=1 form, reproduced deliberately (see Notes).
    f_a = jnp.where(x >= 5.9, -0.04473 * (x - 5.9) ** 2 - 0.009779 * (x - 5.9) ** 3, 0.0)
    f_b = jnp.where(x >= 5.9, 0.2130 * (x - 5.9) ** 2 + 0.1207 * (x - 5.9) ** 3, 0.0)
    # Scale only the Drude bump terms: 0.104 and 1.206
    a_uv = 1.752 - 0.316 * x - 0.104 * dust_bump_strength / ((x - 4.67) ** 2 + 0.341) + f_a
    b_uv = -3.090 + 1.825 * x + 1.206 * dust_bump_strength / ((x - 4.62) ** 2 + 0.263) + f_b

    # Compute the discontinuity at x=3.3 boundary
    x_boundary = 3.3
    y_boundary = x_boundary - 1.82
    a_opt_boundary = (
        1.0
        + 0.17699 * y_boundary
        - 0.50447 * y_boundary**2
        - 0.02427 * y_boundary**3
        + 0.72085 * y_boundary**4
        + 0.01979 * y_boundary**5
        - 0.77530 * y_boundary**6
        + 0.32999 * y_boundary**7
    )
    b_opt_boundary = (
        1.41338 * y_boundary
        + 2.28305 * y_boundary**2
        + 1.07233 * y_boundary**3
        - 5.38434 * y_boundary**4
        - 0.62251 * y_boundary**5
        + 5.30260 * y_boundary**6
        - 2.09002 * y_boundary**7
    )
    k_opt_at_boundary = a_opt_boundary + b_opt_boundary / dust_Rv

    a_uv_boundary = (
        1.752
        - 0.316 * x_boundary
        - 0.104 * dust_bump_strength / ((x_boundary - 4.67) ** 2 + 0.341)
    )
    b_uv_boundary = (
        -3.090
        + 1.825 * x_boundary
        + 1.206 * dust_bump_strength / ((x_boundary - 4.62) ** 2 + 0.263)
    )
    k_uv_at_boundary = a_uv_boundary + b_uv_boundary / dust_Rv

    # Apply hack term: smoothly correct the discontinuity from boundary to large x
    hack_term = (x_boundary / jnp.clip(x, x_boundary, jnp.inf)) ** 6 * (
        k_opt_at_boundary - k_uv_at_boundary
    )

    # Far-UV: 8.0 <= x <= 12.0, held constant beyond x=12 -- FSPS's
    # attn_curve.f90 evaluates this same CCM89 cubic out to x=12 (mwdindex(6),
    # sps_setup.f90) before holding it constant, beyond CCM89's own 8-10 fit;
    # conroy2010 is labeled as the FSPS dust_type=1 form, so it matches FSPS
    # exactly here rather than stopping at CCM89's fitted domain like cardelli.
    a_fuv, b_fuv = _ccm89_far_uv_ab(x, 12.0)

    a = jnp.where(
        x < 1.1,
        a_ir,
        jnp.where(x < 3.3, a_opt, jnp.where(x < 8.0, a_uv, a_fuv)),
    )
    b = jnp.where(
        x < 1.1,
        b_ir,
        jnp.where(x < 3.3, b_opt, jnp.where(x < 8.0, b_uv, b_fuv)),
    )

    k = a + b / dust_Rv
    # Add continuity correction to the near-UV segment only (attn_curve.f90
    # applies `hack` on tmp(mwdindex(4):mwdindex(3)), i.e. 3.3 <= x < 5.9; the
    # mid-UV segment 5.9 <= x < 8.0 carries no such term).
    k = k + jnp.where((x >= 3.3) & (x < 5.9), hack_term, 0.0)
    # Normalize by k(5500) to ensure k(5500) = 1.0
    # Compute k(5500) for the current dust_Rv and dust_bump_strength values
    x_5500 = 1.0 / 0.55  # 5500 Å = 0.55 μm
    a_5500 = 1.0 + 0.17699 * (x_5500 - 1.82) - 0.50447 * (x_5500 - 1.82) ** 2
    b_5500 = 1.41338 * (x_5500 - 1.82) + 2.28305 * (x_5500 - 1.82) ** 2
    k_5500 = a_5500 + b_5500 / dust_Rv
    return jnp.clip(k / k_5500, 0.0)


# ── Two-component dust model ──────────────────────────────────────


from tengri.components.dust._apply import (
    _TWO_COMPONENT_LAW_PARAMS as _TWO_COMPONENT_LAW_PARAMS,
    TWO_COMPONENT_OVERRIDE_KEYS as TWO_COMPONENT_OVERRIDE_KEYS,
    apply_lyman_cutoff as apply_lyman_cutoff,
    merge_neb_screen_live_overrides as merge_neb_screen_live_overrides,
    resolve_bc_diff_law_params as resolve_bc_diff_law_params,
    single_component_dust as single_component_dust,
    single_component_dust_fast as single_component_dust_fast,
    two_component_dust as two_component_dust,
    two_component_dust_fast as two_component_dust_fast,
    two_component_dust_separable as two_component_dust_separable,
    two_component_interval_transmission as two_component_interval_transmission,
)


def wg00_shell(
    wavelength: jnp.ndarray,
    tau_v: float,
    law: str = "cardelli",
    **law_params,
) -> jnp.ndarray:
    r"""Witt & Gordon (2000) SHELL geometry: foreground screen.

    The simplest geometry: a uniform dust slab in front of all stars.
    Transmission is the standard Beer-Lambert law.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    tau_v : float
        V-band optical depth (at 5500 Å). [dimensionless]
    law : str
        Underlying extinction curve name. Default: "cardelli" (MW).
    **law_params
        Passed to the extinction curve function (e.g., ``dust_Rv``).

    Returns
    -------
    ndarray, shape (n_wave,)
        Transmission T(λ) in [0, 1]. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    **Gradient-safe**: yes, differentiable everywhere.

    The transmission is:

    .. math::

        T(\lambda) = \exp[-\tau_V k(\lambda)]

    This is identical to ``single_component_dust`` with ``f_obscuration=0``
    and is included for completeness alongside the CLOUDY and DUSTY models.

    References
    ----------
    .. [1] A. N. Witt and K. D. Gordon, "Multiple Scattering in Clumpy Media.
       II. Galactic Environments," ApJ, 528, 799 (2000).
       https://doi.org/10.1086/308197
    """
    reject_unread_law_kwargs(law_params, (law,), "wg00_shell")
    k = resolve_dust_law(law)(wavelength, **select_law_kwargs(law, law_params))
    return jnp.exp(-tau_v * k)


def wg00_cloudy(
    wavelength: jnp.ndarray,
    tau_v: float,
    law: str = "cardelli",
    **law_params,
) -> jnp.ndarray:
    r"""Witt & Gordon (2000) CLOUDY dust geometry: homogeneous dust-star mix.

    Stars and dust are uniformly mixed throughout a slab of total V-band optical depth.
    The analytic solution integrates radiative transfer, producing a wavelength-dependent
    transmission that is grayer (less wavelength-dependent) than a foreground screen.
    Realistic for galaxies with well-mixed ISM (e.g., starburst regions).

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    tau_v : float
        Total V-band optical depth through the slab. [dimensionless]
    law : str, optional
        Underlying attenuation curve name, from ``DUST_LAWS`` registry. Default: "cardelli" (MW).
    **law_params
        Keyword arguments passed to the attenuation curve function (e.g., ``dust_Rv``).

    Returns
    -------
    ndarray, shape (n_wave,)
        Transmission T(λ) ∈ [0, 1]. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives, with numerically stable
    Taylor expansion for small optical depth.

    **Gradient-safe**: yes, differentiable everywhere via smooth blending between exact
    and Taylor regimes.

    The transmission for a homogeneous slab is:

    .. math::

        T(\lambda) = \frac{1 - \exp[-\tau_V \, k(\lambda)]}{\tau_V \, k(\lambda)}

    where :math:`k(\lambda)` is the normalized attenuation curve. This follows the solution
    of radiative transfer in a uniform dust-star slab (Natta & Panagia 1984, Section 3.1;
    Calzetti et al. 1994).

    **Limiting behavior**: At low optical depth (:math:`\tau_V k \ll 1`), :math:`T \to 1`
    (transparent). At high optical depth, :math:`T \approx 1/(\tau_V k)`, producing
    a grayer (less wavelength-dependent) effective attenuation than the foreground screen
    because stars near the observer-facing side suffer less extinction.

    **Numerical stability**: Uses a Taylor expansion (correct to order :math:`\tau^3`)
    for :math:`\tau_V k < 10^{-4}` to avoid division-by-zero, preserving gradients throughout.

    **Approximation**: The analytic solution assumes pure absorption (zero scattering).
    Witt & Gordon (2000) Monte Carlo simulations including scattering find the effective
    attenuation is slightly grayer still. The analytic form captures the dominant geometric
    effect and is widely used in SED fitting codes (e.g., Synthesizer, CIGALE).

    References
    ----------
    .. [1] A. Natta and N. Panagia, "Extinction in inhomogeneous clouds," ApJ, 287, 228 (1984).
       https://doi.org/10.1086/162681

    .. [2] D. Calzetti, A. L. Kinney, and T. Storchi-Bergmann, "Dust Extinction of the Stellar
       Continua in Starburst Galaxies: The Ultraviolet and Optical Extinction Law,"
       ApJ, 429, 582 (1994). https://doi.org/10.1086/174346

    .. [3] A. N. Witt and K. D. Gordon, "Multiple Scattering in Clumpy Media. II. Galactic
       Environments," ApJ, 528, 799 (2000). Section 3.2, "homogeneous" model.
       https://doi.org/10.1086/308197
    """
    reject_unread_law_kwargs(law_params, (law,), "wg00_cloudy")
    k = resolve_dust_law(law)(wavelength, **select_law_kwargs(law, law_params))
    tau_k = tau_v * k

    # Numerically stable: for small tau_k, use Taylor expansion
    # (1 - exp(-x)) / x -> 1 - x/2 + x^2/6 - ... for x -> 0
    # Switch at |x| < 1e-4 to avoid loss of precision
    # Use jnp.maximum (not jnp.where) so the gradient of ratio w.r.t. tau_k stays
    # connected when tau_k is small: jnp.where with a constant fallback gives zero
    # gradient in the masked branch, producing dead gradients near tau_k=0.
    ratio = (1.0 - jnp.exp(-jnp.maximum(tau_k, 1e-10))) / jnp.maximum(tau_k, 1e-10)
    # Taylor expansion for small tau_k: correct gradient throughout [0, 1e-4]
    taylor = 1.0 - tau_k / 2.0 + tau_k**2 / 6.0
    return jnp.where(tau_k > 1e-4, ratio, taylor)


def wg00_dusty(
    wavelength: jnp.ndarray,
    tau_v: float,
    law: str = "cardelli",
    n_clumps: float = 10.0,
    **law_params,
) -> jnp.ndarray:
    r"""Witt & Gordon (2000) DUSTY geometry: clumpy two-phase medium.

    The ISM is modeled as ``n_clumps`` identical clumps, each with
    optical depth ``tau_clump = tau_V / n_clumps``, distributed along
    random sightlines (Natta & Panagia 1984; Hobson & Padman 1993).
    The probability of a photon traversing N clumps follows a Poisson
    distribution, giving the mean transmission.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid. [Å]
    tau_v : float
        Total V-band optical depth (= ``n_clumps × tau_clump``). [dimensionless]
    law : str
        Underlying extinction curve name. Default: "cardelli" (MW).
    n_clumps : float
        Mean number of clumps along a sightline. [dimensionless] Default: 10.0.
        Higher values approach the homogeneous limit. Typical range: 1–40.
    **law_params
        Passed to the extinction curve function (e.g., ``dust_Rv``).

    Returns
    -------
    ndarray, shape (n_wave,)
        Transmission T(λ) in [0, 1]. [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    **Gradient-safe**: yes, differentiable everywhere.

    The transmission is:

    .. math::

        T(\lambda) = \exp[-n_{\rm clumps} (1 - \exp[-\tau_{\rm clump} \, k(\lambda)])]

    where :math:`\tau_{\rm clump} = \tau_V / n_{\rm clumps}`.

    This produces the *grayest* (least wavelength-dependent) effective attenuation
    of the three WG00 geometries because photons preferentially escape through
    low-column channels between clumps.

    **Limiting behavior:**

    - :math:`n_{\rm clumps} \to \infty` (fixed :math:`\tau_V`): recovers the homogeneous slab.
    - :math:`n_{\rm clumps} = 1`: single clump with Poisson averaging.
    - :math:`\tau_V = 0`: T = 1 (transparent), regardless of n_clumps.

    References
    ----------
    .. [1] A. Natta and N. Panagia, "Extinction in Inhomogeneous Clouds,"
       ApJ, 287, 228 (1984). https://doi.org/10.1086/162681

    .. [2] M. P. Hobson and L. Padman, "Radiative transfer in a clumpy medium - II. The mega-grains
       approximation for two-phase models," MNRAS, 264, 161 (1993).
       https://doi.org/10.1093/mnras/264.1.161

    .. [3] A. N. Witt and K. D. Gordon, "Multiple Scattering in Clumpy Media.
       II. Galactic Environments," ApJ, 528, 799 (2000).
       https://doi.org/10.1086/308197
    """
    reject_unread_law_kwargs(law_params, (law,), "wg00_dusty")
    k = resolve_dust_law(law)(wavelength, **select_law_kwargs(law, law_params))
    tau_clump = tau_v / jnp.maximum(n_clumps, 1e-10)
    return jnp.exp(-n_clumps * (1.0 - jnp.exp(-tau_clump * k)))


# ── Dust-to-gas ratio scaling ─────────────────────────────────────


def dust_to_gas_scaling_remy_ruyer(logzsol: float) -> float:
    r"""Metallicity-dependent dust-to-gas ratio scaling (Rémy-Ruyer+2014).

    Returns multiplicative factor for dust optical depths relative to solar.
    Broken power law: linear above 0.1 Z_sun, quadratic below.

    Parameters
    ----------
    logzsol : float
        log10(Z / Z_sun). [dimensionless]

    Returns
    -------
    float
        D/G ratio relative to solar (1.0 at solar metallicity). [dimensionless]

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    The scaling is a broken power law:

    .. math::

        \text{D/G} = \begin{cases}
        (Z/Z_{\odot})^2 \times 0.1 & (Z/Z_{\odot}) \leq 0.1 \\
        (Z/Z_{\odot}) & (Z/Z_{\odot}) > 0.1
        \end{cases}

    References
    ----------
    .. [1] A. Rémy-Ruyer, S. C. Madden, F. Galliano, et al., "Gas-to-dust mass ratios in local
       galaxies over a 2 dex metallicity range," A&A, 563, A31 (2014).
       https://doi.org/10.1051/0004-6361/201322803
    """
    z_ratio = 10.0**logzsol
    scaling = jnp.where(
        z_ratio > 0.1,
        z_ratio,
        0.1 * (z_ratio / 0.1) ** 2.0,
    )
    return scaling


# ── Grain model dust attenuation laws (DBP90, WD01, D03, ZDA04, C11, J13, HD23, Y24) ──
# Precomputed at module import from dust_extinction (astropy-affiliated).
# Stored as numpy constants; JAX functions use jnp.interp for JIT compatibility.


def _precompute_grain_curve(model_cls: type, submodel: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a grain model and return wavelength [Å] + k(λ) arrays.

    Parameters
    ----------
    model_cls : type
        Class from ``dust_extinction.grain_models``.
    submodel : str
        Submodel key (e.g. ``"SMCBar"``, ``"MWRV31"``).

    Returns
    -------
    wave_aa : ndarray, shape (n,)
        Wavelength array [Å], sorted ascending.
    k_norm : ndarray, shape (n,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: no, uses astropy units at call time.
    Call at module level (import time), not inside JIT.
    """
    from dust_extinction.grain_models import WD01  # noqa: F401 (ensures package present)

    m = model_cls(submodel)
    data_x = np.asarray(m.data_x, dtype=np.float64)
    data_axav = np.asarray(m.data_axav, dtype=np.float64)
    # data_x is in 1/μm (wavenumber); valid where > 0
    mask = data_x > 0
    wave_aa = 1e4 / data_x[mask]
    k = data_axav[mask]
    order = np.argsort(wave_aa)
    wave_aa, k = wave_aa[order], k[order]
    # Normalize to k(V-band) = 1 for consistency with other tengri dust laws
    k_at_5500 = float(np.interp(V_BAND_ANGSTROM, wave_aa, k))
    return wave_aa, k / k_at_5500


def _make_grain_law(wave_aa: np.ndarray, k_norm: np.ndarray):
    """Return a JIT-compatible dust law that interpolates a precomputed curve.

    Parameters
    ----------
    wave_aa : ndarray, shape (n,)
        Precomputed wavelength grid [Å].
    k_norm : ndarray, shape (n,)
        Precomputed k(λ) values, k(5500 Å) = 1 [dimensionless].

    Returns
    -------
    callable
        Function ``(wavelength) -> k(λ)`` compatible with
        ``@register_dust_law``.
    """
    _wave = jnp.asarray(wave_aa)
    _k = jnp.asarray(k_norm)

    def _law(wavelength: jnp.ndarray) -> jnp.ndarray:
        """Interpolate precomputed dust attenuation curve at given wavelengths."""
        return jnp.maximum(jnp.interp(wavelength, _wave, _k), 0.0)

    return _law


# Precompute at module import (numpy, once).
try:
    from dust_extinction.grain_models import C11, D03, DBP90, HD23, J13, WD01, Y24, ZDA04

    _DBP90_MWRV31 = _precompute_grain_curve(DBP90, "MWRV31")
    _WD01_SMCBAR = _precompute_grain_curve(WD01, "SMCBar")
    _WD01_MWRV31 = _precompute_grain_curve(WD01, "MWRV31")
    _WD01_MWRV40 = _precompute_grain_curve(WD01, "MWRV40")
    _WD01_MWRV55 = _precompute_grain_curve(WD01, "MWRV55")
    _WD01_LMCAVG = _precompute_grain_curve(WD01, "LMCAvg")
    _WD01_LMC2 = _precompute_grain_curve(WD01, "LMC2")
    _D03_MWRV31 = _precompute_grain_curve(D03, "MWRV31")
    _D03_MWRV40 = _precompute_grain_curve(D03, "MWRV40")
    _D03_MWRV55 = _precompute_grain_curve(D03, "MWRV55")
    _ZDA04_BARE_GR_S = _precompute_grain_curve(ZDA04, "BARE-GR-S")
    _C11_MWRV31 = _precompute_grain_curve(C11, "MWRV31")
    _J13_MWRV31 = _precompute_grain_curve(J13, "MWRV31")
    _HD23_MWRV31 = _precompute_grain_curve(HD23, "MWRV31")
    _Y24_MWRV31 = _precompute_grain_curve(Y24, "MWRV31")
    _GRAIN_MODELS_AVAILABLE = True
except ImportError:
    _GRAIN_MODELS_AVAILABLE = False


def _precompute_averages_curve(model_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate an averages attenuation model on a fine grid and return wavelength + k(λ).

    Parameters
    ----------
    model_name : str
        Name of the averages model: ``"G03_SMCBar"`` (Gordon+2003) or ``"G23"``
        (Gordon+2023, R(V) = 3.1).

    Returns
    -------
    wave_aa : ndarray, shape (n,)
        Wavelength array [Å], sorted ascending.
    k_norm : ndarray, shape (n,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: no, uses astropy units at call time.
    Call at module level (import time), not inside JIT.

    ``"G03_SMCBar"`` is evaluated on a fine grid of 4001 points spanning its x_range
    (wavenumber domain). ``"G23"`` is evaluated on 4001 points uniform in log
    wavelength over its x_range, plus 2001 points uniform in wavelength from 8 to
    13 um and a node at 5500 A, so the 9.7 um silicate feature is resolved and
    k(5500 A) = 1 holds exactly.
    """
    import astropy.units as u

    if model_name == "G03_SMCBar":
        from dust_extinction.averages import G03_SMCBar

        m = G03_SMCBar()
        # x_range is in [1/micron]; evaluate on 4001 points for smooth interpolation
        x_min, x_max = m.x_range
        x_fine = np.linspace(x_min, x_max, 4001)
    elif model_name == "G23":
        from dust_extinction.parameter_averages import G23

        m = G23(Rv=3.1)
        x_min, x_max = m.x_range
        # Log spacing: a grid uniform in wavenumber is 1.0 % off at 9.665 um.
        x_fine = np.unique(
            np.concatenate(
                [
                    np.geomspace(x_min, x_max, 4001),
                    1e4 / np.linspace(8e4, 13e4, 2001),
                    [1e4 / V_BAND_ANGSTROM],
                ]
            )
        )
    else:
        raise ValueError(f"Unknown averages model: {model_name}")

    # Apply model: evaluate at each wavenumber with astropy units
    k_fine = np.asarray(m(x_fine / u.micron), dtype=np.float64)

    # Convert wavenumber to wavelength [Å]
    wave_aa = 1e4 / x_fine
    # Sort ascending (wavenumber was descending, so reverse the order)
    order = np.argsort(wave_aa)
    wave_aa, k = wave_aa[order], k_fine[order]

    # Normalize to k(V-band) = 1 for consistency with other tengri dust laws
    k_at_5500 = float(np.interp(V_BAND_ANGSTROM, wave_aa, k))
    return wave_aa, k / k_at_5500


# Precompute Gordon+2003 SMC-bar curve from dust_extinction (averages model).
try:
    from dust_extinction.averages import G03_SMCBar  # noqa: F401 (ensures package present)

    _G03_SMCBAR = _precompute_averages_curve("G03_SMCBar")
    _AVERAGES_MODELS_AVAILABLE = True
except ImportError:
    _AVERAGES_MODELS_AVAILABLE = False

# Gordon+2023 Milky Way curve, R(V) = 3.1. Separate guard: older dust_extinction
# releases have no G23 and must keep the SMC-bar law.
try:
    from dust_extinction.parameter_averages import G23  # noqa: F401 (ensures G23 present)

    _G23_RV31 = _precompute_averages_curve("G23")
    _G23_AVAILABLE = True
except ImportError:
    _G23_AVAILABLE = False


def _grain_law_unavailable(wavelength: jnp.ndarray) -> jnp.ndarray:
    """Fallback when dust-extinction package is not installed."""
    raise ImportError(
        "dust-extinction package required for grain model dust laws. "
        "Install with: pip install dust-extinction"
    )


@register_dust_law(
    "wd01_smcbar",
    citation="Weingartner & Draine 2001 (ApJ 548, 296)",
    short_doc="WD01 SMC Bar grain model attenuation",
)
def wd01_smcbar(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Weingartner & Draine (2001) SMC Bar grain model attenuation curve.

    Physically motivated dust grain-size + composition distribution for SMC-like
    dust: steep UV rise, no 2175 Å bump. Most relevant for high-redshift galaxies.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.WD01("SMCBar")`` at module
    import time. Data cover ~100–10\ :sup:`7` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Weingartner & Draine (2001) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.
    Independent implementation in synthesizer (Wilkins et al. 2025 [2]_).

    References
    ----------
    .. [1] J. C. Weingartner & B. T. Draine, "Dust Grain-Size Distributions
       and Extinction in the Milky Way, Large Magellanic Cloud, and Small
       Magellanic Cloud," ApJ, 548, 296 (2001).
       arXiv:astro-ph/0008146. https://doi.org/10.1086/318651
    .. [2] C. C. Lovell et al. 2025, Open J. Astrophys. 8,
       "Synthesizer: a Software Package for Synthetic Astronomical Observables,"
       doi:10.33232/001c.145766; W. J. Roper et al. 2026, JOSS 11, 9436,
       doi:10.21105/joss.09436 (cite both Synthesizer papers).
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_WD01_SMCBAR)(wavelength)


@register_dust_law(
    "wd01_mwrv31",
    citation="Weingartner & Draine 2001 (ApJ 548, 296)",
    short_doc="WD01 MW R_V=3.1 grain model attenuation",
)
def wd01_mwrv31(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Weingartner & Draine (2001) MW R_V=3.1 grain model attenuation curve.

    Physically motivated dust grain-size + composition distribution for Milky
    Way diffuse ISM dust: prominent 2175 Å bump, R_V = 3.1.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Upstream credit: grain model data from Weingartner & Draine (2001) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.
    Independent implementation in synthesizer (Wilkins et al. 2025 [2]_).

    References
    ----------
    .. [1] J. C. Weingartner & B. T. Draine, "Dust Grain-Size Distributions
       and Extinction in the Milky Way, Large Magellanic Cloud, and Small
       Magellanic Cloud," ApJ, 548, 296 (2001).
       arXiv:astro-ph/0008146. https://doi.org/10.1086/318651
    .. [2] C. C. Lovell et al. 2025, Open J. Astrophys. 8,
       "Synthesizer: a Software Package for Synthetic Astronomical Observables,"
       doi:10.33232/001c.145766; W. J. Roper et al. 2026, JOSS 11, 9436,
       doi:10.21105/joss.09436 (cite both Synthesizer papers).
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_WD01_MWRV31)(wavelength)


@register_dust_law(
    "d03_mwrv31",
    citation="Draine 2003 (ARA&A 41, 241)",
    short_doc="Draine 2003 MW R_V=3.1 grain model attenuation",
)
def d03_mwrv31(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Draine (2003) MW R_V=3.1 updated grain model attenuation curve.

    Updated Milky Way grain model incorporating revised PAH properties and
    emission efficiencies relative to WD01. R_V = 3.1.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Upstream credit: grain model data from Draine (2003) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.
    Independent implementation in synthesizer (Wilkins et al. 2025 [2]_).

    References
    ----------
    .. [1] B. T. Draine, "Interstellar Dust Grains," ARA&A, 41, 241 (2003).
       arXiv:astro-ph/0304489. https://doi.org/10.1146/annurev.astro.41.011802.094840
    .. [2] C. C. Lovell et al. 2025, Open J. Astrophys. 8,
       "Synthesizer: a Software Package for Synthetic Astronomical Observables,"
       doi:10.33232/001c.145766; W. J. Roper et al. 2026, JOSS 11, 9436,
       doi:10.21105/joss.09436 (cite both Synthesizer papers).
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_D03_MWRV31)(wavelength)


@register_dust_law(
    "hd23_mwrv31",
    citation="Hensley & Draine 2023 (ApJ 948, 55)",
    short_doc="Hensley & Draine 2023 astrodust+PAH grain model",
)
def hd23_mwrv31(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Hensley & Draine (2023) astrodust+PAH MW R_V=3.1 grain model.

    State-of-the-art MW grain model combining astrodust grains with PAH
    emission. R_V = 3.1. Supersedes WD01/D03 for the diffuse MW ISM.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Upstream credit: grain model data from Hensley & Draine (2023) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.
    Independent implementation in synthesizer (Wilkins et al. 2025 [2]_).

    References
    ----------
    .. [1] B. S. Hensley & B. T. Draine, "The Astrodust+PAH Model: A Unified
       Description of the Extinction, Emission, and Polarization from Dust in the
       Diffuse Interstellar Medium," ApJ, 948, 55 (2023).
       arXiv:2208.12365. https://doi.org/10.3847/1538-4357/acc4c2
    .. [2] C. C. Lovell et al. 2025, Open J. Astrophys. 8,
       "Synthesizer: a Software Package for Synthetic Astronomical Observables,"
       doi:10.33232/001c.145766; W. J. Roper et al. 2026, JOSS 11, 9436,
       doi:10.21105/joss.09436 (cite both Synthesizer papers).
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_HD23_MWRV31)(wavelength)


@register_dust_law(
    "dbp90_mwrv31",
    citation="Désert, Boulanger & Puget 1990 (A&A 237, 215)",
    short_doc="DBP90 MW R_V=3.1 grain model attenuation",
)
def dbp90_mwrv31(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Désert, Boulanger & Puget (1990) MW R_V=3.1 grain model attenuation curve.

    Three-component DustEm grain model (big grains, very small grains, PAHs) for
    Milky Way diffuse-ISM dust: 2175 Å bump, moderate far-UV rise.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.DBP90("MWRV31")`` at module
    import time. Data cover ~918–10\ :sup:`9` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Désert, Boulanger & Puget (1990) [1]_,
    computed by DustEm and accessed via the ``dust-extinction`` astropy-affiliated
    package.

    References
    ----------
    .. [1] F.~X. Désert, F. Boulanger, and J.~L. Puget, "Interstellar dust models
       for extinction and emission," A&A, 237, 215 (1990).
       https://ui.adsabs.harvard.edu/abs/1990A%26A...237..215D
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_DBP90_MWRV31)(wavelength)


@register_dust_law(
    "wd01_mwrv40",
    citation="Weingartner & Draine 2001 (ApJ 548, 296)",
    short_doc="WD01 MW R_V=4.0 grain model attenuation",
)
def wd01_mwrv40(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Weingartner & Draine (2001) MW R_V=4.0 grain model attenuation curve.

    Physically motivated Milky Way grain-size + composition distribution with
    enhanced large-grain mass, R_V = 4.0: attenuated 2175 Å bump and a flatter
    UV rise than the R_V = 3.1 curve.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.WD01("MWRV40")`` at module
    import time. Data cover ~103–10\ :sup:`8` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Weingartner & Draine (2001) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.

    References
    ----------
    .. [1] J. C. Weingartner & B. T. Draine, "Dust Grain-Size Distributions
       and Extinction in the Milky Way, Large Magellanic Cloud, and Small
       Magellanic Cloud," ApJ, 548, 296 (2001).
       arXiv:astro-ph/0008146. https://doi.org/10.1086/318651
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_WD01_MWRV40)(wavelength)


@register_dust_law(
    "wd01_mwrv55",
    citation="Weingartner & Draine 2001 (ApJ 548, 296)",
    short_doc="WD01 MW R_V=5.5 grain model attenuation",
)
def wd01_mwrv55(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Weingartner & Draine (2001) MW R_V=5.5 grain model attenuation curve.

    Physically motivated Milky Way grain-size + composition distribution with
    strong large-grain growth, R_V = 5.5: near-absent 2175 Å bump and the
    flattest UV rise of the WD01 MW family.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.WD01("MWRV55")`` at module
    import time. Data cover ~103–10\ :sup:`8` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Weingartner & Draine (2001) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.

    References
    ----------
    .. [1] J. C. Weingartner & B. T. Draine, "Dust Grain-Size Distributions
       and Extinction in the Milky Way, Large Magellanic Cloud, and Small
       Magellanic Cloud," ApJ, 548, 296 (2001).
       arXiv:astro-ph/0008146. https://doi.org/10.1086/318651
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_WD01_MWRV55)(wavelength)


@register_dust_law(
    "wd01_lmcavg",
    citation="Weingartner & Draine 2001 (ApJ 548, 296)",
    short_doc="WD01 LMC-average grain model attenuation",
)
def wd01_lmcavg(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Weingartner & Draine (2001) LMC-average grain model attenuation curve.

    Grain-size + composition distribution fitted to the average LMC extinction
    curve: weak 2175 Å bump, steeper UV rise than the MW R_V = 3.1 curve.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.WD01("LMCAvg")`` at module
    import time. Data cover ~103–10\ :sup:`8` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Weingartner & Draine (2001) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.

    References
    ----------
    .. [1] J. C. Weingartner & B. T. Draine, "Dust Grain-Size Distributions
       and Extinction in the Milky Way, Large Magellanic Cloud, and Small
       Magellanic Cloud," ApJ, 548, 296 (2001).
       arXiv:astro-ph/0008146. https://doi.org/10.1086/318651
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_WD01_LMCAVG)(wavelength)


@register_dust_law(
    "wd01_lmc2",
    citation="Weingartner & Draine 2001 (ApJ 548, 296)",
    short_doc="WD01 LMC2 supershell grain model attenuation",
)
def wd01_lmc2(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Weingartner & Draine (2001) LMC2 supershell grain model attenuation curve.

    Grain-size + composition distribution fitted to the LMC2 supershell near 30
    Doradus: no 2175 Å bump, steep UV rise between the LMC average and SMC Bar.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.WD01("LMC2")`` at module
    import time. Data cover ~103–10\ :sup:`8` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Weingartner & Draine (2001) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.

    References
    ----------
    .. [1] J. C. Weingartner & B. T. Draine, "Dust Grain-Size Distributions
       and Extinction in the Milky Way, Large Magellanic Cloud, and Small
       Magellanic Cloud," ApJ, 548, 296 (2001).
       arXiv:astro-ph/0008146. https://doi.org/10.1086/318651
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_WD01_LMC2)(wavelength)


@register_dust_law(
    "d03_mwrv40",
    citation="Draine 2003 (ARA&A 41, 241)",
    short_doc="Draine 2003 MW R_V=4.0 grain model attenuation",
)
def d03_mwrv40(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Draine (2003) MW R_V=4.0 updated grain model attenuation curve.

    Updated Milky Way grain model with R_V = 4.0: attenuated 2175 Å bump and a
    flatter UV rise than the R_V = 3.1 curve.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.D03("MWRV40")`` at module
    import time. Data cover ~1–10\ :sup:`8` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Draine (2003) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.

    References
    ----------
    .. [1] B. T. Draine, "Interstellar Dust Grains," ARA&A, 41, 241 (2003).
       arXiv:astro-ph/0304489. https://doi.org/10.1146/annurev.astro.41.011802.094840
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_D03_MWRV40)(wavelength)


@register_dust_law(
    "d03_mwrv55",
    citation="Draine 2003 (ARA&A 41, 241)",
    short_doc="Draine 2003 MW R_V=5.5 grain model attenuation",
)
def d03_mwrv55(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Draine (2003) MW R_V=5.5 updated grain model attenuation curve.

    Updated Milky Way grain model with R_V = 5.5: near-absent 2175 Å bump and
    the flattest UV rise of the D03 MW family.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.D03("MWRV55")`` at module
    import time. Data cover ~1–10\ :sup:`8` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Draine (2003) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.

    References
    ----------
    .. [1] B. T. Draine, "Interstellar Dust Grains," ARA&A, 41, 241 (2003).
       arXiv:astro-ph/0304489. https://doi.org/10.1146/annurev.astro.41.011802.094840
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_D03_MWRV55)(wavelength)


@register_dust_law(
    "zda04_bare_gr_s",
    citation="Zubko, Dwek & Arendt 2004 (ApJS 152, 211)",
    short_doc="Zubko+2004 BARE-GR-S grain model attenuation",
)
def zda04_bare_gr_s(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Zubko, Dwek & Arendt (2004) BARE-GR-S grain model attenuation curve.

    Bare (mantle-free) graphite + silicate + PAH grain model fitted jointly to
    extinction, IR emission, and interstellar abundance constraints, R_V = 3.1:
    2175 Å bump, MW-like UV rise. No single grain model fits all three data
    sets at once, which makes the grain model itself a systematic axis.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.ZDA04("BARE-GR-S")`` at
    module import time. Data cover ~10–10\ :sup:`8` Å. Values outside the
    tabulated range are held constant at boundary values.

    Upstream credit: grain model data from Zubko, Dwek & Arendt (2004) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.

    References
    ----------
    .. [1] V. Zubko, E. Dwek, and R.~G. Arendt, "Interstellar Dust Models
       Consistent with Extinction, Emission, and Abundance Constraints," ApJS,
       152, 211 (2004). arXiv:astro-ph/0312641. https://doi.org/10.1086/382351
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_ZDA04_BARE_GR_S)(wavelength)


@register_dust_law(
    "c11_mwrv31",
    citation="Compiègne et al. 2011 (A&A 525, A103)",
    short_doc="Compiègne+2011 MW R_V=3.1 grain model attenuation",
)
def c11_mwrv31(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Compiègne et al. (2011) MW R_V=3.1 grain model attenuation curve.

    DustEm grain model for the Milky Way diffuse high-latitude ISM, fitted to
    extinction and dust emission from the UV to the millimeter: weak 2175 Å
    bump, MW-like UV rise.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.C11("MWRV31")`` at module
    import time. Data cover ~400–10\ :sup:`9` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Compiègne et al. (2011) [1]_,
    computed by DustEm and accessed via the ``dust-extinction``
    astropy-affiliated package.

    References
    ----------
    .. [1] M. Compiègne, L. Verstraete, A.~P. Jones, et al., "The global dust
       SED: tracing the nature and evolution of dust with DustEM," A&A, 525,
       A103 (2011). https://doi.org/10.1051/0004-6361/201015292
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_C11_MWRV31)(wavelength)


@register_dust_law(
    "j13_mwrv31",
    citation="Jones et al. 2013 (A&A 558, A62)",
    short_doc="THEMIS 1.0 (Jones+2013) R_V=3.1 grain model attenuation",
)
def j13_mwrv31(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Jones et al. (2013) THEMIS 1.0 MW R_V=3.1 grain model attenuation curve.

    THEMIS amorphous-hydrocarbon + silicate grain model for the Milky Way
    diffuse ISM, R_V = 3.1: weak 2175 Å bump, MW-like UV rise.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.J13("MWRV31")`` at module
    import time. Data cover ~400–10\ :sup:`9` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Jones et al. (2013) [1]_, with the
    Köhler, Jones & Ysard (2014) [2]_ silicate update, computed by DustEm and
    accessed via the ``dust-extinction`` astropy-affiliated package.

    References
    ----------
    .. [1] A.~P. Jones, L. Fanciullo, M. Köhler, et al., "The evolution of amorphous
       hydrocarbons in the ISM: dust modelling from a new vantage point," A&A,
       558, A62 (2013). https://doi.org/10.1051/0004-6361/201321686
    .. [2] M. Köhler, A.~P. Jones, and N. Ysard, "A hidden reservoir of Fe/FeS
       in interstellar silicates?," A&A, 565, L9 (2014).
       https://doi.org/10.1051/0004-6361/201423985
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_J13_MWRV31)(wavelength)


@register_dust_law(
    "y24_mwrv31",
    citation="Ysard et al. 2024 (A&A 684, A34)",
    short_doc="THEMIS 2.0 (Ysard+2024) R_V=3.1 grain model attenuation",
)
def y24_mwrv31(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Ysard et al. (2024) THEMIS 2.0 MW R_V=3.1 grain model attenuation curve.

    THEMIS 2.0 grain model, self-consistent across extinction, emission and
    polarization for the Milky Way diffuse ISM, R_V = 3.1: 2175 Å bump,
    MW-like UV rise. Supersedes THEMIS 1.0 (``j13_mwrv31``).

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.grain_models.Y24("MWRV31")`` at module
    import time. Data cover ~407–10\ :sup:`9` Å. Values outside the tabulated
    range are held constant at boundary values.

    Upstream credit: grain model data from Ysard et al. (2024) [1]_,
    accessed via the ``dust-extinction`` astropy-affiliated package.

    References
    ----------
    .. [1] N. Ysard, A.~P. Jones, V. Guillet, et al., "THEMIS 2.0: A
       self-consistent model for dust extinction, emission, and polarisation,"
       A&A, 684, A34 (2024). https://doi.org/10.1051/0004-6361/202348391
    """
    if not _GRAIN_MODELS_AVAILABLE:
        return _grain_law_unavailable(wavelength)
    return _make_grain_law(*_Y24_MWRV31)(wavelength)


@register_dust_law(
    "gordon03_smcbar",
    citation="Gordon et al. 2003 (ApJ 594, 279)",
    short_doc="Gordon+2003 SMC Bar average extinction curve",
)
def gordon03_smcbar(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Gordon et al. (2003) SMC-bar average extinction curve.

    Empirically-derived SMC-bar average extinction curve from direct observations
    of SMC stars: steep ultraviolet rise, no 2175 Å bump. Represents the Magellanic
    Cloud population most relevant for high-redshift star-forming galaxies.

    The attenuation curve is evaluated from the dust_extinction model on a fine
    grid (4001 points) spanning the model's native wavenumber domain and interpolated
    via ``jnp.interp`` with linear interpolation.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.averages.G03_SMCBar`` at module import
    time by evaluating the model on a fine grid spanning exactly 1000–33333 Å
    (0.3 µm⁻¹ ≤ x ≤ 10 µm⁻¹). For x ≥ 3.70 µm⁻¹ (λ ≤ 2700 Å) the model is the
    FM90 form; redward of 2700 Å it is a cubic spline through the Table 4
    optical/NIR nodes anchored on FM90 at 2700 and 2600 Å (the spline sits 3.5 %
    above pure FM90 at x = 3.3 µm⁻¹). Redward of 33333 Å the curve holds its end value 0.0624;
    blueward of 1000 Å it holds 9.6346.

    For x ≥ 3.70 µm⁻¹ (λ ≤ 2700 Å), the model implements the Fitzpatrick & Massa
    (1990) form with SMC-bar FM90 parameters: c1 = −4.959, c2 = 2.264,
    c3 = 0.389, c4 = 0.461, x0 = 4.600 µm⁻¹, γ = 1.000 µm⁻¹, R_V = 2.74.

    Repackaged from the dust_extinction package (astropy-affiliated). The same
    curve is shipped by FSPS as ``dust_type=5`` and by BAGPIPES as ``"SMC"`` type.

    References
    ----------
    .. [1] K. D. Gordon, G. C. Clayton, K. A. Misselt, A. U. Landolt, and
       M. J. Wolff, "A Quantitative Comparison of the Small Magellanic Cloud,
       Large Magellanic Cloud, and Milky Way Ultraviolet to Near-Infrared
       Extinction Curves," ApJ, 594, 279 (2003). arXiv:astro-ph/0305257.
       https://doi.org/10.1086/376774
    .. [2] E. L. Fitzpatrick and D. Massa, "An analysis of the shapes of
       ultraviolet extinction curves. III - an atlas of ultraviolet extinction
       curves," ApJS, 72, 163 (1990). https://doi.org/10.1086/191413
    """
    if not _AVERAGES_MODELS_AVAILABLE:
        raise ImportError(
            "dust-extinction package required for averages-based dust laws. "
            "Install with: pip install dust-extinction"
        )
    return _make_grain_law(*_G03_SMCBAR)(wavelength)


@register_dust_law(
    "gordon23",
    citation="Gordon et al. 2023 (ApJ 950, 86)",
    short_doc="Gordon+2023 Milky Way extinction curve, R(V) = 3.1, 0.0912-32 um",
)
def gordon23(wavelength: jnp.ndarray) -> jnp.ndarray:
    r"""Gordon et al. (2023) Milky Way extinction curve at R(V) = 3.1.

    The R(V)-dependent Milky Way extinction relationship measured spectroscopically
    from the far-ultraviolet to the mid-infrared, including the 2175 Å bump and the
    10 and 20 µm silicate features. tengri registers the R(V) = 3.1 curve.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Wavelength grid [Å].

    Returns
    -------
    ndarray, shape (n_wave,)
        Normalized attenuation curve k(λ), k(5500 Å) = 1 [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.interp`` on precomputed curve.

    Precomputed from ``dust_extinction.parameter_averages.G23(Rv=3.1)`` at module
    import time on 6003 nodes: 4001 uniform in log wavelength over the model's range
    (912 Å to 32 µm), 2001 uniform in wavelength from 8 to 13 µm, and one at 5500 Å.
    The extra nodes resolve the 9.7 µm silicate feature, where a grid uniform in
    wavenumber is 1.0 % off at 9.665 µm. Outside 912 Å to 32 µm the end value is
    held on purpose: the source defines no curve there. Blueward of
    912 Å the curve holds 6.3632; redward of 32 µm it holds 0.028208.

    The package applies the normalization 0.9854 of Gordon et al. (2023) that
    corrects the offset between ground-based photometry and Hubble STIS
    spectroscopy; the curve returned here is divided by its own value at 5500 Å.

    Repackaged from the dust_extinction package (astropy-affiliated).

    References
    ----------
    .. [1] K. D. Gordon, G. C. Clayton, M. Decleir, E. L. Fitzpatrick, D. Massa,
       K. A. Misselt, and E. J. Tollerud, "One Relation for All Wavelengths: The
       Far-ultraviolet to Mid-infrared Milky Way Spectroscopic R(V)-dependent Dust
       Extinction Relationship," ApJ, 950, 86 (2023).
       https://doi.org/10.3847/1538-4357/accb59
    """
    if not _G23_AVAILABLE:
        raise ImportError(
            "dust-extinction package with parameter_averages.G23 required for the "
            "gordon23 dust law. Install with: pip install dust-extinction"
        )
    return _make_grain_law(*_G23_RV31)(wavelength)
