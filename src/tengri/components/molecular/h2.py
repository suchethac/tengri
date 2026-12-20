# SPDX-License-Identifier: BSD-3-Clause
"""H2 rotational line emission kernel.

The kernel computes the intrinsic log10 luminosities [erg/s] of the H2 pure
rotational lines S(0) through S(7) for a power-law distribution of gas
temperatures between 100 K and 2000 K, with a break in the ortho-to-para ratio
at 1000 K.

The level populations are loaded from :mod:`tengri.components.molecular.h2_levels`
and the steady-state departure coefficients are computed at run time.
"""

from __future__ import annotations

from importlib.resources import as_file, files
from typing import NamedTuple

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from tengri.components.molecular.h2_levels import (
    H2Levels,
    h2_departure_coefficients,
    load_h2_levels,
)
from tengri.config.exceptions import ConfigError
from tengri.utils.physics_constants import C_CGS, H_PLANCK, M_ELECTRON, M_PROTON, M_SUN

__all__ = [
    "LINE_INDICES",
    "H2Static",
    "build_static",
    "h2_log_lums",
    "h2_mean_opr",
    "load_line_data",
]


#: Default temperature limits [K].
_T_LOW = 100.0
_T_EQ = 1000.0
_T_HIGH = 2000.0

#: Default quadrature nodes per segment.
_K_DEFAULT = 12

#: Default H2-H2 collision rate set.
_RATES_DEFAULT = "wan2018"

#: S(0) to S(7) correspond to J = 2 to 9.
LINE_INDICES = slice(2, 10)  # levels 2..9


class H2Static(NamedTuple):
    """Static data for the H2 kernel, built once at model construction.

    Attributes
    ----------
    levels : H2Levels
        Level data at the quadrature temperatures.
    lnT : jnp.ndarray, shape (n_t,)
        Logarithm of the quadrature temperatures [K].
    lnw : jnp.ndarray, shape (n_t,)
        Logarithm of the quadrature weights.
    warm : jnp.ndarray, shape (n_t,)
        Boolean mask: True for T < t_eq.
    log_per_msun : jnp.ndarray, shape (8,)
        log10(L_line / M_sun) prefactor for S(0) to S(7) [erg/s].
    """

    levels: H2Levels
    lnT: jnp.ndarray
    lnw: jnp.ndarray
    warm: jnp.ndarray
    log_per_msun: jnp.ndarray


def load_line_data() -> tuple[np.ndarray, np.ndarray]:
    """Einstein A and wavelengths of the levels, from the level file.

    Returns
    -------
    einstein_a : np.ndarray, shape (16,)
        Einstein A coefficients [s^-1] for J=0..15.
    wave_um : np.ndarray, shape (16,)
        Wavelengths [um] for J=0..15 (0 for J<2).
    """
    with as_file(files("tengri.data.h2_levels") / "h2_levels.h5") as path, h5py.File(path) as f:
        return f["A"][()].astype(float), f["wave_um"][()].astype(float)


def build_static(
    einstein_a: np.ndarray,
    wave_um: np.ndarray,
    rates: str = _RATES_DEFAULT,
    t_low: float = _T_LOW,
    t_eq: float = _T_EQ,
    t_high: float = _T_HIGH,
    k: int = _K_DEFAULT,
) -> H2Static:
    """Build static arrays for the H2 kernel.

    Parameters
    ----------
    einstein_a : array_like, shape (16,)
        Einstein A coefficients from the level file [s^-1].
    wave_um : array_like, shape (16,)
        Wavelengths from the level file [um].
    rates : {'wan2018', 'flower_roueff1998'}, optional
        H2-H2 collision rate set passed to :func:`load_h2_levels`, which raises
        ``ParameterError`` for any other name.
    t_low : float, optional
        Lower temperature limit [K]. Default 100 K.
    t_eq : float, optional
        Temperature at which the OPR fraction is applied [K]. Default 1000 K.
    t_high : float, optional
        Upper temperature limit [K]. Default 2000 K.
    k : int, optional
        Gauss-Legendre nodes per segment. Default 12.

    Returns
    -------
    H2Static
        Static data for :func:`h2_log_lums`.

    Notes
    -----
    **JIT-compatible**: no. Call once at build time.

    The temperature integral is split at ``t_eq`` because the OPR fraction is
    applied only below ``t_eq``. Gauss-Legendre quadrature in log T is used on
    each segment.
    """
    if not (0 < t_low < t_eq < t_high):
        raise ConfigError(
            f"Temperature limits must satisfy 0 < t_low < t_eq < t_high; "
            f"got {t_low}, {t_eq}, {t_high}."
        )

    x, w = np.polynomial.legendre.leggauss(k)
    ln_t, ln_w = [], []
    for lo, hi in ((t_low, t_eq), (t_eq, t_high)):
        h = 0.5 * np.log(hi / lo)
        ln_t.append(h * x + 0.5 * np.log(hi * lo))
        ln_w.append(np.log(h * w))
    ln_t = np.concatenate(ln_t)
    ln_w = np.concatenate(ln_w)

    a = einstein_a[LINE_INDICES]
    wv = wave_um[LINE_INDICES]

    # m_H2 = 2 * (m_p + m_e) ≈ 2 * m_H
    m_h2 = 2.0 * (M_PROTON + M_ELECTRON)

    log_per_msun = np.log10(M_SUN / m_h2) + np.log10(a * H_PLANCK * (C_CGS * 1e4) / wv)

    levels = load_h2_levels(np.exp(ln_t), rates)
    warm = np.exp(ln_t) < t_eq

    return H2Static(
        levels=levels,
        lnT=jnp.asarray(ln_t),
        lnw=jnp.asarray(ln_w),
        warm=jnp.asarray(warm),
        log_per_msun=jnp.asarray(log_per_msun),
    )


def h2_log_lums(
    log_mass: float,
    slope: float,
    log_density: float,
    log_h_ratio: float,
    opr_frac: float,
    s: H2Static,
) -> jnp.ndarray:
    """Intrinsic log10 line luminosities [erg/s] for S(0) to S(7), before extinction.

    Parameters
    ----------
    log_mass : float
        log10 of H2 mass between the two temperature limits [log10 Msun], no helium.
    slope : float
        Power-law index n of dN/dT ∝ T^-n.
    log_density : float
        log10 H2 volume density [log10 cm^-3].
    log_h_ratio : float
        log10 of atomic hydrogen to H2 density ratio, log10 n(H)/n(H2).
    opr_frac : float
        OPR fraction relative to equilibrium OPR, applied only below t_eq.
    s : H2Static
        Static data from :func:`build_static`.

    Returns
    -------
    jnp.ndarray, shape (8,)
        log10 L [erg/s] for S(0), S(1), ..., S(7).

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes.

    The line luminosity is:

    .. math::

        L_{J\\to J-2} = \\frac{M_{\\mathrm{H}_2}}{m_{\\mathrm{H}_2}} \\,
        \\frac{A_{J\\to J-2} h c}{\\lambda} \\,
        \\frac{N_J}{N_{\\mathrm{tot}}}

    with :math:`m_{\\mathrm{H}_2} = 2 (m_p + m_e)`, so :math:`M_{\\mathrm{H}_2}/m_{\\mathrm{H}_2}`
    is the number of molecules, and :math:`N_J/N_{\\mathrm{tot}}` is the population fraction
    of the upper level obtained by integrating the level populations over the power-law
    temperature distribution. The ortho-to-para ratio fraction ``opr_frac``
    multiplies the ortho ladder only at temperatures below ``t_eq``.

    Approximations: optically thin lines; power-law dN/dT; OPR fraction applied
    below t_eq only; no v > 0 levels; no UV or formation pumping; no ortho-para
    conversion beyond the imposed fraction.

    References
    ----------
    .. [1] A. Togi and J. D. T. Smith, "Lighting the dark molecular gas: H2 as a
       direct tracer," ApJ, 830, 18 (2016).
       arXiv:1607.08036. https://doi.org/10.3847/0004-637X/830/1/18
    .. [2] D. A. Neufeld et al., "Spitzer spectral line mapping of protostellar
       outflows. I. Basic data and outflow energetics," ApJ, 706, 170 (2009).
       arXiv:0910.1107. https://doi.org/10.1088/0004-637x/706/1/170
    """
    ln_lte = s.levels.ln_lte  # (2, n_t, 8)
    b = h2_departure_coefficients(10.0**log_density, 10.0**log_h_ratio, s.levels)
    ln_xi = jnp.where(s.warm, jnp.log(opr_frac), 0.0)
    ln_z = logsumexp(ln_lte, axis=-1)  # (2, n_t)
    ln_f = s.lnw + (1.0 - slope) * s.lnT
    ln_f = ln_f - logsumexp(ln_f) - jnp.logaddexp(ln_z[0], ln_xi + ln_z[1])
    ln_n = ln_lte + jnp.log(b) + ln_f[:, None]
    ln_n = jnp.stack([ln_n[0], ln_n[1] + ln_xi[:, None]])
    para, ortho = logsumexp(ln_n, axis=1) / float(np.log(10.0))
    # S(0) to S(7) are J=2..9: para J=2,4,6,8 and ortho J=3,5,7,9
    # para indices 1..4, ortho indices 1..4 (since J=0 is index 0)
    lines = jnp.stack([para[1:5], ortho[1:5]], axis=1).ravel()
    return log_mass + s.log_per_msun + lines


def h2_mean_opr(slope: float, opr_frac: float, s: H2Static) -> jnp.ndarray:
    r"""Ortho-to-para ratio of the warm gas, averaged over its temperature distribution.

    Parameters
    ----------
    slope : float
        Power-law index n of dN/dT proportional to T^-n.
    opr_frac : float
        OPR fraction relative to equilibrium, applied below t_eq.
    s : H2Static
        Static data from :func:`build_static`.

    Returns
    -------
    jnp.ndarray
        Mean ortho-to-para ratio [dimensionless] of the gas below t_eq.

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes.

    .. math::

        \mathrm{OPR} = \xi \,
        \frac{\sum_{T_i < T_{\rm eq}} w_i \, Z_{\rm o}(T_i) / Z_{\rm p}(T_i)}
        {\sum_{T_i < T_{\rm eq}} w_i}, \qquad w_i \propto q_i \, T_i^{\,1-n},

    where :math:`\xi` is ``opr_frac``, :math:`q_i` the quadrature weight in ln T, and
    :math:`Z_{\rm o}`, :math:`Z_{\rm p}` the partition sums of the ortho and para ladders
    over the J <= 15 levels of the level file. The ratio :math:`Z_{\rm o}/Z_{\rm p}` is the
    equilibrium ortho-to-para ratio.
    """
    ln_z = logsumexp(s.levels.ln_lte, axis=-1)  # (2, n_t): para, ortho
    equilibrium = jnp.exp(ln_z[1] - ln_z[0])
    ln_f = jnp.where(s.warm, s.lnw + (1.0 - slope) * s.lnT, -jnp.inf)
    return opr_frac * jnp.sum(jax.nn.softmax(ln_f) * equilibrium)
