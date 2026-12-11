# SPDX-License-Identifier: BSD-3-Clause
r"""Richards+2006 mean Type-1 quasar SED template.

Empirical big blue bump (BBB) from 259 Type-1 SDSS quasars
(Richards et al. 2006, ApJS 166, 470). The template covers
~30 Å (soft X-ray) through ~30 cm (radio); tengri loads it
without normalization and rescales at the bolometric anchor.

This is an alternative empirical disc choice alongside
``qsogen`` (Temple+2021, narrower wavelength range, different
power-law parameterization) and the physical multicolor /
Kubota-Done 2018 discs.

References
----------
.. [1] G. T. Richards, et al., "Spectral Energy Distributions and
   Multiwavelength Selection of Type 1 Quasars," ApJ, 166, 470 (2006).
   https://doi.org/10.1086/506525
"""

from __future__ import annotations

import functools
from importlib.resources import files
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.agn._params import DEFAULT_AGN_LOG_LBOL, DEFAULT_AGN_LUM_RATIO
from tengri.utils.grid_interp import loglog_integral, resample_template
from tengri.utils.host_array import device_table, host_array
from tengri.utils.physics_constants import C_AA as _C_AA_PER_S, L_SUN as _L_SUN_ERG_S
from tengri.utils.scale import pow10

__all__ = [
    "RICHARDS2006_LNU",  # noqa: F822 (served by module __getattr__)
    "RICHARDS2006_WAVE_AA",  # noqa: F822 (served by module __getattr__)
    "richards2006",
    "richards2006_disc",
]


def _load_template() -> tuple[np.ndarray, np.ndarray]:
    """Load Richards+2006 (wavelength, L_nu) tabulation on first use.

    Column 2 of richards2006.dat is L_nu [erg/s/Hz], matching Richards et al. 2006
    ApJS 166, 470 Table 3 (mean Type-1 quasar SED, big blue bump only).
    """
    path = files("tengri.data.agn_bbb") / "richards2006.dat"
    with path.open("r") as fh:
        arr = np.loadtxt(fh)
    wave_aa = np.asarray(arr[:, 0], dtype=np.float64)
    lnu = np.asarray(arr[:, 1], dtype=np.float64)
    return wave_aa, lnu


class _Richards2006Tables(NamedTuple):
    """Host NumPy tables of the Richards+2006 template."""

    wave_aa: np.ndarray
    """Tabulated wavelength [Å], ascending."""
    lnu: np.ndarray
    """Tabulated L_nu [erg/s/Hz] (Richards et al. 2006 ApJS 166, 470 Table 3)."""
    nu_hz: np.ndarray
    """Frequency [Hz] of each tabulated node."""


@functools.cache
def _richards2006_tables() -> _Richards2006Tables:
    """Host tables, read on first use. No JAX array is cached: the integral is per dtype."""
    wave_aa, lnu = (host_array(x) for x in _load_template())
    return _Richards2006Tables(wave_aa, lnu, _C_AA_PER_S / wave_aa)


def _richards2006_bol_integral() -> float:
    """Log-log bolometric integral in the active float dtype, as the import-time value was.

    Not cached: the value is dtype-dependent, so each caller takes it in its own precision.
    """
    tables = _richards2006_tables()
    idx_sort = np.argsort(tables.nu_hz)
    # Log-log over the template's own nodes: the integral of the log-log interpolant the
    # template is resampled with. A trapezoid over the same nodes is 3.5e-4 high.
    # Concrete even under jit: only the float result leaves this function.
    with jax.ensure_compile_time_eval():
        return float(
            loglog_integral(
                jnp.asarray(np.asarray(tables.nu_hz)[idx_sort]),
                jnp.asarray(np.asarray(tables.lnu)[idx_sort]),
            )
        )


def _richards2006_log10_norm_offset() -> float:
    """``log10(L_sun / bol_integral)`` [dex]: the template scales as ``10**(log_lbol + this)``."""
    return float(np.log10(_L_SUN_ERG_S) - np.log10(_richards2006_bol_integral()))


_LAZY_TABLE_NAMES = {
    "RICHARDS2006_WAVE_AA": lambda: _richards2006_tables().wave_aa,
    "RICHARDS2006_LNU": lambda: _richards2006_tables().lnu,
    "_RICHARDS2006_NU_HZ": lambda: _richards2006_tables().nu_hz,
    "_RICHARDS2006_LNU_SHAPE": lambda: _richards2006_tables().lnu,
    "_RICHARDS2006_BOL_INTEGRAL": _richards2006_bol_integral,
    "_RICHARDS2006_LOG10_NORM_OFFSET": _richards2006_log10_norm_offset,
}


def __getattr__(name: str):
    """Serve the former import-time tables on first access (``module.NAME`` still works)."""
    if name in _LAZY_TABLE_NAMES:
        return _LAZY_TABLE_NAMES[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def richards2006_disc(
    wavelength: jnp.ndarray,
    log_lbol: float = DEFAULT_AGN_LOG_LBOL,
) -> jnp.ndarray:
    r"""Richards+2006 mean quasar SED at a chosen bolometric luminosity.

    The shipped template is integrated over frequency to give the
    arbitrary-unit bolometric value, then the spectrum is rescaled so that
    :math:`\int L_\nu \, d\nu = 10^{\log L_{\rm bol}} \cdot L_\odot`.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength grid [Å]. Values outside the template's
        coverage (30.5 Å to 3×10⁸ Å) yield 0.
    log_lbol : float, optional
        Bolometric luminosity in :math:`\log_{10}(L/L_\odot)`. Defaults to
        the declared ``agn_log_lbol`` default.

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density :math:`L_\nu` [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp`` ops (log-log resampling) + linear scale.

    This is an empirical SDSS composite; it carries no free spectral-shape
    parameters. To vary the UV slope, prefer the GRAHSP bending power-law
    (``AGN_MODELS["grahsp"]``). To vary the optical break, prefer QSOgen
    (``AGN_MODELS["qsogen"]``). To anchor to a physical disc, prefer
    ``multicolor_agn`` or ``kubota_done_full``.

    References
    ----------
    .. [1] G. T. Richards et al., ApJ, 166, 470 (2006).
       https://doi.org/10.1086/506525
    """
    # Same power-law interpolant the bolometric integral was taken on (zero outside coverage)
    tables = _richards2006_tables()
    lnu_shape = resample_template(
        wavelength,
        device_table(tables.wave_aa),
        device_table(tables.lnu),
    )
    # Rescale to the L_bol target: ``norm = 10**log_lbol * L_sun / integral`` formed in
    # log10, so neither the erg/s-scale target (1e44) nor the template's bolometric
    # integral (1e46) is ever a linear float32 intermediate; only the net factor
    # (about 1e-2 to 1e-4 here) is exponentiated.
    norm = pow10(log_lbol + _richards2006_log10_norm_offset())
    return lnu_shape * norm


# Deprecated: richards2006 is no longer registered in AGN_MODELS.
# Use composable AGN blocks instead: agn_disc_block="richards2006_disc".
# This function is retained for backward compatibility if imported directly.
def richards2006(
    wavelength: jnp.ndarray,
    agn_log_lbol: float = DEFAULT_AGN_LOG_LBOL,
    agn_lum_ratio: float = DEFAULT_AGN_LUM_RATIO,
    **_kwargs,
) -> jnp.ndarray:
    """Richards+2006 BBB composite: registered model entry point.

    Thin wrapper around :func:`richards2006_disc` matching the
    AGN_MODELS registry signature::

        fn(wavelength, agn_log_lbol, **kwargs) -> L_nu

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength grid [Å].
    agn_log_lbol : float, optional
        Total AGN bolometric luminosity, :math:`\\log_{10}(L_\\odot)`.
        Defaults to the declared ``agn_log_lbol`` default.
    agn_lum_ratio : float, optional
        Fraction of bolometric luminosity emitted by this component.
        Default: 1.0.
    **_kwargs
        Additional keyword arguments (ignored: Richards+2006 is a fixed
        empirical template with no free shape parameters).

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density [erg/s/Hz].
    """
    sed = richards2006_disc(wavelength, log_lbol=agn_log_lbol)
    return sed * agn_lum_ratio
