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

from importlib.resources import files

import jax.numpy as jnp
import numpy as np

from tengri.utils.grid_interp import loglog_integral, resample_template
from tengri.utils.host_array import device_table, host_array

__all__ = [
    "RICHARDS2006_LNU",
    "RICHARDS2006_WAVE_AA",
    "richards2006",
    "richards2006_disc",
]


def _load_template() -> tuple[np.ndarray, np.ndarray]:
    """Load Richards+2006 (wavelength, L_nu) tabulation at import time.

    Column 2 of richards2006.dat is L_nu [erg/s/Hz], matching Richards et al. 2006
    ApJS 166, 470 Table 3 (mean Type-1 quasar SED, big blue bump only).
    """
    path = files("tengri.data.agn_bbb") / "richards2006.dat"
    with path.open("r") as fh:
        arr = np.loadtxt(fh)
    wave_aa = np.asarray(arr[:, 0], dtype=np.float64)
    lnu = np.asarray(arr[:, 1], dtype=np.float64)
    return wave_aa, lnu


RICHARDS2006_WAVE_AA, RICHARDS2006_LNU = (host_array(x) for x in _load_template())
"""Tabulated Richards+2006 template, ascending in wavelength [Å].
L_nu [erg/s/Hz] as stored in Richards et al. 2006 ApJS 166, 470 Table 3.
"""

# Pre-compute L_nu shape and bolometric integral for normalization.
# The template's L_nu values are integrated over frequency to determine
# the arbitrary-unit bolometric value, then rescaled at the bolometric anchor.
from tengri.utils.physics_constants import C_AA as _C_AA_PER_S

_RICHARDS2006_NU_HZ = _C_AA_PER_S / RICHARDS2006_WAVE_AA
_RICHARDS2006_LNU_SHAPE = RICHARDS2006_LNU
# Integrate L_nu shape over frequency for bolometric normalization
_idx_sort = np.argsort(_RICHARDS2006_NU_HZ)
# Log-log over the template's own nodes: the integral of the log-log interpolant the template is
# resampled with. A trapezoid over the same nodes is 3.5e-4 high.
_RICHARDS2006_BOL_INTEGRAL = float(
    loglog_integral(
        jnp.asarray(np.asarray(_RICHARDS2006_NU_HZ)[_idx_sort]),
        jnp.asarray(np.asarray(_RICHARDS2006_LNU_SHAPE)[_idx_sort]),
    )
)

# L_sun in erg/s (IAU 2015)
from tengri.components.agn._params import DEFAULT_AGN_LOG_LBOL, DEFAULT_AGN_LUM_RATIO
from tengri.utils.physics_constants import L_SUN as _L_SUN_ERG_S
from tengri.utils.scale import pow10

#: ``log10(L_sun / integral)`` [dex]: the template is scaled by ``10**(log_lbol + this)``.
_RICHARDS2006_LOG10_NORM_OFFSET = float(
    np.log10(_L_SUN_ERG_S) - np.log10(_RICHARDS2006_BOL_INTEGRAL)
)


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
    lnu_shape = resample_template(
        wavelength,
        device_table(RICHARDS2006_WAVE_AA),
        device_table(_RICHARDS2006_LNU_SHAPE),
    )
    # Rescale to the L_bol target: ``norm = 10**log_lbol * L_sun / integral`` formed in
    # log10, so neither the erg/s-scale target (1e44) nor the template's bolometric
    # integral (1e46) is ever a linear float32 intermediate; only the net factor
    # (about 1e-2 to 1e-4 here) is exponentiated.
    norm = pow10(log_lbol + _RICHARDS2006_LOG10_NORM_OFFSET)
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
