# SPDX-License-Identifier: BSD-3-Clause
"""Bernhard+2021 AGN IR torus blocks.

Implements the Bernhard et al. 2021 intrinsic AGN IR templates (AGN_A, AGN_B)
as composable torus blocks, normalized so the total luminosity integrated over
all wavelengths equals ``agn_torus_frac * 10**agn_log_lbol * L_sun``. The
templates are cut below 1 micron (10 000 A) to avoid double-counting the
accretion-disc block's emission, and the silicate term is switched off.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from tengri.components.agn._params import DEFAULT_AGN_TORUS_FRAC
from tengri.components.agn.bernhard21 import _LAM_MAX_AA, bernhard21_agn_lnu
from tengri.components.agn.blocks._protocol import register_agn_block, register_spectral_edges
from tengri.utils.physics_constants import C_AA as _C_AA_PER_S, L_SUN as _L_SUN

__all__ = ["bernhard21_a_block", "bernhard21_b_block"]

#: Shortest wavelength the blocks emit at [Å]: 1 micron.
_CUT_AA = 1.0e4

#: Silicate switch: log10(silicate luminosity / continuum luminosity).  -1000.0
#: makes pow10(log_l_ir + log_si_ratio + ...) underflow to exactly 0 in both
#: float64 and float32, so the silicate term contributes exactly zero.
_SILICATE_OFF = -1000.0


@functools.cache
def _normalization_ratio(template: str) -> float:
    r"""R(template): unit-template power above 1 micron, in units of L_sun.

    .. math::

        R(t) = \frac{1}{L_\odot}
               \int_{\lambda \ge 1\,\mu{\rm m}}
               L_{\nu}^{(t)}(\lambda;\ \log L_{\rm IR}=0)\,d\nu

    where :math:`L_{\nu}^{(t)}` is the Bernhard+2021 unit template
    (``log_l_ir = 0``, silicates off).  At ``log_l_ir = 0`` the template's
    8–1000 micron integral is exactly :math:`1\,L_\odot`, so :math:`R` is also
    the ratio of the full (>= 1 micron) power to the 8–1000 micron IR power.

    The block uses :math:`\log L_{\rm IR} = \log L_{\rm bol} +
    \log_{10}{\rm agn\_torus\_frac} - \log_{10} R`, so that the total power
    above 1 micron is ``agn_torus_frac * 10**agn_log_lbol * L_sun``.

    Computed once per template and cached with :func:`functools.cache` on a
    dense numpy float64 :func:`numpy.geomspace` grid, under
    :func:`jax.ensure_compile_time_eval` so the first call may come from inside
    a :func:`jax.jit` trace.  Never evaluated at import time.
    """
    wave = np.geomspace(_CUT_AA, _LAM_MAX_AA, 200_000)  # 1–997.7 micron, ascending [Å]
    # Concrete evaluation even when the first call happens inside a jit trace.
    with jax.ensure_compile_time_eval():
        l_nu = np.asarray(bernhard21_agn_lnu(wave, 0.0, _SILICATE_OFF, template=template))
    nu = _C_AA_PER_S / wave
    # L = ∫ L_nu dnu = ∫ L_nu · nu · d(ln λ),  λ ascending; trapezoid rule.
    integrand = l_nu * nu
    power = float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(np.log(wave))))
    return power / _L_SUN


def _bernhard21_torus(
    wavelength: Array,
    agn_log_lbol: float,
    agn_torus_frac: float,
    template: str,
) -> Array:
    r"""Bernhard+2021 IR torus L_lambda for one template.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength [Å].
    agn_log_lbol : float
        :math:`\log_{10}(L_{\rm bol}/L_\odot)`.
    agn_torus_frac : float
        Torus covering factor: fraction of :math:`L_{\rm bol}` reprocessed by
        the torus.  Zero returns exactly zero with finite gradients.
    template : {"A", "B"}
        Which Bernhard+2021 continuum template to use.

    Returns
    -------
    L_lambda : ndarray, shape (n_wave,)
        Spectral luminosity density [erg s^-1 A^-1].  Exactly zero below
        10 000 A (1 micron) and exactly zero at ``agn_torus_frac == 0``.
    """
    wave_aa = jnp.asarray(wavelength)
    # Safe frac for the logarithm: at frac == 0 use 1.0 so log10 stays finite;
    # the outer where below forces the output to exactly zero anyway.
    safe_frac = jnp.where(agn_torus_frac > 0.0, agn_torus_frac, 1.0)
    log_l_ir = agn_log_lbol + jnp.log10(safe_frac) - jnp.log10(_normalization_ratio(template))
    l_nu = bernhard21_agn_lnu(wave_aa, log_l_ir, _SILICATE_OFF, template=template)
    # Suppress the sub-micron (UV/optical) tail to avoid double counting the disc.
    l_nu = jnp.where(wave_aa < _CUT_AA, 0.0, l_nu)
    # Exactly zero at agn_torus_frac == 0 with finite gradients (the selected
    # branch carries no dependence on agn_log_lbol or agn_torus_frac).
    l_nu = jnp.where(agn_torus_frac == 0.0, 0.0, l_nu)
    return l_nu * _C_AA_PER_S / wave_aa**2


@register_agn_block(
    "torus",
    "bernhard21_a",
    citation="Bernhard et al. 2021, MNRAS, 503, 2598",
    status="production",
    short_doc="Bernhard+2021 AGN IR template A",
)
def bernhard21_a_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_torus_frac: float = DEFAULT_AGN_TORUS_FRAC,
    **_params,
) -> Array:
    r"""Bernhard+2021 AGN IR torus block (Template A).

    Normalization: the integral over all wavelengths of ``L_lambda`` equals
    ``agn_torus_frac * 10**agn_log_lbol * L_sun``.  The template is cut below
    1 micron (10 000 A) to avoid double-counting the accretion-disc block's
    emission, and the silicate term is switched off.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength [Å].
    agn_log_lbol : float
        :math:`\log_{10}(L_{\rm bol}/L_\odot)`.
    l5100_disc : array_like, scalar
        Ignored (kept for protocol compatibility).
    agn_torus_frac : float, optional
        Torus covering factor: fraction of :math:`L_{\rm bol}` reprocessed by
        the torus.  Default ``0.5``.

    Returns
    -------
    L_lambda : ndarray, shape (n_wave,)
        Spectral luminosity density [erg s^-1 A^-1].  Exactly zero below
        10 000 A and exactly zero at ``agn_torus_frac == 0``.

    Notes
    -----
    **Normalization**: with :math:`R_A` the unit-template power above 1 micron
    in units of :math:`L_\odot`,

    .. math::

        \log L_{\rm IR} = \log L_{\rm bol}
          + \log_{10}{\rm agn\_torus\_frac} - \log_{10} R_A

    so that :math:`\int L_\lambda\,d\lambda
    = {\rm agn\_torus\_frac}\,10^{\log L_{\rm bol}}\,L_\odot`.

    **JIT / grad / vmap**: pure :mod:`jax.numpy` ops.  the normalization ratio
    is a concrete constant computed once (also when first reached inside a
    trace), so ``jax.jit``,
    :func:`jax.grad` (wrt ``agn_log_lbol`` or ``agn_torus_frac``) and
    :func:`jax.vmap` over ``agn_log_lbol`` are all supported and match eager
    evaluation.

    **Approximation**: empirical average templates normalized to :math:`L_{\rm
    IR}` over 8–1000 micron; below 1 micron suppressed to avoid double-counting
    the accretion disc.  Not a radiative-transfer model.

    References
    ----------
    .. [1] Bernhard, E. et al. 2021, MNRAS, 503, 2598,
       "The post-Herschel view of intrinsic AGN emission: constructing
       templates for galaxy and AGN emission at IR wavelengths",
       DOI: 10.1093/mnras/stab419, arXiv: 2102.05663.
    """
    del l5100_disc
    return _bernhard21_torus(wavelength, agn_log_lbol, agn_torus_frac, "A")


@register_agn_block(
    "torus",
    "bernhard21_b",
    citation="Bernhard et al. 2021, MNRAS, 503, 2598",
    status="production",
    short_doc="Bernhard+2021 AGN IR template B",
)
def bernhard21_b_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_torus_frac: float = DEFAULT_AGN_TORUS_FRAC,
    **_params,
) -> Array:
    r"""Bernhard+2021 AGN IR torus block (Template B).

    Normalization: the integral over all wavelengths of ``L_lambda`` equals
    ``agn_torus_frac * 10**agn_log_lbol * L_sun``.  The template is cut below
    1 micron (10 000 A) to avoid double-counting the accretion-disc block's
    emission, and the silicate term is switched off.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength [Å].
    agn_log_lbol : float
        :math:`\log_{10}(L_{\rm bol}/L_\odot)`.
    l5100_disc : array_like, scalar
        Ignored (kept for protocol compatibility).
    agn_torus_frac : float, optional
        Torus covering factor: fraction of :math:`L_{\rm bol}` reprocessed by
        the torus.  Default ``0.5``.

    Returns
    -------
    L_lambda : ndarray, shape (n_wave,)
        Spectral luminosity density [erg s^-1 A^-1].  Exactly zero below
        10 000 A and exactly zero at ``agn_torus_frac == 0``.

    Notes
    -----
    **Normalization**: with :math:`R_B` the unit-template power above 1 micron
    in units of :math:`L_\odot`,

    .. math::

        \log L_{\rm IR} = \log L_{\rm bol}
          + \log_{10}{\rm agn\_torus\_frac} - \log_{10} R_B

    so that :math:`\int L_\lambda\,d\lambda
    = {\rm agn\_torus\_frac}\,10^{\log L_{\rm bol}}\,L_\odot`.

    **JIT / grad / vmap**: pure :mod:`jax.numpy` ops.  the normalization ratio
    is a concrete constant computed once (also when first reached inside a
    trace), so ``jax.jit``,
    :func:`jax.grad` (wrt ``agn_log_lbol`` or ``agn_torus_frac``) and
    :func:`jax.vmap` over ``agn_log_lbol`` are all supported and match eager
    evaluation.

    **Approximation**: empirical average templates normalized to :math:`L_{\rm
    IR}` over 8–1000 micron; below 1 micron suppressed to avoid double-counting
    the accretion disc.  Not a radiative-transfer model.

    References
    ----------
    .. [1] Bernhard, E. et al. 2021, MNRAS, 503, 2598,
       "The post-Herschel view of intrinsic AGN emission: constructing
       templates for galaxy and AGN emission at IR wavelengths",
       DOI: 10.1093/mnras/stab419, arXiv: 2102.05663.
    """
    del l5100_disc
    return _bernhard21_torus(wavelength, agn_log_lbol, agn_torus_frac, "B")


def _bernhard21_edges() -> tuple[float, ...]:
    """The blocks' two steps [Å]: the 1 micron cut and the template's last node."""
    return (_CUT_AA, float(_LAM_MAX_AA))


for _name in ("bernhard21_a", "bernhard21_b"):
    register_spectral_edges("torus", _name)(_bernhard21_edges)
