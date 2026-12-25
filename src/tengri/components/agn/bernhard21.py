# SPDX-License-Identifier: BSD-3-Clause
"""Bernhard et al. 2021 X-ray-selected intrinsic AGN IR templates.

Implements the Bernhard+2021 empirical AGN IR templates (AGN_A, AGN_B, AGN_Siem)
repackaged from the iragnsep package v7.3.2 (MIT license). The templates are
empirical average SEDs of 100 Swift-BAT X-ray-selected local AGN at z < 0.3.

References
----------
.. [1] Bernhard, E. et al. 2021, MNRAS, 503, 2598, "The post-Herschel view of
   intrinsic AGN emission: constructing templates for galaxy and AGN emission
   at IR wavelengths",
   DOI: 10.1093/mnras/stab419, arXiv: 2102.05663.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from tengri.utils.physics_constants import C_AA
from tengri.utils.scale import pow10
from tengri.utils.sed_quantities import LOG10_L_SUN

# LOG10_L_SUN is not defined in tengri.utils.physics_constants (only L_SUN is);
# keep the sed_quantities copy, which is float(np.log10(L_SUN)) with the same L_SUN.

# ── Load template npz data at import time ────────────────────────────────

_NPZ_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "bernhard21"
    / "bernhard21_agn_templates.npz"
)
_NPZ = np.load(str(_NPZ_PATH), allow_pickle=False)

_wave_aa = _NPZ["wave_aa"]  # ascending Angstrom, 0.1–997.7 µm → 1000–9977000 Å
_agn_a_raw = _NPZ["agn_a"]  # nu L_nu [Lsun]
_agn_b_raw = _NPZ["agn_b"]  # nu L_nu [Lsun]
_agn_siem_raw = _NPZ["agn_siem"]  # nu L_nu [Lsun]

# ── Template range in Angstrom (from the actual data nodes) ──────────────

# The template data spans 0.1–997.7 micron; use the actual node min/max so
# edge nodes are not misclassified as outside due to 997.7 * 1e4 rounding.
_LAM_MIN_AA = float(_wave_aa.min())  # ~1000 Å (0.1 micron)
_LAM_MAX_AA = float(_wave_aa.max())  # ~9 977 000 Å (997.7 micron)

# ── 8–1000 micron mask: bounds derived from micron constants * 1e4 ───────

_IR_MIN_MIC = 8.0  # L_IR integration lower bound [micron]
_IR_MAX_MIC = 1000.0  # L_IR integration upper bound [micron]
_IR_MIN_AA = _IR_MIN_MIC * 1e4  # 80 000 Å
_IR_MAX_AA = _IR_MAX_MIC * 1e4  # 10 000 000 Å
_MASK8_1K = (_wave_aa >= _IR_MIN_AA) & (_wave_aa <= _IR_MAX_AA)


def _trapz_dlnl(y, xln):
    """Trapezoid rule ∫ y d(ln x) = sum (y[i+1]+y[i])/2 * Δln x_i."""
    dln = np.diff(xln)
    yn = (y[1:] + y[:-1]) / 2
    return float(np.sum(yn * dln))


# Compute I for each template (8–1000 micron, d ln λ)
_I_a = _trapz_dlnl(_agn_a_raw[_MASK8_1K], np.log(_wave_aa[_MASK8_1K]))
_I_b = _trapz_dlnl(_agn_b_raw[_MASK8_1K], np.log(_wave_aa[_MASK8_1K]))
_I_s = _trapz_dlnl(_agn_siem_raw[_MASK8_1K], np.log(_wave_aa[_MASK8_1K]))

# Store shapes divided by I → unit L_IR; guard floor before log10 at load time
_FLOOR = 1e-30  # small positive floor; templates are positive, prevents log10(-/0)
_agn_a_shape = np.where(_agn_a_raw > _FLOOR, _agn_a_raw / _I_a, _FLOOR / _I_a)
_agn_b_shape = np.where(_agn_b_raw > _FLOOR, _agn_b_raw / _I_b, _FLOOR / _I_b)
_agn_siem_shape = np.where(_agn_siem_raw > _FLOOR, _agn_siem_raw / _I_s, _FLOOR / _I_s)

# Log10 of the shape, with floor guard
_log10_agn_a_shape = np.log10(_agn_a_shape)
_log10_agn_b_shape = np.log10(_agn_b_shape)
_log10_agn_siem_shape = np.log10(_agn_siem_shape)

# ── Wavelength constants ─────────────────────────────────────────────────

_LOG10_C_AA = float(np.log10(C_AA))  # log10(c) where c = C_AA Å/s


# ── Public function ──────────────────────────────────────────────────────


def bernhard21_agn_lnu(wave_aa, log_l_ir, log_si_ratio, *, template):
    r"""Bernhard+2021 empirical AGN IR template evaluated at *wave_aa*.

    Computes :math:`L_\nu` [erg s^{-1} Hz^{-1}] from the three empirical
    templates :math:`\texttt{AGN_A}`, :math:`\texttt{AGN_B}`, and
    :math:`\texttt{AGN_Siem}` (silicate emission), with free logarithmic
    normalization :math:`\log_{10}(L_{\rm IR}/L_\odot)` and optional silicate
    emission strength.

    Parameters
    ----------
    wave_aa : array_like, shape (n_wave,)
        Rest-frame wavelength grid [Å].  Values outside the template range
        (:math:`\lambda < 0.1` micron or :math:`\lambda > 997.7` micron) yield
        exactly zero.
    log_l_ir : float
        Log10 of the continuum template's rest-frame 8–1000 micron luminosity
        in :math:`L_\odot` :math:`\log_{10}(L_{\rm IR}/L_\odot)`.
    log_si_ratio : float
        Log10 ratio of silicate-emission luminosity to continuum luminosity:
        :math:`\log_{10}\big(L_{8-1000}(\texttt{Si emi}) /
        L_{8-1000}(\texttt{continuum})\big)`.
    template : {"A", "B"}
        Which AGN continuum template to use.  ``"A"`` selects ``AGN_A``;
        ``"B"`` selects ``AGN_B``.  Any other value raises ``ValueError``.

    Returns
    -------
    L_nu : ndarray, shape (n_wave,)
        Spectral luminosity density :math:`L_\nu` [erg s^{-1} Hz^{-1}].

    Notes
    -----
    **Normalization definition**: at load time each template's 8–1000 micron
    integral is

    .. math:: I = \int_{8}^{1000} \nu L_\nu \, d\ln\lambda

    computed by the trapezoid rule on the template's own nodes restricted to
    :math:`8 \le \lambda \le 1000` micron.  The stored shapes are divided by
    :math:`I`, so they represent :math:`\nu L_\nu / I` in units of unit
    :math:`L_{\rm IR}`.

    **Evaluation**: :math:`\log_{10}(\nu L_\nu / I)` is interpolated linearly
    in :math:`\log_{10}\lambda` onto the output wavelength grid.  Then

    .. math:: \log_{10} L_\nu = \log_{10}\text{shape} + \log_{10} L_{\rm IR}
       + \log_{10} L_\odot - \log_{10} \nu , \qquad \nu = c / \lambda

    carried entirely in the log domain and exponentiated once with
    :func:`~tengri.utils.scale.pow10` (float32-safe: never forms
    :math:`10^{\log_{10} L_{\rm IR}} \cdot L_\odot` as a linear intermediate).

    The silicate term uses the same logic with the Si shape and
    :math:`\log_{10} L_{\rm IR} + \log_{10} {\rm Si\ ratio}` in place of
    :math:`\log_{10} L_{\rm IR}`.

    **Outside range**: for :math:`\lambda < 0.1` micron or
    :math:`\lambda > 997.7` micron the function returns exactly zero (via
    :func:`jax.numpy.where`, so gradients stay finite).

    **JIT / grad / vmap**: pure :mod:`jax.numpy` ops (linear interpolation in
    log-log), exponentiation via :func:`~tengri.utils.scale.pow10`.  The Si
    term is always added; :func:`jax.numpy.exp` (inside :func:`pow10`) of a
    very negative exponent underflows to 0, so no Python branch on traced
    values is needed.  Vmap over batches of ``(log_l_ir, log_si_ratio)``
    matches eager loops.

    **Template AGN_A** carries an intrinsic UV-optical power law below 1 micron,
    which overlaps any accretion-disc block.

    **Approximation**: these are empirical average templates; they are not
    physically motivated radiative-transfer models.

    References
    ----------
    .. [1] Bernhard, E. et al. 2021, MNRAS, 503, 2598,
       "The post-Herschel view of intrinsic AGN emission: constructing
       templates for galaxy and AGN emission at IR wavelengths", DOI: 10.1093/mnras/stab419,
       arXiv: 2102.05663.
    """
    # ── validate template name ──────────────────────────────────────
    if template not in ("A", "B"):
        raise ValueError(
            f"template must be 'A' or 'B', got '{template}'. Both AGN_A and AGN_B are available."
        )

    # ── convert input to jax arrays (default float dtype) ───────────
    wave = jnp.asarray(wave_aa)
    dtype = wave.dtype

    # Module-level template arrays are numpy float64; cast to the input
    # dtype so jit/vmap work under both float32 and float64.
    _wave = jnp.asarray(_wave_aa, dtype=dtype)

    # ── outside-range mask: exactly 0 for lambda < 0.1 micron or > 997.7 micron ──
    outside = (wave < _LAM_MIN_AA) | (wave > _LAM_MAX_AA)

    # ── select template shape ─────────────────────────────────────
    _shape = _log10_agn_a_shape if template == "A" else _log10_agn_b_shape
    log10_shape = jnp.asarray(_shape, dtype=dtype)

    # ── interpolate log10_shape linearly in log10 lambda ────────────
    log10_lambda_t = jnp.log10(_wave)
    log10_lambda_out = jnp.log10(wave)
    log10_shape_interp = jnp.interp(
        log10_lambda_out,
        log10_lambda_t,
        log10_shape,
    )

    # ── compute -log10(nu) = log10(lambda) - log10(c) ─────────────
    neg_log10_nu = log10_lambda_out - _LOG10_C_AA

    # Continuum term: log10 L_nu = log10_shape + log_l_ir + LOG10_L_SUN - log10(nu)
    log10_L_nu = log10_shape_interp + log_l_ir + LOG10_L_SUN + neg_log10_nu
    L_nu = pow10(log10_L_nu)
    L_nu = jnp.where(outside, 0.0, L_nu)

    # Si term: same logic with the Si shape and log_l_ir + log_si_ratio.
    # Always added: pow10 of a very negative exponent underflows to 0, so no
    # Python branch on traced values (jit/vmap-safe).
    log10_shape_s = jnp.asarray(_log10_agn_siem_shape, dtype=dtype)
    log10_shape_s_interp = jnp.interp(
        log10_lambda_out,
        log10_lambda_t,
        log10_shape_s,
    )
    log10_L_nu_s = log10_shape_s_interp + log_l_ir + log_si_ratio + LOG10_L_SUN + neg_log10_nu
    L_nu_s = pow10(log10_L_nu_s)
    L_nu = L_nu + jnp.where(outside, 0.0, L_nu_s)

    return L_nu
