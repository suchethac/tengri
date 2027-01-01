# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the corona-anchored mm core and the 14-150 keV corona band keys.

``radio_agn_core_mm`` pins the Kawamuro+2022 (BASS XXXII, ApJ 938, 87, Table 6)
relation between :math:`\\nu L_\\nu(230\\,\\mathrm{GHz})` and the model's own hard
X-ray corona luminosity, with a power-law spectrum in :math:`\\alpha_{\\rm mm}`
about 230 GHz and an exponential cutoff above it. The X-ray side contributes the
``agn_14_150`` band keys, checked here against an independent numpy quadrature
of the corona shape.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from tengri.components.radio.radio import radio_agn_core_mm
from tengri.components.xray import xray as xray_mod
from tengri.components.xray.xray import (
    xray_anisotropy,
    xray_total_log_band_luminosities,
    xray_total_lopez24_log_band_luminosities,
)

# Kawamuro+2022 Table 6, independent of the module's own table.
_SLOPE = {"14_150": 1.19, "2_10": 1.08}
_INTERCEPT = {"14_150": -12.74, "2_10": -7.41}

_NU_230 = 230.0e9  # Hz
_NU_CUT = 1.0e12  # Hz


def _lnu(nu_hz, log_l_anchor, offset_dex, alpha_mm, anchor):
    """``radio_agn_core_mm`` on Python floats, as plain float64."""
    return float(
        radio_agn_core_mm(
            jnp.asarray(float(nu_hz)),
            jnp.asarray(float(log_l_anchor)),
            jnp.asarray(float(offset_dex)),
            jnp.asarray(float(alpha_mm)),
            anchor=anchor,
        )
    )


@pytest.mark.parametrize("anchor", ["14_150", "2_10"])
@pytest.mark.parametrize("offset_dex", [0.0, 0.3])
@pytest.mark.parametrize("log_l_anchor", [41.0, 43.0, 44.5])
@pytest.mark.regression_paper
def test_anchor_relation_at_230_ghz(log_l_anchor, offset_dex, anchor):
    r"""At 230 GHz, ``nu L_nu`` equals the Kawamuro+2022 Table 6 relation (rtol 1e-12).

    Reference: Kawamuro et al. 2022, ApJ 938, 87, Table 6:
    ``log10(nu L_nu(230 GHz)) = slope * log10(L_anchor) + intercept + offset``
    with (1.19, -12.74) for the 14-150 keV anchor and (1.08, -7.41) for 2-10 keV.
    The relation is exact by construction at the anchor frequency, so the
    tolerance is the float64 round-off of one pow10/log10 pair, not a fit error:
    1e-12 leaves six orders of magnitude over that round-off (~5e-15).
    """
    nu = _NU_230
    expected = 10.0 ** (_SLOPE[anchor] * log_l_anchor + _INTERCEPT[anchor] + offset_dex)
    got = nu * _lnu(nu, log_l_anchor, offset_dex, 0.5, anchor)
    assert got == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("anchor", ["14_150", "2_10"])
@pytest.mark.parametrize("alpha_mm", [-0.5, 0.5, 1.5])
@pytest.mark.regression_paper
def test_power_law_index_below_230_ghz(alpha_mm, anchor):
    r"""Below 230 GHz the log-log slope of ``L_nu`` is exactly ``-alpha_mm`` (1e-10).

    Reference: the tengri mm-core power-law convention about the 230 GHz anchor;
    below the anchor the cutoff is 1, so the function must carry
    ``d log10 L_nu / d log10 nu = -alpha_mm``. Exact by construction, so the
    tolerance is float64 round-off of the two log10 evaluations.
    """
    nu1, nu2 = 5.0e10, 1.5e11  # both below 230 GHz
    d = (
        math.log10(_lnu(nu2, 43.0, 0.0, alpha_mm, anchor))
        - math.log10(_lnu(nu1, 43.0, 0.0, alpha_mm, anchor))
    ) / (math.log10(nu2) - math.log10(nu1))
    assert d == pytest.approx(-alpha_mm, abs=1e-10)


@pytest.mark.parametrize("anchor", ["14_150", "2_10"])
@pytest.mark.regression_paper
def test_exponential_cutoff_above_230_ghz(anchor):
    r"""Above 230 GHz the core is the power law times ``exp(-(nu-230 GHz)/1e12 Hz)``.

    Reference: the tengri mm-core cutoff convention (this PR): the power-law
    extrapolation is suppressed by ``exp(-(nu - nu_230)/nu_cut)`` with
    ``nu_cut = 1e12 Hz``, 1 below 230 GHz. Exact by construction, so rtol 1e-12
    is float64 round-off. At 1e13 Hz the factor is exp(-9.77) = 5.7e-5, so the
    full core there is below 1e-3 of the bare power law.
    """
    log_l_anchor, alpha_mm = 43.0, 0.5

    def power_law(nu):
        return 10.0 ** (
            _SLOPE[anchor] * log_l_anchor
            + _INTERCEPT[anchor]
            - math.log10(_NU_230)
            - alpha_mm * math.log10(nu / _NU_230)
        )

    for nu in (3.0e11, 1.0e12, 2.0e12):
        got = _lnu(nu, log_l_anchor, 0.0, alpha_mm, anchor)
        factor = math.exp(-(nu - _NU_230) / _NU_CUT) if nu > _NU_230 else 1.0
        expected = power_law(nu) * factor
        assert got == pytest.approx(expected, rel=1e-12)
    nu = 1.0e13
    assert _lnu(nu, log_l_anchor, 0.0, alpha_mm, anchor) < 1e-3 * power_law(nu)


@pytest.mark.parametrize("anchor", ["14_150", "2_10"])
@pytest.mark.gradient
def test_gradients_finite_and_nonzero(anchor):
    """``jax.grad`` of ``sum(L_nu)`` w.r.t. offset, alpha and log-anchor.

    Differentiating ``sum(L_nu)`` with respect to ``radio_core_mm_offset``
    (via ``offset_dex``), ``radio_core_alpha_mm`` (via ``alpha_mm``) and the
    X-ray anchor ``log_l_anchor``. At the ``-inf`` anchor the result is exactly
    0, so every gradient must be finite (the masked zero, not a NaN). With a
    finite anchor all three are finite and non-zero: ``offset_dex`` enters
    linearly in the exponent, ``alpha_mm`` and ``log_l_anchor`` enter
    multiplicatively, so no gradient can vanish.
    """
    nu = jnp.asarray([5.0e10, 1.0e11, _NU_230, 1.0e12])
    args = (jnp.asarray(43.0), jnp.asarray(0.1), jnp.asarray(0.5))

    # -inf anchor: finite gradients, the where-mask zeroes them.
    out_inf = radio_agn_core_mm(nu, -jnp.inf, args[1], args[2], anchor=anchor)
    assert jnp.all(out_inf == 0.0)
    g_off_inf = jax.grad(
        lambda o: jnp.sum(radio_agn_core_mm(nu, -jnp.inf, o, 0.5, anchor=anchor))
    )(0.1)
    g_al_inf = jax.grad(lambda a: jnp.sum(radio_agn_core_mm(nu, -jnp.inf, 0.1, a, anchor=anchor)))(
        0.5
    )
    g_log_inf = jax.grad(lambda x: jnp.sum(radio_agn_core_mm(nu, x, 0.1, 0.5, anchor=anchor)))(
        jnp.asarray(43.0)
    )
    for g in [g_off_inf, g_al_inf, g_log_inf]:
        # grad-assert: finite-only -- the -inf arm pins the masked zero by design;
        # the finite arm below carries the finite-and-non-zero claim.
        assert jnp.all(jnp.isfinite(g))
    assert jnp.all(g_off_inf == 0.0)

    # finite anchor: gradients finite and non-zero, eagerly and under jit.
    def grad_off(o):
        return jnp.sum(radio_agn_core_mm(nu, 43.0, o, 0.5, anchor=anchor))

    def grad_alpha(a):
        return jnp.sum(radio_agn_core_mm(nu, 43.0, 0.1, a, anchor=anchor))

    def grad_log(x):
        return jnp.sum(radio_agn_core_mm(nu, x, 0.1, 0.5, anchor=anchor))

    for grad_fn, arg in ((grad_off, args[1]), (grad_alpha, args[2]), (grad_log, args[0])):
        for g in (jax.grad(grad_fn)(arg), jax.jit(jax.grad(grad_fn))(arg)):
            assert jnp.all(jnp.isfinite(g))
            assert jnp.any(g != 0.0)


@pytest.mark.parametrize("anchor", ["14_150", "2_10"])
@pytest.mark.contract
def test_jit_vmap_match_eager_loop(anchor):
    """Public surface: ``radio_agn_core_mm`` under ``jit`` and ``vmap``.

    The vectorized call must equal an eager per-element loop exactly; the
    jitted call may differ only at round-off (XLA fuses ``pow10`` and ``exp``,
    measured 2e-14 relative), so it is held to rtol 1e-13: the sampler batches
    the mm core over posterior draws, and a jit/vmap-only discrepancy would
    silently fit a different model.
    """
    nus = jnp.array([5.0e10, 1.0e11, _NU_230, 1.0e12, 3.0e12])
    log_anchors = jnp.array([41.0, 43.0, 44.5, 42.0, 43.5, 41.5, 44.0, 42.5])
    offsets = jnp.array([0.0, 0.1, -0.2, 0.3, 0.0, 0.3, -0.1, 0.2])
    alphas = jnp.array([0.5, 1.5, -0.5, 0.5, 2.0, 0.0, 1.0, 0.7])

    def total(log_l, off, alpha):
        # Broadcast: nus maps over frequencies, the scalars over draws.
        return jnp.sum(radio_agn_core_mm(nus, log_l, off, alpha, anchor=anchor))

    vmapped = jax.vmap(total, in_axes=(0, 0, 0), out_axes=0)(log_anchors, offsets, alphas)
    jitted = jax.jit(jax.vmap(total))(log_anchors, offsets, alphas)
    eager = np.array(
        [float(total(l, o, a)) for l, o, a in zip(log_anchors, offsets, alphas, strict=True)]
    )
    assert np.array_equal(np.asarray(vmapped), eager)
    np.testing.assert_allclose(np.asarray(jitted), eager, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("anchor", ["14_150", "2_10"])
@pytest.mark.contract
def test_float32_finite_and_close_to_float64(anchor):
    """``radio_agn_core_mm`` values at log-anchor 44 in pure float32.

    Public surface: a float32 build must stay finite and within 1e-4 relative
    of the float64 evaluation. 1e-4 is two orders above float32 round-off
    (~1e-6 per pow10/exp pair) so it flags a broken float32 path, not noise.
    """
    nus = (5.0e10, 1.0e11, _NU_230, 1.0e12, 3.0e12)
    with jax.enable_x64(False):
        got = np.asarray(
            radio_agn_core_mm(
                jnp.array(nus, dtype=jnp.float32),
                jnp.asarray(44.0, dtype=jnp.float32),
                jnp.asarray(0.1, dtype=jnp.float32),
                jnp.asarray(0.5, dtype=jnp.float32),
                anchor=anchor,
            ),
            dtype=np.float32,
        ).astype(np.float64)
    expected = np.asarray([_lnu(n, 44.0, 0.1, 0.5, anchor) for n in nus])
    assert np.all(np.isfinite(got))
    assert np.all(got > 0.0)
    assert np.max(np.abs(got / expected - 1.0)) < 1e-4


#: keV to Hz, E / h, written here so the reference does not read tengri's constant.
_KEV_HZ = 2.417989242e17


def _corona_quadrature(e1, e2, gamma, e_cut):
    """``scipy.integrate.quad`` of the unabsorbed corona shape over [e1, e2] keV, in Hz.

    The shape is ``(E/2)^(1-Gamma) exp(-(E-2)/E_cut)`` normalized to 1 at
    2 keV, integrated against frequency, ``d nu = (keV to Hz) dE``. Written
    from the published corona definition, independently of tengri's closed form.
    """
    value, _ = quad(
        lambda e: (e / 2.0) ** (1.0 - gamma) * math.exp(-(e - 2.0) / e_cut),
        e1,
        e2,
        epsabs=0.0,
        epsrel=1e-12,
        limit=200,
    )
    return value * _KEV_HZ


@pytest.mark.regression_paper
@pytest.mark.parametrize(("gamma", "e_cut"), [(1.8, 300.0), (2.2, 100.0)])
def test_xray_agn_14_150_keys_match_numpy_quadrature(gamma, e_cut):
    r"""The ``agn_14_150`` keys equal log-amplitude + log of a numpy quadrature.

    Reference: the yang20 corona definition (Yang+2022 anisotropy applied to
    the alpha_ox anchor) and the lopez24 12 um anchor (Lopez+2024), with the
    corona shape ``(E/2)^(1-Gamma) exp(-(E-2)/E_cut)``. yang20:
    ``agn_14_150 = log_l_2kev + log10(anisotropy * Q(14,150))``. lopez24:
    ``agn_14_150 = log_l_12um - alpha_irx + log10(Q(14,150)/Q(2,10))``.
    Tolerance: rtol 1e-6,
    from the trapezoid-vs-closed-form comparison documented on
    ``_corona_quadrature``.
    """
    cos_inc, a1, a2 = 0.7, 0.5, 0.0
    closed = float(xray_mod._intrinsic_corona_band_integral(14.0, 150.0, gamma, e_cut))
    assert closed == pytest.approx(_corona_quadrature(14.0, 150.0, gamma, e_cut), rel=1e-6)

    yang = xray_total_log_band_luminosities(
        l_2500_30deg=1.0e28,
        gamma_agn=gamma,
        E_cut=e_cut,
        cos_inc=cos_inc,
        a1=a1,
        a2=a2,
        log_nh=-jnp.inf,  # no absorber: the key carries the intrinsic corona
    )
    anisotropy = float(xray_anisotropy(1.0, cos_inc, a1=a1, a2=a2))
    expected = float(yang["lnu_2kev_30deg"]) + math.log10(
        anisotropy * _corona_quadrature(14.0, 150.0, gamma, e_cut)
    )
    assert float(yang["agn_14_150"]) == pytest.approx(expected, rel=1e-6)
    # Same anchor and anisotropy: the two keys differ only by the band integrals.
    e_lo, e_hi = xray_mod.CORONA_TOTAL_BAND_KEV
    band_ratio = math.log10(
        _corona_quadrature(14.0, 150.0, gamma, e_cut)
        / _corona_quadrature(e_lo, e_hi, gamma, e_cut)
    )
    assert float(yang["agn_14_150"]) - float(yang["agn_total"]) == pytest.approx(
        band_ratio, abs=1e-9
    )

    lopez = xray_total_lopez24_log_band_luminosities(
        log_l_12um_erg=44.0,
        alpha_irx=0.3,
        gamma_agn=gamma,
        E_cut=e_cut,
        log_nh=-jnp.inf,  # no absorber: T = 1, so the scattered term is exactly 1.01
    )
    # lopez24 sets the intrinsic 2-10 keV luminosity to nuL_nu(12 um) / 10**alpha_irx,
    # and the corona shape carries it to 14-150 keV.
    ratio = _corona_quadrature(14.0, 150.0, gamma, e_cut) / _corona_quadrature(
        2.0, 10.0, gamma, e_cut
    )
    expected = 44.0 - 0.3 + math.log10(ratio)
    assert float(lopez["agn_14_150"]) == pytest.approx(expected, rel=1e-6)


@pytest.mark.contract
def test_unknown_anchor_raises():
    """An unknown anchor name raises ``ValueError`` naming both valid anchors."""
    with pytest.raises(ValueError, match="14_150") as excinfo:
        radio_agn_core_mm(jnp.asarray(_NU_230), 43.0, 0.0, 0.5, anchor="20_100")
    assert "2_10" in str(excinfo.value)
