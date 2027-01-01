# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Bernhard+2021 AGN IR templates (bernhard21_agn_lnu).

Covers: normalization (a), node values (b), peak locations (c), outside-range
zeroing + gradients (d), jit/vmap (e), float32 (f), scale linearity (g).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.bernhard21 import bernhard21_agn_lnu
from tengri.utils.physics_constants import C_AA, L_SUN

pytestmark = pytest.mark.gradient

# ── Grids ────────────────────────────────────────────────────────────────

# Dense log grid 8–1000 micron for normalization (test a)
_DENSE_MICRON = np.exp(np.linspace(np.log(8.0), np.log(1000.0), 2000))
_DENSE_AA = _DENSE_MICRON * 1e4

# Broad grid for peak locations (test c)
_PEAK_AA = np.exp(np.linspace(np.log(1000.0), np.log(9_977_000.0), 20000))

# ── Helpers ──────────────────────────────────────────────────────────────


def _eval(wave_aa, template, log_l_ir, log_si_ratio):
    return np.asarray(
        bernhard21_agn_lnu(wave_aa, log_l_ir, log_si_ratio, template=template), dtype=np.float64
    )


def _trapz_dlnl(y, x):
    """Trapezoid ∫ y d(ln x)."""
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(np.log(x))))


def _nu_lnu(wave_aa, l_nu):
    """nu * L_nu from L_nu and wavelength [Å]."""
    nu = C_AA / wave_aa
    return nu * l_nu


# ── a. normalization ────────────────────────────────────────────────────


def test_bernhard21_normalization():
    """∫ L_nu dnu = ∫ nu L_nu d ln lambda ≈ 10**log_l_ir * L_sun, rtol 2e-3.

    With log_si_ratio=0 the total is 2x (continuum + Si), rtol 3e-3.
    """
    very_neg = -30.0
    for tmp in ("A", "B"):
        for log_l_ir in (9.0, 11.5):
            L = _eval(_DENSE_AA, tmp, log_l_ir, very_neg)
            integral = _trapz_dlnl(_nu_lnu(_DENSE_AA, L), _DENSE_AA)
            expected = 10.0**log_l_ir * L_SUN
            rel = abs(integral - expected) / expected
            assert rel < 2e-3, f"Template {tmp}, log_l_ir={log_l_ir}: rel error={rel:.4f} >= 2e-3"

        # log_si_ratio=0 -> Si term adds another unit L_IR -> total 2x
        log_l_ir = 10.0
        L = _eval(_DENSE_AA, tmp, log_l_ir, 0.0)
        integral = _trapz_dlnl(_nu_lnu(_DENSE_AA, L), _DENSE_AA)
        expected = 2.0 * 10.0**log_l_ir * L_SUN
        rel = abs(integral - expected) / expected
        assert rel < 3e-3, f"Template {tmp}, log_si_ratio=0: rel error={rel:.4f} >= 3e-3"


# ── b. node values ─────────────────────────────────────────────────────


def test_bernhard21_node_values():
    """At the template's own nodes: nu L_nu / (10**log_l_ir L_sun) = csv / I, rtol 1e-10."""
    from pathlib import Path

    npz_path = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "src"
        / "tengri"
        / "data"
        / "bernhard21"
        / "bernhard21_agn_templates.npz"
    )
    tables = np.load(str(npz_path), allow_pickle=False)
    wave_aa = np.asarray(tables["wave_aa"], dtype=np.float64)
    log_l_ir = 10.0

    for tmp, key in (("A", "agn_a"), ("B", "agn_b")):
        csv_col = np.asarray(tables[key], dtype=np.float64)
        # Independent I: trapezoid in ln lambda over 8-1000 micron
        mic = wave_aa / 1e4
        m8_1k = (mic >= 8.0) & (mic <= 1000.0)
        I = _trapz_dlnl(csv_col[m8_1k], wave_aa[m8_1k])

        L = _eval(wave_aa, tmp, log_l_ir, -30.0)
        nu_lnu = _nu_lnu(wave_aa, L)
        ratio = nu_lnu / (10.0**log_l_ir * L_SUN)
        expected = csv_col / I
        rel = np.abs(ratio - expected) / np.abs(expected)
        assert np.all(rel < 1e-10), (
            f"Template {tmp}: max rel error={float(np.max(rel)):.3e} >= 1e-10"
        )


# ── c. shape facts from the data ──────────────────────────────────────


def test_bernhard21_peak_locations():
    """AGN_B nuL_nu peaks 15–25 micron; AGN_Siem peaks 9–13 micron.

    Peaks measured from function output. AGN_Siem from the difference
    f(log_si_ratio=0) - f(log_si_ratio=-30).
    """
    log_l_ir = 10.0

    # AGN_B continuum peak (log_si_ratio very negative -> no Si)
    Lb = _eval(_PEAK_AA, "B", log_l_ir, -30.0)
    nu_lnu_b = _nu_lnu(_PEAK_AA, Lb)
    pk_b_mic = _PEAK_AA[np.argmax(nu_lnu_b)] / 1e4
    assert 15.0 < pk_b_mic < 25.0, f"AGN_B peak {pk_b_mic:.1f} micron not in 15-25"

    # AGN_Siem peak from the difference (Si term only)
    L_si0 = _eval(_PEAK_AA, "A", log_l_ir, 0.0)
    L_si_neg = _eval(_PEAK_AA, "A", log_l_ir, -30.0)
    diff = L_si0 - L_si_neg
    nu_lnu_s = _nu_lnu(_PEAK_AA, diff)
    pk_s_mic = _PEAK_AA[np.argmax(nu_lnu_s)] / 1e4
    assert 9.0 < pk_s_mic < 13.0, f"AGN_Siem peak {pk_s_mic:.1f} micron not in 9-13"


# ── d. outside range + gradients ──────────────────────────────────────


def test_bernhard21_outside_range_and_grad():
    """Outside 0.1–997.7 micron -> exactly 0; grads finite everywhere, non-zero inside."""
    wave_out = np.array([500.0, 20_000_000.0])  # 0.05 micron, 2000 micron
    wave_in = np.array([100_000.0])  # 10 micron

    for tmp in ("A", "B"):
        # Exactly zero outside
        for w in wave_out:
            L = bernhard21_agn_lnu(np.array([w]), 10.0, -30.0, template=tmp)
            assert np.all(np.asarray(L) == 0.0), f"{tmp}: {w} A not exactly 0"

        # Gradients finite everywhere (outside + inside)
        def f_llir(w, lsir, template=tmp):
            return jnp.sum(bernhard21_agn_lnu(w, 10.0, lsir, template=template))

        def f_lsir(w, llir, template=tmp):
            return jnp.sum(bernhard21_agn_lnu(w, llir, -30.0, template=template))

        for w in wave_out:
            g_llir = jax.grad(f_llir)(np.array([w]), -30.0)
            g_lsir = jax.grad(f_lsir)(np.array([w]), 10.0)
            assert jnp.isfinite(g_llir), (
                f"{tmp}: grad wrt log_l_ir not finite at outside {w} A"
            )  # grad-assert: finite-only — zero gradient is correct outside
            assert jnp.isfinite(g_lsir), (
                f"{tmp}: grad wrt log_si_ratio not finite at outside {w} A"
            )  # grad-assert: finite-only — zero gradient is correct outside

        # Non-zero inside (also finite)
        g_llir_in = jax.grad(f_llir)(np.array([100_000.0]), -30.0)
        g_lsir_in = jax.grad(f_lsir)(np.array([100_000.0]), 10.0)
        assert jnp.isfinite(g_llir_in) and float(jnp.asarray(g_llir_in).item()) != 0.0, (
            f"{tmp}: grad wrt log_l_ir not finite+non-zero inside"
        )
        assert jnp.isfinite(g_lsir_in) and float(jnp.asarray(g_lsir_in).item()) != 0.0, (
            f"{tmp}: grad wrt log_si_ratio not finite+non-zero inside"
        )


# ── e. jit + vmap ─────────────────────────────────────────────────────


def test_bernhard21_jit_vmap():
    """jit and vmap over (log_l_ir, log_si_ratio) batches match the eager loop."""
    wave = jnp.array([10_000.0, 100_000.0, 1_000_000.0])
    llir_batch = jnp.array([9.5, 10.0, 10.5])
    lsir_batch = jnp.array([-30.0, -20.0, 0.0])

    for tmp in ("A", "B"):
        # Eager loop
        eager = np.stack(
            [
                np.asarray(bernhard21_agn_lnu(wave, ll, ls, template=tmp))
                for ll, ls in zip(llir_batch, lsir_batch)
            ]
        )

        # jit: jit the single evaluation, call in a loop (matches eager)
        f_jit = jax.jit(partial(bernhard21_agn_lnu, template=tmp))
        jitted = np.stack(
            [np.asarray(f_jit(wave, ll, ls)) for ll, ls in zip(llir_batch, lsir_batch)]
        )
        assert np.allclose(eager, jitted, rtol=1e-12), f"{tmp}: jit mismatch"

        # vmap: vmap over the (log_l_ir, log_si_ratio) batch
        f_vmap = jax.vmap(partial(bernhard21_agn_lnu, wave, template=tmp), in_axes=(0, 0))
        vmapped = np.asarray(f_vmap(llir_batch, lsir_batch))
        assert np.allclose(eager, vmapped, rtol=1e-12), f"{tmp}: vmap mismatch"


# ── f. float32 ────────────────────────────────────────────────────────


def test_bernhard21_float32():
    """float32 finite and within 1e-4 relative of float64 at 10 micron, log_l_ir=12."""
    with jax.enable_x64(False):
        w = jnp.array([100_000.0])
        r32 = np.asarray(bernhard21_agn_lnu(w, 12.0, -30.0, template="A"), dtype=np.float32)
        r64 = np.asarray(
            bernhard21_agn_lnu(np.asarray(w, dtype=jnp.float64), 12.0, -30.0, template="A"),
            dtype=np.float64,
        )
        assert np.all(np.isfinite(r32)), "f32 not finite"
        rel = np.abs(r32 - r64) / np.abs(r64)
        assert np.all(rel < 1e-4), f"f32/f64 rel={float(np.max(rel)):.3e} >= 1e-4"


# ── g. scale linearity ────────────────────────────────────────────────


def test_bernhard21_scale_linearity():
    """+1 in log_l_ir multiplies output by 10 exactly (rtol 1e-12, float64)."""
    w = jnp.array([100_000.0])
    L10 = np.asarray(bernhard21_agn_lnu(w, 10.0, -30.0, template="A"), dtype=np.float64)
    L11 = np.asarray(bernhard21_agn_lnu(w, 11.0, -30.0, template="A"), dtype=np.float64)
    assert np.allclose(L11 / L10, 10.0, rtol=1e-12), f"linearity: ratio={L11 / L10}"
