# SPDX-License-Identifier: BSD-3-Clause
"""Radio AGN B-band fallback uses the Hopkins, Richards & Hernquist (2007) B-band correction.

With no disc-derived anchor (``l_bband=0``) the 4400 A luminosity density is
``L_nu(4400) = L_bol / (BC_B(L_bol) * nu_B)``, where ``BC_B`` is the luminosity-dependent
double power law of Hopkins+2007 Eq. (bolcorr) for ``L_band = L_B``. The numbers below are
computed here in float64 from the paper's coefficients, independently of the module under test.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.radio import radio_agn, radio_agn_dpl

pytestmark = pytest.mark.regression_paper

_C_ANGSTROM_PER_S = 2.99792458e18
_NU_B = _C_ANGSTROM_PER_S / 4400.0  # Hz
# Hopkins+2007 (astro-ph/0605678) Sec. 4: L_sun = 3.9e33 erg/s; pivot 1e10 L_sun.
_HOPKINS_LSUN = 3.9e33
_HOPKINS_LREF = 1e10 * _HOPKINS_LSUN
_C1, _K1, _C2, _K2 = 6.25, -0.37, 9.00, -0.012  # Hopkins+2007, L_band = L_B

# Chosen so the B-band term is not clamped by the luminosity range of the fit.
_LUMINOSITIES = (1e44, 1e46)


def _bc_b_hopkins(l_bol):
    """Hopkins+2007 B-band bolometric correction L_bol / L_B, float64 numpy."""
    x = np.asarray(l_bol, dtype=np.float64) / _HOPKINS_LREF
    return _C1 * x**_K1 + _C2 * x**_K2


def _expected_l_nu_b(l_bol):
    return l_bol / (_bc_b_hopkins(l_bol) * _NU_B)


@pytest.mark.parametrize("l_bol", _LUMINOSITIES)
def test_radio_agn_linear_fallback_matches_hopkins_bc(l_bol):
    """L_nu(4400) with no disc anchor equals L_bol / (BC_B(L_bol) nu_B) at the B band."""
    wav = jnp.array([_C_ANGSTROM_PER_S / _NU_B])
    out = radio_agn(
        wav,
        L_agn_bol=l_bol,
        radio_loudness=0.0,
        nu_ref=_NU_B,
        log_nu_cut=30.0,
    )
    np.testing.assert_allclose(float(out[0]), _expected_l_nu_b(l_bol), rtol=1e-6)


@pytest.mark.parametrize("l_bol", _LUMINOSITIES)
def test_radio_agn_dpl_linear_fallback_matches_hopkins_bc(l_bol):
    """Same B-band normalization for the double power law (shape is 1 at nu_ref)."""
    wav = jnp.array([_C_ANGSTROM_PER_S / _NU_B])
    out = radio_agn_dpl(
        wav,
        L_agn_bol=l_bol,
        radio_loudness=0.0,
        nu_ref=_NU_B,
        log_nu_cut=30.0,
    )
    np.testing.assert_allclose(float(out[0]), _expected_l_nu_b(l_bol), rtol=1e-6)


@pytest.mark.parametrize("l_bol", _LUMINOSITIES)
@pytest.mark.parametrize("fn", [radio_agn, radio_agn_dpl])
def test_log_path_agrees_with_linear_path(fn, l_bol):
    """The #1206 log path (log_L_agn_bol) and the linear path give the same radio flux."""
    wav = jnp.array([_C_ANGSTROM_PER_S / 1e9, _C_ANGSTROM_PER_S / 1e11])
    kwargs = {"radio_loudness": 1.0, "nu_ref": _NU_B, "log_nu_cut": 30.0}
    lin = fn(wav, L_agn_bol=l_bol, **kwargs)
    log = fn(wav, L_agn_bol=l_bol, log_L_agn_bol=float(np.log10(l_bol)), **kwargs)
    np.testing.assert_allclose(np.asarray(log), np.asarray(lin), rtol=1e-6)


def test_hopkins_bc_at_1e46_is_about_nine():
    """Sanity value quoted in the PR: BC_B at 1e46 erg/s is roughly 9."""
    assert 8.5 < float(_bc_b_hopkins(1e46)) < 9.5


@pytest.mark.parametrize("fn", [radio_agn, radio_agn_dpl])
def test_float32_log_path_jit_grad_finite(fn):
    """float32 jit(grad) through the log fallback stays finite at a realistic AGN power."""
    wav = jnp.asarray([_C_ANGSTROM_PER_S / 1.4e9], dtype=jnp.float32)

    def total(log_l):
        out = fn(
            wav,
            L_agn_bol=jnp.float32(0.0),
            log_L_agn_bol=log_l,
            radio_loudness=1.0,
        )
        return jnp.sum(out)

    val, grad = jax.jit(jax.value_and_grad(total))(jnp.float32(46.0))
    assert np.isfinite(float(val)) and float(val) > 0.0
    assert np.isfinite(float(grad)), "the float32 log path produced a non-finite gradient"
    assert float(grad) != 0.0, "the fallback flux does not respond to log_L_agn_bol"


@pytest.mark.parametrize("fn", [radio_agn, radio_agn_dpl])
def test_disc_anchor_branch_is_finite_in_grad(fn):
    """With l_bband > 0 the dead fallback branch still gives finite gradients (#1206)."""
    wav = jnp.asarray([_C_ANGSTROM_PER_S / 1.4e9], dtype=jnp.float32)

    def total(log_l):
        out = fn(
            wav,
            L_agn_bol=jnp.float32(0.0),
            log_L_agn_bol=log_l,
            l_bband=jnp.float32(1e28),
            radio_loudness=1.0,
        )
        return jnp.sum(out)

    grad = jax.jit(jax.grad(total))(jnp.float32(46.0))
    # grad-assert: finite-only — with l_bband > 0 the fallback is dead, so d/dlog_L is 0
    assert np.isfinite(float(grad))


@pytest.mark.parametrize("fn", [radio_agn, radio_agn_dpl])
def test_agn_off_linear_is_zero_with_finite_grad(fn):
    """L_bol = 0 with no anchor gives zero flux and a finite gradient (no 0/inf NaN)."""
    wav = jnp.asarray([_C_ANGSTROM_PER_S / 1.4e9], dtype=jnp.float64)

    def total(l_bol):
        return jnp.sum(fn(wav, L_agn_bol=l_bol, radio_loudness=1.0))

    val = float(total(jnp.float64(0.0)))
    grad = float(jax.grad(total)(jnp.float64(0.0)))
    assert val == 0.0
    # grad-assert: finite-only — the AGN is off at L_bol = 0, so the gradient is 0 there
    assert np.isfinite(grad)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_agn_off_log_path_is_zero_with_zero_gradient(dtype):
    """``log_L_agn_bol = -inf`` (AGN off) gives zero flux and a zero gradient, not NaN (#1388)."""
    with jax.enable_x64(dtype == "float64"):
        wav = jnp.asarray([_C_ANGSTROM_PER_S / 1.4e9], dtype=dtype)

        def total(log_l):
            return jnp.sum(radio_agn(wav, L_agn_bol=0.0, radio_loudness=1.0, log_L_agn_bol=log_l))

        off = jnp.asarray(-jnp.inf, dtype)
        assert float(total(off)) == 0.0
        assert float(jax.grad(total)(off)) == 0.0
