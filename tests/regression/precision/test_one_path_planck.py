# SPDX-License-Identifier: BSD-3-Clause
"""The Planck function takes one arithmetic path in float32 and float64.

``_planck_core`` forms ``2 h nu^3 / c^2 * exp(-x)`` in log space in both precisions. These
tests hold the float64 result to the direct product to 1e-12, and the float32 result to the
float64 one wherever float32 can represent the value.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils import blackbody as bb

pytestmark = pytest.mark.regression_bug

WAVES_AA = np.geomspace(0.01, 1e7, 400)
TEMPS_K = (3.0, 20.0, 300.0, 5000.0, 2.0e5)
#: Float32 against float64 where float32 holds the value as a normal number. Measured worst on
#: this grid 1.21e-5 on values and 1.20e-5 on dB/dT; bound at 2x, rounded up.
FLOAT32_RTOL = 3e-5


def _direct_product(wave_aa, temperature):
    """B_nu as the plain float64 product 2 h nu (nu/c)^2 e^-x / (1 - e^-x), same clamps."""
    nu = bb._C_CGS / (jnp.asarray(wave_aa) * 1e-8)
    t = jnp.maximum(temperature, bb._T_MIN)
    x = jnp.clip((bb._H_PLANCK / bb._K_BOLTZ) * nu / t, bb._X_MIN, bb._X_MAX)
    return (2.0 * bb._H_PLANCK * nu) * (nu / bb._C_CGS) ** 2 * jnp.exp(-x) / -jnp.expm1(-x)


@pytest.mark.parametrize("temperature", TEMPS_K)
def test_float64_matches_direct_product(temperature):
    """Values and dB/dT agree with the direct float64 product to rtol 1e-12."""
    got = np.asarray(bb.planck_bnu_wave(WAVES_AA, temperature))
    ref = np.asarray(_direct_product(WAVES_AA, temperature))
    live = ref > 0
    np.testing.assert_allclose(got[live], ref[live], rtol=1e-12, atol=0)
    np.testing.assert_array_equal(got[~live], 0.0)

    got_d = np.asarray(jax.jacfwd(lambda t: bb.planck_bnu_wave(WAVES_AA, t))(temperature))
    ref_d = np.asarray(jax.jacfwd(lambda t: _direct_product(WAVES_AA, t))(temperature))
    live_d = ref_d != 0
    np.testing.assert_allclose(got_d[live_d], ref_d[live_d], rtol=1e-12, atol=0)
    np.testing.assert_array_equal(got_d[~live_d], 0.0)


@pytest.mark.parametrize("temperature", TEMPS_K)
def test_float32_follows_float64(temperature):
    """Float32 values are finite everywhere and match float64 where float32 holds them."""
    ref = np.asarray(bb.planck_bnu_wave(WAVES_AA, temperature))
    with jax.enable_x64(False):
        got = np.asarray(bb.planck_bnu_wave(WAVES_AA.astype(np.float32), np.float32(temperature)))
    assert got.dtype == np.float32
    assert np.all(np.isfinite(got))
    assert np.any(got != 0.0), "float32 Planck function is identically zero"
    normal = ref > 1e3 * np.finfo(np.float32).tiny
    np.testing.assert_allclose(got[normal], ref[normal], rtol=FLOAT32_RTOL, atol=0)

    ref_d = np.asarray(jax.jacfwd(lambda t: bb.planck_bnu_wave(WAVES_AA, t))(temperature))
    with jax.enable_x64(False):
        got_d = np.asarray(
            jax.jacfwd(lambda t: bb.planck_bnu_wave(WAVES_AA.astype(np.float32), t))(
                np.float32(temperature)
            )
        )
    assert np.all(np.isfinite(got_d)), "float32 dB/dT is non-finite"
    assert np.any(got_d != 0.0), "float32 dB/dT is identically zero"
    normal_d = np.abs(ref_d) > 1e3 * np.finfo(np.float32).tiny
    np.testing.assert_allclose(got_d[normal_d], ref_d[normal_d], rtol=FLOAT32_RTOL, atol=0)
