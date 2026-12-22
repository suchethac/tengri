# SPDX-License-Identifier: BSD-3-Clause
"""``_planck_core`` is one formula for both dtypes (owner ruling 2026-12-22).

The float32 path formed the Wien-tail product in log space (#3104) while float64 kept the linear
product ``(2 h nu) (nu / c)**2 exp(-x) / -expm1(-x)``. Both now use the log-space form. Float64
may differ from the old linear path only by rounding: measured over a 400 x 300 grid
(nu 1e12..3e18 Hz, T 20..3e6 K) values and dB/dT by 3.1e-14, dB/dnu by 2.9e-11 (relative, at
points where the two terms of the derivative nearly cancel). These tests pin the float64 values
and gradients against the linear reference and the analytic derivative, and the float32 run
(a subprocess, x64 off) against float64.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.blackbody import _X_MAX, planck_bnu_nu

pytestmark = pytest.mark.regression_bug

_H = 6.62607015e-27
_C = 2.99792458e10
_K = 1.380649e-16
_ROOT = Path(__file__).resolve().parents[3]

#: Frequencies and temperatures where the linear reference neither under- nor overflows float64.
_NU = np.geomspace(3e12, 3e16, 40)
_T = np.geomspace(100.0, 1e6, 30)


def _linear_reference(nu, temp):
    x = _H * nu / (_K * temp)
    return 2.0 * _H * nu**3 / _C**2 / np.expm1(x)


def test_float64_values_match_the_linear_formula():
    nu, temp = np.meshgrid(_NU, _T)
    got = np.asarray(jax.vmap(jax.vmap(planck_bnu_nu))(jnp.asarray(nu), jnp.asarray(temp)))
    ref = _linear_reference(nu, temp)
    # Past the exponent clamp the library saturates by design (same before the change).
    ok = (ref > 1e-250) & (_H * nu / (_K * temp) < 0.9 * _X_MAX)
    assert ok.sum() > 0.5 * ok.size, "too few points carry signal; the check would be vacuous"
    np.testing.assert_allclose(got[ok], ref[ok], rtol=1e-12)


def test_float64_gradients_match_the_analytic_derivatives():
    nu, temp = np.meshgrid(_NU, _T)
    nu_j, t_j = jnp.asarray(nu), jnp.asarray(temp)
    x = _H * nu / (_K * temp)
    b = _linear_reference(nu, temp)
    d_dt = np.asarray(jax.vmap(jax.vmap(jax.grad(planck_bnu_nu, argnums=1)))(nu_j, t_j))
    # dB/dT = B (x / T) / (1 - e^-x);  dB/dnu = B (3 / nu - (x / nu) / (1 - e^-x))
    expected_t = b * (x / temp) / -np.expm1(-x)
    d_dnu = np.asarray(jax.vmap(jax.vmap(jax.grad(planck_bnu_nu, argnums=0)))(nu_j, t_j))
    expected_nu = b * (3.0 / nu - (x / nu) / -np.expm1(-x))
    ok = (b > 1e-250) & (x < 0.9 * _X_MAX) & (np.abs(expected_nu) > 1e-3 * np.abs(b / nu))
    assert ok.sum() > 0.4 * ok.size
    np.testing.assert_allclose(d_dt[ok], expected_t[ok], rtol=1e-10)
    np.testing.assert_allclose(d_dnu[ok], expected_nu[ok], rtol=1e-9)


_CHILD = textwrap.dedent(
    """
    import json, sys
    import numpy as np, jax, jax.numpy as jnp
    from tengri.utils.blackbody import _X_MAX, planck_bnu_nu
    assert jnp.result_type(float) == jnp.float32
    nu, temp = np.meshgrid(np.geomspace(3e12, 3e16, 40), np.geomspace(100.0, 1e6, 30))
    f = jax.jit(jax.vmap(jax.vmap(planck_bnu_nu)))
    g = jax.jit(jax.vmap(jax.vmap(jax.grad(planck_bnu_nu, argnums=1))))
    gn = jax.jit(jax.vmap(jax.vmap(jax.grad(planck_bnu_nu, argnums=0))))
    val = np.asarray(f(jnp.asarray(nu), jnp.asarray(temp)), dtype=np.float64)
    grad = np.asarray(g(jnp.asarray(nu), jnp.asarray(temp)), dtype=np.float64)
    grad_nu = np.asarray(gn(jnp.asarray(nu), jnp.asarray(temp)), dtype=np.float64)
    print(json.dumps({"val": val.tolist(), "grad": grad.tolist(), "grad_nu": grad_nu.tolist()}))
    """
)


def test_float32_is_finite_and_agrees_with_float64():
    env = {**os.environ, "JAX_ENABLE_X64": "0", "JAX_PLATFORMS": "cpu"}
    done = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=_ROOT,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-1500:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    val32, grad32 = np.array(out["val"]), np.array(out["grad"])
    nu, temp = np.meshgrid(_NU, _T)
    ref = _linear_reference(nu, temp)
    x = _H * nu / (_K * temp)
    ref_grad = ref * (x / temp) / -np.expm1(-x)
    assert np.all(np.isfinite(val32)) and np.all(np.isfinite(grad32))
    ok = ref > 1e-30
    assert ok.sum() > 0.4 * ok.size
    np.testing.assert_allclose(val32[ok], ref[ok], rtol=5e-5)
    np.testing.assert_allclose(grad32[ok], ref_grad[ok], rtol=5e-5)
    assert np.any(val32[ok] > 0) and np.any(grad32[ok] != 0)

    # dB/dnu = (B / nu) (3 - x / (1 - e^-x)) is a difference of two O(3) terms that crosses zero at
    # x = 2.82, so its error is judged against its scale B / nu, not against itself: relative to
    # that scale float32 is within 5e-4 wherever B is in float32's normal range (measured 2.4e-4).
    # Where B < 1e-10 the scale B / nu falls below ~1e-27 and a float32 gradient near 1e-38 is
    # subnormal; those points carry no information and are excluded (a "relative error" there is
    # an underflow artefact, not an accuracy gap).
    grad_nu32 = np.array(out["grad_nu"])
    b64, scale = ref, ref / nu
    ref_nu = b64 * (3.0 / nu - (x / nu) / -np.expm1(-x))
    strong = b64 > 1e-10
    assert strong.sum() > 0.3 * strong.size
    assert np.all(np.isfinite(grad_nu32))
    err = np.abs(grad_nu32[strong] - ref_nu[strong]) / scale[strong]
    assert err.max() < 5e-4, f"float32 dB/dnu error {err.max():.2e} of its scale B/nu"
    assert np.any(grad_nu32[strong] != 0)
