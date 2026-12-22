# SPDX-License-Identifier: BSD-3-Clause
"""The XRB and hot-gas X-ray terms fold the band integral into the exponent in both dtypes.

The float32 path computed ``pow10(log L - log10 band) * sfr * spec`` (the linear ``10**40.28``
exceeds the float32 maximum, #1206) while float64 formed the linear reference luminosity first.
Both now use the log-space fold. Float64 differs from the old path by rounding only: measured
1.5e-14 (relative) on values and on the gradient with respect to (sfr, M_star, offsets), at four
parameter points; float32 is bit-for-bit unchanged. The golden numbers below were produced by the
linear float64 path before the change (``wave = geomspace(0.5, 130, 600) A``, indices 40, 200,
420).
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

from tengri.components.xray import xray as X

pytestmark = pytest.mark.regression_bug

_WAVE = np.geomspace(0.5, 130.0, 600)
_IDX = [40, 200, 420]
_ROOT = Path(__file__).resolve().parents[3]

# (sfr, stellar mass, log offset HMXB, log offset LMXB) -> golden L_nu at _IDX [erg/s/Hz]
_GOLDEN_XRB = {
    (1.0, 1e10, 0.0, 0.0): (
        [4.2803276437185593e20, 2.1577968861388934e21, 1.7203527477329001e22],
        [4.458898838586881e21, 1.1693142566360073e22, 3.795526644041854e22],
    ),
    (30.0, 5e10, 0.2, -0.1): (
        [2.035158643209799e22, 1.0259632786665962e23, 8.179726075540935e23],
        [1.770914621634433e22, 4.644096646558075e22, 1.507446989505371e23],
    ),
}
_GOLDEN_HOT = {
    1.0: [271528087720903.53, 1.5148476404013246e20, 4.407704302178546e21],
    30.0: [8145842631627106.0, 4.544542921203974e21, 1.3223112906535637e23],
}
# d/d(sfr, M_star, off_h, off_l) of sum(hmxb) + sum(lmxb) at the first point, and
# d/d(sfr) of sum(hot gas)
_GOLDEN_GRAD = [
    9.235736284889919e24,
    1703015287268868.2,
    2.1266068692411735e25,
    3.9213376136062684e25,
]
_GOLDEN_HOT_GRAD = 1.427899221267522e24


def _xrb(point):
    sfr, mass, off_h, off_l = (jnp.asarray(v) for v in point)
    out = X.xray_xrb_terms(
        jnp.asarray(_WAVE), sfr, mass, log_L_hmxb_offset=off_h, log_L_lmxb_offset=off_l
    )
    return out["hmxb"], out["lmxb"]


@pytest.mark.parametrize("point", sorted(_GOLDEN_XRB))
def test_xrb_float64_matches_the_linear_path(point):
    hmxb, lmxb = _xrb(point)
    want_h, want_l = _GOLDEN_XRB[point]
    np.testing.assert_allclose(np.asarray(hmxb)[_IDX], want_h, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(lmxb)[_IDX], want_l, rtol=1e-12)
    assert np.all(np.asarray(hmxb)[_IDX] > 0) and np.all(np.asarray(lmxb)[_IDX] > 0)


@pytest.mark.parametrize("sfr", sorted(_GOLDEN_HOT))
def test_hotgas_float64_matches_the_linear_path(sfr):
    got = np.asarray(X.xray_hotgas(jnp.asarray(_WAVE), jnp.asarray(sfr)))
    np.testing.assert_allclose(got[_IDX], _GOLDEN_HOT[sfr], rtol=1e-12)


def test_float64_gradients_match_the_linear_path():
    point = (1.0, 1e10, 0.0, 0.0)

    def total(args):
        h, lo = _xrb(args)
        return jnp.sum(h) + jnp.sum(lo)

    grads = jax.grad(total)(tuple(jnp.asarray(v) for v in point))
    np.testing.assert_allclose([float(g) for g in grads], _GOLDEN_GRAD, rtol=1e-12)
    g_hot = jax.grad(lambda s: jnp.sum(X.xray_hotgas(jnp.asarray(_WAVE), s)))(jnp.asarray(1.0))
    np.testing.assert_allclose(float(g_hot), _GOLDEN_HOT_GRAD, rtol=1e-12)


_CHILD = textwrap.dedent(
    """
    import json
    import numpy as np, jax, jax.numpy as jnp
    from tengri.components.xray import xray as X
    assert jnp.result_type(float) == jnp.float32
    wave = jnp.asarray(np.geomspace(0.5, 130.0, 600))
    h = X.xray_xrb_terms(wave, jnp.asarray(1.0), jnp.asarray(1e10))
    hot = X.xray_hotgas(wave, jnp.asarray(1.0))
    g = jax.grad(lambda s, m: jnp.sum(X.xray_xrb_terms(wave, s, m)["hmxb"]), argnums=(0, 1))(
        jnp.asarray(1.0), jnp.asarray(1e10)
    )
    print(json.dumps({
        "hmxb": [float(h["hmxb"][i]) for i in (40, 200, 420)],
        "lmxb": [float(h["lmxb"][i]) for i in (40, 200, 420)],
        "hot": [float(hot[i]) for i in (40, 200, 420)],
        "finite": bool(
            np.all(np.isfinite(np.asarray(h["hmxb"]))) and np.all(np.isfinite(np.asarray(hot)))
        ),
        "grad": [float(x) for x in g],
    }))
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
    assert out["finite"], "float32 produced a non-finite value (inf * spec = nan, #1206)"
    want_h, want_l = _GOLDEN_XRB[(1.0, 1e10, 0.0, 0.0)]
    np.testing.assert_allclose(out["hmxb"], want_h, rtol=5e-5)
    np.testing.assert_allclose(out["lmxb"], want_l, rtol=5e-5)
    np.testing.assert_allclose(out["hot"], _GOLDEN_HOT[1.0], rtol=5e-5)
    assert all(np.isfinite(out["grad"])) and any(g != 0.0 for g in out["grad"])
