# SPDX-License-Identifier: BSD-3-Clause
"""The Richards+2006 bolometric integral is finite in a pure float32 process (#3852).

The integral is 1.28e46 in template units, above the float32 maximum. The float32
tests run inside a float64 process, so they never reach it; this one starts a child
with ``JAX_ENABLE_X64=0`` set before Python starts, and compares its disc SED with the
float64 result computed here.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = [pytest.mark.regression_bug]

_MODULE = "tengri.components.agn.richards2006_disc"

_CHILD = r"""
import importlib
import json

import jax.numpy as jnp
import numpy as np

import tengri  # noqa: F401  (applies the JAX_ENABLE_X64 policy)
import jax

m = importlib.import_module("tengri.components.agn.richards2006_disc")
wave = jnp.logspace(2.5, 5, 40)
sed = np.asarray(m.richards2006_disc(wave, 11.0))
print("RESULT " + json.dumps({
    "x64": bool(jax.config.jax_enable_x64),
    "integral": float(m._richards2006_bol_integral()),
    "offset": float(m._richards2006_log10_norm_offset()),
    "sed": sed.tolist(),
}))
"""


def _child_report() -> dict:
    """Run the float32 child once and return its RESULT payload."""
    env = dict(os.environ)
    env["JAX_ENABLE_X64"] = "0"
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, f"float32 child failed:\n{proc.stderr[-3000:]}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT "))
    return json.loads(line[len("RESULT ") :])


def test_richards2006_disc_finite_in_float32_process():
    import jax

    assert jax.config.jax_enable_x64, "parent float64 reference needs x64 on"
    m = importlib.import_module(_MODULE)
    ref_sed = np.asarray(m.richards2006_disc(jnp.logspace(2.5, 5, 40), 11.0))
    ref_integral = m._richards2006_bol_integral()

    report = _child_report()

    assert report["x64"] is False, "child did not run in float32"
    assert np.isfinite(report["integral"])
    assert np.isfinite(report["offset"])
    assert report["integral"] == pytest.approx(ref_integral, rel=1e-4)
    sed = np.asarray(report["sed"])
    assert np.all(np.isfinite(sed))
    assert np.any(sed != 0.0)
    np.testing.assert_allclose(sed, ref_sed, rtol=1e-4)
