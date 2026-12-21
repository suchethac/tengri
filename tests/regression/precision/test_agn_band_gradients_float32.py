# SPDX-License-Identifier: BSD-3-Clause
"""Float32 gradients of the AGN band fluxes match float64 for the disc and torus parameters.

#3432: in a pure-float32 process d log(AGN band flux) / d agn_log_mbh and d agn_cos_inc were 30 %
low and d agn_a_spin 0.8 % low, while the mass and fracAGN gradients agreed. The multicolor disc's
flushed Wien tail (#4162) was the cause: with it floored the three agree to 1e-4.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

PROBE = Path(__file__).with_name("_float32_agn_grad_probe.py")
REPO = Path(__file__).resolve().parents[3]
#: Relative agreement required of float32 against float64 (measured 1e-4 or better).
RTOL = 2e-3


def _run(x64, params_path):
    env = {**os.environ, "JAX_ENABLE_X64": "1" if x64 else "0", "JAX_PLATFORMS": "cpu"}
    done = subprocess.run(
        [sys.executable, str(PROBE), str(params_path)],
        env=env,
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=900,
    )
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("GRAD_JSON ")]
    assert lines, f"probe failed (x64={x64}):\n{done.stderr[-1500:]}"
    return json.loads(lines[-1][len("GRAD_JSON ") :])


def test_agn_band_flux_gradients_agree_in_float32(tmp_path):
    params = tmp_path / "params.json"
    f64 = _run(True, params)
    f32 = _run(False, params)
    for name, want in f64.items():
        assert np.isfinite(want) and np.isfinite(f32[name]), name
        assert want != 0.0 and f32[name] != 0.0, name
        assert f32[name] == pytest.approx(want, rel=RTOL), (name, f32[name], want)
