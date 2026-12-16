# SPDX-License-Identifier: BSD-3-Clause
"""Richards+2006 template tables are built on first use, not at ``import tengri``."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.grid_interp import loglog_integral
from tengri.utils.physics_constants import C_AA, L_SUN

pytestmark = pytest.mark.contract

_SRC = str(Path(__file__).resolve().parents[2] / "src")
_RICHARDS_DAT = Path(_SRC) / "tengri" / "data" / "agn_bbb" / "richards2006.dat"

_IMPORT_ONLY = """
import importlib
import json
m = importlib.import_module("tengri.components.agn.richards2006_disc")
print(json.dumps({"built": m._richards2006_tables.cache_info().currsize}))
"""

_CALL = """
import importlib
import json
import numpy as np
m = importlib.import_module("tengri.components.agn.richards2006_disc")
out = m.richards2006_disc(np.geomspace(1.0e3, 1.0e4, 8), 44.0)
print(json.dumps({"built": m._richards2006_tables.cache_info().currsize, "n": len(out)}))
"""


def _run_fresh(script: str) -> dict:
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    env["PYTHONPATH"] = _SRC + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_richards_tables_not_built_by_import():
    assert _run_fresh(_IMPORT_ONLY) == {"built": 0}


def test_richards_tables_built_by_first_call():
    assert _run_fresh(_CALL) == {"built": 1, "n": 8}


def test_richards_deferred_values_equal_original_expressions():
    # ``richards2006_disc`` the package attribute is the function; get the module itself.
    m = importlib.import_module("tengri.components.agn.richards2006_disc")

    arr = np.loadtxt(_RICHARDS_DAT)
    wave = np.asarray(arr[:, 0], dtype=np.float64)
    lnu = np.asarray(arr[:, 1], dtype=np.float64)
    nu = C_AA / wave
    idx = np.argsort(nu)
    bol = float(
        loglog_integral(jnp.asarray(np.asarray(nu)[idx]), jnp.asarray(np.asarray(lnu)[idx]))
    )
    offset = float(np.log10(L_SUN) - np.log10(bol))

    assert np.array_equal(m.RICHARDS2006_WAVE_AA, wave)
    assert np.array_equal(m.RICHARDS2006_LNU, lnu)
    assert np.array_equal(m._RICHARDS2006_NU_HZ, nu)
    assert np.array_equal(m._RICHARDS2006_LNU_SHAPE, lnu)
    # The module forms the integral in float64 (#3874): equal to the last bit (owner, 2026-12-16).
    assert bol == pytest.approx(m._RICHARDS2006_BOL_INTEGRAL, rel=1e-12, abs=0)
    assert offset == pytest.approx(m._RICHARDS2006_LOG10_NORM_OFFSET, rel=1e-12, abs=0)
    with pytest.raises(AttributeError):
        _ = m.NOT_A_TABLE


def test_nthcomp_availability_reads_host_cache_only(monkeypatch):
    from tengri.components.agn import _nthcomp as m

    def _no_device_copies(*_args, **_kwargs):
        raise AssertionError("availability check built device copies of the template")

    monkeypatch.setattr(m, "_get_nthcomp_templates", _no_device_copies)
    assert m._is_table_available() == m._load_nthcomp_templates_impl()[5]
