# SPDX-License-Identifier: BSD-3-Clause
"""The nebular shape-drift probe traces its jitted kernel once for both histories (#3526).

``probe_ionizing_shape_drift`` evaluates the stand-in and the quenched history through one
kernel. Building a fresh ``jax.jit`` per history made JAX trace and compile the same
function twice; the body is traced once per compiled program, so the trace count is the
compile count.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular import nebular_grid_precompute as ngp

pytestmark = pytest.mark.contract


class _ChainlessModel:
    def _full_state_chain(self):
        return None


def test_both_histories_share_one_traced_probe_kernel(monkeypatch):
    traces = []

    def _probe(model, p, wavelengths):
        traces.append(1)
        return jnp.asarray(0.0), p["x"] * wavelengths

    monkeypatch.setattr(ngp, "_probe_line_per_qh", _probe)
    kernel = ngp._line_per_qh_kernel(_ChainlessModel())
    waves = jnp.asarray([4862.68, 5008.24])

    standard = ngp._log10_line_per_qh(kernel, {"x": jnp.asarray(1.0)}, waves)
    quenched = ngp._log10_line_per_qh(kernel, {"x": jnp.asarray(2.0)}, waves)

    assert len(traces) == 1
    np.testing.assert_allclose(quenched - standard, np.log10(2.0))
