# SPDX-License-Identifier: BSD-3-Clause
"""Unit: the DL07 dust-mass scale module matches the shipped template grid (#4003).

``_dl07_mass_scale`` stores log10(P0 [erg/s per Msun of dust]) at U = 1 per
q_PAH node, computed offline from the original Draine & Li (2007) tables.
These checks pin its q_PAH axis to the shipped HDF5 grid's axis and require
the stored scales to be finite and smooth in q_PAH. The full
recompute-from-source check belongs to the later wiring job.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from tengri._data_setup import find_data_str
from tengri.components.dust.emission.templates._dl07_mass_scale import (
    DL07_LOG10_P0,
    DL07_QPAH,
)

pytestmark = pytest.mark.unit


def _read_shipped_qpah() -> np.ndarray:
    """Return the q_PAH axis of the shipped DL07 grid (read-only)."""
    path = find_data_str("dl07_templates_v2.h5", "dl07_templates.h5")
    assert path is not None, "no shipped DL07 template grid found"
    with h5py.File(path, "r") as f:
        if "grid" in f and "qpah" in f["grid"]:
            return np.asarray(f["grid"]["qpah"])
        return np.asarray(f["qpah_grid"])


def test_qpah_nodes_match_shipped_grid():
    """The module's q_PAH nodes equal the shipped template grid's nodes."""
    shipped = _read_shipped_qpah()
    assert len(DL07_QPAH) == len(shipped)
    np.testing.assert_allclose(np.asarray(DL07_QPAH), shipped, rtol=0.0, atol=1e-10)


def test_log10_p0_finite_and_smooth():
    """log10(P0) is finite at every node and varies by less than 1 dex."""
    vals = np.asarray(DL07_LOG10_P0)
    assert len(vals) == len(DL07_QPAH)
    assert np.all(np.isfinite(vals))
    assert float(vals.max() - vals.min()) < 1.0
