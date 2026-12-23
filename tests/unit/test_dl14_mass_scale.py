# SPDX-License-Identifier: BSD-3-Clause
import h5py
import numpy as np
import pytest

from tengri.components.dust.emission.templates._dl14_mass_scale import (
    DL14_LOG10_P0,
    DL14_QPAH,
)

pytestmark = pytest.mark.unit


def test_dl14_mass_scale_nodes():
    """The mass scale nodes must match the shipped template grid."""
    # Read shipped grid (read-only)
    with h5py.File("data/dl14_templates.h5", "r") as f:
        qpah_grid = np.array(f["qpah_grid"][:])

    np.testing.assert_allclose(DL14_QPAH, qpah_grid, atol=1e-10)


def test_dl14_mass_scale_finite():
    """log10 P0 must be finite and physically plausible."""
    lp0 = np.array(DL14_LOG10_P0)
    assert np.all(np.isfinite(lp0))

    # Values should be within 1 dex of each other
    assert np.max(lp0) - np.min(lp0) < 1.0
