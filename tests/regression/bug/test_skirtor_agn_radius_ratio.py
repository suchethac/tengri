# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for bug #4644: skirtor_agn follows agn_radius_ratio.

The direct monolithic SKIRTOR function previously accepted the radius ratio only
through ``**_kwargs`` and silently returned the default R = 20 torus.
"""

import numpy as np
import pytest

from tengri.components.agn.skirtor import _find_skirtor_grid
from tengri.components.agn.unified import skirtor_agn

pytestmark = pytest.mark.regression_bug


def test_skirtor_agn_follows_radius_ratio():
    """Explicit radius ratios reach the SKIRTOR template grid."""
    if _find_skirtor_grid() is None:
        pytest.skip("SKIRTOR grid not available (data-gated)")

    wavelength = np.array([1.2e5, 1.0e6])
    r20_default = np.asarray(skirtor_agn(wavelength, agn_log_lbol=11.0))
    r20_explicit = np.asarray(skirtor_agn(wavelength, agn_log_lbol=11.0, agn_radius_ratio=20.0))
    r30 = np.asarray(skirtor_agn(wavelength, agn_log_lbol=11.0, agn_radius_ratio=30.0))

    np.testing.assert_array_equal(r20_explicit, r20_default)
    ratios = r30 / r20_explicit
    assert np.any(np.abs(ratios - 1.0) > 0.01)
    assert np.all(np.isfinite(r20_default))
    assert np.all(np.isfinite(r20_explicit))
    assert np.all(np.isfinite(r30))
