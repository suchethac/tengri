# SPDX-License-Identifier: BSD-3-Clause
"""Float32 emission lines keep their share of each wavelength cell (#4326).

A line's flux in a cell depends on the distance from the line center to the cell's edges. Edge
minus center cancels in float32, so the edges are kept as a grid node plus an offset.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular._shared import render_nebular_lines

pytestmark = pytest.mark.regression_bug

_GRID = np.arange(4000.0, 7000.0, 0.9)
_LINES = np.array([4862.68, 5008.24, 6549.85, 6564.61, 6585.27])
_LUMINOSITIES = np.array([1.0, 3.0, 0.5, 2.9, 1.5])


@pytest.mark.parametrize("sigma_kms", [30.0, 100.0, 400.0])
def test_float32_lines_match_float64_on_the_same_inputs(sigma_kms):
    # Inputs are rounded to float32 for both, so only the arithmetic differs.
    def render(dtype):
        with jax.enable_x64(dtype == jnp.float64):
            args = (_LINES, _LUMINOSITIES, _GRID, sigma_kms)
            sed = render_nebular_lines(*(jnp.asarray(np.float32(a), dtype) for a in args))
        assert sed.dtype == dtype
        return np.asarray(sed, float)

    want = render(jnp.float64)
    err = np.max(np.abs(render(jnp.float32) - want)) / np.max(want)
    # Measured at most 8e-7; 2e-4 to 3e-4 before #4326.
    assert err < 5e-6
