# SPDX-License-Identifier: BSD-3-Clause
"""A grid node with no ionizing photons stores zero line light, not NaN (#4255)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular.nebular_grid_precompute import _scale_line_flux

pytestmark = pytest.mark.regression_bug


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dark_line_stays_zero_at_the_clamped_ionizing_rate(dtype):
    """Distance divisor (~57 dex) plus the Q_H floor (30 dex) overflows float32 alone."""
    with jax.enable_x64(dtype == jnp.float64):
        scale = jnp.full((2,), 87.0, dtype)
        dark = _scale_line_flux(jnp.zeros((2,), dtype), scale)
        lit = _scale_line_flux(jnp.asarray([0.0, 1e-20], dtype), jnp.asarray([87.0, 4.0], dtype))
    np.testing.assert_array_equal(np.asarray(dark), 0.0)
    np.testing.assert_allclose(np.asarray(lit), [0.0, 1e-16], rtol=1e-6)
