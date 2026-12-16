# SPDX-License-Identifier: BSD-3-Clause
"""Honor the stationarity certificate even after a failed SciPy stop (#3205)."""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.backends.map_dispatch import _certify_map_point
from tengri.inference.map_stationarity import MAP_DECREMENT_BAR

pytestmark = pytest.mark.regression_bug


def test_stationary_scipy_failure_does_not_continue():
    """A stiff quadratic can have a large gradient but a sub-bar decrement."""
    curvature = 1e8
    stop = jnp.array([1e-8], dtype=jnp.float64)
    expected_loss = 0.5 * curvature * float(stop[0]) ** 2
    gtol = 1e-3

    def loss(x):
        return 0.5 * curvature * jnp.sum(x**2)

    point, nlp, grad_norm, decrement, converged, attempts, reason = _certify_map_point(
        loss, stop, scipy_success=False, n_steps=10, gtol=gtol
    )

    assert attempts == 1
    assert converged is True
    assert reason is None
    np.testing.assert_array_equal(point, stop)
    assert grad_norm == pytest.approx(curvature * float(stop[0]))
    assert np.isfinite(grad_norm) and grad_norm != 0.0
    assert nlp == pytest.approx(expected_loss, rel=1e-12, abs=0)
    assert decrement == pytest.approx(expected_loss, rel=1e-12, abs=0)
    assert decrement < MAP_DECREMENT_BAR
