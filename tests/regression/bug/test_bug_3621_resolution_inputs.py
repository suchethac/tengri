# SPDX-License-Identifier: BSD-3-Clause
"""Spectral resolution inputs are validated and the Gaussian band is wide enough (#3621)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.observation.spectroscopy import Spectroscopy

pytestmark = pytest.mark.regression_bug


def test_spectroscopy_rejects_nonfinite_or_nonpositive_resolution() -> None:
    """R=0, negative, NaN and infinite values must be refused, scalar or array (#3621)."""
    wave = jnp.asarray(np.linspace(4000.0, 7000.0, 50))
    invalid = (
        0.0,
        -1000.0,
        float("nan"),
        float("inf"),
        np.full(50, -1000.0),
        jnp.full(50, 0.0),
    )
    for resolution in invalid:
        with pytest.raises(ValueError, match="finite and positive"):
            Spectroscopy(wave_obs=wave, resolution=resolution)

    assert Spectroscopy(wave_obs=wave, resolution=1000.0).resolution == 1000.0
    positive = np.full(50, 1000.0)
    np.testing.assert_array_equal(
        np.asarray(Spectroscopy(wave_obs=wave, resolution=positive).resolution), positive
    )
