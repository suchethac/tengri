# SPDX-License-Identifier: BSD-3-Clause
"""Regression for #4577: a band with no nebular light does not fail the sub-band sum check.

Both numbers of such a band are round-off of the brightest one, so their ratio means nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from tengri.components.nebular.nebular_grid_dust_build import _check_conservation

pytestmark = pytest.mark.regression_bug

BRIGHTEST = 1e19
N_NODES = 6000


def _parts(sums) -> np.ndarray:
    """Two equal sub-bands per band that add up to ``sums``."""
    return np.repeat(np.asarray(sums)[:, None] / 2.0, 2, axis=-1)


def test_band_at_round_off_level_is_accepted():
    """The reported case: -0.025 against 15.4, next to a band of 1e19."""
    worst = _check_conservation(
        _parts([15.4, BRIGHTEST]), np.array([-0.025, BRIGHTEST]), "test", n_nodes=N_NODES
    )
    assert 0.0 < worst <= 1e-8


@pytest.mark.parametrize(
    ("dtype", "level"),
    [(np.float64, 1.0), (np.float64, 1e-8), (np.float32, 1.0), (np.float32, 1e-2)],
)
def test_diverged_band_still_raises(dtype, level):
    """A 1e-3 divergence is caught unless it is below ``eps`` times the brightest band."""
    whole = np.array([level * BRIGHTEST, BRIGHTEST], dtype=dtype)
    with pytest.raises(RuntimeError, match="do not sum"):
        _check_conservation(_parts(whole * [1.001, 1.0]), whole, "test", n_nodes=N_NODES)


def test_non_finite_band_raises():
    """A NaN in one band raises although every other band agrees."""
    whole = np.array([1.0, 2.0])
    with pytest.raises(RuntimeError, match="do not sum"):
        _check_conservation(_parts([np.nan, 2.0]), whole, "test", n_nodes=N_NODES)
