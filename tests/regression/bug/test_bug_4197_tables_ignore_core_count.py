# SPDX-License-Identifier: BSD-3-Clause
"""Band-table contractions give the same bits on any number of cores (#4197).

Threaded BLAS splits the wavelength sum by thread, so the build-time tables (and the
goldens that pin them) changed in the last bits with the machine's core count.
"""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from tengri.utils.grid_interp import _FoldedIntegrand, _rows_dot

pytestmark = pytest.mark.regression_bug

_N_WAVE, _N_ROWS, _N_FILTERS = 4000, 1395, 11


def _folded_dot():
    rng = np.random.default_rng(0)
    left = np.arange(_N_WAVE - 1)
    grid = np.linspace(1.0, 2.0, left.size)
    half = np.full(left.size, 0.5)
    fold = _FoldedIntegrand(
        grid,
        np.ones_like(grid),
        rng.random((_N_WAVE, _N_ROWS)),
        (_N_ROWS,),
        left,
        half,
        left + 1,
        half,
    )
    return fold.dot(rng.random((left.size, _N_FILTERS)))


def _plain_dot():
    rng = np.random.default_rng(0)
    return _rows_dot(rng.random((_N_ROWS, _N_WAVE)), rng.random((_N_WAVE, _N_FILTERS)))


@pytest.mark.parametrize("contract", [_folded_dot, _plain_dot])
def test_contraction_is_bit_identical_for_every_thread_count(contract):
    results = []
    for n_threads in (1, 2, 3, 4):
        with threadpool_limits(limits=n_threads, user_api="blas"):
            results.append(contract())
    assert np.all(np.isfinite(results[0])) and np.any(results[0])
    for other in results[1:]:
        np.testing.assert_array_equal(other, results[0])
