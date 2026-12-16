# SPDX-License-Identifier: BSD-3-Clause
"""The per-age factorization scales each column by its own magnitude, zero columns included.

``compress_per_age`` divided a column the build shares do not reach by 1 and multiplied the
SVD back by 1. In per-photon units the other columns are near 1e-11, so the SVD round-off in
such a column (about eps times the largest singular value) came back unscaled, about 1e-3 of
the energy-balance block. The size of that round-off depends on the BLAS kernel, which made
the per-age build pass on one CPU and refuse on another at every rank.
"""

from __future__ import annotations

import numpy as np
import pytest

from tengri.components.nebular.nebular_grid_per_age import compress_per_age

pytestmark = pytest.mark.regression_bug

_N_AGE, _N_CH = 30, 60


def _matrix():
    rng = np.random.default_rng(11)
    m = rng.lognormal(sigma=2.0, size=(_N_AGE, _N_CH)) * 1e-11
    m[:, ::12] = 0.0  # unit screen: exactly nothing absorbed
    q = rng.uniform(0.5, 1.0, _N_AGE)
    q[-3:] = 0.0
    m[:-3, 5] = 0.0  # reached only by ages the build history leaves empty
    return m, q


def _approx(m, q, share):
    uf, vf = compress_per_age(m, q, rank=_N_AGE)
    return (share @ uf.astype(np.float64)) @ vf.astype(np.float64)


def test_all_zero_columns_reconstruct_as_exact_zero():
    m, q = _matrix()
    approx = _approx(m, q, q / q.sum())
    assert np.all(approx[::12] == 0.0), approx[::12]


def test_column_outside_build_shares_keeps_float32_accuracy():
    m, q = _matrix()
    probe = np.full(_N_AGE, 1.0 / _N_AGE)
    approx = _approx(m, q, probe)
    exact = probe @ m
    assert abs(approx[5] - exact[5]) / abs(exact[5]) < 1e-6
