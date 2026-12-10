# SPDX-License-Identifier: BSD-3-Clause
"""Student-t CDF agrees with scipy in the core and in the far lower tail.

The bound is a probability in [0, 1] that is monotone in z, equals 1/2 at
z = 0 by symmetry, and runs from 0 at z = -inf to 1 at z = +inf. The
young-fraction ratio prior takes the log of truncation masses
``F(hi) - F(lo)``, so the far lower tail needs relative accuracy as well as
absolute accuracy near the centre. The shared CDF in ``tengri.parameters.priors``
switches between two exact incomplete-beta forms at ``|z| = 1``; this file
checks both sides of that switch.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from tengri.components.stellar.sfh.young_fraction import _student_t_cdf as yf_cdf
from tengri.parameters.priors import _student_t_cdf

pytestmark = pytest.mark.bounds


@pytest.mark.parametrize("df", [1.0, 3.0, 10.0, 30.0])
def test_cdf_matches_scipy_on_grid(df):
    x = np.linspace(-20.0, 20.0, 4001)
    with jax.enable_x64(True):
        got = np.asarray(_student_t_cdf(jnp.asarray(x), df))
    assert np.all(np.abs(got - stats.t.cdf(x, df)) <= 1e-12)


@pytest.mark.parametrize("df", [10.0, 100.0])
def test_cdf_near_zero_matches_scipy(df):
    x = np.array([-1e-7, 1e-7, -1e-3, 1e-3])
    with jax.enable_x64(True):
        got = np.asarray(_student_t_cdf(jnp.asarray(x), df))
    assert np.all(np.abs(got - stats.t.cdf(x, df)) <= 1e-12)


@pytest.mark.parametrize("df", [2.0, 10.0, 30.0, 100.0])
@pytest.mark.parametrize("z", [-5.0, -10.0, -20.0, -40.0])
def test_far_lower_tail_relative_accuracy(df, z):
    with jax.enable_x64(True):
        got = float(_student_t_cdf(jnp.asarray(z), df))
    ref = float(stats.t.cdf(z, df))
    assert ref > 0.0
    assert abs(got - ref) / ref < 1e-10


def test_infinite_bounds_are_exact_in_shared_cdf():
    with jax.enable_x64(True):
        lo = float(_student_t_cdf(jnp.asarray(-jnp.inf), 2.0))
        hi = float(_student_t_cdf(jnp.asarray(jnp.inf), 2.0))
    assert lo == 0.0
    assert hi == 1.0


def test_nan_propagates():
    with jax.enable_x64(True):
        out = float(_student_t_cdf(jnp.asarray(jnp.nan), 3.0))
    assert np.isnan(out)


def test_young_fraction_wrapper_infinite_bounds_are_exact():
    with jax.enable_x64(True):
        lo = float(yf_cdf(jnp.asarray(-jnp.inf), 2.0, 0.3))
        hi = float(yf_cdf(jnp.asarray(jnp.inf), 2.0, 0.3))
    assert lo == 0.0
    assert hi == 1.0


@pytest.mark.parametrize("z", [-40.0, -5.0, -1.0, -0.999999, -1e-7, 0.0, 1e-7, 1.0, 40.0])
def test_gradient_is_finite_across_branch_switch(z):
    with jax.enable_x64(True):
        grad = float(jax.grad(lambda t: _student_t_cdf(t, 10.0))(jnp.asarray(z)))
    assert np.isfinite(grad)
    assert grad > 0.0
