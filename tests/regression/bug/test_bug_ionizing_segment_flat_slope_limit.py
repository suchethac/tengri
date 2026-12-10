# SPDX-License-Identifier: BSD-3-Clause
"""Regression test: the ionizing power integral at slope alpha == 0 (flat spectrum).

Bug: ``(xmax**a - xmin**a) / a`` is 0/0 at ``a == 0``. A flat segment has an
initial slope of exactly 0, so the first objective call hits the singular point and
warns "invalid value encountered in scalar divide" (CI Linux).

Fix (carried into the Cue shape fit, #3573): :func:`_log10_power_integral` evaluates
``log10 |(hi**a - lo**a) / a|`` through ``expm1``, so the limit at ``a == 0`` and at
tiny slopes such as ``a = 1e-17`` is the analytic ``log10 ln(hi/lo)``, not 0/0.

Guards:
1. A flat segment returns finite values and gradients with warnings as errors.
2. The limit matches the direct form evaluated at ``a = 1e-6``.
3. A tiny non-zero slope (``a = 1e-17``) returns the limit, not 0 from 0/0.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular.ionizing_fit import _log10_power_integral

pytestmark = pytest.mark.regression_bug

_XMIN, _XMAX = 100.0, 912.0
_ELL = np.log(_XMIN / _XMAX)  # ln(lo/hi) < 0


def _call(alpha):
    return _log10_power_integral(jnp.float64(alpha), np.log10(_XMAX), _ELL)


def _limit():
    return np.log10(np.log(_XMAX / _XMIN))


def test_flat_segment_power_integral_emits_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = _call(0.0)
        grad = jax.grad(_log10_power_integral)(jnp.float64(0.0), np.log10(_XMAX), _ELL)
    assert np.isfinite(float(value))
    assert np.isfinite(float(grad))
    # d log10 I / d alpha at alpha=0 is ((ln hi)^2 - (ln lo)^2) / (2 ln(hi/lo) ln10) != 0;
    # a zero gradient would mean the slope dependence was lost at the flat segment.
    assert np.any(grad != 0.0), "zero d/d(alpha) at alpha=0 would mean the slope is ignored"


def test_power_integral_limit_matches_small_alpha():
    direct = np.log10(abs((_XMAX**1e-6 - _XMIN**1e-6) / 1e-6))
    assert float(_call(0.0)) == pytest.approx(_limit(), rel=1e-12)
    # The direct form at 1e-6 differs from the limit by O(alpha), about 1e-6 in log10.
    assert direct == pytest.approx(float(_call(0.0)), rel=1e-4)


def test_power_integral_tiny_nonzero_slope_returns_limit():
    value = float(_call(1e-17))
    assert np.isfinite(value)
    assert value == pytest.approx(_limit(), rel=1e-12)
