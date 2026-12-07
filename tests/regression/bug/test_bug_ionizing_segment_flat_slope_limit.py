# SPDX-License-Identifier: BSD-3-Clause
"""Regression test: the ionizing segment fit at slope alpha == 0 (flat spectrum).

Bug: ``(xmax**a - xmin**a) / a`` is 0/0 at ``a == 0``. A flat segment has an
initial slope of exactly 0, so SLSQP's first objective call hits the singular
point and warns "invalid value encountered in scalar divide" (CI Linux).

Fix: :func:`_power_integral` returns the analytic limits
``ln(xmax/xmin)`` and ``(ln xmax + ln xmin)/2`` for ``|a| < 1e-8``.

Guards:
1. A flat segment fits with warnings as errors and returns finite coefficients.
2. The limit matches the direct form evaluated at ``a = 1e-6``.
"""

import warnings

import numpy as np
import pytest

from tengri.components.nebular.ionizing_spectrum import _fit_segment

pytestmark = pytest.mark.regression_bug


def test_flat_segment_fit_emits_no_warning():
    wave = np.geomspace(100.0, 900.0, 40)
    flux = np.ones_like(wave)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        coeff = _fit_segment(wave, flux, norm=1.0)
    assert np.all(np.isfinite(coeff))


def test_power_integral_limit_matches_small_alpha():
    from tengri.components.nebular.ionizing_spectrum import _power_integral

    xmin, xmax = 100.0, 912.0
    ratio_0, dlog_0 = _power_integral(0.0, xmin, xmax)
    ratio_s, dlog_s = _power_integral(1e-6, xmin, xmax)
    assert ratio_0 == pytest.approx(np.log(xmax / xmin), rel=1e-12)
    assert dlog_0 == pytest.approx(0.5 * (np.log(xmax) + np.log(xmin)), rel=1e-12)
    # The direct form at 1e-6 differs from the limit by O(alpha), about 6e-6 relative here.
    assert ratio_s == pytest.approx(ratio_0, rel=1e-4)
    assert dlog_s == pytest.approx(dlog_0, rel=1e-4)
