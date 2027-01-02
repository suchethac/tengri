# SPDX-License-Identifier: BSD-3-Clause
"""Tests for widened tau_gyr plausibility range."""

from __future__ import annotations

import pytest

from tengri import Parameters
from tengri.config.exceptions import ParameterError
from tengri.parameters.priors import LogUniform

pytestmark = pytest.mark.bounds


def test_widened_tau_range_accepted():
    """A tau_gyr parameter can be freed up to 40 Gyr."""
    # 31.6 Gyr is the BEAGLE limit.
    # This should pass because _tau_gyr bound is 40.
    Parameters(mean_sfh_type="delayed", sfh_delayed_tau_gyr=LogUniform(0.01, 31.6))


def test_non_tau_gyr_range_still_limited():
    """A non-tau _gyr parameter is still limited to 20 Gyr."""
    # sfh_dpl_lookback_peak_gyr ends in _gyr and is not a tau.
    # It should be limited by the _gyr bound (20 Gyr).
    with pytest.raises(ParameterError, match="outside the plausible range"):
        Parameters(mean_sfh_type="dpl_lookback", sfh_dpl_lookback_peak_gyr=LogUniform(0.01, 31.6))


def test_default_tau_priors_unchanged():
    """Default tau priors remain at their original values."""
    # Check a few examples from the registry using the public API
    p = Parameters(mean_sfh_type="delayed")
    # sfh_delayed_tau_gyr default is Uniform(0.1, 10.0, default=2.0)
    # We check the free prior bound via the public get_distribution() method
    dist = p.get_distribution("sfh_delayed_tau_gyr")
    assert dist.bounds == (0.1, 10.0)
