# SPDX-License-Identifier: BSD-3-Clause
"""#3505: the observation cache key moves with the emission-line treatment.

Two observations that differ only in their line treatment must not share a compiled
kernel, and two equal treatments must share one key.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from tengri import LineTreatment, Observation, Spectroscopy

pytestmark = pytest.mark.contract


def _observation(line: LineTreatment) -> Observation:
    spectroscopy = Spectroscopy(wave_obs=jnp.linspace(4000.0, 7000.0, 50), resolution=1500.0)
    return Observation(spectroscopy=spectroscopy, line_treatment=line)


def test_line_mode_moves_the_observation_key_and_equal_treatments_share_it():
    marginalized = _observation(LineTreatment(mode="marginalized"))
    assert marginalized.cache_key() != _observation(LineTreatment(mode="off")).cache_key()
    assert marginalized.cache_key() == _observation(LineTreatment(mode="marginalized")).cache_key()
