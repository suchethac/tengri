# SPDX-License-Identifier: BSD-3-Clause
"""D8 B2: ``apply_zp_floor`` is retired; every access raises, naming the replacement.

The observed-flux calibration floor it implemented (``sigma_eff^2 = sigma^2 +
(f * |F|)^2``) is now one declaration on the model's Observation:
``NoiseModel(calibration_floor=f, scale='observed')``. The per-galaxy and
batched-Catalog equivalence of that declaration with a pre-inflated error is
pinned in ``tests/contract/test_observed_floor_equivalence.py``.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.contract

_REPLACEMENT = "NoiseModel(calibration_floor=f, scale='observed')"


def _assert_removed(getter):
    with pytest.raises(AttributeError) as excinfo:
        getter()
    assert _REPLACEMENT in str(excinfo.value)


def test_observation_apply_zp_floor_removed():
    from tengri import observation

    _assert_removed(lambda: observation.apply_zp_floor)


def test_observation_physics_apply_zp_floor_removed():
    from tengri.observation import physics

    _assert_removed(lambda: physics.apply_zp_floor)


def test_observation_noise_module_has_no_apply_zp_floor():
    from tengri.observation import noise

    _assert_removed(lambda: noise.apply_zp_floor)


def test_apply_zp_floor_out_of_observation_all():
    from tengri import observation

    assert "apply_zp_floor" not in observation.__all__


def test_apply_zp_floor_out_of_physics_all():
    from tengri.observation import physics

    assert "apply_zp_floor" not in physics.__all__
