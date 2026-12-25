# SPDX-License-Identifier: BSD-3-Clause
"""MAPPINGS nebular SED unit conversion (#1388, stage 3).

The shipped ``data/flury2024_grids.h5`` is refused at build (51% NaN, issue #2082),
so this exercises the backend directly on a synthetic grid.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular.mappings_photo import (
    MappingsPhotoAGNBackend,
    MappingsPhotoStellarBackend,
)
from tengri.utils.scale import SED_UNIT_LOG10_F32
from tests.components.nebular.test_mappings_photo import _make_stellar_backend_with_qh

pytestmark = [pytest.mark.regression_bug]


def _predict(backend, sed_unit_log10=None):
    ssp_wave = jnp.linspace(1000.0, 10000.0, 200)
    ssp_weights = jnp.ones(4)
    ssp_log_ages = jnp.array([6.0, 6.5, 7.0, 7.5])
    kwargs = {"log_z": -2.0, "line_sigma_kms": 300}
    if sed_unit_log10 is not None:
        kwargs["sed_unit_log10"] = sed_unit_log10
    return backend.predict_nebular_sed(ssp_weights, ssp_wave, ssp_log_ages, **kwargs)


def test_hat_scale_reproduces_unit_zero():
    backend = _make_stellar_backend_with_qh()
    hat = _predict(backend, sed_unit_log10=SED_UNIT_LOG10_F32)
    phys = _predict(backend)
    np.testing.assert_allclose(np.asarray(hat) * 2.0**100, np.asarray(phys), rtol=1e-12)
    assert float(jnp.max(phys)) > 0.0


def test_hat_native_sed_declaration():
    assert getattr(MappingsPhotoStellarBackend, "hat_native_sed", False) is True
    assert getattr(MappingsPhotoAGNBackend, "hat_native_sed", False) is False
