# SPDX-License-Identifier: BSD-3-Clause
"""Every X-ray kernel forms its luminosity in the SED unit it is given (#1388 stage 3).

With ``sed_unit_log10 = log10(2**100)`` each kernel must return exactly its unit-0 result
divided by ``2**100`` (to float64 rounding). The forced-unit model test reaches the X-ray
binaries and hot gas; an AGN chain keeps unit 0 until the AGN component converts, so the three
corona forms (disc-anchored, bolometric, Lopez+24) are pinned here at the kernel.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.xray.xray import (
    _xray_agn_corona_bolometric,
    xray_agn_corona_from_disc,
    xray_agn_corona_lopez24,
    xray_hotgas,
    xray_xrb_terms,
)
from tengri.utils.scale import SED_UNIT_LOG10_F32

pytestmark = pytest.mark.regression_bug

_WAVE = jnp.geomspace(0.05, 120.0, 96)  # [Angstrom], ~0.1-250 keV
_U = 2.0**100


def _assert_scaled(plain, hat, label):
    plain, hat = np.asarray(plain, dtype=float), np.asarray(hat, dtype=float)
    on = plain != 0.0
    assert on.any(), f"probe setup: {label} is zero everywhere"
    np.testing.assert_allclose(hat[on] * _U, plain[on], rtol=1e-12, atol=0.0, err_msg=label)
    assert np.all(hat[~on] == 0.0), label


def _both(fn, *args, **kw):
    return fn(*args, **kw), fn(*args, **kw, sed_unit_log10=SED_UNIT_LOG10_F32)


def test_x_ray_binaries():
    plain, hat = _both(xray_xrb_terms, _WAVE, 10.0, 1.0e10)
    for term in ("hmxb", "lmxb"):
        _assert_scaled(plain[term], hat[term], term)


def test_hot_gas():
    _assert_scaled(*_both(xray_hotgas, _WAVE, 10.0), "hot gas")


@pytest.mark.parametrize("reflection", [0.0, 1.0])
def test_disc_anchored_corona(reflection):
    _assert_scaled(
        *_both(xray_agn_corona_from_disc, _WAVE, 1.0e30, pexrav_R=reflection),
        f"corona from disc, R={reflection}",
    )


@pytest.mark.parametrize("with_log", [True, False])
def test_bolometric_corona(with_log):
    log_l = jnp.asarray(45.0) if with_log else None
    _assert_scaled(
        *_both(_xray_agn_corona_bolometric, _WAVE, 1.0e45, log_L_agn_bol=log_l),
        f"bolometric corona log={with_log}",
    )


def test_lopez24_corona():
    _assert_scaled(*_both(xray_agn_corona_lopez24, _WAVE, 44.0), "lopez24 corona")
