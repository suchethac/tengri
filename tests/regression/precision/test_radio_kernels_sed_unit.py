# SPDX-License-Identifier: BSD-3-Clause
"""Every radio kernel forms its luminosity in the SED unit it is given (#1388 stage 3).

With ``sed_unit_log10 = log10(2**100)`` each kernel must return exactly its unit-0 result
divided by ``2**100`` (to float64 rounding), on the log-companion path and on the linear
fallback. The forced-unit model test cannot reach the AGN jet terms yet (an AGN chain keeps
unit 0 until the AGN component converts), so this pins them at the kernel.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.radio.radio import (
    radio_agn,
    radio_agn_dpl,
    radio_freefree,
    radio_total_dpl_terms,
    radio_total_terms,
)
from tengri.utils.scale import SED_UNIT_LOG10_F32

pytestmark = pytest.mark.regression_bug

_WAVE = jnp.geomspace(1.0e5, 1.0e11, 64)  # [Angstrom], 3 MHz to 30 THz
_U = 2.0**100


def _assert_scaled(plain, hat, label):
    plain, hat = np.asarray(plain, dtype=float), np.asarray(hat, dtype=float)
    on = plain != 0.0
    assert on.any(), f"probe setup: {label} is zero everywhere"
    np.testing.assert_allclose(hat[on] * _U, plain[on], rtol=1e-12, atol=0.0, err_msg=label)
    assert np.all(hat[~on] == 0.0), label


@pytest.mark.parametrize("sfr_mode", ["bell2003", "delvecchio2021", "mccheyne2022"])
@pytest.mark.parametrize("with_log", [True, False])
def test_star_forming_and_free_free_terms(sfr_mode, with_log):
    kw = {
        "L_ir": 1.0e44,
        "L_agn_bol": 0.0,
        "sfr_mode": sfr_mode,
        "include_freefree": True,
        "log_L_ir": jnp.asarray(44.0) if with_log else None,
    }
    plain = radio_total_terms(_WAVE, **kw)
    hat = radio_total_terms(_WAVE, **kw, sed_unit_log10=SED_UNIT_LOG10_F32)
    for term in ("sf", "ff"):
        _assert_scaled(plain[term], hat[term], f"{sfr_mode} {term} log={with_log}")


@pytest.mark.parametrize("with_log", [True, False])
def test_free_free_kernel(with_log):
    log_l = jnp.asarray(44.0) if with_log else None
    _assert_scaled(
        radio_freefree(_WAVE, 1.0e44, 1.0e4, 0.1, log_L_ir=log_l),
        radio_freefree(
            _WAVE, 1.0e44, 1.0e4, 0.1, log_L_ir=log_l, sed_unit_log10=SED_UNIT_LOG10_F32
        ),
        f"free-free log={with_log}",
    )


@pytest.mark.parametrize("kernel", [radio_agn, radio_agn_dpl])
@pytest.mark.parametrize("anchor", ["bolometric_log", "bolometric_linear", "b_band"])
def test_agn_jet_kernels(kernel, anchor):
    """The jet from the bolometric correction (log or linear) and from a 4400 A anchor."""
    kw = {"L_agn_bol": 10.0**46.0, "radio_loudness": jnp.asarray(1.0)}
    if anchor == "bolometric_log":
        kw["log_L_agn_bol"] = jnp.asarray(46.0)
    elif anchor == "b_band":
        kw["l_bband"] = 1.0e30
    _assert_scaled(
        kernel(_WAVE, **kw),
        kernel(_WAVE, **kw, sed_unit_log10=SED_UNIT_LOG10_F32),
        f"{kernel.__name__} {anchor}",
    )


def test_double_power_law_total():
    kw = {
        "L_ir": 1.0e44,
        "L_agn_bol": 10.0**46.0,
        "log_L_ir": jnp.asarray(44.0),
        "log_L_agn_bol": jnp.asarray(46.0),
        "include_freefree": True,
    }
    plain = radio_total_dpl_terms(_WAVE, **kw)
    hat = radio_total_dpl_terms(_WAVE, **kw, sed_unit_log10=SED_UNIT_LOG10_F32)
    for term in ("sf", "ff", "agn"):
        _assert_scaled(plain[term], hat[term], f"dpl {term}")
