# SPDX-License-Identifier: BSD-3-Clause
"""GRAHSP publishes its SED in the float32 hat unit when the state carries one (#1388, stage 3).

In float32 the SED arrays are carried as ``hat = L_nu / U`` with ``U = 2**100``. The GRAHSP
component converts at source: with a non-zero ``state.sed_unit_log10`` its ``sed_grahsp`` and
``sed_intrinsic`` come out as ``L_nu / U`` while every published log10 power stays physical.
This test evaluates the component alone in float64 with the unit forced on and off and checks
the hat outputs differ by exactly ``U`` and the published powers do not move.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.grahsp import GRAHSPSEDComponent
from tengri.protocols.component import ForwardState
from tengri.utils.scale import SED_UNIT_LOG10_F32

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

#: Rest-frame Angstrom grid, log-spaced, float64.
_WAVE = jnp.geomspace(500.0, 1.0e6, 400, dtype=jnp.float64)


def _params():
    """Float64 GRAHSP parameters (log form of l5100, no DeprecationWarning)."""
    return {
        "agn_grahsp_log_l5100": jnp.array(44.0),
        "agn_grahsp_uvslope": jnp.array(0.0),
        "agn_grahsp_plslope": jnp.array(-1.7),
        "agn_grahsp_plbendloc_nm": jnp.array(100.0),
        "agn_grahsp_plbendwidth": jnp.array(1.0),
        "agn_grahsp_cutoff_nm": jnp.array(10000.0),
        "agn_grahsp_a_lines": jnp.array(1.0),
        "agn_grahsp_a_feii": jnp.array(5.0),
        "agn_grahsp_linewidth_kms": jnp.array(5000.0),
        "agn_grahsp_fcov": jnp.array(0.4),
        "agn_grahsp_si": jnp.array(0.0),
        "agn_grahsp_cool_lam_um": jnp.array(17.0),
        "agn_grahsp_cool_width": jnp.array(0.45),
        "agn_grahsp_hot_lam_um": jnp.array(2.0),
        "agn_grahsp_hot_width": jnp.array(0.5),
        "agn_grahsp_hot_fcov": jnp.array(1.0),
        "agn_grahsp_ebv": jnp.array(0.05),
        "agn_grahsp_ebv_agn": jnp.array(0.05),
    }


def _eval(unit):
    comp = GRAHSPSEDComponent()
    state = ForwardState(wave=_WAVE, sed_unit_log10=unit)
    return comp.apply(state, _params())


def test_grahsp_publishes_hat_when_unit_forced():
    plain = _eval(0.0)
    forced = _eval(SED_UNIT_LOG10_F32)
    assert plain.sed_unit_log10 == 0.0
    assert forced.sed_unit_log10 == SED_UNIT_LOG10_F32

    U = 2.0**100

    want = np.asarray(plain.derived["sed_grahsp"], dtype=float)
    got = np.asarray(forced.derived["sed_grahsp"], dtype=float) * U
    scale = float(np.max(np.abs(want))) or 1.0
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9 * scale, err_msg="sed_grahsp")

    want_si = np.asarray(plain.sed_intrinsic, dtype=float)
    got_si = np.asarray(forced.sed_intrinsic, dtype=float) * U
    scale_si = float(np.max(np.abs(want_si))) or 1.0
    np.testing.assert_allclose(
        got_si, want_si, rtol=0, atol=1e-9 * scale_si, err_msg="sed_intrinsic"
    )

    for key, value in plain.derived.items():
        if key.startswith("log_L_agn"):
            np.testing.assert_allclose(
                np.asarray(forced.derived[key], dtype=float),
                np.asarray(value, dtype=float),
                rtol=0,
                atol=1e-9,
                err_msg=key,
            )

    np.testing.assert_allclose(
        np.asarray(forced.derived["L_agn_bol"], dtype=float),
        np.asarray(plain.derived["L_agn_bol"], dtype=float),
        rtol=1e-12,
        atol=0.0,
        err_msg="L_agn_bol",
    )
