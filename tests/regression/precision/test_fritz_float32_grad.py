# SPDX-License-Identifier: BSD-3-Clause
"""Float32 gradient of the composable Fritz torus with respect to ``agn_cos_inc`` (#3182).

The float32 arm runs in a ``jax.enable_x64(False)`` context; the float64 reference runs in
the default x64 process. At ``agn_log_lbol`` of 6 the float32 gradient must be finite and
agree with float64. At 11 and 14 the torus power enters the reverse pass as a Jacobian of
about ``10**43`` and above, which float32 cannot represent (#1388): those cases are strict
xfails, so they go red when that seam is fixed.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.blocks.runner import composable_agn_l_nu

pytestmark = pytest.mark.regression_bug

WAVE = np.geomspace(20.0, 1.0e4, 3001)
COS_INCS = (0.05, 0.3, 0.6, 1.0)


def _dlnu_dcos(dtype, agn_log_lbol, cos_inc):
    """Gradient of ``sum(L_nu)`` with respect to ``agn_cos_inc``, in ``dtype``."""
    wave = jnp.asarray(WAVE, dtype=dtype)

    def total(c):
        out = composable_agn_l_nu(
            wave,
            jnp.asarray(agn_log_lbol, dtype),
            agn_disc_block="none",
            agn_nlr_block="none",
            agn_blr_block="none",
            agn_feii_block="none",
            agn_torus_block="fritz",
            agn_attenuation_block="none",
            agn_cos_inc=c,
        )
        return jnp.sum(out)

    grad = jax.jit(jax.grad(total))
    return float(grad(jnp.asarray(cos_inc, dtype)))


def _float32_and_reference(agn_log_lbol, cos_inc):
    with jax.enable_x64(False):
        g32 = _dlnu_dcos(jnp.float32, agn_log_lbol, cos_inc)
    with jax.enable_x64(True):
        g64 = _dlnu_dcos(jnp.float64, agn_log_lbol, cos_inc)
    return g32, g64


_FACE_ON_EDGE_REASON = (
    "#1388, #3182: float32 round-off in the tensor-product stages feeding the psy axis at "
    "the face-on edge: 0.506% at lbol 6 (f32 2.11802e24 vs f64 2.107354e24), rtol 1e-3"
)


@pytest.mark.parametrize(
    "cos_inc",
    [
        c
        if c < 1.0
        else pytest.param(
            c,
            marks=pytest.mark.xfail(
                strict=True, raises=AssertionError, reason=_FACE_ON_EDGE_REASON
            ),
        )
        for c in COS_INCS
    ],
)
def test_fritz_float32_grad_matches_float64_at_lbol6(cos_inc):
    g32, g64 = _float32_and_reference(6.0, cos_inc)
    assert np.isfinite(g32)
    assert g32 != 0
    np.testing.assert_allclose(g32, g64, rtol=1e-3)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#1388: the torus Jacobian 10**s exceeds float32 above s ~ 38.5 dex",
)
@pytest.mark.parametrize("agn_log_lbol", (11.0, 14.0))
def test_fritz_float32_grad_matches_float64_high_lbol(agn_log_lbol):
    g32, g64 = _float32_and_reference(agn_log_lbol, 0.6)
    assert np.isfinite(g32)
    assert g32 != 0
    np.testing.assert_allclose(g32, g64, rtol=1e-3)
