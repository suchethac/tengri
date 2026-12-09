# SPDX-License-Identifier: BSD-3-Clause
r"""The QSOgen Baldwin blend follows the true L_bol in float32 (#3622).

In float32 the composable runner evaluates every block at the reference
``agn_log_lbol`` and hands the true value to blocks as ``agn_log_lbol_shape``,
then restores the magnitude in log space. The emission-line blend depends on
the luminosity itself (Baldwin effect through ``m_i``), so the float32 line
spectrum, rescaled the same way, must match the float64 evaluation at the true
luminosity.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn._lbol_reference import _AGN_LBOL_REF
from tengri.components.agn.blocks.qsogen_blocks import qsogen_blr_block

pytestmark = pytest.mark.regression_bug

_WAVE_AA = np.geomspace(1000.0, 8000.0, 600)


def _float64_blr(log_lbol: float) -> np.ndarray:
    """BLR L_lambda at the true luminosity, float64."""
    with jax.enable_x64(True):
        wave = jnp.asarray(_WAVE_AA, dtype=jnp.float64)
        return np.asarray(qsogen_blr_block(wave, log_lbol, None), dtype=np.float64)


def _float32_runner_blr(log_lbol: float) -> np.ndarray:
    """BLR L_lambda as the float32 runner delivers it: reference L_bol plus shape hand-off."""
    with jax.enable_x64(True):
        wave = jnp.asarray(_WAVE_AA, dtype=jnp.float32)
        blr = qsogen_blr_block(wave, _AGN_LBOL_REF, None, agn_log_lbol_shape=log_lbol)
        blr = np.asarray(blr, dtype=np.float64)
    return blr * 10.0 ** (log_lbol - _AGN_LBOL_REF)


@pytest.mark.parametrize("log_lbol", [11.0, 12.5, 13.5])
def test_qsogen_blr_float32_matches_float64_at_true_lbol(log_lbol):
    """Float32 BLR lines equal float64 to float32 precision for every luminosity."""
    ref = _float64_blr(log_lbol)
    f32 = _float32_runner_blr(log_lbol)
    peak = np.max(np.abs(ref))
    assert peak > 0.0
    np.testing.assert_allclose(f32, ref, rtol=0.0, atol=1e-5 * peak)
