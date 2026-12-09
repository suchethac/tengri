# SPDX-License-Identifier: BSD-3-Clause
r"""The composable Fritz torus gradient in pure float32 is finite and equals float64 (#3182).

``d(SED)/d(agn_cos_inc)`` of the composable AGN with the ``fritz`` torus returned NaN in
float32 while the values matched float64. Checked at several viewing angles, including the
face-on end and a value near zero.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.blocks._protocol import collect_block_templates
from tengri.components.agn.blocks.runner import composable_agn_l_nu

pytestmark = pytest.mark.regression_bug

_SELECTORS = {
    "agn_disc_block": "none",
    "agn_nlr_block": "none",
    "agn_blr_block": "none",
    "agn_feii_block": "none",
    "agn_torus_block": "fritz",
    "agn_attenuation_block": "none",
}
_WAVE = np.geomspace(100.0, 1.0e7, 400)
_LOG_LBOL = 11.0
_COS_INC = (0.02, 0.3, 0.6, 0.9, 1.0)
_RTOL = 1.0e-4


def _cos_inc_gradient(x64: bool) -> np.ndarray:
    """``d(sum SED)/d(agn_cos_inc)`` at each sightline, in float64 or float32."""
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        templates = collect_block_templates(
            {k[len("agn_") : -len("_block")]: v for k, v in _SELECTORS.items()}
        ).templates
        wave = jnp.asarray(_WAVE, dtype=dtype)

        def total(cos_inc):
            sed, _ = composable_agn_l_nu(
                wave,
                jnp.asarray(_LOG_LBOL, dtype),
                return_components=True,
                template_state=templates,
                strict_keys=False,
                agn_cos_inc=cos_inc,
                **_SELECTORS,
            )
            return jnp.sum(sed)

        grad = jax.jit(jax.grad(total))
        return np.asarray([float(grad(jnp.asarray(c, dtype))) for c in _COS_INC], dtype=np.float64)


def test_composable_fritz_cos_inc_gradient_is_finite_in_float32():
    g32 = _cos_inc_gradient(x64=False)
    assert np.all(np.isfinite(g32)), f"float32 d(SED)/d(agn_cos_inc) is not finite: {g32}"


def test_composable_fritz_cos_inc_gradient_matches_float64_in_float32():
    g64 = _cos_inc_gradient(x64=True)
    g32 = _cos_inc_gradient(x64=False)
    assert np.all(np.isfinite(g64))
    rel = np.abs(g32 - g64) / np.abs(g64)
    assert np.all(rel < _RTOL), (
        f"float32 vs float64 d(SED)/d(agn_cos_inc) at cos_inc={_COS_INC}: "
        f"relative error {rel} (tolerance {_RTOL:.0e})"
    )
