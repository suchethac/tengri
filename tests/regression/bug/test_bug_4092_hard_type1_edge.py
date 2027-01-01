# SPDX-License-Identifier: BSD-3-Clause
"""Test the hard Type-1/Type-2 step edge in polar_dust.type1_weight.

The weight is 0 at i = 90 - oa (the edge), 0 at i = 90 - oa + 0.01 deg, 1 at
i = 90 - oa - 0.01 deg, 1 face-on and 0 edge-on, in both float64 and float32.
A float32 cos_inc must not be promoted.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.polar_dust import type1_weight
from tengri.components.agn.unified import unified_nlr_blr

OPENING_ANGLES = (10.0, 20.0, 40.0, 60.0, 80.0)


@pytest.mark.regression_bug
@pytest.mark.parametrize("oa", OPENING_ANGLES)
@pytest.mark.parametrize("x64", (True, False))
def test_hard_type1_edge(oa, x64):
    """Hard step at i = 90 - oa: weight 0 at the edge and past it, 1 just before it."""
    with jax.enable_x64(x64):
        i_crit_deg = 90.0 - oa

        def cos_of(deg):
            return float(np.cos(np.radians(deg)))

        assert type1_weight(cos_of(i_crit_deg), oa) == 0.0, oa
        assert type1_weight(cos_of(i_crit_deg + 0.01), oa) == 0.0, oa
        assert type1_weight(cos_of(i_crit_deg - 0.01), oa) == 1.0, oa
        assert type1_weight(1.0, oa) == 1.0, oa  # face-on
        assert type1_weight(0.0, oa) == 0.0, oa  # edge-on


@pytest.mark.regression_bug
def test_type1_weight_dtype_stays_float32():
    """A float32 cos_inc is not promoted to float64 by the mask."""
    with jax.enable_x64(False):
        out = type1_weight(jnp.float32(0.5), 30.0)
        assert out.dtype == jnp.float32


@pytest.mark.regression_bug
def test_unified_nlr_blr_geometry_sense():
    """unified_nlr_blr obscures edge-on sightlines: visible disc-dominated flux is larger.

    theta_torus=20 deg -> critical inclination 70 deg: cos_inc=0.9 (i~25 deg,
    Type 1, visible) must exceed cos_inc=0.1 (i~84 deg, Type 2, obscured) in
    the disc-dominated UV/optical.
    """
    wavelength = jnp.linspace(1000.0, 10000.0, 200)
    l_visible = unified_nlr_blr(
        wavelength,
        agn_log_lbol=10.42,
        agn_cos_inc=0.9,
        agn_theta_torus=20.0,
        agn_polar_ebv=0.0,
        agn_lum_ratio=1.0,
    )
    l_obscured = unified_nlr_blr(
        wavelength,
        agn_log_lbol=10.42,
        agn_cos_inc=0.1,
        agn_theta_torus=20.0,
        agn_polar_ebv=0.0,
        agn_lum_ratio=1.0,
    )
    idx = int(jnp.argmin(jnp.abs(wavelength - 2500.0)))
    assert float(l_visible[idx]) > float(l_obscured[idx])


@pytest.mark.regression_bug
@pytest.mark.parametrize("x64", (True, False))
def test_disc_and_polar_dust_change_side_at_the_same_angle(x64):
    """On whole-degree sightlines, edges included, the SKIRTOR disc and the mask agree.

    An edge sightline (i = 50 at oa = 40) once read the obscured disc record and the Type-1
    polar reddening together.
    """
    from tengri.components.agn.skirtor import _disc_side

    with jax.enable_x64(x64):
        for oa in range(10, 81, 5):
            inc = np.arange(0.0, 91.0)
            cos_inc = jnp.asarray(np.cos(np.radians(inc)))
            expected = inc < 90 - oa
            np.testing.assert_array_equal(np.asarray(type1_weight(cos_inc, oa)), expected)
            disc_side = np.asarray(_disc_side(cos_inc, oa)[0](True, False))
            np.testing.assert_array_equal(disc_side, expected)
