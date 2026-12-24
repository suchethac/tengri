# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tengri.components.agn.polar_dust.type1_weight: the hard Type-1/Type-2 step."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tengri.components.agn.polar_dust import type1_weight

pytestmark = pytest.mark.bounds


class TestType1Weight:
    """Tests for the hard Type-1/2 step mask.

    The sightline is Type 1 (weight 1) when i <= 90 deg - theta_torus, i.e.
    cos_inc >= sin(theta_torus); Type 2 (weight 0) otherwise.
    """

    def test_face_on_is_one(self):
        """Face-on (cos_inc=1) is exactly Type 1 (weight 1)."""
        assert type1_weight(1.0, 30.0) == 1.0

    def test_edge_on_is_zero(self):
        """Edge-on (cos_inc=0) is exactly Type 2 (weight 0)."""
        assert type1_weight(0.0, 30.0) == 0.0

    def test_output_is_zero_or_one(self):
        """Mask value is always exactly 0.0 or 1.0."""
        for cos_inc in [0.0, 0.25, 0.5, 0.75, 1.0]:
            val = float(type1_weight(cos_inc, 30.0))
            assert val in (0.0, 1.0), f"Mask not 0/1 at cos_inc={cos_inc}: {val}"

    def test_half_opening_angle_sense(self):
        """cos_inc=0.707 (i~45 deg): narrow torus (20 deg) visible, wide torus (60 deg) obscured.

        theta_torus is the torus half-angle; inc_crit = 90 - theta_torus.
        Narrow torus (20 deg): inc_crit = 70 deg, 45 deg < 70 deg -> visible.
        Wide torus (60 deg):   inc_crit = 30 deg, 45 deg > 30 deg -> obscured.
        """
        # cos(45 deg) ~ 0.707
        mask_narrow = float(type1_weight(0.707, 20.0))
        mask_wide = float(type1_weight(0.707, 60.0))
        assert mask_narrow == 1.0, f"narrow torus should be visible, got {mask_narrow}"
        assert mask_wide == 0.0, f"wide torus should be obscured, got {mask_wide}"

    def test_monotone_in_cos_inc(self):
        """More face-on (larger cos_inc) never hides the disc (hard step is non-decreasing)."""
        theta_torus = 60.0  # critical inclination 30 deg
        vals = [float(type1_weight(c, theta_torus)) for c in (0.0, 0.5, 0.9, 1.0)]
        assert vals == sorted(vals), vals
        assert vals[0] == 0.0 and vals[-1] == 1.0, vals

    def test_jit_compatible(self):
        """type1_weight is JIT-compilable."""

        @jax.jit
        def _run(cos_inc):
            return type1_weight(cos_inc, 30.0)

        result = _run(jnp.array(0.5))
        assert jnp.isfinite(result)

    def test_gradient_wrt_cos_inc(self):
        """type1_weight has a finite, exactly-zero gradient w.r.t. cos_inc."""
        g = float(jax.grad(type1_weight)(0.5, 30.0))
        assert jnp.isfinite(jnp.array(g))
        # grad-assert: finite-only — the Type-1/2 edge is a hard step
        assert g == 0.0, "Gradient of the hard-step mask must be exactly zero"
