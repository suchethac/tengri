# SPDX-License-Identifier: BSD-3-Clause
"""The photometry of a conserving AGN has a finite gradient at ``agn_lum_ratio = 0`` (#4518)."""

import jax
import jax.numpy as jnp
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform

pytestmark = pytest.mark.regression_bug


@pytest.mark.parametrize("ir_frac", [0.0, 0.3])
def test_gradient_at_zero_agn_light_is_the_one_sided_slope(
    synthetic_ssp_wide, synthetic_tophat_obs, ir_frac
):
    """At ratio 0 the torus share is capped at 1, so the flux is linear in the ratio nearby."""
    rest = Fixed(DEFAULT)
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=synthetic_tophat_obs,
        sfh={"type": "dpl", "all_params": rest},
        dust_attenuation={"type": "two_component", "law": "calzetti", "all_params": rest},
        dust_emission={"type": "modified_blackbody", "all_params": rest},
        agn={
            "type": "composable",
            "norm": "conserving",
            "disc": {"type": "multicolor"},
            "torus": {"type": "nenkova"},
            "ir_frac": Fixed(ir_frac),
            "lum_ratio": Uniform(0.0, 2.0),
            "other_params": rest,
        },
        redshift=Fixed(0.1),
    )
    reference = model.predict_photometry({"agn_lum_ratio": 1.0})

    def total(ratio):
        return jnp.sum(model.predict_photometry({"agn_lum_ratio": ratio}) / reference)

    step = 1e-4
    slope = (float(total(step)) - float(total(0.0))) / step
    assert slope > 0.0
    assert float(jax.grad(total)(0.0)) == pytest.approx(slope, rel=1e-6)
