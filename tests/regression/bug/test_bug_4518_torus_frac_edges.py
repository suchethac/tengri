# SPDX-License-Identifier: BSD-3-Clause
"""The gradient with respect to ``agn_torus_frac`` is right at 0 and 1.

``jnp.clip``, ``jnp.minimum`` and ``jnp.maximum`` average the two slopes at a tie, and both
ends of the parameter's prior are ties.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform

pytestmark = pytest.mark.regression_bug

_H = 1e-5


@pytest.mark.parametrize("with_lines", [False, True], ids=["no_lines", "nlr"])
@pytest.mark.parametrize("norm", ["cigale_joint", "conserving", "independent"])
@pytest.mark.parametrize("torus", ["fritz", "nenkova_agnfitter", "skirtor_agnfitter_2p"])
def test_torus_frac_gradient_matches_the_one_sided_slope_at_both_ends(
    synthetic_ssp_wide, synthetic_tophat_obs, torus, norm, with_lines
):
    agn = {
        "type": "composable",
        "norm": norm,
        "disc": {"type": "multicolor"},
        "torus": {
            "type": torus,
            "torus_frac": Uniform(0.0, 1.0),
            "other_params": Fixed(DEFAULT),
        },
        "other_params": Fixed(DEFAULT),
    }
    if with_lines:
        agn["nlr"] = {"type": "analytic", "all_params": Fixed(DEFAULT)}
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=synthetic_tophat_obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
        agn=agn,
    )
    reference = model.predict_photometry({"agn_torus_frac": 0.5})

    def scaled_flux(frac):
        return jnp.sum(model.predict_photometry({"agn_torus_frac": frac}) / reference)

    at_0 = (-3.0 * scaled_flux(0.0) + 4.0 * scaled_flux(_H) - scaled_flux(2.0 * _H)) / (2.0 * _H)
    at_1 = (3.0 * scaled_flux(1.0) - 4.0 * scaled_flux(1.0 - _H) + scaled_flux(1.0 - 2.0 * _H)) / (
        2.0 * _H
    )
    gradient = jax.grad(scaled_flux)
    assert float(gradient(0.0)) == pytest.approx(float(at_0), rel=1e-4, abs=1e-6)
    assert float(gradient(1.0)) == pytest.approx(float(at_1), rel=1e-4, abs=1e-6)
