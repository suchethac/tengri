# SPDX-License-Identifier: BSD-3-Clause
"""The Fe II strength has its full slope at 0, its default and the edge of its prior (#4509).

``apply_log10_scale`` returned slope 1 instead of ``10**scale`` for an all-zero array. The Fe II
spectrum at strength 0 is such an array, so the photometry had a slope about 41 dex too small
there and a gradient-based fit started from the default never moved.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform

pytestmark = pytest.mark.regression_bug


def _band_slopes(ssp, obs, strength):
    off = {"type": "none"}
    model = SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        redshift=Fixed(0.1),
        sfh={"type": "const", "all_params": Fixed(DEFAULT)},
        dust_attenuation=off,
        agn={
            "type": "composable",
            "all_params": Fixed(DEFAULT),
            "disc": {"type": "powerlaw", "all_params": Fixed(DEFAULT)},
            "torus": off,
            "nlr": off,
            "blr": off,
            "feii": {
                "type": "boroson_green",
                "all_params": Fixed(DEFAULT),
                "fe2_strength": Uniform(0.0, 2.0),
            },
            "atten": off,
        },
    )
    assert model.spec.free_params == ["agn_fe2_strength"]

    def bands(value):
        return model.predict_photometry({"agn_fe2_strength": value})

    return np.asarray(jax.jacfwd(bands)(jnp.asarray(strength)), np.float64)


@pytest.mark.parametrize("x64", [True, False])
def test_photometry_slope_in_fe2_strength_is_the_same_at_zero(
    x64, synthetic_ssp_wide, synthetic_tophat_obs
):
    """The photometry is linear in the strength, so its slope does not depend on it."""
    with jax.enable_x64(x64):
        at_zero = _band_slopes(synthetic_ssp_wide, synthetic_tophat_obs, 0.0)
        inside = _band_slopes(synthetic_ssp_wide, synthetic_tophat_obs, 0.5)
    assert np.max(inside) > 0.0
    np.testing.assert_allclose(at_zero, inside, rtol=1e-10 if x64 else 1e-4)
