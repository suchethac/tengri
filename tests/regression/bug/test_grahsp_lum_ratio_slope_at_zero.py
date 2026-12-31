# SPDX-License-Identifier: BSD-3-Clause
"""The GRAHSP photometry has a finite slope in ``agn_lum_ratio`` at 0, its lowest value (#4627).

The normalization took ``log10`` of the ratio, whose slope is infinite at 0, and raised ten to
the sum, whose value is 0 there, so the gradient was ``0 * inf = NaN``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform, WavePrecomp

pytestmark = pytest.mark.regression_bug


@pytest.mark.parametrize("approx", [None, WavePrecomp()], ids=["exact", "wave_precomp"])
@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_photometry_slope_at_zero_ratio_matches_one_sided_difference(
    x64, approx, synthetic_ssp_wide, synthetic_tophat_obs
):
    """The photometry is linear in the ratio, so a one-sided difference gives its slope."""
    with jax.enable_x64(x64):
        model = SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=synthetic_tophat_obs,
            redshift=Fixed(0.1),
            sfh={"type": "const", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "none"},
            agn={"type": "grahsp", "all_params": Fixed(DEFAULT), "lum_ratio": Uniform(0.0, 5.0)},
            approx=approx,
        )
        assert model.spec.free_params == ["agn_lum_ratio"]

        def bands(ratio):
            return model.predict_photometry({"agn_lum_ratio": ratio})

        slope = np.asarray(jax.jacfwd(bands)(jnp.asarray(0.0)), np.float64)
        at_zero = np.asarray(bands(jnp.asarray(0.0)), np.float64)
        at_one = np.asarray(bands(jnp.asarray(1.0)), np.float64)
        if x64:  # In float32, reverse mode of a flux in cgs units underflows for any model.
            reverse = np.asarray(jax.jacrev(bands)(jnp.asarray(0.0)))
            np.testing.assert_allclose(reverse, slope, rtol=1e-9)
    assert np.all(slope > 0.0)
    np.testing.assert_allclose(slope, at_one - at_zero, rtol=1e-9 if x64 else 1e-4)
