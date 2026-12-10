# SPDX-License-Identifier: BSD-3-Clause
"""``agn_lum_ratio`` scales every AGN channel, anchors included (#3622).

``agn_lum_ratio`` multiplies the composable AGN SED. The un-reddened 2500 A and 4400 A
anchors and the published ``log_L_agn_bol`` are what the X-ray corona (yang20) and the AGN
radio component read, so they must carry the same ratio: doubling it doubles the disc, the
anchors and the AGN radio output together (rtol 1e-6) and scales the X-ray corona by the factor its
model implies (2 for lopez24, which reads the 12 um luminosity; 2^(1 - 0.137/0.3838) for
yang20, whose alpha_ox - L_2500 relation, Just+2007, is not linear). At ratio 0 the anchors
and the AGN power are zero. The host's own X-ray and radio emission is removed with the
ratio-0 state, so only the AGN parts are compared.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel

pytestmark = pytest.mark.regression_bug

_RTOL = 1e-6
_LOG10_2 = float(np.log10(2.0))
#: yang20: L_2keV ~ L_2500^(1 - 0.137/0.3838) (alpha_ox = -0.137 log L_2500 + 2.638).
_XRAY_FACTOR = {"yang20": 2.0 ** (1.0 - 0.137 / 0.3838), "lopez24": 2.0}


def _state(ssp, ratio, *, xray, radio_loudness_ref):
    agn = {
        "type": "composable",
        "disc": {"type": "schartmann2005", "all_params": Fixed(DEFAULT)},
        "agn_log_lbol": Fixed(11.5),
        "agn_lum_ratio": Fixed(ratio),
        "all_params": Fixed(DEFAULT),
    }
    model = SEDModel.build(
        ssp_data=ssp,
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "all_params": Fixed(DEFAULT),
        },
        agn=agn,
        xray={"type": xray, "all_params": Fixed(DEFAULT)},
        radio={
            "sf": {"type": "none"},
            "agn": {
                "type": "powerlaw",
                "radio_loudness": Fixed(4.0),
                "loudness_ref": radio_loudness_ref,
            },
            "all_params": Fixed(DEFAULT),
        },
        redshift=Fixed(0.0),
    )
    return model.predict_state({})


@pytest.fixture(scope="module", params=["yang20", "lopez24"])
def xray(request):
    return request.param


@pytest.fixture(scope="module", params=["4400", "2500_30deg"])
def states(request, synthetic_ssp_wide_physical, xray):
    """The AGN states at ratio 0, 1 and 2 for one X-ray model and one radio anchor."""
    return {
        r: _state(synthetic_ssp_wide_physical, r, xray=xray, radio_loudness_ref=request.param)
        for r in (0.0, 1.0, 2.0)
    }


def test_doubling_ratio_scales_anchors_xray_and_radio(states, xray):
    zero, one, two = states[0.0], states[1.0], states[2.0]
    for key in ("L_2500_intrinsic", "L_4400_intrinsic", "L_agn_bol"):
        np.testing.assert_allclose(
            float(two.derived[key]) / float(one.derived[key]), 2.0, rtol=_RTOL, err_msg=key
        )
    np.testing.assert_allclose(
        float(two.derived["log_L_agn_bol"] - one.derived["log_L_agn_bol"]),
        _LOG10_2,
        rtol=_RTOL,
        err_msg="log_L_agn_bol",
    )
    disc = float(jnp.sum(two.derived["sed_agn_disc"]) / jnp.sum(one.derived["sed_agn_disc"]))
    np.testing.assert_allclose(disc, 2.0, rtol=_RTOL)
    for key, factor in (("sed_xray", _XRAY_FACTOR[xray]), ("sed_radio", 2.0)):
        base = np.asarray(zero.derived[key])
        agn_one = np.asarray(one.derived[key]) - base
        agn_two = np.asarray(two.derived[key]) - base
        keep = agn_one > 1e-2 * agn_one.max()
        assert keep.any(), key
        np.testing.assert_allclose(agn_two[keep] / agn_one[keep], factor, rtol=_RTOL, err_msg=key)


def test_zero_ratio_zeroes_the_anchors_and_the_power(states):
    zero = states[0.0]
    for key in ("L_2500_intrinsic", "L_4400_intrinsic", "L_agn_bol"):
        assert float(zero.derived[key]) == 0.0, key
    assert float(zero.derived["log_L_agn_bol"]) == -np.inf
    for key in ("sed_xray", "sed_radio"):
        assert np.all(np.isfinite(np.asarray(zero.derived[key]))), key
