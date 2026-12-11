# SPDX-License-Identifier: BSD-3-Clause
"""The engagement report of a ForwardModel reads the SEDModel it wraps.

ForwardModel has no ``__getattr__`` fall-through, so the report must resolve the inner
SEDModel before reading its private cache state; otherwise a fitter's report says
"never attempted" for tables that are live on the model.
"""

from __future__ import annotations

import pytest

from tengri import DEFAULT, Fixed, SEDModel
from tengri.forward.forward_model import ForwardModel
from tengri.forward.precompute_report import precompute_engagement_report
from tengri.forward.sed_model import WavePrecomp

pytestmark = pytest.mark.contract


def _forward(ssp, obs, approx=None):
    kwargs = {} if approx is None else {"approx": approx}
    sed = SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
        **kwargs,
    )
    return ForwardModel.build(sed=sed, observation=obs), sed


def _assert_matches_inner(forward, sed):
    outer = precompute_engagement_report(forward)
    inner = precompute_engagement_report(sed)
    assert outer.energy_balance_lut == inner.energy_balance_lut
    assert outer.observed_facts.get("wave_precomp_enabled") == inner.observed_facts.get(
        "wave_precomp_enabled"
    )
    assert outer.observed_facts.get("igm_fold") == inner.observed_facts.get("igm_fold")
    return outer


def test_wrapper_reports_wave_precomp_of_inner_model(ssp_data_wne, synthetic_tophat_obs):
    forward, sed = _forward(ssp_data_wne, synthetic_tophat_obs, approx=WavePrecomp())
    outer = _assert_matches_inner(forward, sed)
    assert outer.observed_facts["wave_precomp_enabled"] is True


def test_wrapper_reports_exact_model_as_inner_does(ssp_data_wne, synthetic_tophat_obs):
    forward, sed = _forward(ssp_data_wne, synthetic_tophat_obs)
    outer = _assert_matches_inner(forward, sed)
    assert outer.observed_facts.get("wave_precomp_enabled", False) is False
