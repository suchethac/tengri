# SPDX-License-Identifier: BSD-3-Clause
"""Without a shock component, the exact nebular path publishes no shock SED.

A zero ``sed_shock`` placeholder made the two-component dust component attenuate
an all-zero shock SED and project it onto every band on each evaluation. Absence
is the contract: ``sed_shock`` is published only by ``ShockNebular``, and readers
treat its absence as zero.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed

pytestmark = pytest.mark.contract

_DUST = {
    "type": "two_component",
    "law": "calzetti",
    "all_params": Fixed(DEFAULT),
    "tau_diff": Fixed(0.0),
    "tau_bc": Fixed(0.0),
}


def _build(ssp, obs, *, neb, shock=None, dust=None):
    return tengri.SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "const", "all_params": Fixed(DEFAULT)},
        neb=neb,
        dust_attenuation=dust,
        shock=shock,
        redshift=Fixed(0.1),
    )


def test_exact_nebular_without_shock_publishes_no_shock_projection(
    synthetic_ssp_wide, synthetic_tophat_obs
):
    m = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        neb={"type": "cue", "all_params": Fixed(DEFAULT)},
        dust=_DUST,
    )
    theta = dict(m.spec.sample(jax.random.PRNGKey(0)))
    state = m.predict_state(theta)
    # (a) no shock SED and no shock projection are published.
    assert state.derived.get("sed_shock") is None
    assert state.derived.get("sed_shock_attenuated_precomp") is None
    # (b) photometry is finite and not identically zero (nebular light is present).
    phot = np.asarray(m.predict_photometry(theta), dtype=np.float64)
    assert np.all(np.isfinite(phot))
    assert float(np.max(np.abs(phot))) > 0.0


def test_shock_model_still_publishes_shock_sed(synthetic_ssp_wide, synthetic_tophat_obs):
    # The shock projection (``sed_shock_attenuated_precomp``) is published only on the
    # filter-integrated path (``filter_eff_waves``), which this exact predict_state
    # does not run; the photometry difference below is what proves the shock lands.
    shock = {"norm": "frac", "all_params": Fixed(DEFAULT), "frac": Fixed(0.8)}
    with_shock = _build(
        synthetic_ssp_wide, synthetic_tophat_obs, neb={"type": "none"}, dust=_DUST, shock=shock
    )
    without = _build(synthetic_ssp_wide, synthetic_tophat_obs, neb={"type": "none"}, dust=_DUST)
    state = with_shock.predict_state(dict(with_shock.spec.sample(jax.random.PRNGKey(0))))
    # (c) a shock-bearing model still publishes the shock SED.
    assert float(np.nanmax(np.abs(np.asarray(state.derived["sed_shock"])))) > 0.0
    # The shock must reach the photometry: a shock-free model differs by a non-zero amount.
    phot_shock = np.asarray(
        with_shock.predict_photometry(dict(with_shock.spec.sample(jax.random.PRNGKey(0)))),
        dtype=np.float64,
    )
    phot_none = np.asarray(
        without.predict_photometry(dict(without.spec.sample(jax.random.PRNGKey(0)))),
        dtype=np.float64,
    )
    assert np.all(np.isfinite(phot_shock))
    assert float(np.max(np.abs(phot_shock - phot_none))) > 0.0
