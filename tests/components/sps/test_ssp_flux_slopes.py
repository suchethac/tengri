# SPDX-License-Identifier: BSD-3-Clause
"""The stored native slopes read the SSP cube exactly as the PCHIP read does (#3541)."""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.stellar.sps.dsps_wrapper import with_flux
from tengri.components.stellar.sps.met_pchip import read_met, read_met_hermite

pytestmark = pytest.mark.regression_bug


def test_stored_slopes_match_pchip_read_off_node(ssp_data_wne):
    ssp = ssp_data_wne
    assert ssp.ssp_flux_slopes is not None
    assert ssp.ssp_flux_slopes.shape == ssp.ssp_flux.shape
    lgmet = np.asarray(ssp.ssp_lgmet)
    queries = np.linspace(lgmet[0], lgmet[-1], 7)[1:-1] + 0.013
    for z in queries:
        ref = np.asarray(read_met(ssp.ssp_flux, ssp.ssp_lgmet, jnp.asarray(z)))
        got = np.asarray(
            read_met_hermite(ssp.ssp_flux, ssp.ssp_flux_slopes, ssp.ssp_lgmet, jnp.asarray(z))
        )
        scale = np.max(np.abs(ref))
        assert np.max(np.abs(got - ref)) <= 1e-12 * scale


def test_replaced_flux_clears_old_slopes(ssp_data_wne):
    ssp = ssp_data_wne
    scaled = with_flux(ssp, ssp.ssp_flux * 2.0)
    assert scaled.ssp_flux_slopes is None
    z = jnp.asarray(float(np.asarray(ssp.ssp_lgmet)[3]) + 0.013)
    got = np.asarray(read_met(scaled.ssp_flux, scaled.ssp_lgmet, z))
    old = np.asarray(read_met(ssp.ssp_flux, ssp.ssp_lgmet, z))
    np.testing.assert_allclose(got, 2.0 * old, rtol=1e-12, atol=0.0)
    stale = np.asarray(read_met_hermite(scaled.ssp_flux, ssp.ssp_flux_slopes, scaled.ssp_lgmet, z))
    assert np.max(np.abs(stale - got)) > 1e-3 * np.max(np.abs(got))
