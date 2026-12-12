# SPDX-License-Identifier: BSD-3-Clause
"""The stored native slopes read the SSP cube exactly as the PCHIP read does (#3541)."""

import jax.numpy as jnp
import numpy as np

from tengri.components.stellar.sps.met_pchip import read_met, read_met_hermite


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
