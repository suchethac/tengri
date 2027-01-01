# SPDX-License-Identifier: BSD-3-Clause
"""The synthetic SSP grid with an [alpha/Fe] axis shared by the evolving-alpha tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.utils.physics_constants import LOG10_ZSUN

ALPHA_NODES = np.array([-0.2, 0.0, 0.2, 0.4, 0.6])


def build_ssp4d():
    """Build 3 Z x 5 [alpha/Fe] x 20 ages x 1200 wavelengths, 500 to 10000 A.

    The grid starts below the Lyman limit so the ionizing slice is populated (test b). The
    alpha axis deepens a Mg b-like trough at 5175 A, so every node differs."""
    n_met, n_age, n_wave = 3, 20, 1200
    wave = jnp.linspace(500.0, 10000.0, n_wave)
    ages = jnp.linspace(-1.0, 1.14, n_age)
    key = jax.random.PRNGKey(7)
    base = jnp.abs(jax.random.normal(key, (n_met, n_age, n_wave))) * 1e-3 + 1e-3
    feature = jnp.exp(-0.5 * ((wave - 5175.0) / 40.0) ** 2)
    cubes = [base * (1.0 - 0.25 * (1.0 + a) * feature)[None, None, :] for a in ALPHA_NODES]
    flux = jnp.stack(cubes, axis=1)  # (n_met, n_alpha, n_age, n_wave)
    lgmet = jnp.array([-1.5, -0.5, 0.0]) + LOG10_ZSUN
    return SSPData(
        ssp_wave=wave,
        ssp_flux=flux,
        ssp_lg_age_gyr=ages,
        ssp_lgmet=lgmet,
        ssp_alpha_fe=jnp.asarray(ALPHA_NODES),
    )


def alpha_slab(ssp4d, k):
    """Return the grid at alpha node ``k`` without the alpha axis."""
    return SSPData(
        ssp_wave=ssp4d.ssp_wave,
        ssp_flux=ssp4d.ssp_flux[:, k],
        ssp_lg_age_gyr=ssp4d.ssp_lg_age_gyr,
        ssp_lgmet=ssp4d.ssp_lgmet,
    )
