# SPDX-License-Identifier: BSD-3-Clause
"""The IGM redshift tables do not depend on how the z axis is chunked (#3153).

The tables used to map one ``jax.vmap`` over every redshift node at once, which
allocated ~7 MB per node in a single pass. They now go through
``vmap_chunked``. Chunking is a memory strategy, so each table must equal the
same per-redshift function evaluated one node at a time. This checks identity
only; the memory reduction is measured separately, not by this test.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.igm import exact_fold
from tengri.components.igm.component import IGMSEDComponent, IGMSEDComponentConfig
from tengri.components.igm.igm import igm_absorption
from tengri.utils.band_projection import project_bands
from tests._band_keys import spec_of

pytestmark = pytest.mark.contract

# 40 nodes with the default chunk of 16 leaves a ragged last chunk (8 nodes).
N_Z = 40
WAVE = np.linspace(1000.0, 9000.0, 200)
Z_GRID = np.linspace(0.01, 12.0, N_Z)


def test_transmission_table_matches_per_redshift_loop():
    table = exact_fold._transmission_table("inoue", WAVE, Z_GRID)

    loop = np.stack([exact_fold._transmission("inoue", WAVE, z) for z in Z_GRID])
    assert table.shape == (N_Z, WAVE.size)
    np.testing.assert_allclose(table, loop, rtol=1e-12, atol=0.0)


def test_band_factor_table_matches_per_redshift_loop():
    """precompute_band_factors on the free-z grid (floor 400 nodes) vs one node at a time."""
    filter_waves = np.linspace(4000.0, 6000.0, 50)
    bands = spec_of([filter_waves], [np.ones_like(filter_waves)], "bessell")
    spec = {"mode": "free", "z_min": 0.01, "z_max": 12.0, "n_z": 400}
    wave = jnp.asarray(WAVE)

    state = IGMSEDComponent(
        config=IGMSEDComponentConfig(igm_model="inoue14")
    ).precompute_band_factors(wave, bands, spec)
    zgrid = np.asarray(state.band_zgrid)

    def _row(z):
        trans = igm_absorption(
            wave * (1.0 + z), z, igm_patchy=False, igm_model="inoue", use_dla=False
        )
        return np.asarray(project_bands(trans, wave, bands, z))

    loop = np.stack([_row(z) for z in zgrid])
    np.testing.assert_allclose(np.asarray(state.band_table), loop, rtol=1e-12, atol=0.0)
