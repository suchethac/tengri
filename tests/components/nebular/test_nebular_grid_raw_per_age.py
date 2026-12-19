# SPDX-License-Identifier: BSD-3-Clause
"""Raw nebular grid readers refuse per-age storage (#4037)."""

import jax.numpy as jnp
import pytest

from tengri.components.nebular.nebular_grid_precompute import (
    NebularGridTable,
    reconstruct_nebular_eb_absorbed_per_qh,
    reconstruct_nebular_line_log_lums,
    reconstruct_nebular_line_lums,
    reconstruct_nebular_lines,
    reconstruct_nebular_phot,
    reconstruct_nebular_phot_subband,
    reconstruct_nebular_restband,
    reconstruct_nebular_restband_subband,
    reconstruct_nebular_subband_waves,
)

pytestmark = pytest.mark.contract


def test_raw_readers_refuse_per_age_table():
    """Per-age channels require the history-weighted grid reader."""
    table = NebularGridTable(
        axis_names=(),
        axes=(),
        log_line_per_qh=jnp.empty((0,)),
        wavelengths=jnp.array([5008.0]),
        per_age_log_line_per_qh=jnp.zeros((2, 1)),
        per_age_columns=(),
    )
    calls = (
        lambda: reconstruct_nebular_line_lums(1.0, {}, table),
        lambda: reconstruct_nebular_line_log_lums(0.0, {}, table),
        lambda: reconstruct_nebular_lines(1.0, {}, 0.15, table),
        lambda: reconstruct_nebular_phot(0.0, {}, table),
        lambda: reconstruct_nebular_restband(0.0, {}, table),
        lambda: reconstruct_nebular_phot_subband(0.0, {}, table),
        lambda: reconstruct_nebular_restband_subband(0.0, {}, table),
        lambda: reconstruct_nebular_subband_waves({}, table, rest=False),
        lambda: reconstruct_nebular_eb_absorbed_per_qh({}, table),
    )
    for call in calls:
        with pytest.raises(ValueError, match=r"grid_reader.*per_age_log_shares"):
            call()
