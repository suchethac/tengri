# SPDX-License-Identifier: BSD-3-Clause
"""Regression: the nebular grid dust sub-band build keeps ``lyc_gate=False``.

PR #3870 made additive emitters integrate the Lyman-limit (912 A) step exactly
in photometry via ``lyc_gate=True``. The sibling site in
``nebular_grid_dust_build.py`` builds the dust-attenuated nebular grid's
sub-band chunks with ``lyc_gate=False``.

Measured with a dusty Cue model (``fsps_prsc_miles_chabrier``, Cue
``neb_fesc=Fixed(0.3)``, two-component dust) at ``z in {3, 5, 7}`` with bands
straddling ``912*(1+z)``: the gate-F equal-mass partition reproduces the exact
whole-band attenuated integral to ~7e-4, while forcing the Lyman edge as an
extra boundary (``lyc_gate=True``) degrades the dust-screened sub-band
photometry by up to ~9.6% vs exact (z=5 sdss_g).

The tests pin that the table keeps K chunks and that the chunks conserve the
whole band. The test redshift (0.15) does not straddle the edge, so it guards
the setting, not the edge integral. See the comment beside
``BandSpec(..., lyc_gate=False)`` in ``nebular_grid_dust_build.py``.

Data-gated on the bare FSPS SSP and ``cue_weights.npz`` (skips where absent).
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.components.nebular.nebular_grid_precompute import (
    precompute_nebular_grid,
    reconstruct_nebular_phot,
    reconstruct_nebular_phot_subband,
    reference_redshift,
)
from tengri.components.stellar.reference_history import reference_history_params
from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data
from tengri.forward.sed_model import WavePrecomp
from tengri.parameters.resolve import merge_fixed_params
from tengri.parameters.timing import reference_timing_fracs

pytestmark = pytest.mark.regression_bug

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_BANDS = ["galex_nuv", "des_g", "des_r", "des_i", "des_z", "wise_w1"]
_K = 5
_Z = 0.15
_LOG_NION = 50.0


def _require():
    for f in (_BARE, "data/cue_weights.npz"):
        if not Path(f).is_file():
            pytest.skip(f"missing {f}")


def _dusty_model(ssp, dust):
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        approx=WavePrecomp(),
        redshift=Fixed(_Z),
        sfh={
            "type": "dpl",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Fixed(DEFAULT),
        },
        dust_attenuation=dust,
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        # the FeaturePrecomp table serves composite Cue only (#3573)
        neb={
            "type": "cue",
            "ionizing_combine": "composite",
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
        },
    )


_TWO = {
    "type": "two_component",
    "law": "calzetti",
    "all_params": Fixed(DEFAULT),
    "tau_bc": Uniform(0.0, 2.0),
    "tau_diff": Uniform(0.0, 2.0),
}


def _resolved_params(m):
    spec = m.spec
    p = merge_fixed_params(spec, dict(spec.sample(jax.random.PRNGKey(0))))
    ref_z = reference_redshift(m)
    p["redshift"] = ref_z
    p = reference_timing_fracs(spec, p, ref_z)
    p = {**reference_history_params(m, redshift=ref_z), **p}
    p["neb_dig_frac"] = 0.0
    return p


def _point(m, table, p=None):
    if p is None:
        p = _resolved_params(m)
    return {k: p[k] for k in table.axis_names}


@pytest.fixture(scope="module")
def built():
    _require()
    ssp = load_ssp_data(_BARE)
    m = _dusty_model(ssp, _TWO)
    chain = m._build_component_chain()
    eb = m._energy_balance_lut(chain)
    assert eb is not None, "fixture must carry the stellar energy-balance LUT"
    dust_comp = next(c for c in chain if c.name in ("dust", "dust_attenuation"))
    table = precompute_nebular_grid(
        m,
        jnp.asarray([]),
        n_grid=5,
        dust_component=dust_comp,
        eb_tau_grids=(eb.tau_bc_grid, eb.tau_diff_grid),
        n_subbands=_K,
    )
    return m, table


def test_subband_table_keeps_n_subbands_chunks(built):
    """The build site keeps ``lyc_gate=False``: K chunks, not K+1.

    Flipping the site to ``lyc_gate=True`` splits the Lyman edge into an extra
    boundary (K+1 chunks) and, measured, degrades the dust-screened sub-band
    photometry without moving it toward exact. This test fails under that flip.
    """
    _m, table = built
    assert table.serves_dust
    log_parts = jnp.asarray(table.log_phot_subband_per_qh)
    assert log_parts.shape[-1] == _K, (
        f"sub-band table has {log_parts.shape[-1]} chunks, expected {_K}: "
        "the nebular grid dust build site must stay lyc_gate=False"
    )


def test_subband_chunks_conserve_the_whole_band(built):
    """The sub-band chunks sum to the whole-band channel (conservation)."""
    _m, table = built
    log_nion = jnp.asarray(_LOG_NION)
    pt = _point(_m, table)
    parts = reconstruct_nebular_phot_subband(log_nion, pt, table)
    whole = reconstruct_nebular_phot(log_nion, pt, table)
    np.testing.assert_allclose(
        np.asarray(parts.sum(-1)),
        np.asarray(whole),
        rtol=5e-3,
    )
