# SPDX-License-Identifier: BSD-3-Clause
"""Per-age Cue grid build at fixed redshift (#3573): rank-15 factors, bound, size gate.

The build stores, per grid node, every SSP age's contribution per ionizing photon of that
age, compressed to rank 15. The oracles pin: the factorization against the exact per-age
matrix (full rank); the exact matrix against the age-summed model's per-photon channels
(build history and a quenched probe); the in-build bound and size gate on the table; the
populated rows of ages the reference history leaves empty; and that the public build still
refuses per-age Cue.

Data-gated on the bare FSPS SSP and ``cue_weights.npz`` (skips where absent).
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri.components.nebular.component import NebularSEDComponent
from tengri.components.nebular.nebular_grid_dust_build import _nebular_eb_channel
from tengri.components.nebular.nebular_grid_per_age import (
    PER_AGE_BOUND,
    PER_AGE_RANK,
    _core_row,
    compress_per_age,
    make_per_age_setup,
    per_age_exact_node,
)
from tengri.components.nebular.nebular_grid_precompute import (
    build_reference_params,
    precompute_nebular_grid,
)
from tengri.config.exceptions import PrecomputeRefusal

pytestmark = pytest.mark.conservation

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_CUE = "data/cue_weights.npz"
_BANDS = ["galex_nuv", "des_g", "des_r", "des_i", "des_z", "wise_w1"]
_K = 5
_WL = jnp.asarray([4862.68, 5008.24, 6564.61])
_AXES = ("met_logzsol", "neb_logU", "neb_logZ_gas")
_CENTER = {"met_logzsol": -0.3, "neb_logU": -2.75, "neb_logZ_gas": -0.4}
_TWO = {
    "type": "two_component",
    "law": "calzetti",
    "all_params": Fixed(DEFAULT),
    "tau_bc": Uniform(0.0, 2.0),
    "tau_diff": Uniform(0.0, 2.0),
}


def _require():
    for f in (_BARE, _CUE):
        if not Path(f).is_file():
            pytest.skip(f"missing {f}")


def _model(ssp):
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        approx=WavePrecomp(n_subbands=_K),
        redshift=Fixed(0.15),
        sfh={"type": "delayed_bq", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        met={"logzsol": Uniform(-1.0, 0.2)},
        dust_attenuation=_TWO,
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
            "neb_logZ_gas": Uniform(-1.0, 0.2),
        },
    )


@pytest.fixture(scope="module")
def model_and_setup():
    _require()
    ssp = load_ssp_data(_BARE)
    m = _model(ssp)
    chain = m._build_component_chain()
    eb = m._energy_balance_lut(chain)
    dust = next(c for c in chain if c.name in ("dust", "dust_attenuation"))
    ref, ref_z = build_reference_params(m)
    setup = make_per_age_setup(
        m,
        ref_params=ref,
        ref_z=ref_z,
        wavelengths=_WL,
        dust_component=dust,
        eb_tau_grids=(eb.tau_bc_grid, eb.tau_diff_grid),
        n_subbands=_K,
        axis_names=_AXES,
    )
    return m, setup, dust, (eb.tau_bc_grid, eb.tau_diff_grid), ssp


@pytest.fixture(scope="module")
def node(model_and_setup):
    _, setup, *_ = model_and_setup
    return per_age_exact_node(setup, _CENTER)


def test_public_build_still_refuses_per_age(model_and_setup):
    m, _, dust, eb_grids, _ = model_and_setup
    with pytest.raises(PrecomputeRefusal):
        precompute_nebular_grid(
            m,
            _WL,
            n_grid=2,
            dust_component=dust,
            eb_tau_grids=eb_grids,
            n_subbands=_K,
        )


def test_eb_weights_reproduce_per_row_energy_balance(model_and_setup):
    """The EB map ``row @ W`` equals the per-row energy-balance channel on real age SEDs.

    Metric: per row, the largest absolute difference over all grid points, relative to the
    row's largest absolute energy-balance value (the values cross zero).
    """
    _, setup, dust, eb_grids, _ = model_and_setup
    rows = np.asarray(
        _core_row(setup, jnp.asarray([_CENTER[n] for n in _AXES]))["sed_pp"], dtype=np.float64
    )
    rng = np.random.default_rng(7)
    live = np.flatnonzero(np.any(rows != 0, axis=1))
    sed = rows[rng.choice(live, size=4, replace=False)]
    ref = _nebular_eb_channel(
        sed, np.zeros(sed.shape[0]), setup.wave_rest, dust, setup.params, eb_grids
    ).reshape(sed.shape[0], -1)
    got = sed @ setup.eb_weights
    scale = np.max(np.abs(ref), axis=1)
    assert np.all(scale > 0)
    worst = np.max(np.abs(got - ref), axis=1) / scale
    assert np.all(worst <= 1e-10), worst
    assert np.any(ref == 0) and np.all(got[ref == 0] == 0), "unit screen must stay exact zero"


def test_full_rank_factors_reproduce_exact_matrix(node):
    qc, probes, M = node.qc, node.probes, node.M
    uf, vf = compress_per_age(M, qc, rank=M.shape[0])
    assert uf.shape == (M.shape[0], M.shape[0]) and vf.shape == (M.shape[0], M.shape[1])
    for q in (qc, probes["quenched30"]):
        exact = q @ M
        approx = (q @ uf.astype(np.float64)) @ vf.astype(np.float64)
        np.testing.assert_allclose(
            approx, exact, rtol=1e-5, atol=1e-5 * np.max(np.abs(exact)), err_msg="factors"
        )


@pytest.mark.parametrize("history", ["build", "quenched30"])
def test_exact_matrix_matches_age_summed_per_photon_channels(model_and_setup, node, history):
    """q @ M equals the age-summed model's channels per ionizing photon, to round-off."""
    _, setup, *_ = model_and_setup
    summed = per_age_exact_node(setup, _CENTER, history=history, keep_age_axis=False)
    q = node.qc if history == "build" else node.probes[history]
    for name, cols in (("phot", node.cols("band_obs")), ("rest", node.cols("band_rest"))):
        np.testing.assert_allclose(
            q @ node.M[:, cols],
            summed[name] * 10.0 ** (-summed["log_nion"]),
            rtol=1e-9,
            atol=0,
            err_msg=name,
        )
    np.testing.assert_allclose(
        q @ node.lines_pp,
        summed["lines"] * 10.0 ** (-summed["log_nion"]),
        rtol=1e-9,
        atol=0,
        err_msg="lines",
    )


def test_empty_reference_ages_are_populated_below_universe_age(model_and_setup, node):
    _, setup, *_, ssp = model_and_setup
    ages_yr = 10.0 ** (np.asarray(ssp.ssp_lg_age_gyr) + 9.0)
    young = ages_yr < 1e9 * setup.t_univ_gyr
    assert np.all(node.qc[young] > 0)
    # Above the universe's age the CIC split of the youngest parcels leaves a share of
    # order 1e-27 of the peak in the bracketing node; it is the composite path's own tail.
    assert np.all(node.qc[~young] <= 1e-20 * node.qc.max())
    assert np.all(np.any(node.M[young] != 0, axis=1))


def test_table_records_bound_size_and_factor_shapes(model_and_setup):
    m, _, dust, eb_grids, _ = model_and_setup
    table = precompute_nebular_grid(
        m,
        _WL,
        n_grid=2,
        dust_component=dust,
        eb_tau_grids=eb_grids,
        n_subbands=_K,
        _per_age_build=True,
    )
    grid = tuple(len(a) for a in table.axes)
    n_age, n_line = table.per_age_log_line_per_qh.shape[-2:]
    assert table.per_age_log_line_per_qh.shape == (*grid, n_age, n_line)
    assert table.per_age_log_line_per_qh.dtype == np.float32
    assert table.per_age_u.shape == (*grid, n_age, PER_AGE_RANK)
    assert table.per_age_v.shape == (*grid, PER_AGE_RANK, table.per_age_v.shape[-1])
    assert table.per_age_bytes > 0
    assert table.per_age_bytes <= 0.9e9
    assert table.per_age_worst_error < PER_AGE_BOUND, table.per_age_worst_where
    assert table.per_age_worst_where
    names = [name for name, _, _ in table.per_age_columns]
    assert names[0] == "band_obs" and names[1] == "band_rest"
    assert table.per_age_columns[-1][2] == table.per_age_v.shape[-1]


def test_free_redshift_refuses_per_age(model_and_setup):
    *_, ssp = model_and_setup
    m = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        approx=WavePrecomp(n_subbands=_K),
        redshift=Uniform(0.05, 0.3),
        sfh={"type": "delayed_bq", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        dust_attenuation=_TWO,
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
        },
    )
    chain = m._build_component_chain()
    assert any(isinstance(c, NebularSEDComponent) for c in chain)
    with pytest.raises(PrecomputeRefusal, match="free redshift"):
        precompute_nebular_grid(
            m, _WL, n_grid=2, dust_component=None, n_subbands=None, _per_age_build=True
        )
