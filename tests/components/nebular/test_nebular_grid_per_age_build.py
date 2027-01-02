# SPDX-License-Identifier: BSD-3-Clause
"""Per-age Cue grid build at fixed redshift (#3573): rank-20 factors, bound, size gate.

The build stores, per grid node, every SSP age's contribution per ionizing photon of that
age, compressed to rank 20. The oracles pin: the factorization against the exact per-age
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
    _band_twin,
    _core_row,
    _group_error,
    _log_nion_of_state,
    compress_per_age,
    make_per_age_setup,
    per_age_exact_node,
)
from tengri.components.nebular.nebular_grid_per_age_read import _composite_fields, per_age_window
from tengri.components.nebular.nebular_grid_precompute import (
    _kinds,
    build_reference_params,
    precompute_nebular_grid,
    reconstruct_nebular_line_log_lums,
)
from tengri.config.exceptions import PrecomputeRefusal
from tengri.utils.grid_interp import interp_nd_pchip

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
        met={"type": "delta", "logzsol": Uniform(-1.0, 0.2)},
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


def _summed_oracle(setup, point, history: str = "build") -> dict:
    """The age-summed model at ``point`` on a fresh twin, the oracle of the per-age channels.

    Returns the summed band, rest band, line and log Q_H of ``history``. Its lines carry the
    luminosity distance factor, so they compare with ``q @ lines_pp`` after the
    ``10**(-log_nion)`` of the history.
    """
    twin = _band_twin(setup.model, keep_age_axis=False)
    p = {**setup.params, **{n: jnp.asarray(float(point[n])) for n in setup.axis_names}}
    if history != "build":
        p["sfh_sfr"] = jnp.asarray(setup.probe_sfr[history])
    state = twin.predict_state(p, fixed_values={})
    flux = twin.predict_line_fluxes(
        p,
        target_wavelengths=setup.wavelengths,
        redden=False,
        state=state,
        params_are_resolved=True,
    )
    return {
        "phot": np.asarray(state.derived["nebular_phot_lnu_precomp"], dtype=np.float64),
        "rest": np.asarray(state.derived["nebular_restband_lnu_precomp"], dtype=np.float64),
        "lines": np.asarray(flux, dtype=np.float64) * 10.0 ** np.asarray(setup.log10_div),
        "log_nion": float(_log_nion_of_state(state)),
    }


@pytest.fixture(scope="module")
def node(model_and_setup):
    _, setup, *_ = model_and_setup
    return per_age_exact_node(setup, _CENTER)


def test_public_build_serves_per_age_cue(read_table):
    """The public build of a per-age Cue model is the per-age table (no private flag)."""
    assert read_table.per_age_u is not None
    assert read_table.serves_bands and read_table.serves_dust


def test_young_old_cue_is_refused_with_a_reason(model_and_setup):
    _, _, dust, eb_grids, ssp = model_and_setup
    m = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        approx=WavePrecomp(n_subbands=_K),
        redshift=Fixed(0.15),
        sfh={"type": "delayed_bq", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        dust_attenuation=_TWO,
        neb={
            "type": "cue",
            "ionizing_combine": "young_old",
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
        },
    )
    with pytest.raises(PrecomputeRefusal, match="young_old"):
        precompute_nebular_grid(
            m, _WL, n_grid=2, dust_component=dust, eb_tau_grids=eb_grids, n_subbands=_K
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
    summed = _summed_oracle(setup, _CENTER, history)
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
    )
    grid = tuple(len(a) for a in table.axes)
    n_age, n_line = table.per_age_log_line_per_qh.shape[-2:]
    assert table.per_age_log_line_per_qh.shape == (*grid, n_age, n_line)
    assert table.per_age_log_line_per_qh.dtype == np.float32
    rank = table.per_age_rank
    assert PER_AGE_RANK <= rank <= table.per_age_rank_cap
    assert table.per_age_u.shape == (*grid, n_age, rank)
    assert table.per_age_v.shape == (*grid, rank, table.per_age_v.shape[-1])
    # The chosen rank enters the compile signature explicitly, not only through the shapes.
    import copy
    import dataclasses

    sigs = []
    for r in (rank, rank + 1):
        twin = copy.copy(m)
        twin._nebular_grid_table = dataclasses.replace(table, per_age_rank=r)
        twin._invalidate_signature()
        sigs.append(twin.compile_signature())
    assert sigs[0] != sigs[1]
    assert table.per_age_bytes > 0
    assert table.per_age_bytes <= 0.9e9
    assert table.per_age_worst_error < PER_AGE_BOUND, table.per_age_worst_where
    assert table.per_age_worst_where
    names = [name for name, _, _ in table.per_age_columns]
    assert names[0] == "band_obs" and names[1] == "band_rest"
    assert table.per_age_columns[-1][2] == table.per_age_v.shape[-1]


def test_build_uses_one_program_and_does_not_depend_on_the_chunk(model_and_setup, monkeypatch):
    """The default chunk builds the grid with one program, and the table does not depend on it.

    A chunk size that does not divide the number of nodes leaves a short last chunk, which is
    traced (and compiled) a second time; the trace count shows it. The reference builds two
    nodes at a time: every node at once needs about 40 GB.
    """
    from tengri.components.nebular import nebular_grid_per_age as per_age

    m, _, dust, eb_grids, _ = model_and_setup
    traces = []

    def counted(setup, row):
        traces.append(row)
        return _core_row(setup, row)

    monkeypatch.setattr(per_age, "_core_row", counted)

    def build():
        traces.clear()
        table = precompute_nebular_grid(
            m, _WL, n_grid=2, dust_component=dust, eb_tau_grids=eb_grids, n_subbands=_K
        )
        return table, len(traces)

    chunked, n_chunked = build()
    n_nodes = int(np.prod([len(axis) for axis in chunked.axes]))
    assert n_nodes % 2 == 0
    assert per_age.PER_AGE_CHUNK_NODES != 2
    monkeypatch.setattr(per_age, "PER_AGE_CHUNK_NODES", 2)
    pairs, n_pairs = build()
    assert n_chunked == n_pairs
    assert chunked.per_age_rank == pairs.per_age_rank
    lines, ref_lines = (np.asarray(t.per_age_log_line_per_qh) for t in (chunked, pairs))
    np.testing.assert_allclose(lines, ref_lines, rtol=1e-6)
    # U and V are fixed only up to the sign of each component; their product is the table.
    product, ref = (np.asarray(t.per_age_u) @ np.asarray(t.per_age_v) for t in (chunked, pairs))
    scale = np.max(np.abs(ref), axis=-2, keepdims=True)
    scale = np.where(scale > 0, scale, 1.0)
    np.testing.assert_allclose(product / scale, ref / scale, atol=2e-6)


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
        precompute_nebular_grid(m, _WL, n_grid=2, dust_component=None, n_subbands=None)


_READ_NODES = 3


@pytest.fixture(scope="module")
def read_table(model_and_setup):
    m, _, dust, eb_grids, _ = model_and_setup
    return precompute_nebular_grid(
        m,
        _WL,
        n_grid=_READ_NODES,
        dust_component=dust,
        eb_tau_grids=eb_grids,
        n_subbands=_K,
    )


def _point(table, frac: float) -> dict:
    """Query point at fractional node coordinate ``frac`` along every axis."""
    return {
        name: float(np.interp(frac, np.arange(len(ax)), np.asarray(ax, dtype=np.float64)))
        for name, ax in zip(table.axis_names, table.axes, strict=True)
    }


def _log_shares(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.where(q > 0, np.log10(np.maximum(q, 1e-300)), -99.0)


def _read(table, name, point) -> np.ndarray:
    """Composite field ``name`` interpolated at ``point``, as the composite readers do."""
    coords = tuple(jnp.asarray(point[n]) for n in table.axis_names)
    return np.asarray(interp_nd_pchip(getattr(table, name), table.axes, coords, _kinds(table)))


_COMPOSITE_FIELDS = (
    "log_line_per_qh",
    "log_phot_per_qh",
    "log_restband_per_qh",
    "log_phot_subband_per_qh",
    "phot_subband_waves_rest",
    "log_restband_subband_per_qh",
    "restband_subband_waves_rest",
    "eb_absorbed_per_qh",
)


def test_window_reads_the_same_as_the_materialized_full_table(model_and_setup, read_table):
    """Reading the window equals reading the history-weighted full table (exact stencil)."""
    _, setup, *_ = model_and_setup
    point = _point(read_table, 0.5)
    shares = _log_shares(per_age_exact_node(setup, point).probes["quenched30"])
    full = _composite_fields(
        read_table,
        read_table.per_age_u,
        read_table.per_age_v,
        read_table.per_age_log_line_per_qh,
        jnp.asarray(shares),
    )
    win = per_age_window(read_table, point, shares)
    assert set(full) <= set(_COMPOSITE_FIELDS)
    coords = tuple(jnp.asarray(point[n]) for n in read_table.axis_names)
    for name, arr in full.items():
        ref = interp_nd_pchip(arr, read_table.axes, coords, _kinds(read_table))
        got = interp_nd_pchip(getattr(win, name), win.axes, coords, _kinds(win))
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0, err_msg=name)
    assert win.per_age_u is None and win.cue_clamped_qh_share is None


@pytest.mark.parametrize("history", ["build", "quenched30"])
def test_window_at_a_node_matches_the_exact_per_age_history(model_and_setup, read_table, history):
    """At a grid node the window's bands and lines are the exact per-age history sums."""
    _, setup, *_ = model_and_setup
    point = _point(read_table, 1.0)
    node = per_age_exact_node(setup, point)
    summed = _summed_oracle(setup, point, history)
    q = node.qc if history == "build" else node.probes[history]
    win = per_age_window(read_table, point, _log_shares(q))
    scale = 10.0 ** (-summed["log_nion"])
    for name, key in (("log_phot_per_qh", "phot"), ("log_restband_per_qh", "rest")):
        got = 10.0 ** _read(win, name, point)
        np.testing.assert_allclose(got, summed[key] * scale, rtol=1e-3, atol=0, err_msg=name)
    lines = summed["lines"] * scale
    judged = lines > 0.03 * np.max(lines)
    got = 10.0 ** _read(win, "log_line_per_qh", point)
    np.testing.assert_allclose(got[judged], lines[judged], rtol=1e-3, atol=0, err_msg="lines")


def test_window_subband_integrals_sum_to_the_band_at_a_node(model_and_setup, read_table):
    """The chunks sum to the band at every node (the identity is not kept between nodes)."""
    _, setup, *_ = model_and_setup
    point = _point(read_table, 1.0)
    shares = _log_shares(per_age_exact_node(setup, point).qc)
    win = per_age_window(read_table, point, shares)
    sub = 10.0 ** _read(win, "log_phot_subband_per_qh", point)
    band = 10.0 ** _read(win, "log_phot_per_qh", point)
    # Bands and chunks are reconstructed from the same float32 rank-20 factors, so the identity
    # holds to their storage precision (about 5e-8 measured), not to round-off.
    np.testing.assert_allclose(sub.sum(axis=-1), band, rtol=1e-6, atol=0)


def test_per_age_table_carries_no_build_history_lines(read_table):
    """No composite reader can reach the build history's lines from a per-age table."""
    assert read_table.log_line_per_qh.shape[-1] == 0
    assert read_table.per_age_log_line_per_qh is not None
    assert read_table.cue_clamped_qh_share is None
    assert read_table.eb_tau_a_grid is not None and read_table.eb_tau_b_grid is not None
    assert isinstance(read_table.lyc_in_energy_balance, bool)
    # A raw (composite) read of a per-age table is refused by name, rather than returning
    # an empty line array a caller could index silently (#4037).
    with pytest.raises(ValueError, match="grid_reader"):
        reconstruct_nebular_line_log_lums(0.0, _point(read_table, 1.0), read_table)


def test_bound_judges_a_tiny_column_against_its_group_scale():
    """A column far below its group's largest value is judged at the group floor.

    The composite read stores log10 with a 1e-300 floor, so a column 1e-6 below its group
    contributes nothing measurable. Judged against its own value it reads as a relative
    error of 100 here, and the table is refused for it (#3573).
    """
    cols = np.array([0, 1])
    exact = np.array([1.0, 1e-12])
    approx = np.array([1.0, 1e-12 + 1e-10])
    assert _group_error("bands", exact, approx, cols) < PER_AGE_BOUND
    # A column at the group scale keeps its own relative error.
    assert _group_error("bands", np.array([1.0, 1.0]), np.array([1.0, 1.01]), cols) == (
        pytest.approx(0.01)
    )


def test_row_bound_refusal_names_node_group_and_column(model_and_setup, monkeypatch):
    """A row residual above the bound refuses the table, naming the node, group and column.

    The bound is forced: the bands row residual of every node is set above
    :data:`PER_AGE_BOUND`, so the refusal is the build's own, not a property of the factors.
    """
    from tengri.components.nebular import nebular_grid_per_age as per_age

    m, _, dust, eb_grids, _ = model_and_setup
    real = per_age._node_bound
    bands_row = len(per_age.bound_labels()) - len(per_age._BOUND_GROUPS[:3])

    def forced(setup, node, uf, vf, lines_lg, col=None):
        errs = np.asarray(real(setup, node, uf, vf, lines_lg, col)).copy()
        errs[bands_row] = 1.0  # the bands row residual, at every candidate rank
        return errs

    monkeypatch.setattr(per_age, "_node_bound", forced)
    with pytest.raises(
        PrecomputeRefusal,
        match=r"node \{'met_logzsol'.*bands / row, column band_(obs|rest) \(index \d+\)",
    ):
        precompute_nebular_grid(
            m, _WL, n_grid=2, dust_component=dust, eb_tau_grids=eb_grids, n_subbands=_K
        )


def test_bound_failure_refuses_even_without_channels(model_and_setup, monkeypatch):
    """A bound failure refuses the table at every rank, including a lines-only one (no channels).

    The bound is forced above :data:`PER_AGE_BOUND` on every entry (lines included), so the
    refusal does not depend on which channels the table carries.
    """
    from tengri.components.nebular import nebular_grid_per_age as per_age

    m, _, dust, eb_grids, _ = model_and_setup
    real = per_age._node_bound

    def forced(setup, node, uf, vf, lines_lg, col=None):
        return np.full_like(np.asarray(real(setup, node, uf, vf, lines_lg, col)), 1.0)

    monkeypatch.setattr(per_age, "_node_bound", forced)
    with pytest.raises(PrecomputeRefusal, match=r"no rank up to the budget's cap"):
        precompute_nebular_grid(
            m, _WL, n_grid=2, dust_component=dust, eb_tau_grids=eb_grids, n_subbands=_K
        )


def test_smallest_passing_rank_is_taken_above_the_floor():
    """A model whose rank-20 row residual exceeds the bound takes the smallest passing rank."""
    from tengri.components.nebular.nebular_grid_per_age import (
        PER_AGE_BOUND,
        PER_AGE_RANK,
        _smallest_passing_index,
    )

    worst_by_rank = np.array([0.5, 0.2, 0.0009, 0.0002])  # ranks 20, 21, 22, 23
    idx = _smallest_passing_index(worst_by_rank, PER_AGE_BOUND)
    assert idx == 2
    assert PER_AGE_RANK + idx == 22


def test_no_rank_within_the_cap_passes_the_bound():
    from tengri.components.nebular.nebular_grid_per_age import (
        PER_AGE_BOUND,
        _smallest_passing_index,
    )

    assert _smallest_passing_index(np.array([0.5, 0.2]), PER_AGE_BOUND) is None


def test_rank_cap_is_the_largest_rank_inside_the_byte_budget():
    from tengri.components.nebular.nebular_grid_per_age import PER_AGE_MAX_BYTES, _rank_cap

    n_nodes, n_age, n_ch = 5632, 93, 266
    per_rank = n_nodes * (n_age + n_ch) * 4
    cap = _rank_cap(n_nodes, n_age, 0, n_ch)
    assert cap * per_rank <= PER_AGE_MAX_BYTES < (cap + 1) * per_rank
