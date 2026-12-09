# SPDX-License-Identifier: BSD-3-Clause
"""Build-side per-age Cue nebular grid (#3573): each SSP age's per-photon channels.

The grid stores, at every node, the contribution of every SSP age per ionizing photon
of that age. A fit reads the sum over ages weighted by its own per-age Q_H, so the
per-photon values are what the table keeps. The per-age channels are compressed to rank
:data:`PER_AGE_RANK` by a Q_H-weighted SVD (:func:`compress_per_age`), and the build
checks the compression against the exact matrix at every node and against four
delayed-tau probe histories (:data:`PER_AGE_PROBES`).

This module is the build only. The read is a later change; the public
:func:`~tengri.components.nebular.nebular_grid_precompute.precompute_nebular_grid`
refuses per-age Cue until the read lands.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.nebular.cue import per_age_log_qion
from tengri.components.nebular.nebular_grid_precompute import (
    _DUST_TAU_NAMES,
    _log_nion_of_state,
    _nebular_component,
    _tabulated_sfh_twin,
    _twin_probe_params,
)
from tengri.config.exceptions import PrecomputeRefusal
from tengri.utils.scale import apply_log10_scale

#: Rank of the per-age factorization (the stored U and V have this many columns).
PER_AGE_RANK = 15
#: Largest tolerated relative departure of a factorized channel from the exact matrix.
PER_AGE_BOUND = 1e-3
#: Grid nodes evaluated per chunk. Measured: with the age axis kept, peak RSS is about
#: 1.26 GB plus 50 MB per node, so the per-age build uses 48 nodes where the composite
#: build uses :data:`~tengri.components.nebular.nebular_grid_precompute._BUILD_CHUNK_NODES`.
PER_AGE_CHUNK_NODES = 48
#: Stored-table size gate [bytes]; a build whose factors exceed it is refused before any node.
PER_AGE_MAX_BYTES = 0.9e9
#: Log10 Q_H below which an SSP age has no ionizing photon (Cue's ``-99`` sentinel).
_ZERO_LOG_QH = -99.0
#: Floor of the per-age ``-log10 Q_H`` offset, as the composite build clamps it.
_LOG_QH_CLAMP = -30.0
#: Delayed-bq probe histories, ``(tau_main_gyr, age_main_frac, age_bq_gyr, r_sfr)``. The
#: age of the main episode is ``age_main_frac`` of the universe's age at the build
#: redshift. These four are fixed share sets: the probes judge the factorization on them.
PER_AGE_PROBES: dict[str, tuple[float, float, float, float]] = {
    "constant": (10.0, 0.9, 0.1, 1.0),
    "burst3_on_old": (1.0, 0.9, 0.003, 10.0),
    "burst30_on_old": (1.0, 0.9, 0.03, 10.0),
    "quenched30": (3.0, 0.9, 0.03, 0.0),
}
_YR_PER_GYR = 1.0e9


def compress_per_age(matrix, qc, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank-``rank`` factors of a per-age matrix, weighted by a Q_H share vector.

    Parameters
    ----------
    matrix : array_like, shape (n_age, n_ch)
        Per-photon channel of every SSP age [per photon].
    qc : array_like, shape (n_age,)
        Ionizing-photon shares of the reference history (normalized here).
    rank : int
        Number of retained factors; columns beyond the matrix's rank are zero.

    Returns
    -------
    uf : ndarray, shape (n_age, rank), float32
        Per-age factors, singular values folded in.
    vf : ndarray, shape (rank, n_ch), float32
        Channel factors, the Q_H-mean scale folded in. ``(q @ uf) @ vf`` reconstructs
        ``q @ matrix`` for a history with per-age share vector ``q``.

    Notes
    -----
    **JIT-compatible**: no; build-time numpy precompute. The scale is the share-weighted
    mean of ``|matrix|`` per channel, so a channel's relative error is measured against its
    own magnitude; a zero column takes scale 1.
    """
    m = np.asarray(matrix, dtype=np.float64)
    q = np.asarray(qc, dtype=np.float64)
    q = q / np.sum(q)
    scale = q @ np.abs(m)
    scale = np.where(scale == 0, 1.0, scale)
    u, s, vt = np.linalg.svd(m / scale, full_matrices=False)
    r = min(rank, s.size)
    uf = np.zeros((m.shape[0], rank), dtype=np.float32)
    vf = np.zeros((rank, m.shape[1]), dtype=np.float32)
    uf[:, :r] = (u[:, :r] * s[:r]).astype(np.float32)
    vf[:r] = (vt[:r] * scale).astype(np.float32)
    return uf, vf


@dataclasses.dataclass(frozen=True)
class PerAgeSetup:
    """The build's per-age evaluator: a tabulated twin and its constant reference history.

    Attributes
    ----------
    model : SEDModel
        The caller's model; its composite nebular is never evaluated here.
    twin : SEDModel
        The model rebuilt with a tabulated SFH, its neb backend on ``keep_age_axis``. Every
        build-side per-age value is read from this twin.
    params : Mapping
        Reference parameters on the twin: the constant stand-in history, the dust optical
        depths zeroed (intrinsic continuum), ``neb_dig_frac`` and the reconstruction scales
        at their build values.
    axis_names : tuple of str
        Grid axes, in the order of the node rows.
    wavelengths : ndarray, shape (n_line,)
        Target line wavelengths [Angstrom, vacuum].
    log10_div : ndarray, shape (n_line,)
        ``log10(4 pi d_L^2)`` at the reference redshift, minus each line's IGM factor's log10:
        the same constant the composite build applies to line luminosities.
    probe_sfr : dict
        Probe name to its SFR on the twin's time axis [Msun/yr].
    probe_weights : dict
        Probe name to its per-age SSP weights (the shares' unnormalized basis).
    t_univ_gyr : float
        Age of the universe at the reference redshift [Gyr].
    ref_z : float
        Reference redshift.
    """

    model: Any
    twin: Any
    params: Mapping
    axis_names: tuple
    wavelengths: Any
    log10_div: float
    probe_sfr: dict
    probe_weights: dict
    t_univ_gyr: float
    ref_z: float


def _delayed_bq_probe_sfr(t_gyr: np.ndarray, t_univ_gyr: float, spec) -> np.ndarray:
    """The registry's ``delayed_bq`` SFR on the twin's cosmic-time axis [Msun/yr].

    The lookback time is measured from the universe's age, and the registry function
    integrates over an ascending lookback grid, so the array is evaluated reversed. The
    amplitude is set by its own normalization and divides out of every share.
    """
    from tengri.components.stellar.sfh.mean_sfh import delayed_bq

    tau_gyr, age_frac, age_bq_gyr, r_sfr = spec
    t_lb = (t_univ_gyr - np.asarray(t_gyr, dtype=np.float64)) * _YR_PER_GYR
    sfr = delayed_bq(
        jnp.asarray(t_lb[::-1]),
        0.0,
        tau_gyr * _YR_PER_GYR,
        age_frac * t_univ_gyr * _YR_PER_GYR,
        age_bq_gyr * _YR_PER_GYR,
        r_sfr,
    )
    return np.asarray(sfr)[::-1]


def _neb_backend(model):
    return _nebular_component(model).backend


def _summed_twin(model):
    """A fresh tabulated twin of ``model`` with the age-summed (composite-shaped) output."""
    twin = _tabulated_sfh_twin(model)
    from tengri import WavePrecomp

    band_configs = tuple(c for c in model.approx_configs if isinstance(c, WavePrecomp))
    if band_configs:
        twin = twin.with_approx(band_configs)
    twin._cached_component_chain = twin._build_component_chain()
    _neb_backend(twin).keep_age_axis = False
    return twin


def make_per_age_setup(
    model,
    *,
    ref_params: Mapping,
    ref_z: float,
    wavelengths,
    dust_component,
    eb_tau_grids,
    n_subbands,
    axis_names: tuple,
) -> PerAgeSetup:
    """Build the twin, its reference parameters and the probe shares' weights.

    Parameters
    ----------
    model : SEDModel
        The caller's model (its SSP, nebular, dust and observation are copied to the twin).
    ref_params : Mapping
        The resolved reference parameters of the build (overrides applied).
    ref_z : float
        Reference redshift.
    wavelengths : array_like, shape (n_line,)
        Target line wavelengths [Angstrom, vacuum].
    dust_component, eb_tau_grids, n_subbands
        As in :func:`~tengri.components.nebular.nebular_grid_precompute.precompute_nebular_grid`.
    axis_names : tuple of str
        Grid axes.

    Returns
    -------
    PerAgeSetup

    Raises
    ------
    PrecomputeRefusal
        When the tabulated twin cannot be built.

    Notes
    -----
    **JIT-compatible**: no; build-time precompute. The twin always comes from a fresh build,
    so the caller's model keeps its composite outputs.
    """
    del dust_component, eb_tau_grids, n_subbands  # consumed by the table builder
    try:
        twin = _tabulated_sfh_twin(model)
    except Exception as exc:
        raise PrecomputeRefusal(
            f"per-age grid: the tabulated twin of the model cannot be built ({exc})."
        ) from exc
    # The twin carries the model's band LUT (the band channels are read from its state).
    # Only WavePrecomp: a FeaturePrecomp attached here would serve the twin from a grid
    # that is being built.
    from tengri import WavePrecomp

    band_configs = tuple(c for c in model.approx_configs if isinstance(c, WavePrecomp))
    if band_configs:
        twin = twin.with_approx(band_configs)
    chain = twin._build_component_chain()
    twin._cached_component_chain = chain
    _neb_backend(twin).keep_age_axis = True

    base = _twin_probe_params(twin, ref_params)
    for name in _DUST_TAU_NAMES:
        if name in base:
            base[name] = jnp.zeros(())
    t_gyr = np.asarray(base["sfh_t_gyr"], dtype=np.float64)
    t_univ = float(np.max(t_gyr))
    probe_sfr, probe_weights = {}, {}
    for name, spec in PER_AGE_PROBES.items():
        probe_sfr[name] = _delayed_bq_probe_sfr(t_gyr, t_univ, spec)
        state = twin.predict_state(
            {**base, "sfh_sfr": jnp.asarray(probe_sfr[name])}, fixed_values={}
        )
        probe_weights[name] = np.asarray(state.derived["age_weights"], dtype=np.float64)
    from tengri.components.nebular.line_precompute import _log10_four_pi_dl2

    igm_t_ref = model._line_igm_transmission(ref_params, jnp.asarray(wavelengths), ref_z)
    log10_div = _log10_four_pi_dl2(ref_z) - jnp.log10(igm_t_ref)
    return PerAgeSetup(
        model=model,
        twin=twin,
        params=base,
        axis_names=tuple(axis_names),
        wavelengths=jnp.asarray(wavelengths),
        log10_div=log10_div,
        probe_sfr=probe_sfr,
        probe_weights=probe_weights,
        t_univ_gyr=t_univ,
        ref_z=float(ref_z),
    )


def _core_row(setup: PerAgeSetup, row) -> dict:
    """Per-photon per-age channels and shares at one node (traceable).

    Every luminosity is scaled to per-photon in log space before it leaves this function,
    so no ~1e53 linear value is formed.
    """
    p = dict(setup.params)
    for i, name in enumerate(setup.axis_names):
        p[name] = row[i]
    twin = setup.twin
    state = twin.predict_state(p, fixed_values={})
    flux = twin.predict_line_fluxes(
        p,
        target_wavelengths=setup.wavelengths,
        redden=False,
        state=state,
        params_are_resolved=True,
    )
    cube = jnp.asarray(state.derived["lnu_age_ion"])
    weights = jnp.asarray(state.derived["age_weights"])
    log_nion = _log_nion_of_state(state)
    wave_ion = jnp.asarray(_neb_backend(twin)._ssp_wave_host[: cube.shape[1]])
    logq = per_age_log_qion(cube, wave_ion, 0.0)
    live_w = jnp.where(weights > 0, weights, 1.0)
    unit = jnp.where(weights[:, None] > 0, cube / live_w[:, None], 0.0)
    probes = {
        name: per_age_log_qion(
            jnp.asarray(setup.probe_weights[name])[:, None] * unit, wave_ion, 0.0
        )
        for name in PER_AGE_PROBES
    }
    valid = logq > _ZERO_LOG_QH
    neg = jnp.where(valid, -jnp.maximum(log_nion + logq, _LOG_QH_CLAMP), 0.0)
    lines = jnp.where(valid[:, None], apply_log10_scale(flux, setup.log10_div + neg[:, None]), 0.0)
    phot = state.derived["nebular_phot_lnu_precomp"]
    rest = state.derived["nebular_restband_lnu_precomp"]
    return {
        "lines_pp": lines,
        "phot_pp": jnp.where(valid[:, None], apply_log10_scale(phot, neg[:, None]), 0.0),
        "rest_pp": jnp.where(valid[:, None], apply_log10_scale(rest, neg[:, None]), 0.0),
        "share": jnp.where(valid, jnp.power(10.0, logq), 0.0),
        "share_probes": {
            name: jnp.where(lq > _ZERO_LOG_QH, jnp.power(10.0, lq), 0.0)
            for name, lq in probes.items()
        },
    }


@dataclasses.dataclass(frozen=True)
class PerAgeNode:
    """One node's exact per-age matrices and the shares they are read with.

    Attributes
    ----------
    M : ndarray, shape (n_age, n_ch)
        Per-photon channels, columns in ``columns`` order.
    lines_pp : ndarray, shape (n_age, n_line)
        Per-photon line luminosities [erg/s per (photon/s)].
    qc : ndarray, shape (n_age,)
        Build history's ionizing-photon shares (sum 1).
    probes : dict
        Probe name to its shares (sum 1).
    band_cols, rest_cols : slice
        Columns of the observed-frame and rest-frame band channels.
    """

    M: np.ndarray
    lines_pp: np.ndarray
    qc: np.ndarray
    probes: dict
    band_cols: slice
    rest_cols: slice


def _node_result(setup: PerAgeSetup, out: dict) -> PerAgeNode:
    """Assemble one node's exact matrices from the core output (numpy, float64)."""
    phot = np.asarray(out["phot_pp"], dtype=np.float64)
    rest = np.asarray(out["rest_pp"], dtype=np.float64)
    matrix = np.concatenate([phot, rest], axis=1)
    n_band = phot.shape[1]
    band_cols, rest_cols = slice(0, n_band), slice(n_band, 2 * n_band)
    return PerAgeNode(
        M=matrix,
        lines_pp=np.asarray(out["lines_pp"], dtype=np.float64),
        qc=np.asarray(out["share"], dtype=np.float64),
        probes={k: np.asarray(v, dtype=np.float64) for k, v in out["share_probes"].items()},
        band_cols=band_cols,
        rest_cols=rest_cols,
    )


def per_age_exact_node(
    setup: PerAgeSetup, point: Mapping, *, history: str = "build", keep_age_axis: bool = True
) -> PerAgeNode | dict:
    """The exact per-age node at ``point`` (test and build oracle).

    With ``keep_age_axis=False`` the age-summed model is evaluated on a fresh twin, and the
    summed band, line and log Q_H of ``history`` are returned instead, so a test can check the
    per-age channels against the composite-style sums without sharing a jitted state.
    """
    if keep_age_axis:
        row = jnp.asarray([float(point[n]) for n in setup.axis_names])
        out = _core_row(setup, row)
        return _node_result(setup, out)
    twin = _summed_twin(setup.model)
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
        "lines": np.asarray(flux, dtype=np.float64) * 10.0**setup.log10_div,
        "log_nion": float(_log_nion_of_state(state)),
    }


def _chunk_factors(setup: PerAgeSetup, out: dict) -> tuple:
    """Per-node factors of one chunk: (log lines, U, V, line totals), stacked over nodes."""
    lg, us, vs, qls = [], [], [], []
    for i in range(out["share"].shape[0]):
        node = _node_result(setup, {k: _take(v, i) for k, v in out.items()})
        with np.errstate(divide="ignore"):
            lg.append(np.where(node.lines_pp > 0, np.log10(node.lines_pp), -np.inf))
        uf, vf = compress_per_age(node.M, node.qc, PER_AGE_RANK)
        us.append(uf)
        vs.append(vf)
        qls.append(node.qc @ node.lines_pp)
    return (
        np.stack(lg).astype(np.float32),
        np.stack(us),
        np.stack(vs),
        np.stack(qls),
    )


def _take(value, i):
    if isinstance(value, dict):
        return {k: v[i] for k, v in value.items()}
    return value[i]


def build_per_age_table(
    model,
    *,
    ref_params: Mapping,
    ref_z: float,
    axes: tuple,
    axis_names: tuple,
    axis_kinds: tuple,
    pts,
    wavelengths,
    dust_component,
    eb_tau_grids,
    n_subbands,
    chunk_runner,
):
    """The per-age :class:`NebularGridTable` over every grid node (see the module docstring).

    ``chunk_runner(fn, pts, n_out, chunk)`` evaluates ``fn`` over the node rows in chunks of
    ``chunk`` nodes and concatenates the outputs; ``fn`` returns factors only, so no
    per-age continuum survives its chunk.
    """
    from tengri.components.nebular.nebular_grid_precompute import NebularGridTable

    setup = make_per_age_setup(
        model,
        ref_params=ref_params,
        ref_z=ref_z,
        wavelengths=wavelengths,
        dust_component=dust_component,
        eb_tau_grids=eb_tau_grids,
        n_subbands=n_subbands,
        axis_names=axis_names,
    )
    grid = tuple(len(a) for a in axes)
    core = jax.jit(jax.vmap(lambda row: _core_row(setup, row)))

    def chunk_fn(rows):
        return tuple(jnp.asarray(x) for x in _chunk_factors(setup, core(rows)))

    lg, us, vs, qls = chunk_runner(chunk_fn, pts, 4, PER_AGE_CHUNK_NODES)
    n_age, n_line = lg.shape[1], lg.shape[2]
    n_ch = vs.shape[2]
    columns = (("band_obs", 0, n_ch // 2), ("band_rest", n_ch // 2, n_ch))
    return NebularGridTable(
        axis_names=axis_names,
        axes=axes,
        log_line_per_qh=jnp.log10(jnp.maximum(qls, 1e-300)).reshape(*grid, n_line),
        wavelengths=jnp.asarray(wavelengths),
        axis_kinds=axis_kinds,
        reference_redshift=float(ref_z),
        cue_clamped_qh_share=None,
        per_age_log_line_per_qh=lg.reshape(*grid, n_age, n_line),
        per_age_u=us.reshape(*grid, n_age, PER_AGE_RANK),
        per_age_v=vs.reshape(*grid, PER_AGE_RANK, n_ch),
        per_age_columns=columns,
        per_age_bytes=int(
            np.prod(grid)
            * (n_age * n_line * 4 + n_age * PER_AGE_RANK * 4 + PER_AGE_RANK * n_ch * 4)
        ),
    )
