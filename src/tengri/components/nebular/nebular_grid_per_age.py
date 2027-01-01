# SPDX-License-Identifier: BSD-3-Clause
"""Build-side per-age Cue nebular grid (#3573): each SSP age's per-photon channels.

The grid stores, at every node, the contribution of every SSP age per ionizing photon
of that age. A fit reads the sum over ages weighted by its own per-age Q_H, so the
per-photon values are what the table keeps. The channels of every age are compressed to
rank r (from :data:`PER_AGE_RANK` up, within the byte budget) by a Q_H-weighted SVD
(:func:`compress_per_age`). The build takes the smallest r at which the compression passes
:data:`PER_AGE_BOUND` at every node, and refuses if none does. The row residual holds for
every history: a share vector ``q`` on the simplex gives
``|q·(M - UV)| <= max_a |M_a - (UV)_a|``, normalized per column by its peak over ages. The
build history and the four delayed-tau probe histories (:data:`PER_AGE_PROBES`) are checked
as well.

The read is :mod:`~tengri.components.nebular.nebular_grid_per_age_read`: a fit reads the
history-weighted window of its own query point, so the build history's lines are not kept.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.nebular.cue import per_age_log_qion
from tengri.components.nebular.nebular_grid_dust_build import (
    _eb_screen_stacks,
    _lyc_cutoff_for,
    _nebular_filters,
    _nebular_subband_channels,
)
from tengri.components.nebular.nebular_grid_per_age_cache import (
    PerAgeFactors,
    announce_build,
    factors_key,
    load_factors,
    store_factors,
)
from tengri.components.nebular.nebular_grid_per_age_read import _LOG_ZERO
from tengri.components.nebular.nebular_grid_precompute import (
    _DUST_TAU_NAMES,
    _log10_four_pi_dl2,
    _log_nion_of_state,
    _nebular_component,
    _tabulated_sfh_twin,
    _twin_probe_params,
)
from tengri.config.exceptions import PrecomputeRefusal, TengriError
from tengri.forward.energy_balance import bolometric_absorbed
from tengri.observation.line_projection import grid_share
from tengri.utils.blas_threads import single_thread_blas
from tengri.utils.physics_constants import C_AA
from tengri.utils.scale import apply_log10_scale, pow10

#: Floor of the per-age factorization rank. The build takes the smallest rank from here that
#: passes the row bound, up to the byte budget (``_rank_cap``); the stored U and V carry it.
PER_AGE_RANK = 20
#: Largest tolerated relative departure of a factorized channel from the exact matrix.
PER_AGE_BOUND = 1e-3
#: Grid nodes evaluated per chunk. One node already holds every SSP age on the full wavelength
#: grid, so a batch of nodes multiplies the peak memory: a whole MAP fit peaks about 1.5 GB lower
#: with 1 node per chunk than with 8. The price is about 9 % more CPU time per node (0.56 s
#: against 0.51 s), paid only when the table is first built, not when it is read from disk. One
#: node per chunk also gives every chunk the same shape, so one compiled program serves the whole
#: grid. The composite build uses ``_BUILD_CHUNK_NODES`` in ``nebular_grid_precompute``.
PER_AGE_CHUNK_NODES = 1
#: Stored-table size gate [bytes]; a build whose factors exceed it is refused before any node.
PER_AGE_MAX_BYTES = 0.9e9
#: Log10 Q_H below which an SSP age has no ionizing photon (Cue's ``-99`` sentinel).
_ZERO_LOG_QH = -99.0
#: Floor of the per-age ``-log10 Q_H`` offset, as the composite build clamps it.
_LOG_QH_CLAMP = -30.0
#: Delayed-bq probe histories, ``(tau_main_gyr, age_main_frac, age_bq_gyr, r_sfr)``. The
#: main episode starts at ``age_main_frac`` of the universe's age at the build redshift.
#: Fixed share sets checked alongside the row bound. They are not a bound for every history.
PER_AGE_PROBES: dict[str, tuple[float, float, float, float]] = {
    "constant": (10.0, 0.9, 0.1, 1.0),
    "burst3_on_old": (1.0, 0.9, 0.003, 10.0),
    "burst30_on_old": (1.0, 0.9, 0.03, 10.0),
    "quenched30": (3.0, 0.9, 0.03, 0.0),
}
#: Bound groups, in the order the check reports them.
_BOUND_GROUPS = ("bands", "sub-bands", "EB", "lines")
#: Line whose per-photon luminosity sets the floor the line bound is judged above.
_REF_LINE_AA = 4862.68
_REF_LINE_TOL_AA = 1.0
#: Lines weaker than this fraction of the reference line are not judged by the line bound.
_LINE_JUDGE_FLOOR = 0.03
_YR_PER_GYR = 1.0e9
#: Power of two moved from the age factor to the channel factor in storage, ``2**32``. A
#: channel is scaled by its share-weighted mean, which can lie 1e8 below its peak over ages,
#: so without this the age factor reaches about 1e9. An entry of the channel factor below the
#: smallest normal float32 (1.2e-38) is rounded to a multiple of 1.4e-45, and the age factor
#: multiplies that error: for a line in the far tail of a band, with a peak near 1e-38, the
#: error was as large as the line. With the age factor at order one the error stays below
#: 1e-5 of the smallest channel stored. A power of two leaves the product unchanged.
_FACTOR_BALANCE = 2.0**32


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
        Per-age factors, singular values folded in, divided by :data:`_FACTOR_BALANCE`.
    vf : ndarray, shape (rank, n_ch), float32
        Channel factors, the Q_H-mean scale and :data:`_FACTOR_BALANCE` folded in.
        ``(q @ uf) @ vf`` reconstructs ``q @ matrix`` for a history with per-age share
        vector ``q``.

    Notes
    -----
    **JIT-compatible**: no; build-time numpy precompute. The scale is the share-weighted
    mean of ``|matrix|`` per channel, so a channel's error is measured against its own
    magnitude; a channel the shares do not reach takes its peak over ages, and an all-zero
    channel takes scale 0, so it is stored as exact zero, not as SVD round-off.
    :data:`_FACTOR_BALANCE` is moved from ``uf`` to ``vf``; their product is unchanged.
    """
    m = np.asarray(matrix, dtype=np.float64)
    q = np.asarray(qc, dtype=np.float64)
    q = q / np.sum(q)
    scale = q @ np.abs(m)
    scale = np.where(scale == 0, np.max(np.abs(m), axis=0), scale)
    u, s, vt = np.linalg.svd(m / np.where(scale == 0, 1.0, scale), full_matrices=False)
    r = min(rank, s.size)
    uf = np.zeros((m.shape[0], rank), dtype=np.float32)
    vf = np.zeros((rank, m.shape[1]), dtype=np.float32)
    uf[:, :r] = (u[:, :r] * s[:r] / _FACTOR_BALANCE).astype(np.float32)
    vf[:r] = (vt[:r] * scale * _FACTOR_BALANCE).astype(np.float32)
    return uf, vf


def _delayed_bq_probe_sfr(t_gyr: np.ndarray, t_univ_gyr: float, spec) -> np.ndarray:
    """The registry's ``delayed_bq`` SFR on the twin's cosmic-time axis [Msun/yr].

    The registry function integrates over an ascending lookback grid, so the array is
    evaluated reversed. Its amplitude is set by its own normalization and divides out of
    every share.
    """
    from tengri.components.stellar.sfh.mean_sfh import delayed_bq

    tau_gyr, age_frac, age_bq_gyr, r_sfr = spec
    t_lb = (t_univ_gyr - np.asarray(t_gyr, dtype=np.float64)) * _YR_PER_GYR
    sfr = jax.jit(delayed_bq)(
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


def _band_twin(model, *, keep_age_axis: bool):
    """A fresh tabulated twin of ``model`` carrying its band LUT and the age-axis switch.

    The twin always comes from a fresh build, so the caller's model keeps its composite
    outputs. Only ``WavePrecomp`` is carried over: a ``FeaturePrecomp`` attached here
    would serve the twin from a grid that is being built.
    """
    from tengri import WavePrecomp
    from tengri.forward.sed_model import agn_lbol_probe_suspended

    twin = _tabulated_sfh_twin(model)
    band_configs = tuple(c for c in model.approx_configs if isinstance(c, WavePrecomp))
    if band_configs:
        with agn_lbol_probe_suspended():  # the table SFH has no runtime arrays yet
            twin = twin.with_approx(band_configs)
    twin._cached_component_chain = twin._build_component_chain()
    _neb_backend(twin).keep_age_axis = keep_age_axis
    return twin


def _eb_width(dust_component, eb_tau_grids) -> int:
    """Columns of the energy-balance channel per node: ``K * n_tau_a * n_tau_b``, or 0."""
    if dust_component is None or eb_tau_grids is None:
        return 0
    channels = getattr(dust_component, "nebular_weight_channels", None) or (None,)
    return len(channels) * len(eb_tau_grids[0]) * len(eb_tau_grids[1])


@dataclasses.dataclass(frozen=True)
class PerAgeSetup:
    """The build's per-age evaluator: a tabulated twin and its constant reference history.

    Attributes
    ----------
    model : SEDModel
        The caller's model; its composite nebular is never evaluated here.
    twin : SEDModel
        A fresh tabulated-SFH build of the model, its band LUT attached and its neb backend
        on ``keep_age_axis``. Every build-side per-age value is read from this twin.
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
        Probe name to its per-age SSP weights.
    t_univ_gyr : float
        Age of the universe at the reference redshift [Gyr].
    ref_z : float
        Reference redshift.
    wave_rest : ndarray, shape (n_wave,)
        Rest-frame wavelength grid of the nebular SED [Angstrom].
    filters : tuple or None
        Observed-frame ``(wave, trans)`` tables of the band channels, or None.
    convention : FilterConvention or None
        Bandpass weight of the band channels.
    dust_component : SEDModelComponent or None
        The chain's dust attenuator, for the energy-balance channel.
    eb_tau_grids : tuple or None
        ``(tau_a_grid, tau_b_grid)`` of the stellar energy-balance LUT.
    n_subbands : int or None
        Sub-band count K; None for no sub-band channels.
    eb_weights : ndarray, shape (n_wave, n_eb) or None
        Linear map from a per-photon age SED to its energy-balance columns, built once per
        build by :func:`_eb_weights`; None when there is no energy-balance channel.
    line_weights : dict
        Line sub-band weights already computed in this build, keyed by frame and line list;
        filled by :func:`add_lines_to_subbands`.
    """

    model: Any
    twin: Any
    params: Mapping
    axis_names: tuple
    wavelengths: Any
    log10_div: Any
    probe_sfr: dict
    probe_weights: dict
    t_univ_gyr: float
    ref_z: float
    wave_rest: Any
    filters: Any
    convention: Any
    dust_component: Any
    eb_tau_grids: Any
    n_subbands: Any
    eb_weights: Any
    has_bands: bool = True
    line_weights: dict = dataclasses.field(default_factory=dict)

    @property
    def needs_sed(self) -> bool:
        """Whether the sub-band or energy-balance channels read the per-age SED."""
        return (self.filters is not None and self.n_subbands is not None) or (
            self.dust_component is not None and self.eb_tau_grids is not None
        )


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
    """Build the twin, its reference parameters and the probe histories' weights.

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
    **JIT-compatible**: no; build-time precompute.
    """
    try:
        twin = _band_twin(model, keep_age_axis=True)
    except (TengriError, ValueError, TypeError, NotImplementedError) as exc:
        raise PrecomputeRefusal(
            f"per-age grid: the tabulated twin of the model cannot be built ({exc})."
        ) from exc
    base = _twin_probe_params(twin, ref_params)
    # The energy-balance screens keep the build depths: the tau grid does not set dust_tau_neb.
    screen_params = dict(base)
    for name in _DUST_TAU_NAMES:
        if name in base:
            base[name] = jnp.zeros(())
    t_gyr = np.asarray(base["sfh_t_gyr"], dtype=np.float64)
    t_univ = float(np.max(t_gyr))
    probe_sfr, probe_weights = {}, {}

    # Traced, like every other build forward (#2914): no eager predict_state at build time.
    def _probe_derived(sfr):
        return twin.predict_state({**base, "sfh_sfr": sfr}, fixed_values={}).derived

    probe_age_weights = jax.jit(lambda sfr: _probe_derived(sfr)["age_weights"])
    for name, spec in PER_AGE_PROBES.items():
        probe_sfr[name] = _delayed_bq_probe_sfr(t_gyr, t_univ, spec)
        weights = probe_age_weights(probe_sfr[name])
        probe_weights[name] = np.asarray(weights, dtype=np.float64)
    has_bands = (
        jax.eval_shape(_probe_derived, jnp.asarray(probe_sfr["constant"])).get(
            "nebular_phot_lnu_precomp"
        )
        is not None
    )
    # One jitted program, as the parent build does: the IGM stencil is the eager hot spot.
    wave_obs = jnp.asarray(wavelengths)
    log10_div = jax.jit(
        lambda p, z: (
            _log10_four_pi_dl2(z) - jnp.log10(model._line_igm_transmission(p, wave_obs, z))
        )
    )(ref_params, ref_z)
    neb_state = _nebular_component(twin)._state
    wave_rest = np.asarray(twin._rest_wavelength, dtype=np.float64)
    convention = None if neb_state.band_spec is None else neb_state.band_spec.convention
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
        wave_rest=wave_rest,
        filters=_nebular_filters(twin) if n_subbands is not None else None,
        convention=convention,
        dust_component=dust_component,
        eb_tau_grids=eb_tau_grids,
        n_subbands=n_subbands,
        eb_weights=_eb_weights(dust_component, screen_params, wave_rest, eb_tau_grids)
        if dust_component is not None and eb_tau_grids is not None
        else None,
        has_bands=has_bands,
    )


def _eb_weights(dust, params: Mapping, wave_rest, eb_tau_grids) -> np.ndarray:
    """Linear map from a rest-frame SED to its absorbed-luminosity columns, once per build.

    ``bolometric_absorbed`` is linear in the SED at fixed optical depth (its integrand is
    ``sed - sed * transmission``), so the energy-balance columns of any row are ``row @ W``.
    W is the reverse-mode Jacobian of that integral over the same screens, LyC cutoff and
    tau grid that ``_nebular_eb_channel`` in ``nebular_grid_dust_build``
    uses. Columns are ordered ``(channel, tau_a, tau_b)`` as there.

    Parameters
    ----------
    dust : SEDModelComponent
        The chain's dust attenuator, for the nebular screens and the LyC cutoff.
    params : Mapping
        Reference parameters of the twin (the dust optical depths zeroed).
    wave_rest : ndarray, shape (n_wave,)
        Rest-frame wavelength grid [Angstrom].
    eb_tau_grids : tuple
        ``(tau_a_grid, tau_b_grid)`` of the stellar energy-balance LUT.

    Returns
    -------
    ndarray, shape (n_wave, n_eb)
        Signed absorbed luminosity per unit SED sample [erg/s per (erg/s/Hz)], ``n_eb =
        K * n_tau_a * n_tau_b``.

    Notes
    -----
    **JIT-compatible**: no; build-time precompute, evaluated once per build. The Jacobian is
    taken at a unit SED, which is exact for a linear map.
    """
    wave = jnp.asarray(np.asarray(wave_rest, dtype=np.float64))
    nu = C_AA / wave
    cutoff = _lyc_cutoff_for(dust)
    screens = _eb_screen_stacks(dust, params, wave, eb_tau_grids)

    def absorbed(sed, t):
        return bolometric_absorbed(sed, sed * t, nu, wave=wave, lyman_cutoff_aa=cutoff)

    weights = jax.jit(
        lambda stack: jax.vmap(lambda t: jax.grad(absorbed)(jnp.ones(wave.shape[0]), t))(stack)
    )

    w = np.concatenate([np.asarray(weights(stack), dtype=np.float64) for stack in screens])
    if not np.all(np.isfinite(w)):
        raise PrecomputeRefusal("per-age grid: the energy-balance weights are not finite.")
    return w.T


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
        contributors=False,
    )
    cube = jnp.asarray(state.derived["lnu_age_ion"])
    weights = jnp.asarray(state.derived["age_weights"])
    log_nion = _log_nion_of_state(state)
    wave_ion = jnp.asarray(_neb_backend(twin)._ssp_wave_host[: cube.shape[1]])
    logq = per_age_log_qion(cube, wave_ion, 0.0)
    unit = jnp.where(
        weights[:, None] > 0, cube / jnp.where(weights > 0, weights, 1.0)[:, None], 0.0
    )
    probe_logq = {
        name: per_age_log_qion(
            jnp.asarray(setup.probe_weights[name])[:, None] * unit, wave_ion, 0.0
        )
        for name in PER_AGE_PROBES
    }
    valid = logq > _ZERO_LOG_QH
    neg = jnp.where(valid, -jnp.maximum(log_nion + logq, _LOG_QH_CLAMP), 0.0)
    out = {
        "lines_pp": jnp.where(
            valid[:, None], apply_log10_scale(flux, setup.log10_div + neg[:, None]), 0.0
        ),
        "share": jnp.where(valid, jnp.power(10.0, logq), 0.0),
        "share_probes": {
            name: jnp.where(lq > _ZERO_LOG_QH, jnp.power(10.0, lq), 0.0)
            for name, lq in probe_logq.items()
        },
    }
    if setup.has_bands:
        out["phot_pp"] = _per_photon(state.derived["nebular_phot_lnu_precomp"], valid, neg)
        out["rest_pp"] = _per_photon(state.derived["nebular_restband_lnu_precomp"], valid, neg)
    if setup.needs_sed:
        sed_neb = state.derived.get("sed_nebular")
        if sed_neb is None:
            # Unreachable by construction: a per-Q_H grid attaches only to a
            # Q_H-linear (photoionized) backend, which publishes the continuum.
            # Loud rather than a zero channel (#3868: a template-mode nebular
            # leaves the key absent on purpose).
            raise ValueError(
                "per-age nebular grid: sed_nebular is absent; a per-Q_H grid needs "
                "a photoionized backend, which publishes the nebular continuum."
            )
        out["sed_pp"] = _per_photon(sed_neb, valid, neg)
        out.update(_line_pieces(state.derived, sed_neb, valid, neg, state.wave))
    return out


def _line_pieces(derived, sed_neb, valid, neg, wave) -> dict:
    """The rendered lines of one node: their deposit on the grid and their luminosities (#4255).

    The sub-band channels read each line through its Gaussian profile, so the SED's line deposit
    (``line_band_deposit``) comes off the node SED and the
    lines enter analytically, each with the share of its profile that lies on the grid
    ``wave`` [Angstrom]. Empty when the nebular component published no line pieces.
    """
    keys = ("line_band_waves", "line_sigma_kms", "log_line_band_lums", "line_band_deposit")
    waves, sigma, log_lums, deposit = (derived.get(k) for k in keys)
    amp = derived.get("line_band_amp")
    if any(v is None for v in (waves, sigma, log_lums, deposit, amp)):
        return {}
    amp = amp * grid_share(wave, waves, sigma)
    n_age = sed_neb.shape[0]
    log_lums = jnp.broadcast_to(jnp.asarray(log_lums), (n_age, jnp.shape(waves)[0]))
    return {
        "dep_pp": _per_photon(jnp.broadcast_to(deposit, sed_neb.shape), valid, neg),
        "lum_pp": jnp.where(valid[:, None], amp * pow10(log_lums + neg[:, None]), 0.0),
        "line_waves": jnp.asarray(waves),
        "line_sigma_kms": jnp.asarray(sigma),
    }


def _per_photon(values, valid, neg):
    """Per-age values scaled to per photon in log space; dead rows exact zero."""
    return jnp.where(valid[:, None], apply_log10_scale(values, neg[:, None]), 0.0)


#: The lines the sub-band channels carry as their own trailing columns: the shortest-wavelength
#: ones, the set the IGM component averages over each line's profile (Lyman alpha sits on a step
#: of the mean-IGM curve, which a chunk centroid cannot resolve).
_UV_LINES = 12

#: The smallest normal value the table's float32 factors hold.
_STORED_TINY = float(np.finfo(np.float32).tiny)


def _layout(n_band, n_subbands, eb_width: int, n_uv: int = 0) -> tuple:
    """Column layout ``(name, start, stop)`` of the per-age channel matrix.

    ``n_band`` is None for a line-only model (no band channel): no band or sub-band columns.
    """
    spec = [] if n_band is None else [("band_obs", n_band), ("band_rest", n_band)]
    if n_band is not None and n_subbands is not None:
        k = int(n_subbands) + int(n_uv)
        spec += [
            ("sub_obs", n_band * k),
            ("sub_rest", n_band * k),
            ("prod_obs", n_band * k),
            ("prod_rest", n_band * k),
        ]
    if eb_width:
        spec.append(("eb", eb_width))
    cols, start = [], 0
    for name, width in spec:
        cols.append((name, start, start + width))
        start += width
    return tuple(cols)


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
    columns : tuple of (name, start, stop)
        Column layout of ``M``.
    """

    M: np.ndarray
    lines_pp: np.ndarray
    qc: np.ndarray
    probes: dict
    columns: tuple

    def cols(self, name: str) -> slice:
        """The column slice of one named channel group."""
        for n, start, stop in self.columns:
            if n == name:
                return slice(start, stop)
        raise KeyError(name)


def _node_result(setup: PerAgeSetup, out: dict) -> PerAgeNode:
    """Assemble one node's exact matrices from the core output (numpy, float64)."""
    channels = {}
    if setup.has_bands:
        channels["band_obs"] = np.asarray(out["phot_pp"], dtype=np.float64)
        channels["band_rest"] = np.asarray(out["rest_pp"], dtype=np.float64)
    if setup.needs_sed:
        lines = {
            k: np.asarray(out[k], dtype=np.float64)
            for k in ("dep_pp", "lum_pp", "line_waves", "line_sigma_kms")
            if k in out
        }
        channels.update(_sed_channels(setup, np.asarray(out["sed_pp"], dtype=np.float64), lines))
    columns = _layout(
        channels["band_obs"].shape[1] if setup.has_bands else None,
        setup.n_subbands if setup.filters is not None else None,
        _eb_width(setup.dust_component, setup.eb_tau_grids),
        _uv_count(out["line_waves"].shape[0]) if "line_waves" in out else 0,
    )
    n_age = out["lines_pp"].shape[0]
    matrix = (
        np.concatenate([channels[name] for name, _, _ in columns], axis=1)
        if columns
        else np.zeros((n_age, 0))
    )
    return PerAgeNode(
        M=matrix,
        lines_pp=np.asarray(out["lines_pp"], dtype=np.float64),
        qc=np.asarray(out["share"], dtype=np.float64),
        probes={k: np.asarray(v, dtype=np.float64) for k, v in out["share_probes"].items()},
        columns=columns,
    )


def _uv_count(n_lines: int) -> int:
    """How many trailing line columns the sub-band channels carry for ``n_lines`` lines."""
    return min(_UV_LINES, int(n_lines))


def add_lines_to_subbands(
    phi,
    prod,
    lines: Mapping,
    filters,
    convention,
    z,
    wave_rest,
    n_subbands,
    *,
    n_uv: int,
    cache: dict | None = None,
) -> tuple:
    """Add each line's analytic Gaussian response to continuum sub-band chunks (#4255).

    Parameters
    ----------
    phi, prod : ndarray, shape (n_row, n_filter, K)
        Continuum band ``L_nu`` of each chunk [erg/s/Hz] and its product with the chunk's
        rest wavelength [erg/s/Hz Angstrom].
    lines : Mapping
        ``lum_pp`` (n_row, n_line) [erg/s], ``line_waves`` (n_line,) [Angstrom] and
        ``line_sigma_kms`` (n_line,) [km/s]; the waves are where the lines are drawn.
    filters : sequence of (wave, trans)
        Observed-frame filter tables [Angstrom, dimensionless].
    convention : FilterConvention
        Bandpass weight.
    z : float
        Redshift of the projection (0 for the rest-band twin).
    wave_rest : ndarray, shape (n_wave,)
        Rest-frame grid the chunks are cut on [Angstrom].
    n_subbands : int
        K.
    n_uv : int
        How many of the shortest-wavelength lines get trailing columns of their own
        instead of joining the chunks (0: every line joins its chunks).
    cache : dict, optional
        Weights computed by earlier calls with the same filters, convention and ``wave_rest``,
        keyed by ``(z, n_subbands, line waves, line widths)``. The weights do not depend on
        ``phi``, ``prod`` or ``lum_pp``, so the nodes of one build share one entry per frame.

    Returns
    -------
    phi, prod : ndarray, shape (n_row, n_filter, K + n_uv)
        The chunks with the lines in them; each row's sum is the analytic whole band.

    Notes
    -----
    **JIT-compatible**: no; build-time numpy precompute.
    """
    from tengri.utils.band_projection import line_subband_weights

    waves = lines["line_waves"]
    sigma = lines["line_sigma_kms"]
    key = (float(z), int(n_subbands), np.asarray(waves).tobytes(), np.asarray(sigma).tobytes())
    weights = None if cache is None else cache.get(key)
    if weights is None:
        weights = line_subband_weights(
            waves,
            (
                [np.asarray(fw, dtype=np.float64) for fw, _ in filters],
                [np.asarray(ft, dtype=np.float64) for _, ft in filters],
            ),
            convention,
            z,
            wave_rest,
            n_subbands,
            sigma_kms=sigma,
        )  # (n_lines, n_filter, K)
        if cache is not None:
            cache[key] = weights
    lum = lines["lum_pp"]  # (n_row, n_lines)
    uv = np.argsort(waves, kind="stable")[: int(n_uv)]
    chunk_lum = lum.copy()
    chunk_lum[:, uv] = 0.0  # the UV lines are columns of their own, below
    phi = phi + np.einsum("aj,jbk->abk", chunk_lum, weights)
    prod = prod + np.einsum("aj,jbk,j->abk", chunk_lum, weights, waves)
    phi_uv = lum[:, None, uv] * weights[uv].sum(axis=-1).T[None]  # (a, b, n_uv)
    # A line far outside a band reaches it only through the Gaussian's far tail. The table
    # stores float32 factors, which hold nothing below ``tiny``: a column that small is stored
    # as zero, so it is zero here too, and the row bound compares like with like.
    phi_uv = np.where(np.abs(phi_uv) < _STORED_TINY, 0.0, phi_uv)
    return (
        np.concatenate([phi, phi_uv], axis=-1),
        np.concatenate([prod, phi_uv * waves[uv]], axis=-1),
    )


def _sed_channels(setup: PerAgeSetup, sed_pp: np.ndarray, lines: Mapping | None = None) -> dict:
    """Sub-band, product and energy-balance channels of one node's per-photon age SEDs.

    With the rendered lines given, each sub-band is the continuum chunk (``sed_pp`` less the line
    deposit) plus the lines through their own Gaussian response in that chunk
    (:func:`~tengri.utils.band_projection.line_subband_weights`), so the chunks sum to the
    analytic whole band.
    """
    out: dict = {}
    if setup.filters is not None and setup.n_subbands is not None:
        k = int(setup.n_subbands)
        split = bool(lines) and "dep_pp" in lines
        for tag, z in (("obs", setup.ref_z), ("rest", 0.0)):
            continuum = sed_pp - lines["dep_pp"] if split else sed_pp
            phi, lam = _nebular_subband_channels(
                continuum, setup.wave_rest, setup.filters, z, k, setup.convention
            )
            prod = phi * lam
            if split:
                phi, prod = add_lines_to_subbands(
                    phi,
                    prod,
                    lines,
                    setup.filters,
                    setup.convention,
                    z,
                    setup.wave_rest,
                    k,
                    n_uv=_uv_count(lines["line_waves"].shape[0]),
                    cache=setup.line_weights,
                )
            out[f"sub_{tag}"] = phi.reshape(phi.shape[0], -1)
            out[f"prod_{tag}"] = prod.reshape(phi.shape[0], -1)
    if setup.eb_weights is not None:
        out["eb"] = sed_pp @ setup.eb_weights
    return out


def per_age_exact_node(setup: PerAgeSetup, point: Mapping) -> PerAgeNode:
    """The exact per-age node at ``point`` (the build's oracle)."""
    row = jnp.asarray([float(point[n]) for n in setup.axis_names])
    return _node_result(setup, _core_row(setup, row))


def _bound_reference_index(wavelengths) -> int | None:
    """Index of the reference line the line bound is judged against, or None."""
    wl = np.asarray(wavelengths, dtype=np.float64)
    if wl.size == 0:
        return None
    i = int(np.argmin(np.abs(wl - _REF_LINE_AA)))
    return i if abs(wl[i] - _REF_LINE_AA) <= _REF_LINE_TOL_AA else None


def bound_labels(probe_names=("build", *PER_AGE_PROBES)) -> tuple[str, ...]:
    """The ``group / history`` labels of the bound check, in its reporting order."""
    return tuple(f"{g} / {h}" for h in probe_names for g in _BOUND_GROUPS) + tuple(
        f"{g} / row" for g in _BOUND_GROUPS[:3]
    )


def _row_column_errors(node: PerAgeNode, uf, vf) -> np.ndarray:
    """Per-column row residual of the factors, normalized by the column's peak over ages.

    ``max_a |M_a - (UV)_a| / max_a |M_a|`` for each column. For any share vector ``q`` on
    the simplex, ``|q @ (M - UV)| / max_a |M_a| <= this value``, so the bound holds for every
    history, not only the probes. The peak cannot vanish where a history's Q-mean would.
    """
    peak = np.max(np.abs(node.M), axis=0)
    peak = np.where(peak > 0, peak, 1.0)
    resid = np.abs(node.M - np.asarray(uf, np.float64) @ np.asarray(vf, np.float64))
    return np.max(resid / peak, axis=0)


def _node_bound(setup: PerAgeSetup, node: PerAgeNode, uf, vf, lines_lg, col=None) -> np.ndarray:
    """Worst departure of the factors per (history, group), one node (float64).

    The row residual (label ``group / row``) is the bound: its largest per-column value per
    group (:func:`_row_column_errors`). The build and probe histories are checked as well.
    Bands and sub-bands: the largest ``|approx - exact| / |exact|`` over the columns whose
    exact value is nonzero. EB: the largest ``|approx - exact|`` over the block, relative to
    its largest exact value. Lines: over the lines whose exact value exceeds 3 % of the
    reference line's (H-beta; the largest line where H-beta is absent).
    """
    uf64, vf64 = np.asarray(uf, np.float64), np.asarray(vf, np.float64)
    lin = 10.0 ** np.asarray(lines_lg, dtype=np.float64)
    ref = _bound_reference_index(setup.wavelengths)
    groups = {g: _group_columns(node.columns, g) for g in _BOUND_GROUPS[:3]}
    errs = []
    for q in (node.qc, *node.probes.values()):
        exact = q @ node.M
        approx = (q @ uf64) @ vf64
        for g in _BOUND_GROUPS[:3]:
            errs.append(_group_error(g, exact, approx, groups[g]))
        errs.append(_line_error(q @ node.lines_pp, q @ lin, ref))
    if col is None:
        col = _row_column_errors(node, uf, vf)
    for g in _BOUND_GROUPS[:3]:
        errs.append(float(np.max(col[groups[g]])) if groups[g].size else 0.0)
    return np.asarray(errs)


def _group_columns(columns, group: str) -> np.ndarray:
    names = {
        "bands": ("band_obs", "band_rest"),
        "sub-bands": ("sub_obs", "sub_rest", "prod_obs", "prod_rest"),
        "EB": ("eb",),
    }[group]
    idx = [np.arange(start, stop) for name, start, stop in columns if name in names]
    return np.concatenate(idx) if idx else np.zeros(0, dtype=int)


#: Columns of a group below this fraction of the group's largest value are judged against
#: that floor, not their own value: the composite read stores log10 with a 1e-300 floor, so
#: such a column contributes nothing measurable (a relative error on it is noise).
_GROUP_FLOOR_FRACTION = 1e-6


def _group_error(group: str, exact, approx, cols) -> float:
    if cols.size == 0:
        return 0.0
    e, a = exact[cols], approx[cols]
    if group == "EB":
        denom = float(np.max(np.abs(e)))
        return float(np.max(np.abs(a - e))) / denom if denom > 0 else 0.0
    mask = e != 0
    if not np.any(mask):
        return 0.0
    scale = float(np.max(np.abs(e[mask])))
    denom = np.maximum(np.abs(e[mask]), _GROUP_FLOOR_FRACTION * scale)
    return float(np.max(np.abs(a[mask] - e[mask]) / denom))


def _line_error(exact_l, approx_l, ref) -> float:
    if exact_l.size == 0:
        return 0.0
    scale = exact_l[ref] if ref is not None else float(np.max(exact_l))
    judged = exact_l > _LINE_JUDGE_FLOOR * scale
    if not np.any(judged):
        return 0.0
    e, a = exact_l[judged], approx_l[judged]
    return float(np.max(np.abs(a - e) / e))


def _worst_column(node: PerAgeNode, col_err: np.ndarray, group: str) -> int:
    """Global index of the column of ``group`` with the largest row residual, or -1."""
    cols = _group_columns(node.columns, group)
    return int(cols[np.argmax(col_err[cols])]) if cols.size else -1


def _rank_cap(n_nodes: int, n_age: int, n_line: int, n_ch: int) -> int:
    """Largest rank whose table stays within :data:`PER_AGE_MAX_BYTES` (the repo's budget)."""
    line_bytes = n_nodes * n_age * n_line * 4
    per_rank = n_nodes * (n_age + n_ch) * 4
    return int((PER_AGE_MAX_BYTES - line_bytes) // per_rank)


def _smallest_passing_index(worst_by_rank, bound: float) -> int | None:
    """Index of the first rank within ``bound``, or None.

    The pass condition is not monotone in the rank (relative probe and line errors can
    rise with it), so the search takes the first passing rank linearly, not by bisection.
    """
    ok = np.flatnonzero(np.asarray(worst_by_rank) <= bound)
    return int(ok[0]) if ok.size else None


def _chunk_factors(setup: PerAgeSetup, out: dict, rank_cap: int) -> tuple:
    """Per-node factors at ``rank_cap`` and the bound numbers at every rank from the floor up.

    One SVD per node serves every rank: the rank-r factors are the first r columns of the
    cap-rank factors. Returns ``(log lines, U, V, bound (node, rank, label), row column
    (node, rank, group))``; the labels are :func:`bound_labels`. Nothing per-age at full
    wavelength resolution leaves the chunk.
    """
    with single_thread_blas():
        return _chunk_factors_serial(setup, out, rank_cap)


def _chunk_factors_serial(setup: PerAgeSetup, out: dict, rank_cap: int) -> tuple:
    """:func:`_chunk_factors`'s body, run under single-threaded BLAS (#3888)."""
    lg, us, vs, errs, cols = [], [], [], [], []
    ranks = range(PER_AGE_RANK, rank_cap + 1)
    for i in range(out["share"].shape[0]):
        node = _node_result(setup, {k: _take(v, i) for k, v in out.items()})
        with np.errstate(divide="ignore"):
            lines_lg = np.where(node.lines_pp > 0, np.log10(node.lines_pp), _LOG_ZERO)
        if node.M.shape[1]:
            uf, vf = compress_per_age(node.M, node.qc, rank_cap)
        else:  # line-only: the lines are stored exactly, there are no channel factors
            uf = np.zeros((node.M.shape[0], rank_cap), dtype=np.float32)
            vf = np.zeros((rank_cap, 0), dtype=np.float32)
        per_rank, col_rank = [], []
        for r in ranks:
            col = _row_column_errors(node, uf[:, :r], vf[:r])
            per_rank.append(_node_bound(setup, node, uf[:, :r], vf[:r], lines_lg, col))
            col_rank.append([_worst_column(node, col, g) for g in _BOUND_GROUPS[:3]])
        lg.append(lines_lg.astype(np.float32))
        us.append(uf)
        vs.append(vf)
        errs.append(np.stack(per_rank))
        cols.append(np.asarray(col_rank))
    return (
        np.stack(lg),
        np.stack(us),
        np.stack(vs),
        np.stack(errs),
        np.stack(cols),
    )


def _subband_fallbacks(setup: PerAgeSetup, n_uv: int = 0) -> tuple:
    """Chunk centroids of an empty SED, observed and rest frame, or ``(None, None)``.

    A sub-band chunk that carries no flux has no flux-weighted wavelength; the composite
    publishes the chunk's filter-mass centroid there. That centroid depends on the filter
    and the convention only, so it is read once from a zero SED and kept on the table.
    """
    if setup.filters is None or setup.n_subbands is None:
        return None, None
    zero = np.zeros((1, setup.wave_rest.size))
    k = int(setup.n_subbands)
    args = (zero, setup.wave_rest, setup.filters)
    _, lam_obs = _nebular_subband_channels(*args, setup.ref_z, k, setup.convention)
    _, lam_rest = _nebular_subband_channels(*args, 0.0, k, setup.convention)
    lam_obs, lam_rest = lam_obs[0], lam_rest[0]
    if n_uv:  # a trailing line column that is empty is dark, so any wavelength serves
        lam_obs = np.concatenate([lam_obs, np.repeat(lam_obs[:, :1], n_uv, axis=1)], axis=1)
        lam_rest = np.concatenate([lam_rest, np.repeat(lam_rest[:, :1], n_uv, axis=1)], axis=1)
    return jnp.asarray(lam_obs), jnp.asarray(lam_rest)


def _take(value, i):
    if isinstance(value, dict):
        return {k: v[i] for k, v in value.items()}
    return value[i]


def _stored_bytes(n_nodes: int, n_age: int, n_line: int, n_ch: int, rank: int) -> int:
    """Bytes of the stored per-age table: the line table, and the rank-``rank`` factors if any."""
    per_node = n_age * n_line * 4
    if n_ch:
        per_node += n_age * rank * 4 + rank * n_ch * 4
    return int(n_nodes * per_node)


def _describe_shapes(n_age, n_line, n_ch) -> str:
    return (
        f"n_age={n_age}, n_line={n_line}, n_ch={n_ch} (rank {PER_AGE_RANK}): "
        f"lines {n_age * n_line * 4} B, U {n_age * PER_AGE_RANK * 4} B, "
        f"V {PER_AGE_RANK * n_ch * 4} B per node"
    )


def refuse_unsupported_per_age(model) -> None:
    """Refuse a model the per-age table cannot serve, from its settings alone.

    Runtime redshift (free, catalog, or promoted with ``with_runtime_redshift``) would reuse
    a table built at one redshift at every other, so it declines like a free one.

    Raises
    ------
    PrecomputeRefusal
        On a free parameter the table would hold at its build value, a runtime redshift, or
        ``publish_line_fraction``, whose split reads age-summed lines and continuum.
    """
    from tengri.components.nebular.nebular_grid_precompute import grid_baked_free_params
    from tengri.forward.sed_model import redshift_is_runtime

    baked = grid_baked_free_params(model.spec)
    if baked:
        raise PrecomputeRefusal(
            "per-age grid: free "
            f"{', '.join(baked)} would be held at its build value by the table; the fit "
            "stays on the exact path."
        )
    if model.spec.cue_publish_line_fraction:
        raise PrecomputeRefusal(
            "per-age grid: neb publish_line_fraction=True is not supported yet; the fit stays "
            "on the exact path."
        )
    if redshift_is_runtime(
        model.spec.get_distribution("redshift"), model._catalog_z_range, model._z_runtime
    ):
        raise PrecomputeRefusal(
            "per-age grid: free redshift not supported yet (runtime redshift too); the fit "
            "stays on the exact path."
        )


def _tabulate_factors(
    setup: PerAgeSetup, core, chunk_runner, pts, *, axis_names, layout, rank_cap
) -> PerAgeFactors:
    """Evaluate every node and keep the smallest rank that passes the bound at all of them.

    Raises
    ------
    PrecomputeRefusal
        When no rank up to ``rank_cap`` passes :data:`PER_AGE_BOUND`.
    """
    n_ch = layout[-1][2] if layout else 0

    # The line list is the same at every node: keep the first traced row's, so the build
    # runs no eager forward (#2914).
    line_rows: list = []

    def chunk_fn(rows):
        out = jax.tree.map(np.asarray, core(rows))
        if not line_rows and "line_waves" in out:
            line_rows.append((out["line_waves"][0], out["line_sigma_kms"][0]))
        return _chunk_factors(setup, out, rank_cap)

    lg, us, vs, errs, cols = chunk_runner(chunk_fn, pts, 5, PER_AGE_CHUNK_NODES)
    by_rank = np.asarray(errs)  # (node, rank, label): the row and probe bounds
    worst_by_rank = by_rank.max(axis=(0, 2))
    r_idx = _smallest_passing_index(worst_by_rank, PER_AGE_BOUND)
    tried = worst_by_rank.size - 1 if r_idx is None else r_idx
    labels = bound_labels()
    node_err = by_rank[:, tried, :]
    worst_node = int(np.argmax(node_err.max(axis=1)))
    label_idx = int(np.argmax(node_err[worst_node]))
    where_text = (
        f"node {dict(zip(axis_names, np.asarray(pts[worst_node]).tolist(), strict=True))}, "
        f"{labels[label_idx]}"
    )
    row_first = len(labels) - len(_BOUND_GROUPS[:3])
    if n_ch and label_idx >= row_first:  # the row labels carry a column; probes and lines do not
        k = int(np.asarray(cols)[worst_node, tried, label_idx - row_first])
        if k >= 0:
            name = next(n for n, start, stop in layout if start <= k < stop)
            where_text += f", column {name} (index {k})"
    if r_idx is None:
        raise PrecomputeRefusal(
            "per-age grid: no rank up to the budget's cap "
            f"{rank_cap} passes the bound: rank {PER_AGE_RANK + tried} departs by "
            f"{worst_by_rank[tried]:.3e} (bound {PER_AGE_BOUND:.0e}) at {where_text}. "
            "Refusing the table."
        )
    rank = PER_AGE_RANK + r_idx
    waves, sigma = line_rows[0] if line_rows else (np.zeros(0), np.zeros(0))
    return PerAgeFactors(
        log_lines=np.asarray(lg),
        u=np.asarray(us[:, :, :rank]),
        v=np.asarray(vs[:, :rank, :]),
        line_waves=np.asarray(waves, dtype=np.float64),
        line_sigma_kms=np.asarray(sigma, dtype=np.float64),
        worst_error=float(worst_by_rank[r_idx]),
        worst_where=where_text,
    )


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
    trained_log_u=None,
):
    """The per-age :class:`NebularGridTable` over every grid node.

    ``chunk_runner(fn, pts, n_out, chunk)`` evaluates ``fn`` over the node rows in chunks of
    ``chunk`` nodes and concatenates the outputs; ``fn`` returns factors and bound numbers
    only, so no per-age continuum survives its chunk. The factors are kept on disk
    (:mod:`~tengri.components.nebular.nebular_grid_per_age_cache`) and a later process with the
    same build reads them back instead of evaluating the nodes.

    Raises
    ------
    PrecomputeRefusal
        On a free redshift, a stored size above :data:`PER_AGE_MAX_BYTES`, or a bound
        departure above :data:`PER_AGE_BOUND` at any node.
    """
    from tengri.components.nebular.nebular_grid_precompute import NebularGridTable

    refuse_unsupported_per_age(model)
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
    core = jax.jit(jax.vmap(lambda row: _core_row(setup, row)))
    n_nodes = int(pts.shape[0])
    shapes = jax.eval_shape(lambda row: _core_row(setup, row), pts[0])
    n_age, n_line = shapes["lines_pp"].shape
    n_uv = _uv_count(shapes["line_waves"].shape[0]) if "line_waves" in shapes else 0
    layout = _layout(
        shapes["phot_pp"].shape[1] if setup.has_bands else None,
        n_subbands if setup.filters is not None else None,
        _eb_width(dust_component, eb_tau_grids),
        n_uv,
    )
    n_ch = layout[-1][2] if layout else 0
    stored = _stored_bytes(n_nodes, n_age, n_line, n_ch, PER_AGE_RANK)
    if stored > PER_AGE_MAX_BYTES:
        raise PrecomputeRefusal(
            f"per-age grid: {stored} bytes stored over {n_nodes} nodes exceeds the "
            f"{PER_AGE_MAX_BYTES:.0f} byte gate; {_describe_shapes(n_age, n_line, n_ch)}."
        )

    # The rank is the smallest from the floor that passes the row bound, up to the cap the
    # repo's byte budget allows. One SVD per node serves every candidate rank.
    # Ranks past min(n_age, n_ch) are exact copies of the full factorization, so the cap stops
    # there; the floor always stands (the stored-size gate above already fits it).
    rank_cap = (
        max(PER_AGE_RANK, min(_rank_cap(n_nodes, n_age, n_line, n_ch), n_age, n_ch))
        if n_ch
        else PER_AGE_RANK
    )

    key = factors_key(
        core,
        setup,
        pts,
        PER_AGE_CHUNK_NODES,
        rank_floor=PER_AGE_RANK,
        rank_cap=rank_cap,
        bound=PER_AGE_BOUND,
        layout=layout,
    )
    factors = load_factors(key, n_node=n_nodes, n_age=n_age, n_line=n_line, n_ch=n_ch)
    if factors is None:
        announce_build(key, n_nodes)
        factors = _tabulate_factors(
            setup,
            core,
            chunk_runner,
            pts,
            axis_names=axis_names,
            layout=layout,
            rank_cap=rank_cap,
        )
        store_factors(key, factors)
    rank = factors.u.shape[-1]
    stored = _stored_bytes(n_nodes, n_age, n_line, n_ch, rank)
    grid = tuple(len(a) for a in axes)
    sub_obs, sub_rest = _subband_fallbacks(setup, n_uv)
    uv_waves = uv_sigma = None
    if n_uv and setup.filters is not None and setup.n_subbands is not None:
        order = np.argsort(factors.line_waves, kind="stable")[:n_uv]
        uv_waves = jnp.asarray(factors.line_waves[order])
        uv_sigma = jnp.asarray(factors.line_sigma_kms[order])
    has_eb = dust_component is not None and eb_tau_grids is not None
    return NebularGridTable(
        axis_names=axis_names,
        axes=axes,
        # The build history's lines are not kept: a per-age table is read only through a
        # window (:func:`~tengri.components.nebular.nebular_grid_per_age_read.per_age_window`),
        # so no composite reader can see a table-wide line row. Zero width says so.
        log_line_per_qh=jnp.zeros((*grid, 0)),
        wavelengths=jnp.asarray(wavelengths),
        axis_kinds=axis_kinds,
        reference_redshift=float(ref_z),
        cue_clamped_qh_share=None,
        trained_log_u=trained_log_u,
        eb_tau_a_grid=jnp.asarray(eb_tau_grids[0]) if has_eb else None,
        eb_tau_b_grid=jnp.asarray(eb_tau_grids[1]) if has_eb else None,
        lyc_in_energy_balance=has_eb and _lyc_cutoff_for(dust_component) is None,
        per_age_subband_fallback_obs=sub_obs,
        per_age_subband_fallback_rest=sub_rest,
        uv_line_waves=uv_waves,
        uv_line_sigma_kms=uv_sigma,
        per_age_log_line_per_qh=jnp.asarray(factors.log_lines.reshape(*grid, n_age, n_line)),
        per_age_u=jnp.asarray(factors.u.reshape(*grid, n_age, rank)) if n_ch else None,
        per_age_v=jnp.asarray(factors.v.reshape(*grid, rank, n_ch)) if n_ch else None,
        per_age_columns=layout or None,
        per_age_bytes=stored,
        per_age_worst_error=factors.worst_error,
        per_age_worst_where=factors.worst_where,
        per_age_rank=rank,
        per_age_rank_cap=rank_cap,
    )
