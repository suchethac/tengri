# SPDX-License-Identifier: BSD-3-Clause
"""Read side of the per-age Cue grid (#3573): the history-weighted stencil window.

A per-age table stores every SSP age's per-photon channels at each node. A fit reads it
through a window: the four-node stencil its query point falls in on every axis (the one
:func:`~tengri.utils.grid_interp.interp_nd_pchip` reads), with the per-age channels summed
over ages by the fit's own Q_H shares. The window carries the composite fields that the
composite readers read, so those readers run unchanged on it.

Shares of a fit are :func:`per_age_log_shares` of the stellar ionizing cube, the same
convention as the exact per-age path (:func:`~tengri.components.nebular.cue.per_age_log_qion`).
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from tengri.components.nebular.cue import per_age_log_qion
from tengri.utils.grid_interp import _axis_stencil
from tengri.utils.scale import representable_floor

_LN10 = math.log(10.0)
#: Log10 share of a row with no ionizing photon (the convention of ``per_age_log_qion``).
_DEAD_LOG_SHARE = -99.0
#: Finite stand-in for a line's log10 zero: keeps the log-sum gradient finite.
_LOG_ZERO = -600.0
#: Window field groups a caller reads: per-line log10 luminosities, and the per-age channel
#: factors (band, sub-band and energy-balance columns). Selected statically per caller.
LINES = "lines"
CHANNELS = "channels"
ALL_FIELDS = frozenset({LINES, CHANNELS})


def per_age_log_shares(lnu_age_ion, ssp_wave_ion) -> jnp.ndarray:
    """Log10 ionizing-photon share of every SSP age, summing to one in linear space.

    Parameters
    ----------
    lnu_age_ion : array_like, shape (n_age, n_ion)
        Age-weighted ionizing L_nu per SSP age row [erg/s/Hz].
    ssp_wave_ion : array_like, shape (n_ion,)
        Rest-frame wavelength of the ionizing prefix [Angstrom].

    Returns
    -------
    ndarray, shape (n_age,)
        Log10 share per age; -99 where the age has no photon.

    Notes
    -----
    **JIT-compatible**: yes; a thin wrapper of
    :func:`~tengri.components.nebular.cue.per_age_log_qion` at ``log_nion=0``.
    """
    return per_age_log_qion(jnp.asarray(lnu_age_ion), jnp.asarray(ssp_wave_ion), 0.0)


def _slice_window(arr, stencils):
    """The stencil windows of the leading grid axes of ``arr``."""
    for axis, st in enumerate(stencils):
        arr = jax.lax.dynamic_slice_in_dim(arr, st.start, st.m, axis=axis)
    return arr


def _log10_floored(linear):
    """log10 of a linear channel, floored where the composite build floors it."""
    return jnp.log10(jnp.maximum(linear, representable_floor(1e-300)))


def _history_sum(u, v, log_shares, dtype):
    """Per-photon channels of the history: ``(q @ U) @ V`` with ``q`` the linear shares."""
    live = log_shares > _DEAD_LOG_SHARE + 1.0
    q = jnp.where(live, jnp.power(10.0, jnp.where(live, log_shares, 0.0)), 0.0).astype(dtype)
    w = jnp.einsum("a,...ar->...r", q, u.astype(dtype))
    return jnp.einsum("...r,...rc->...c", w, v.astype(dtype))


def _history_lines(lg, log_shares, dtype):
    """log10 per-photon line luminosities of the history, a log-sum over ages."""
    lg = jnp.where(jnp.isfinite(lg), lg, _LOG_ZERO).astype(dtype)
    lq = jnp.where(log_shares > _DEAD_LOG_SHARE + 1.0, log_shares, _LOG_ZERO).astype(dtype)
    summed = logsumexp((lg + lq[:, None]) * _LN10, axis=-2) / _LN10
    return jnp.maximum(summed, math.log10(representable_floor(1e-300)))


def _subband_fields(span: dict, n_band: int, tag: str, fallback) -> tuple:
    """Sub-band integral (log10) and flux-weighted wavelength of one frame, composite layout."""
    sub = span[f"sub_{tag}"]
    lead = sub.shape[:-1]
    n_sub = sub.shape[-1] // n_band
    sub = sub.reshape(*lead, n_band, n_sub)
    prod = span[f"prod_{tag}"].reshape(*lead, n_band, n_sub)
    positive = sub > 0
    lam = jnp.where(positive, prod / jnp.where(positive, sub, 1.0), fallback)
    return _log10_floored(sub), lam


def _composite_fields(table, u, v, lg, log_shares, fields=ALL_FIELDS) -> dict:
    """The composite channel fields of one window, from the history-weighted sums.

    Parameters
    ----------
    table : NebularGridTable
        The per-age table; supplies the column layout and the static fallbacks.
    u, v, lg : ndarray or None
        The window's per-age factors and log line luminosities (leading grid axes first).
        ``u`` and ``v`` are read only for :data:`CHANNELS`, ``lg`` only for :data:`LINES`.
    log_shares : ndarray, shape (n_age,)
        Log10 share of each age (:func:`per_age_log_shares`).
    fields : frozenset
        Field groups to build (:data:`LINES`, :data:`CHANNELS`).

    Returns
    -------
    dict
        Composite :class:`NebularGridTable` field names to arrays.
    """
    dtype = jnp.result_type(float)
    out = {}
    if LINES in fields:
        out["log_line_per_qh"] = _history_lines(lg, log_shares, dtype)
    if CHANNELS not in fields or table.per_age_columns is None:  # no channel factors
        return out
    cols = {name: (start, stop) for name, start, stop in table.per_age_columns}
    m = _history_sum(u, v, log_shares, dtype)
    span = {name: m[..., a:b] for name, (a, b) in cols.items()}
    out["log_phot_per_qh"] = _log10_floored(span["band_obs"])
    out["log_restband_per_qh"] = _log10_floored(span["band_rest"])
    if "sub_obs" in cols:
        n_band = cols["band_obs"][1] - cols["band_obs"][0]
        for tag, fallback in (
            ("obs", table.per_age_subband_fallback_obs),
            ("rest", table.per_age_subband_fallback_rest),
        ):
            sub_log, lam = _subband_fields(span, n_band, tag, fallback)
            name = "phot" if tag == "obs" else "restband"
            out[f"log_{name}_subband_per_qh"] = sub_log
            out[f"{name}_subband_waves_rest"] = lam
    if "eb" in cols:
        n_a, n_b = table.eb_tau_a_grid.shape[0], table.eb_tau_b_grid.shape[0]
        eb = span["eb"]
        out["eb_absorbed_per_qh"] = eb.reshape(*eb.shape[:-1], -1, n_a, n_b)
    return out


def per_age_window(table, point, log_shares, fields=ALL_FIELDS):
    """The composite-shaped table a query point reads, summed over ages by the shares.

    Parameters
    ----------
    table : NebularGridTable
        A per-age table (``per_age_u`` set).
    point : Mapping
        Query point: ``point[name]`` for every name in ``table.axis_names``.
    log_shares : array_like, shape (n_age,)
        Log10 share of each age, from :func:`per_age_log_shares`.
    fields : frozenset, optional
        The field groups the caller reads (:data:`LINES`, :data:`CHANNELS`). A group not
        selected is neither gathered nor summed; static, so jit specializes on it.

    Returns
    -------
    NebularGridTable
        A copy whose axes are the four-node windows around ``point`` and whose composite
        channel fields are filled from the history-weighted per-age sums. Its split fields
        stay None and its per-age fields are dropped, so the composite readers take their
        non-split paths on it.

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes; the stencil starts are traced and the windows are
    taken with ``dynamic_slice``. The per-query cost is independent of the node count.
    """
    kinds = tuple(table.axis_kinds) or ("pchip",) * len(table.axes)
    stencils = [
        _axis_stencil(ax, jnp.asarray(point[name]).reshape(()), kind, False)
        for name, ax, kind in zip(table.axis_names, table.axes, kinds, strict=True)
    ]
    want_channels = CHANNELS in fields and table.per_age_u is not None
    u = _slice_window(table.per_age_u, stencils) if want_channels else None
    v = _slice_window(table.per_age_v, stencils) if want_channels else None
    lg = _slice_window(table.per_age_log_line_per_qh, stencils) if LINES in fields else None
    built = _composite_fields(table, u, v, lg, jnp.asarray(log_shares), fields)
    return dataclasses.replace(
        table,
        axes=tuple(st.xs for st in stencils),
        per_age_log_line_per_qh=None,
        per_age_u=None,
        per_age_v=None,
        per_age_columns=None,
        per_age_bytes=None,
        per_age_worst_error=None,
        per_age_worst_where=None,
        per_age_subband_fallback_obs=None,
        per_age_subband_fallback_rest=None,
        **built,
    )


def grid_reader(fn, log_shares, fields=ALL_FIELDS):
    """A composite reader ``fn(amplitude, point, table)`` that reads the window of each point.

    With no shares the table is composite and ``fn`` is returned unchanged, so the composite
    path runs exactly as before. ``fields`` selects the window's field groups.
    """
    if log_shares is None:
        return fn

    def read(amplitude, point, table):
        return fn(amplitude, point, per_age_window(table, point, log_shares, fields))

    return read


def grid_at(table, point, log_shares, fields=ALL_FIELDS):
    """The table a single-point composite reader reads: its window when per-age."""
    if log_shares is None:
        return table
    return per_age_window(table, point, log_shares, fields)
