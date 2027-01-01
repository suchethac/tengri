# SPDX-License-Identifier: BSD-3-Clause
"""Generic template preintegration through photometric filters.

Provides a universal function to collapse the wavelength dimension of any
template grid (SSP, CLOUDY, DL07, SKIRTOR, etc.) into filter-integrated
photometry. At runtime, N-dimensional triweight interpolation in the
grid parameter space + physical scaling gives photometry without ever
touching the full wavelength grid.

The triweight kernel (Hearin et al. 2023) gives C²-continuous gradients,
critical for gradient-based inference (VI, MAP, NUTS).

References
----------

- Zacharegkas et al. 2025, arXiv:2506.19919 (photometric precomputation)
- Hearin et al. 2023, MNRAS, 521, 1741 (triweight kernel / DSPS)

"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from tengri.utils.blas_threads import single_thread_matmul
from tengri.utils.filter_convention import FilterConvention, filter_weight_np as _filter_weight_np
from tengri.utils.interpolation import compute_grid_weights, edges_for_grid
from tengri.utils.physics_constants import C_AA, LYMAN_LIMIT_AA
from tengri.utils.scale import log10_flux_scale as _log10_flux_scale, representable_denominator

__all__ = [
    "PreintegratedGrid",
    "PreintegratedLines",
    "edge_split",
    "interp_nd_pchip",
    "interp_nd_triweight",
    "lyc_augment_grid_for_step",
    "pchip_interp_1d",
    "pchip_interp_local",
    "preintegrate_grid",
    "preintegrate_lines",
    "slice_fixed_axes",
]

# numpy >= 2.0 uses trapezoid; older versions used trapz
_np_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def _cumtrapz_rows(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cumulative trapezoid along the last axis, starting at 0.

    Shapes: y (..., m), x (m,) -> (..., m).
    """
    seg = 0.5 * (y[..., 1:] + y[..., :-1]) * np.diff(x)
    head = np.zeros((*y.shape[:-1], 1), dtype=seg.dtype)
    return np.concatenate([head, np.cumsum(seg, axis=-1)], axis=-1)


def _cumtrapz_weights(x: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Node weights of the cumulative trapezoid read at ``xq``: ``y @ W``.

    ``_interp_rows(xq, x, _cumtrapz_rows(y, x))`` is linear in ``y``, so it equals
    ``y @ W`` with ``W`` built from the 1-D grid alone. Every template row then
    costs one BLAS pass instead of a cumulative sum over the whole grid (#2769).
    The fractional cell is placed exactly as ``_interp_rows`` places it, including
    its extrapolation outside ``[x[0], x[-1]]``.

    Shapes: x (m,), xq (q,) -> (m, q).
    """
    idx = np.clip(np.searchsorted(x, xq) - 1, 0, x.size - 2)
    span = x[idx + 1] - x[idx]
    t = np.where(span > 0, (xq - x[idx]) / np.where(span > 0, span, 1.0), 0.0)
    seg = np.arange(x.size - 1)[:, None]
    coef = (seg < idx).astype(np.float64) + np.where(seg == idx, t, 0.0)
    half = 0.5 * coef * np.diff(x)[:, None]
    weights = np.zeros((x.size, xq.size), dtype=np.float64)
    weights[:-1] += half
    weights[1:] += half
    return weights


def _rows_dot(y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``y @ weights`` over the last axis of ``y``. Shapes: (..., m), (m, q) -> (..., q)."""
    rows = single_thread_matmul(y.reshape(-1, y.shape[-1]), weights)
    return rows.reshape(*y.shape[:-1], weights.shape[-1])


def _interp_rows(xq: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear interpolation of every row of ``y`` (over ``x``) at ``xq``.

    ``np.interp`` takes a single 1-D table, so it cannot do this in one call.
    Shapes: xq (q,), x (m,), y (..., m) -> (..., q).
    """
    idx = np.clip(np.searchsorted(x, xq) - 1, 0, x.size - 2)
    x0, x1 = x[idx], x[idx + 1]
    span = x1 - x0
    t = np.where(span > 0, (xq - x0) / np.where(span > 0, span, 1.0), 0.0)
    y0, y1 = y[..., idx], y[..., idx + 1]
    return y0 + (y1 - y0) * t


def _trapezoid_node_weights(grid: np.ndarray) -> np.ndarray:
    """Node weights of ``np.trapezoid(y, grid)``: ``y @ w``. Shapes: (m,) -> (m,)."""
    half = 0.5 * np.diff(grid)
    weights = np.zeros(grid.size, dtype=np.float64)
    weights[:-1] += half
    weights[1:] += half
    return weights


def _interp_operator(
    xp_target: np.ndarray, xp_source: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Linear interpolation as two nonzeros per row, the arithmetic of ``_vectorized_interp``.

    Returns ``(c1, w1, c2, w2)`` with
    ``interp(y)[..., j] = w1[j] * y[..., c1[j]] + w2[j] * y[..., c2[j]]``.
    Rows out of bounds have both weights zero, exactly as ``_vectorized_interp``
    zeroes them.
    """
    n_source = len(xp_source)
    idx = np.clip(np.searchsorted(xp_source, xp_target) - 1, 0, n_source - 2)
    dx = xp_source[idx + 1] - xp_source[idx]
    dx = np.where(dx > 0, dx, 1.0)
    frac = (xp_target - xp_source[idx]) / dx
    oob = (xp_target < xp_source[0]) | (xp_target > xp_source[-1])
    w1 = np.where(oob, 0.0, 1.0 - frac)
    w2 = np.where(oob, 0.0, frac)
    return idx, w1, idx + 1, w2


def transpose_templates(templates: np.ndarray) -> np.ndarray:
    """Templates ``(..., n_wave)`` as one C-contiguous ``(n_wave, n_templates)`` array.

    Built once per table so every folded integrand reads contiguous SSP rows
    (#2769): a row slice ``[lo:hi]`` is a view, never a copy.
    """
    return np.ascontiguousarray(templates.reshape(-1, templates.shape[-1]).T)


class _FoldedIntegrand:
    """A template integrand ``tw * interp(src)`` kept as a linear map of ``src`` (#2769).

    The interpolated, weighted integrand on ``grid`` is never materialized:
    ``integrand @ W == src[lo:hi].T @ (P^T diag(tw) W)[lo:hi]``, where ``P`` is the
    interpolation operator. ``dot`` applies that restricted map, so the cost scales
    with the SSP nodes the grid actually touches, not with the full template row.

    ``src_T`` is the transposed template layout ``(n_src, n_templates)`` (see
    :func:`transpose_templates`), holding SSP nodes ``origin`` onward. Only the rows
    the grid reads are kept, as a view.
    """

    def __init__(
        self,
        grid: np.ndarray,
        tw_grid: np.ndarray,
        src_T: np.ndarray,
        lead_shape: tuple[int, ...],
        c1: np.ndarray,
        w1: np.ndarray,
        c2: np.ndarray,
        w2: np.ndarray,
        origin: int = 0,
    ):
        lo = int(min(c1.min(), c2.min()))
        hi = int(max(c1.max(), c2.max())) + 1
        self.grid = grid
        self.tw = tw_grid
        self.src_T = src_T[lo - origin : hi - origin]
        self._lead = tuple(lead_shape)
        self._n = hi - lo
        self._c1, self._c2 = c1 - lo, c2 - lo
        self._w1, self._w2 = w1, w2

    @property
    def lead_shape(self) -> tuple[int, ...]:
        """Leading (template) dimensions of the integrand."""
        return self._lead

    def dot(self, weights: np.ndarray) -> np.ndarray:
        """``integrand @ weights`` over the grid axis.

        Shapes: (m,) or (m, q) -> (..., q) or (...).
        """
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim == 1:
            return self.dot(w[:, None])[..., 0]
        scaled = self.tw[:, None] * w
        restricted = np.zeros((self._n, w.shape[1]), dtype=np.float64)
        for q in range(w.shape[1]):
            col = scaled[:, q]
            restricted[:, q] = np.bincount(
                self._c1, weights=self._w1 * col, minlength=self._n
            ) + np.bincount(self._c2, weights=self._w2 * col, minlength=self._n)
        return single_thread_matmul(self.src_T.T, restricted).reshape(*self._lead, w.shape[1])

    def trapezoid(self, factor: np.ndarray | None = None) -> np.ndarray:
        """``np.trapezoid(integrand * factor, grid)`` (``factor`` a grid-only array, default 1)."""
        weights = _trapezoid_node_weights(self.grid)
        if factor is not None:
            weights = weights * factor
        return self.dot(weights)


def _integrand_dot(integrand, weights: np.ndarray) -> np.ndarray:
    """``integrand @ weights`` for an ndarray integrand or a :class:`_FoldedIntegrand`."""
    if isinstance(integrand, _FoldedIntegrand):
        return integrand.dot(weights)
    return _rows_dot(integrand, weights)


def _fold_restricted(grid, tw_grid, templates_src, c1, w1, c2, w2) -> _FoldedIntegrand:
    """Fold over ``templates_src (..., n_src)``: copies only the rows the grid reads."""
    lo = int(min(c1.min(), c2.min()))
    hi = int(max(c1.max(), c2.max())) + 1
    src_T = transpose_templates(templates_src[..., lo:hi])
    return _FoldedIntegrand(
        grid, tw_grid, src_T, templates_src.shape[:-1], c1, w1, c2, w2, origin=lo
    )


def fold_integrand(
    grid: np.ndarray, tw_grid: np.ndarray, wave_src: np.ndarray, templates_src: np.ndarray
) -> _FoldedIntegrand:
    """Folded form of ``_vectorized_interp(grid, wave_src, templates_src) * tw_grid``.

    Shapes: grid (m,), tw_grid (m,), wave_src (n_src,), templates_src (..., n_src).
    """
    c1, w1, c2, w2 = _interp_operator(grid, wave_src)
    return _fold_restricted(grid, tw_grid, templates_src, c1, w1, c2, w2)


def fold_integrand_T(
    grid: np.ndarray,
    tw_grid: np.ndarray,
    wave_src: np.ndarray,
    src_T: np.ndarray,
    lead_shape: tuple[int, ...],
) -> _FoldedIntegrand:
    """:func:`fold_integrand` on a pre-transposed layout (see :func:`transpose_templates`).

    ``src_T`` is the whole ``(n_src, n_templates)`` table, built once by the caller and
    read here by row view: no per-call copy.
    """
    c1, w1, c2, w2 = _interp_operator(grid, wave_src)
    return _FoldedIntegrand(grid, tw_grid, src_T, lead_shape, c1, w1, c2, w2)


def _edge_inside_grid(grid: np.ndarray, edge_aa: float) -> bool:
    """Whether the Lyman edge lies strictly inside the quadrature domain of ``grid``.

    The union grid is trimmed to the filter's support (#2817), so an edge below
    the support (every narrow band at z of a few tenths) is outside it. Inserting
    the zero-width edge pair there puts it in front of the grid, where the
    trapezoid integrates across the empty gap (#3268).
    """
    return grid.size > 1 and float(grid[0]) < edge_aa < float(grid[-1])


def _lyc_augmented_operator(
    grid, tw_grid, wave_src, filter_wave, filter_trans, edge_aa, convention
):
    """Edge-augmented grid, weights and interpolation operator of :func:`lyc_augment_fold`."""
    n_src = wave_src.shape[0]
    n_ion = int(np.sum(wave_src < edge_aa))
    c1, w1, c2, w2 = _interp_operator(grid, wave_src)
    if not (0 < n_ion < n_src):
        return grid, tw_grid, c1, w1, c2, w2

    idx_a = n_ion - 1
    idx_b = n_ion
    wave_a = float(wave_src[idx_a])
    wave_b = float(wave_src[idx_b])
    in_bracket = (grid >= wave_a) & (grid <= wave_b)
    step = np.where(grid < edge_aa, idx_a, idx_b)
    c1 = np.where(in_bracket, step, c1)
    c2 = np.where(in_bracket, step, c2)
    w1 = np.where(in_bracket, 1.0, w1)
    w2 = np.where(in_bracket, 0.0, w2)

    if not _edge_inside_grid(grid, edge_aa):
        # No step inside the integration domain (#3268): a pair at an edge outside
        # the trimmed union grid would sort in front of it, and the trapezoid would
        # draw a spurious ramp from the edge to the first node.
        return grid, tw_grid, c1, w1, c2, w2
    tw_edge = float(
        np.interp(edge_aa, filter_wave, filter_trans, left=0.0, right=0.0)
        * _filter_weight_np(np.array([edge_aa]), convention)[0]
    )
    all_x = np.concatenate([grid, [edge_aa, edge_aa]])
    all_tw = np.concatenate([tw_grid, [tw_edge, tw_edge]])
    all_c1 = np.concatenate([c1, [idx_a, idx_b]])
    all_c2 = np.concatenate([c2, [idx_a, idx_b]])
    all_w1 = np.concatenate([w1, [1.0, 1.0]])
    all_w2 = np.concatenate([w2, [0.0, 0.0]])
    order = np.argsort(all_x, kind="stable")
    return (
        all_x[order],
        all_tw[order],
        all_c1[order],
        all_w1[order],
        all_c2[order],
        all_w2[order],
    )


def lyc_augment_fold(
    grid: np.ndarray,
    tw_grid: np.ndarray,
    wave_src: np.ndarray,
    templates_src: np.ndarray,
    filter_wave: np.ndarray,
    filter_trans: np.ndarray,
    edge_aa: float,
    convention: FilterConvention,
) -> tuple[np.ndarray, _FoldedIntegrand, np.ndarray]:
    """Folded sibling of :func:`lyc_augment_grid_for_step`.

    Returns ``(grid_aug, folded, tw_grid_aug)`` where ``folded`` is the integrand
    of :func:`lyc_augment_grid_for_step` as a :class:`_FoldedIntegrand` on
    ``grid_aug``. The edge-aware resampling is still a linear map of each template
    row: a bracket node reads one SSP node with weight one (the ionizing or the
    non-ionizing bracket value), and the two zero-width edge nodes read those same
    two nodes. Same node order, same ``tw_grid_aug`` as the dense function.
    """
    g, tw, c1, w1, c2, w2 = _lyc_augmented_operator(
        grid, tw_grid, wave_src, filter_wave, filter_trans, edge_aa, convention
    )
    return g, _fold_restricted(g, tw, templates_src, c1, w1, c2, w2), tw


def lyc_augment_fold_T(
    grid: np.ndarray,
    tw_grid: np.ndarray,
    wave_src: np.ndarray,
    src_T: np.ndarray,
    lead_shape: tuple[int, ...],
    filter_wave: np.ndarray,
    filter_trans: np.ndarray,
    edge_aa: float,
    convention: FilterConvention,
) -> tuple[np.ndarray, _FoldedIntegrand, np.ndarray]:
    """:func:`lyc_augment_fold` on a pre-transposed template layout (no per-call copy)."""
    g, tw, c1, w1, c2, w2 = _lyc_augmented_operator(
        grid, tw_grid, wave_src, filter_wave, filter_trans, edge_aa, convention
    )
    return g, _FoldedIntegrand(g, tw, src_T, lead_shape, c1, w1, c2, w2), tw


def edge_split(integrand: np.ndarray, grid: np.ndarray, edge: float):
    """Split a quadrature at a wavelength: the part below it and the part above it.

    Both halves come from ONE cumulative trapezoid, so ``below + above`` is the
    whole integral and a template that does not reach across ``edge`` has
    EXACTLY zero in the half it does not touch. The caller therefore never has
    to recover a half as ``whole - other_half``: in a band wholly on one side of
    the edge that difference is two equal numbers and returns rounding noise,
    which is not zero and not the same in every compiled graph.

    Parameters
    ----------
    integrand : ndarray, shape (..., m)
        Integrand on ``grid`` [any units].
    grid : ndarray, shape (m,)
        Ascending quadrature nodes [Angstrom].
    edge : float
        Split wavelength, same frame as ``grid`` [Angstrom].

    Returns
    -------
    below, above : ndarray, shape (...)
        Integrals over ``grid <= edge`` and ``grid >= edge`` [integrand units x Angstrom].

    Notes
    -----
    **JIT-compatible**: no; build-time numpy.
    """
    folded = isinstance(integrand, _FoldedIntegrand)
    lead = integrand.lead_shape if folded else integrand.shape[:-1]
    if grid.size < 2:
        return np.zeros(lead), np.zeros(lead)
    if not np.any(grid < edge):
        return np.zeros(lead), _whole_band(integrand, grid)
    if int(np.searchsorted(grid, edge)) >= grid.size:
        return _whole_band(integrand, grid), np.zeros(lead)
    # The above-half weights are the whole-band minus the below-half weights on
    # the 1-D grid: identical floats on every segment wholly below the edge, so
    # those nodes weigh exactly zero and no row subtracts two integrals.
    cum_w = _cumtrapz_weights(grid, np.array([edge, grid[-1]]))
    halves = _integrand_dot(integrand, np.stack([cum_w[:, 0], cum_w[:, 1] - cum_w[:, 0]], axis=-1))
    return halves[..., 0], halves[..., 1]


def _whole_band(integrand, grid: np.ndarray) -> np.ndarray:
    """Plain trapezoid over ``grid`` of an ndarray or folded integrand."""
    if isinstance(integrand, _FoldedIntegrand):
        return integrand.trapezoid()
    return _np_trapezoid(integrand, grid, axis=-1)


def subband_edges(
    grid: np.ndarray,
    tw_grid: np.ndarray,
    n_subbands: int,
    lyc_edge_obs: float | None = None,
) -> np.ndarray:
    """Edges of the K equal-filter-mass sub-bands, observed frame [Angstrom].

    Parameters
    ----------
    grid : ndarray, shape (m,)
        Union quadrature grid, observed frame [Angstrom].
    tw_grid : ndarray, shape (m,)
        Transmission x filter weight on ``grid`` [dimensionless].
    n_subbands : int
        Number of sub-bands K.
    lyc_edge_obs : float or None, optional
        Observed-frame Lyman-limit wavelength forced in as an extra edge
        (see :func:`subband_quadrature`).

    Returns
    -------
    ndarray, shape (K+1,) or (K+2,)
        Sub-band edges, ``K+2`` wide when ``lyc_edge_obs`` is given.

    Notes
    -----
    **JIT-compatible**: no; build-time numpy precompute.
    """
    K = int(n_subbands)
    cum_w = _cumtrapz_rows(tw_grid, grid)
    edges = np.interp(np.linspace(0.0, cum_w[-1], K + 1), cum_w, grid)
    if lyc_edge_obs is not None:
        # Clamp into [grid[0], grid[-1]] before inserting: ``_interp_rows``
        # (used by ``subband_quadrature``) is NOT a clip-at-the-boundary
        # interpolator like ``np.interp`` (its docstring only covers in-domain
        # queries) -- for xq outside [x[0], x[-1]] it LINEARLY EXTRAPOLATES
        # using the nearest segment's slope, clamping only the segment INDEX,
        # not the query itself. An un-clamped forced edge outside the filter's own support (any
        # filter the Lyman limit does not straddle at this redshift, e.g.
        # every far-IR band) would then get a genuinely extrapolated
        # (wrong, generally nonzero) cumulative value at that edge instead
        # of the boundary's own value, breaking the "one zero-integral
        # chunk instead" guarantee below and, with it, flux conservation
        # (measured: up to 1.3e-3 relative on a 100 um filter). Clamping
        # here, not fixing ``_interp_rows`` itself, keeps every OTHER
        # caller of that helper (unrelated to this fix) untouched.
        clamped_edge = float(np.clip(lyc_edge_obs, grid[0], grid[-1]))
        edges = np.sort(np.concatenate([edges, [clamped_edge]]))
    return edges


def subband_quadrature(
    grid: np.ndarray,
    tw_grid: np.ndarray,
    integrand: np.ndarray | _FoldedIntegrand,
    denom: float,
    n_subbands: int,
    eff_wave_obs: float,
    lyc_edge_obs: float | None = None,
    with_numerator: bool = False,
) -> tuple[np.ndarray, ...]:
    r"""Sub-band weights and quadrature nodes for one filter (#1122).

    Splits the band into ``K`` sub-bands of equal filter mass and returns, per
    template, the filter integral restricted to each and the template's own
    flux-weighted centroid there:

    .. math::

        \Phi_k = \int_{\lambda_k}^{\lambda_{k+1}} L_\nu T w \,d\lambda
                 \Big/ \int T w \,d\lambda
        \qquad
        \bar\lambda_k = \frac{\int_k \lambda L_\nu T w \,d\lambda}
                             {\int_k L_\nu T w \,d\lambda}

    Both are attenuation-independent, so a multiplicative screen is applied at
    runtime as :math:`\sum_k \Phi_k A(\bar\lambda_k)`: an exact factorization.

    The single implementation, shared by the fixed-z (:func:`preintegrate_grid`)
    and free-z (ztable) precomputes so the two cannot drift.

    Parameters
    ----------
    grid : ndarray, shape (m,)
        Union quadrature grid, observed frame [Angstrom].
    tw_grid : ndarray, shape (m,)
        Transmission x filter weight on ``grid`` [dimensionless].
    integrand : ndarray, shape (..., m), or _FoldedIntegrand
        ``templates * tw_grid``; the thing whose band integral is wanted. A folded
        integrand (#2769) is read through its own node weights, never materialized.
    denom : float
        ``int tw dlambda``, the filter normalization.
    n_subbands : int
        Number of sub-bands K.
    eff_wave_obs : float
        Filter effective wavelength, observed frame: the node fallback where a
        template has no flux in a sub-band [Angstrom].
    lyc_edge_obs : float or None, optional
        Observed-frame Lyman-limit wavelength ``LYMAN_LIMIT_AA*(1+z)``
        (one Lyman edge, 911.76 A rest) [Angstrom]. When
        given, forced into the edge set as an extra edge (#2439, #2427, R1),
        turning K equal-filter-mass chunks into K+1: the equal-mass edges make
        an exact quadrature for a smooth multiplicative screen (#1122) but do
        not know about a PHYSICAL step at a fixed wavelength, so a chunk can
        straddle it and a per-chunk Lyman-continuum mask is then only
        approximate. Forcing the edge -- wherever it falls, clamped into
        ``[grid[0], grid[-1]]`` first so a value outside the filter's own
        support still lands exactly on a boundary rather than being fed to
        ``_interp_rows`` as an out-of-domain query (that helper extrapolates,
        it does not clip, for ``xq`` outside ``x``'s range) -- guarantees
        every chunk lies wholly on one side, so the mask becomes exact; a
        filter this band's break does not straddle gets one zero-integral
        chunk instead, keeping every filter's chunk count the same. ``None``
        (default) reproduces today's K-chunk partition bit-for-bit. Only for
        models with a live nebular Lyman-continuum mask -- pass ``None``
        otherwise so a model without that mask never sees a partition change.

    Returns
    -------
    phi : ndarray, shape (..., K) or (..., K+1)
        Sub-band filter integrals. Sums over the last axis to the full band
        integral. K+1-wide when ``lyc_edge_obs`` is given.
    nodes : ndarray, shape (..., K) or (..., K+1)
        Quadrature nodes, observed frame [Angstrom]. Same width as ``phi``.
    numerator : ndarray, same shape, only when ``with_numerator``
        The flux-weighted wavelength integral over each sub-band divided by the same
        filter normalization as ``phi``: ``int_k lambda L T w / denom`` [Angstrom].
        Linear in the template, so it is a table in its own right; ``nodes`` is the
        ratio ``numerator / phi`` (#3541).

    Raises
    ------
    AssertionError
        If the partition is not flux-conserving.

    Notes
    -----
    **JIT-compatible**: no; build-time numpy precompute.

    The partition is built from CUMULATIVE integrals interpolated at the edges.
    Selecting grid points inside each sub-band instead silently drops the
    fractional interval at every edge: the sub-integrals stop summing to the
    whole and the quadrature error then GROWS with K. Conservation is asserted.
    """
    edges = subband_edges(grid, tw_grid, n_subbands, lyc_edge_obs)
    # Chunk k's weights are the difference of the cumulative weights at its two
    # edges, taken on the 1-D weights, so no template row subtracts two large
    # cumulative integrals. The centroid numerator reuses them times lambda.
    n_chunks = edges.size - 1
    chunk_w = np.diff(_cumtrapz_weights(grid, edges), axis=-1)
    total_w = _cumtrapz_weights(grid, grid[-1:])
    sums = _integrand_dot(
        integrand, np.concatenate([chunk_w, grid[:, None] * chunk_w, total_w], -1)
    )
    i_k = sums[..., :n_chunks]
    l_k = sums[..., n_chunks : 2 * n_chunks]

    total = sums[..., -1]
    resid = np.abs(i_k.sum(axis=-1) - total)
    # Scaled by the magnitude of the summed terms, not by |total|: a signed integrand (the
    # native PCHIP slope across Z, #3541) can cancel to a total far below its terms, and the
    # rounding of those terms is then large relative to the total alone. For a positive flux
    # the two scales agree to rounding, so the check is unchanged there.
    scale = np.maximum(np.abs(i_k).sum(axis=-1), 1e-300)
    if not np.all(resid / scale < 1e-10):
        raise AssertionError(
            "sub-band partition is not flux-conserving (max relative residual "
            f"{float(np.max(resid / scale)):.3e}). The sub-band integrals must "
            "sum to the full filter integral."
        )

    # The node is the template's OWN flux-weighted centroid in the sub-band;
    # that is what makes the rule track the spectrum and converge as 1/K^2, and
    # it also makes the first moment vanish identically, so a Taylor term on top
    # would add exactly zero. Where a template has no flux the weight is zero, so
    # the node cannot change the result: but it is still fed through the dust
    # law, which goes as 1/lambda, so it must stay finite and positive.
    live = i_k != 0.0
    nodes = np.where(live, l_k / np.where(live, i_k, 1.0), eff_wave_obs)
    phi = i_k / np.maximum(denom, representable_denominator(1e-30))
    if with_numerator:
        # The numerator shares phi's clamped normalization; written inline so the
        # zero-hiding-clamp inventory sees this second division (#3541).
        return phi, nodes, l_k / np.maximum(denom, representable_denominator(1e-30))
    return phi, nodes


def lyc_augment_grid_for_step(
    grid: np.ndarray,
    tw_grid: np.ndarray,
    wave_src: np.ndarray,
    templates_src: np.ndarray,
    filter_wave: np.ndarray,
    filter_trans: np.ndarray,
    edge_aa: float,
    convention: FilterConvention,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Augment a union grid so an ORDINARY trapezoid integrates the Lyman step exactly.

    The raw (unmasked) template's near-discontinuous drop at the Lyman
    limit (the #537 "rectangle" feature every LyC-adjacent quantity in
    :mod:`tengri.components.lyc` shares) means the grid cell straddling
    ``edge_aa`` is not a linear ramp between ``templates_src``'s two
    bracketing nodes: it is a step. Two changes make an otherwise-unmodified
    consumer (plain ``trapezoid``, or :func:`subband_quadrature`'s
    cumulative-trapezoid-and-interpolate-at-the-cutoff machinery) integrate
    that step exactly, replacing the linear-ramp assumption that construction
    made (one Lyman edge, #2439/#2427/L3):

    1. **Resample templates edge-aware** onto every existing ``grid`` node
       inside the bracket cell: without this, a filter node that subdivides
       the bracket (the #2447-style scenario) would still see a blended
       (linearly-interpolated) value rather than the constant step value.
    2. **Insert ``edge_aa`` as a zero-width node pair**, tagged with the
       ionizing-side value first and the non-ionizing-side value second.
       Querying the resulting cumulative trapezoid via ordinary linear
       interpolation AT a point exactly coincident with a grid node (here,
       the first copy) resolves to that node's own exact cumulative value,
       not an average across the jump -- verified directly against
       :func:`_interp_rows`.

    Feeding the augmented ``(grid, integrand, tw_grid)`` into
    :func:`subband_quadrature` UNCHANGED (same signature, same K+1 chunking,
    same ``lyc_edge_obs`` argument) makes its own forced-boundary chunks
    exact too, which is what keeps a corrected sub-band sum equal to the
    correspondingly-corrected whole band
    (``test_r3c_corrected_subband_sum_matches_corrected_whole_band``):
    pairing an EXACT ionizing-side split with a whole band that is only
    approximate at the SAME bracket cell (or vice versa) leaves a
    several-1e-6 residual there, because ``NebularSEDComponent``'s
    ``per_age - (1 - fesc) * per_age_lyc`` correction is self-consistent
    only when both terms decompose the bracket the SAME way.

    Parameters
    ----------
    grid : ndarray, shape (m,)
        Union quadrature grid (``wave_src`` nodes + filter nodes), observed
        frame, ascending. [Angstrom]
    tw_grid : ndarray, shape (m,)
        Transmission x bandpass weight on ``grid``.
    wave_src : ndarray, shape (n_src,)
        Template's own (observed-frame) wavelength grid, ascending.
        [Angstrom]
    templates_src : ndarray, shape (..., n_src)
        Template luminosity on ``wave_src``.
    filter_wave : ndarray, shape (n_filt,)
        Filter wavelength grid, observed frame. [Angstrom]
    filter_trans : ndarray, shape (n_filt,)
        Filter transmission (dimensionless, 0-1).
    edge_aa : float
        Observed-frame Lyman limit, ``LYMAN_LIMIT_AA * (1+z)``. [Angstrom]
    convention : FilterConvention, optional
        Bandpass weight matching the whole-band integral's own convention.

    Returns
    -------
    grid_aug, integrand_aug, tw_grid_aug : tuple of ndarray
        ``grid_aug`` shape ``(m,)`` or ``(m+2,)``; ``integrand_aug`` shape
        ``(..., m)`` or ``(..., m+2)`` (``templates_src`` resampled onto
        ``grid_aug``, edge-aware, times ``tw_grid_aug``); ``tw_grid_aug``
        shape matching ``grid_aug``. Unaugmented (``m``-wide, ordinary
        interpolation) when ``edge_aa`` falls outside ``wave_src``'s domain
        (no bracket cell to fix).
    """
    n_src = wave_src.shape[0]
    n_ion = int(np.sum(wave_src < edge_aa))
    templates_on_grid = _vectorized_interp(grid, wave_src, templates_src)
    if not (0 < n_ion < n_src):
        return grid, templates_on_grid * tw_grid, tw_grid

    idx_a = n_ion - 1
    idx_b = n_ion
    wave_a = float(wave_src[idx_a])
    wave_b = float(wave_src[idx_b])
    y_a = templates_src[..., idx_a]
    y_b = templates_src[..., idx_b]

    in_bracket = (grid >= wave_a) & (grid <= wave_b)
    step_vals = np.where(grid < edge_aa, y_a[..., None], y_b[..., None])
    templates_edge_aware = np.where(in_bracket, step_vals, templates_on_grid)

    if not _edge_inside_grid(grid, edge_aa):
        # No step inside the integration domain (#3268): see _lyc_augmented_operator.
        return grid, templates_edge_aware * tw_grid, tw_grid
    tw_edge = float(
        np.interp(edge_aa, filter_wave, filter_trans, left=0.0, right=0.0)
        * _filter_weight_np(np.array([edge_aa]), convention)[0]
    )
    all_x = np.concatenate([grid, [edge_aa, edge_aa]])
    all_tw = np.concatenate([tw_grid, [tw_edge, tw_edge]])
    all_templates = np.concatenate([templates_edge_aware, np.stack([y_a, y_b], axis=-1)], axis=-1)
    order = np.argsort(all_x, kind="stable")
    grid_aug = all_x[order]
    tw_grid_aug = all_tw[order]
    integrand_aug = all_templates[..., order] * tw_grid_aug
    return grid_aug, integrand_aug, tw_grid_aug


@dataclasses.dataclass(frozen=True)
class PreintegratedGrid:
    """Template grid with wavelength dimension collapsed into filter integrals.

    Φ(*grid_dims, band) = ∫ L_ν(*grid_dims, λ) T_b(λ) λ dλ / ∫ T_b(λ) λ dλ

    Grid dimensions are opaque: the caller knows what they mean
    (e.g. (n_met, n_age) for SSP, (n_logU, n_Z) for CLOUDY).

    Parameters
    ----------
    phot : jnp.ndarray
        (*grid_dims, n_filters). Filter-integrated photometry.
    moment : jnp.ndarray or None
        (*grid_dims, n_filters). Taylor moment for dust correction,
        or None if not precomputed.
    subband_phot : jnp.ndarray or None
        (*grid_dims, n_filters, n_subbands). Filter integral restricted to
        each sub-band, or None. Sums over the sub-band axis to ``phot``.
    subband_waves : jnp.ndarray or None
        (*grid_dims, n_filters, n_subbands). Observed-frame quadrature node
        of each sub-band; the template's own flux-weighted centroid there,
        so it tracks the spectrum. [Ångström]
    subband_waves_rest : jnp.ndarray or None
        (*grid_dims, n_filters, n_subbands). Same nodes, rest frame. [Ångström]
    lyc_phot : jnp.ndarray or None
        (*grid_dims, n_filters) [erg/s/Hz, same units as ``phot``].
        Filter-integrated photometry restricted to rest-frame λ <
        ``LYMAN_LIMIT_AA`` (911.76 Å, one Lyman edge; Lyman continuum): the
        exact algebraic split ``phot = lyc_phot + (phot - lyc_phot)`` at the
        physical edge, step-model-exact (see
        :func:`lyc_augment_grid_for_step`). ``None`` unless
        ``lyc_gate=True`` (a live nebular Lyman-continuum mask, #2439,
        #2427): a model without one never computes or caches this. Used by
        :class:`~tengri.components.nebular.component.NebularSEDComponent` to
        apply the ``neb_fesc`` escape-fraction mask to the stellar
        photometric LUT the same way the dense path masks
        ``state.sed_intrinsic``.
    nolyc_phot : jnp.ndarray or None
        (*grid_dims, n_filters) [erg/s/Hz]. The other half of the same split:
        the integral over rest-frame λ >= LYMAN_LIMIT_AA (911.76 Ångström), taken from the same
        cumulative integral as ``lyc_phot`` so that ``lyc_phot + nolyc_phot`` is
        the band integral and a band wholly on one side of the edge has
        EXACTLY zero in the other half. The escape-fraction mask is then
        ``nolyc_phot + fesc * lyc_phot``: an addition, where the equivalent
        ``phot - (1 - fesc) * lyc_phot`` cancels two equal numbers in a band
        wholly below the edge and leaves rounding noise (~1e-16 of the band, and
        different noise in each compiled graph). ``None`` exactly when
        ``lyc_phot`` is.
    axes : tuple[jnp.ndarray, ...]
        One array per grid dimension, giving node coordinates.
    edges : tuple[jnp.ndarray, ...]
        Precomputed bin edges for triweight interpolation, one per axis.
    effective_wavelengths : jnp.ndarray
        (n_filters,) observed-frame effective wavelengths [Ångström].
    effective_wavelengths_rest : jnp.ndarray
        (n_filters,) rest-frame effective wavelengths [Ångström].
    log10_flux_scale : float
        ``log10`` of the geometric scaling factor (1+z) / (4π d_L²)
        [dex re cm⁻²]. Stored as a log because the linear factor is ~1e-57 and
        exactly ``0.0`` in float32 at every distance, so a stored linear scale is
        zeroed by the cast alone (#1859). Apply it with
        :func:`tengri.utils.scale.apply_log10_scale`.
    n_filters : int
        Number of filters.
    """

    phot: jnp.ndarray
    moment: jnp.ndarray | None
    axes: tuple[jnp.ndarray, ...]
    edges: tuple[jnp.ndarray, ...]
    effective_wavelengths: jnp.ndarray
    effective_wavelengths_rest: jnp.ndarray
    log10_flux_scale: float
    n_filters: int
    subband_phot: jnp.ndarray | None = None
    subband_waves: jnp.ndarray | None = None
    subband_waves_rest: jnp.ndarray | None = None
    lyc_phot: jnp.ndarray | None = None
    nolyc_phot: jnp.ndarray | None = None
    #: Rest-frame sub-band numerator ``subband_waves_rest * subband_phot`` taken from
    #: the quadrature's own ``int lambda L T w`` (not as that product), so it is linear
    #: in the template and can be read by its own native-slope sibling (#3541).
    subband_num_rest: jnp.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class PreintegratedLines:
    """Emission lines preintegrated through filters via point-sampling.

    A line at λ_line contributes T_b(λ_line_obs) × λ_line_obs / ∫ T_b(λ) λ dλ
    to filter b. This is exact; no numerical integration needed.

    Parameters
    ----------
    line_filter_weights : jnp.ndarray
        (n_lines, n_filters). Weight of each line in each filter.
    axes : tuple[jnp.ndarray, ...]
        Grid axes for luminosity interpolation (if grid-based).
    edges : tuple[jnp.ndarray, ...]
        Precomputed bin edges for triweight interpolation.
    """

    line_filter_weights: jnp.ndarray
    axes: tuple[jnp.ndarray, ...]
    edges: tuple[jnp.ndarray, ...]


def _vectorized_interp(
    xp_target: np.ndarray, xp_source: np.ndarray, yp_source: np.ndarray
) -> np.ndarray:
    """Vectorized linear interpolation: all grid points at once.

    Replaces the inner ``for ...: np.interp(...)`` loops with a single
    vectorized NumPy operation. Computes interpolation indices and weights
    once, then applies via fancy indexing.

    Parameters
    ----------
    xp_target : array, shape (n_target,)
        Target x-coordinates (e.g. filter wavelengths).
    xp_source : array, shape (n_source,)
        Source x-coordinates (must be sorted ascending).
    yp_source : array, shape (..., n_source)
        Source y-values. All leading dimensions are preserved;
        interpolation occurs only on the trailing axis.

    Returns
    -------
    array, shape (..., n_target)
        Interpolated values, with out-of-bounds set to 0.
    """
    n_source = len(xp_source)

    # Compute interpolation indices and fractional weights once
    idx = np.searchsorted(xp_source, xp_target) - 1
    idx = np.clip(idx, 0, n_source - 2)

    dx = xp_source[idx + 1] - xp_source[idx]
    # Guard against zero-width bins (shouldn't happen with sorted grids)
    dx = np.where(dx > 0, dx, 1.0)
    frac = (xp_target - xp_source[idx]) / dx

    # Vectorized gather: fancy indexing on the trailing dimension
    result = (1.0 - frac) * yp_source[..., idx] + frac * yp_source[..., idx + 1]

    # Zero out-of-bounds (left and right)
    oob = (xp_target < xp_source[0]) | (xp_target > xp_source[-1])
    result[..., oob] = 0.0

    return result


def filter_support_slice(grid: np.ndarray, filter_wave: np.ndarray) -> tuple[int, int]:
    """Index range of the union-grid nodes inside a filter's support (#2817).

    The one support rule every NumPy precompute band integral uses, matching the
    exact path ``lnu_filter_integral`` (which masks intervals whose midpoint lies
    outside ``[filter_wave[0], filter_wave[-1]]``). Both filter edges are nodes of
    ``grid``, so keeping exactly those nodes keeps exactly the intervals inside the
    support. A node kept past an edge would add the straddle ramp to the zero-filled
    transmission, which the exact path does not integrate.

    Parameters
    ----------
    grid : ndarray, shape (n_union,)
        Ascending union of SED nodes and filter nodes [Angstrom].
    filter_wave : ndarray, shape (n_filter,)
        Ascending filter nodes [Angstrom]; its ends define the support.

    Returns
    -------
    lo, hi : int
        ``grid[lo:hi]`` spans ``[filter_wave[0], filter_wave[-1]]``.

    Notes
    -----
    **JIT-compatible**: no (NumPy, build-time). The JAX exact path applies the same
    rule as a midpoint mask in ``tengri.observation.photometry._support_trapezoid``.
    """
    fw = np.asarray(filter_wave, dtype=np.float64)
    lo = int(np.searchsorted(grid, fw[0]))
    hi = int(np.searchsorted(grid, fw[-1], side="right"))
    return lo, hi


def preintegrate_grid(
    templates: np.ndarray,
    wave_rest: np.ndarray,
    filter_waves: list[np.ndarray],
    filter_trans: list[np.ndarray],
    redshift: float,
    dl_cm: float,
    axes: tuple[np.ndarray, ...] = (),
    taylor: bool = False,
    n_subbands: int = 0,
    energy_normalize: bool = False,
    *,
    convention: FilterConvention,
    lyc_gate: bool = False,
) -> PreintegratedGrid:
    """Precompute filter-integrated photometry from a template grid.

    Collapses the wavelength dimension of a template grid into filter
    integrals. Supports arbitrary grid dimensionality (e.g. 2D for SSP's
    (n_met, n_age), 3D for CLOUDY's (n_logU, n_Z, n_Q_H), etc.).

    The filter integration formula (photon-counting ``BESSELL`` default,
    weight ``w = 1/λ``; ``ENERGY`` uses ``w = 1/λ²``) matches
    :func:`tengri.observation.photometry.compute_flux_density`:
        Φ = ∫ L_ν(λ_obs) T_b(λ_obs) w(λ_obs) dλ / ∫ T_b(λ_obs) w(λ_obs) dλ

    When ``n_subbands=K > 0``, the same integral is also computed **restricted
    to each of K sub-bands** carrying equal filter mass, together with the
    template's own flux-weighted centroid in each:

    .. math::

        \\Phi_{k} = \\int_{\\lambda_k}^{\\lambda_{k+1}} L_\\nu T w \\,d\\lambda
                    \\Big/ \\int T w \\,d\\lambda
        \\qquad
        \\bar\\lambda_{k} = \\frac{\\int_{\\lambda_k}^{\\lambda_{k+1}}
            \\lambda L_\\nu T w \\,d\\lambda}
            {\\int_{\\lambda_k}^{\\lambda_{k+1}} L_\\nu T w \\,d\\lambda}

    Both are attenuation-independent, so a *multiplicative* screen A(λ) is
    then applied at runtime as a K-point quadrature, exactly factorized:

    .. math::

        \\int L_\\nu A T w \\,d\\lambda \\Big/ \\int T w \\,d\\lambda
        \\;\\approx\\; \\sum_k \\Phi_k \\, A(\\bar\\lambda_k)

    This supersedes ``taylor``. The Taylor form evaluates A at one point per
    filter and *extrapolates* linearly away from it, which diverges where the
    attenuation curve steepens (GALEX FUV: +45 % at z=0.05 rising to +215 % at
    z=1). The quadrature *evaluates* A instead of extrapolating it and converges
    as 1/K²: K=3 holds ≲1.2 % in FUV, K=5 ≲0.5 %. See #1122.

    Only *multiplicative* transformations need this. Additive emitters (dust IR,
    radio, X-ray, AGN) factorize exactly through the rank-1/rank-K band response
    (#1107, #1117) and need no sub-bands.

    When ``taylor=True``, precomputes instead the first spectral moment:
        Ψ = ∫ L_ν(λ) (λ - λ_eff) T(λ) w(λ) dλ / ∫ T(λ) w(λ) dλ
    where ``λ_eff = ∫ λ T w dλ / ∫ T w dλ`` is the weight's first moment, so
    Ψ ≡ 0 for a flat template.

    Parameters
    ----------
    templates : ndarray
        Shape (*grid_dims, n_wave). Template luminosity L_ν [erg/s/Hz]
        in rest frame.
    wave_rest : ndarray
        Shape (n_wave,). Rest-frame wavelengths [Ångström].
    filter_waves : list[ndarray]
        Wavelength grid per filter [Ångström], observed frame.
    filter_trans : list[ndarray]
        Transmission curve per filter (relative, 0-1).
    redshift : float
        Source redshift.
    dl_cm : float
        Luminosity distance [cm].
    axes : tuple[ndarray, ...]
        One array per grid dimension. Used for runtime interpolation.
        If empty, runtime interpolation is disabled.
    taylor : bool
        If True, precompute first spectral moment tensor. Default False.
        Superseded by ``n_subbands``; see the equations above.
    n_subbands : int
        Number of equal-filter-mass sub-bands K for the multiplicative
        quadrature. ``0`` (default) disables it. K=3 is the recommended
        working point: it is *cheaper* than the Taylor moment at runtime
        (one tensor and an ``exp``, versus two tensors and a ``pow``) and
        ~40× more accurate in the rest-UV.
    energy_normalize : bool
        If True, normalize each template to unit bolometric luminosity
        ``∫ L_ν dν = 1`` before filter integration, so runtime
        ``L_absorbed * lookup(...)`` produces correctly scaled photometry.
        Inputs MUST be ``L_ν`` [erg/s/Hz]: historically this branch
        divided by ``∫ L_ν dλ`` (frequency–wavelength mismatch), which
        caused a wavelength-shape-dependent normalization error. Pass
        ``False`` if templates are already normalized at load time
        (Dale2014/Astrodust/BOSA/THEMIS); the divide is then an
        unnecessary round-trip. Default False.
    convention : FilterConvention
        Bandpass weight ``w(λ)``: ``BESSELL`` (default, photon-counting
        ``1/λ``, matches DSPS) or ``ENERGY`` (``1/λ²``, matches CIGALE). The
        precomputed LUT bakes the convention in, so it must match the
        convention used by the exact path at evaluation time.
    lyc_gate : bool
        Whether this model has a live nebular Lyman-continuum mask (a
        photoionized nebular backend whose ``neb_fesc`` is not pinned at
        exactly ``1.0``; #2439, #2427). Default False. When True: (1) the
        whole-band Lyman-continuum split ``lyc_phot`` is computed (else
        ``None``); (2) ``n_subbands`` sub-band quadrature, if requested, gets
        the forced physical edge described in :func:`subband_quadrature`
        (K -> K+1 chunks). A model without a live mask pays neither the
        compute nor the ~9% larger ztable cache entry, and its sub-band
        partition is bit-for-bit identical to before this gate existed.

    Returns
    -------
    PreintegratedGrid
        Precomputed grid with phot, moment, axes, edges, etc.
    """
    templates = np.asarray(templates)
    wave_rest = np.asarray(wave_rest)

    # Extract grid shape (everything except the trailing wavelength dimension)
    *grid_dims, n_wave = templates.shape

    # Flatten grid dimensions for vectorized processing
    # Shape: (n_grid_points, n_wave) where n_grid_points = prod(grid_dims)
    n_grid_points = int(np.prod(grid_dims)) if grid_dims else 1
    templates_flat = templates.reshape(n_grid_points, n_wave)

    # Normalize templates if requested (before integration).
    # Inputs are L_ν [erg/s/Hz]; bolometric luminosity is ∫ L_ν dν, NOT
    # ∫ L_ν dλ. Sort by ν ascending (i.e. λ descending) to keep the
    # trapezoid sign positive.
    if energy_normalize:
        nu = C_AA / wave_rest
        sort_idx = np.argsort(nu)
        nu_sorted = nu[sort_idx]
        bol_lum = np.zeros(n_grid_points)
        for i in range(n_grid_points):
            bol_lum[i] = _np_trapezoid(templates_flat[i][sort_idx], nu_sorted)
        bol_lum = np.where(bol_lum > 0, bol_lum, 1.0)
        templates_flat = templates_flat / bol_lum[:, None]

    return preintegrate_transposed(
        transpose_templates(templates_flat),
        tuple(grid_dims),
        wave_rest,
        filter_waves,
        filter_trans,
        redshift,
        dl_cm,
        axes=axes,
        taylor=taylor,
        n_subbands=n_subbands,
        convention=convention,
        lyc_gate=lyc_gate,
    )


def preintegrate_transposed(
    src_T: np.ndarray,
    grid_dims: tuple[int, ...],
    wave_rest: np.ndarray,
    filter_waves: list[np.ndarray],
    filter_trans: list[np.ndarray],
    redshift: float,
    dl_cm: float,
    axes: tuple[np.ndarray, ...] = (),
    taylor: bool = False,
    n_subbands: int = 0,
    *,
    convention: FilterConvention,
    lyc_gate: bool = False,
) -> PreintegratedGrid:
    """:func:`preintegrate_grid` on templates already in the transposed layout (#2769).

    ``src_T`` is ``(n_wave, n_grid_points)`` C-contiguous, the flattened grid
    ``templates.reshape(n_grid_points, n_wave).T`` (see :func:`transpose_templates`),
    with ``wave_rest`` its ``n_wave`` rest-frame nodes. ``grid_dims`` gives the leading
    shape of the result. Every other argument and the output are as
    :func:`preintegrate_grid`; the two agree to floating-point roundoff.
    """
    n_filters = len(filter_waves)
    n_grid_points = src_T.shape[1]
    wave_rest = np.asarray(wave_rest)

    # Redshift wavelengths to observed frame
    wave_obs = wave_rest * (1.0 + redshift)

    # Precompute filter-integrated photometry and moments on the union
    # quadrature grid: template nodes + filter nodes, with the smooth
    # transmission interpolated, never the template point-sampled at the
    # filter table's nodes (#960). Matches lnu_filter_integral so the LUT
    # and exact paths agree. λ_eff = ∫ λ T w dλ / ∫ T w dλ (weight first
    # moment, the self-consistent Taylor expansion center) is evaluated on
    # the SAME union grid so the moment Ψ vanishes for a flat template.
    eff_waves_obs = np.zeros(n_filters)
    phot_flat = np.zeros((n_grid_points, n_filters))
    lyc_phot_flat = np.zeros((n_grid_points, n_filters)) if lyc_gate else None
    nolyc_phot_flat = np.zeros((n_grid_points, n_filters)) if lyc_gate else None
    moment_flat = np.zeros((n_grid_points, n_filters)) if taylor else None
    K = int(n_subbands)
    K_sub = K + 1 if (K > 0 and lyc_gate) else K
    sub_phot = np.zeros((n_grid_points, n_filters, K_sub)) if K > 0 else None
    sub_waves = np.zeros((n_grid_points, n_filters, K_sub)) if K > 0 else None
    sub_num = np.zeros((n_grid_points, n_filters, K_sub)) if K > 0 else None

    for f_idx, (fw, ft) in enumerate(zip(filter_waves, filter_trans)):
        fw_np = np.asarray(fw, dtype=np.float64)
        ft_np = np.asarray(ft, dtype=np.float64)
        grid = np.sort(np.concatenate([wave_obs, fw_np]))
        # The filter integral runs over the filter's own support, [fw[0], fw[-1]],
        # and nothing outside it (#2817: no ramp across the straddle segment to the
        # zero-filled transmission). Both edges are nodes of the union grid, so
        # keeping exactly the nodes inside the support gives the same intervals
        # as ``lnu_filter_integral``; a node kept past an edge would add that ramp.
        lo, hi = filter_support_slice(grid, fw_np)
        grid = grid[lo:hi]
        trans_on_grid = np.interp(grid, fw_np, ft_np, left=0.0, right=0.0)
        tw_grid = trans_on_grid * _filter_weight_np(grid, convention)
        denom = _np_trapezoid(tw_grid, grid)
        eff_waves_obs[f_idx] = _np_trapezoid(tw_grid * grid, grid) / np.maximum(
            denom, representable_denominator(1e-30)
        )

        # Interpolate all templates onto the union grid
        # Shape: (n_grid_points, len(grid))
        # Folded (#2769): the interpolated template is never materialized; every
        # consumer below reads ``src_T`` through the fold's node weights.
        fold = fold_integrand_T(grid, tw_grid, wave_obs, src_T, (n_grid_points,))

        # Integrate: ∫ L_ν T w(λ) dλ   (w = 1/λ Bessell, 1/λ² energy)

        # One Lyman edge (#2439, #2427, L3): gated on lyc_gate (a live
        # nebular Lyman-continuum mask) -- a model without one never pays
        # this compute or the extra ztable cache size, and the whole-band
        # table stays bit-identical to the ordinary (unaugmented) path.
        # When live, ``lyc_augment_grid_for_step`` resamples templates
        # edge-aware and inserts the edge as a zero-width node pair, so the
        # WHOLE-band integral, the ionizing-only split, AND
        # ``subband_quadrature``'s own forced-boundary chunks are all exact
        # at the SAME bracket cell -- required for
        # ``NebularSEDComponent``'s ``per_age - (1-fesc)*per_age_lyc``
        # correction to stay self-consistent with the sub-band partition
        # (see :func:`lyc_augment_grid_for_step`).
        lyc_wave_obs = LYMAN_LIMIT_AA * (1.0 + redshift)
        if lyc_gate:
            grid_q, fold_q, tw_grid_q = lyc_augment_fold_T(
                grid,
                tw_grid,
                wave_obs,
                src_T,
                (n_grid_points,),
                fw_np,
                ft_np,
                lyc_wave_obs,
                convention,
            )
            denom_q = _np_trapezoid(tw_grid_q, grid_q)
            num = fold_q.trapezoid()
            # Both halves of the split from ONE cumulative integral on the
            # edge-augmented grid: the below half is the cumulative value at the
            # first copy of the zero-width edge pair (step-exact), the above half
            # is total - below, and a band wholly on one side has exactly zero in
            # the other half (no whole - other-half cancellation).
            lyc_num, above_num = edge_split(fold_q, grid_q, lyc_wave_obs)
            norm = np.maximum(denom_q, representable_denominator(1e-30))
            lyc_phot_flat[:, f_idx] = lyc_num / norm
            nolyc_phot_flat[:, f_idx] = above_num / norm
        else:
            grid_q, fold_q, tw_grid_q, denom_q = grid, fold, tw_grid, denom
            num = fold.trapezoid()
        phot_flat[:, f_idx] = num / np.maximum(denom_q, representable_denominator(1e-30))

        # Compute Taylor moment if requested
        if taylor:
            dlam = grid - eff_waves_obs[f_idx]
            num_moment = fold.trapezoid(dlam)
            moment_flat[:, f_idx] = num_moment / np.maximum(
                denom, representable_denominator(1e-30)
            )

        # Sub-band quadrature nodes and weights (#1122): the single
        # implementation, shared with the free-z ztable precompute so the two
        # cannot drift. ``lyc_edge_obs`` forces a chunk boundary at the
        # physical Lyman limit when this model has a live mask (R1); the
        # (possibly edge-augmented) ``grid_q``/``tw_grid_q``/``integrand_q``
        # keep its own chunks exact at that boundary too.
        if K > 0:
            sub_phot[:, f_idx, :], sub_waves[:, f_idx, :], sub_num[:, f_idx, :] = (
                subband_quadrature(
                    grid_q,
                    tw_grid_q,
                    fold_q,
                    denom_q,
                    K,
                    float(eff_waves_obs[f_idx]),
                    lyc_edge_obs=lyc_wave_obs if lyc_gate else None,
                    with_numerator=True,
                )
            )

    eff_waves_rest = eff_waves_obs / (1.0 + redshift)

    # Reshape back to original grid dimensions
    phot = jnp.array(phot_flat.reshape(*grid_dims, n_filters))
    lyc_phot = jnp.array(lyc_phot_flat.reshape(*grid_dims, n_filters)) if lyc_gate else None
    nolyc_phot = jnp.array(nolyc_phot_flat.reshape(*grid_dims, n_filters)) if lyc_gate else None
    moment = jnp.array(moment_flat.reshape(*grid_dims, n_filters)) if taylor else None
    if K > 0:
        sub_phot_j = jnp.array(sub_phot.reshape(*grid_dims, n_filters, K_sub))
        sub_waves_j = jnp.array(sub_waves.reshape(*grid_dims, n_filters, K_sub))
        sub_waves_rest_j = sub_waves_j / (1.0 + redshift)
        sub_num_rest_j = jnp.array(sub_num.reshape(*grid_dims, n_filters, K_sub)) / (
            1.0 + redshift
        )
    else:
        sub_phot_j = sub_waves_j = sub_waves_rest_j = sub_num_rest_j = None

    # Geometric factor, as a log10 offset. Not ``lnu_to_fnu`` + ``float()``:
    # under a surrounding jit trace ``dl_cm`` and ``redshift`` arrive as tracers
    # and ``float(traced)`` raises ``ConcretizationTypeError``. The shared helper
    # returns a Python-float-compatible scalar when inputs are concrete and a JAX
    # scalar when traced, and (unlike the linear form this replaced) survives
    # float32, where (1+z)/(4 pi d_L^2) is exactly 0.0 at every distance (#1859).
    log10_flux_scale = _log10_flux_scale(redshift, dl_cm)

    # Convert axes to JAX arrays and precompute edges
    axes_jax = tuple(jnp.asarray(ax) for ax in axes)
    edges_jax = tuple(edges_for_grid(ax) for ax in axes_jax)

    return PreintegratedGrid(
        phot=phot,
        moment=moment,
        axes=axes_jax,
        edges=edges_jax,
        effective_wavelengths=jnp.asarray(eff_waves_obs),
        effective_wavelengths_rest=jnp.asarray(eff_waves_rest),
        log10_flux_scale=log10_flux_scale,
        n_filters=n_filters,
        subband_phot=sub_phot_j,
        subband_waves=sub_waves_j,
        subband_waves_rest=sub_waves_rest_j,
        lyc_phot=lyc_phot,
        nolyc_phot=nolyc_phot,
        subband_num_rest=sub_num_rest_j,
    )


def preintegrate_lines(
    line_wavelengths: np.ndarray,
    filter_waves: list[np.ndarray],
    filter_trans: list[np.ndarray],
    redshift: float,
    axes: tuple[np.ndarray, ...] = (),
    *,
    convention: FilterConvention,
) -> PreintegratedLines:
    """Precompute emission line weights through filters.

    Each emission line at rest wavelength λ_line contributes to a filter
    via point-sampling of the filter transmission at the observed wavelength
    λ_line_obs = λ_line × (1 + z).

    The weight for line i in filter b mirrors the continuum convention
    (:func:`preintegrate_grid`) so line and continuum combine consistently:
        w_{ib} = T_b(λ_line_obs) × w(λ_line_obs) / ∫ T_b(λ) w(λ) dλ
    with ``w = 1/λ`` for ``BESSELL`` (default) and ``w = 1/λ²`` for ``ENERGY``.

    Parameters
    ----------
    line_wavelengths : ndarray
        Shape (n_lines,). Rest-frame wavelengths [Ångström].
    filter_waves : list[ndarray]
        Wavelength grid per filter [Ångström], observed frame.
    filter_trans : list[ndarray]
        Transmission curve per filter (relative, 0-1).
    redshift : float
        Source redshift.
    axes : tuple[ndarray, ...]
        Grid axes for interpolation (if the line fluxes are grid-based).
    convention : FilterConvention
        Bandpass weight; must match the continuum/exact path. Default
        ``BESSELL`` (``1/λ``).

    Returns
    -------
    PreintegratedLines
        Weights (n_lines, n_filters) and grid information.
    """
    from tengri.utils.band_projection import BandSpec, line_band_weights

    spec = BandSpec(
        filters=([np.asarray(fw) for fw in filter_waves], [np.asarray(ft) for ft in filter_trans]),
        convention=convention,
        n_subbands=None,
        lyc_gate=False,
    )
    line_filter_weights = np.asarray(
        line_band_weights(np.asarray(line_wavelengths), spec, redshift, per_hz=False),
        dtype=np.float64,
    )

    # Convert axes and precompute edges
    axes_jax = tuple(jnp.asarray(ax) for ax in axes)
    edges_jax = tuple(edges_for_grid(ax) for ax in axes_jax)

    return PreintegratedLines(
        line_filter_weights=jnp.asarray(line_filter_weights),
        axes=axes_jax,
        edges=edges_jax,
    )


def _tensor_contract(
    grid: jnp.ndarray,
    weights_per_axis: list[jnp.ndarray],
) -> jnp.ndarray:
    """Contract grid along leading axes with weight vectors.

    Each weight vector has shape (n_i,) and contracts along axis i.
    After each contraction, the next weight contracts along axis 0 of
    the reduced tensor.

    Parameters
    ----------
    grid : jnp.ndarray
        Shape (*grid_dims, n_trailing). Grid to contract.
    weights_per_axis : list[jnp.ndarray]
        One weight vector per grid dimension. w[i] has shape (grid_dims[i],).

    Returns
    -------
    jnp.ndarray
        Shape (n_trailing,) if grid was (*grid_dims, n_trailing).

    Notes
    -----
    JIT/grad/vmap safe.
    """
    result = grid
    for w in weights_per_axis:
        result = jnp.tensordot(w, result, axes=([0], [0]))
    return result


def _bracket_weights(x: jnp.ndarray, nodes: jnp.ndarray, populated: jnp.ndarray) -> jnp.ndarray:
    """Linear weights of ``x`` on the populated nodes that bracket it (#2575).

    Between a populated node below ``x`` and one above, the weights are the linear
    interpolant. With populated nodes on one side only, the nearest one is held
    (weight 1). With no populated node, every weight is zero.

    Parameters
    ----------
    x : jnp.ndarray, shape ()
        Query coordinate on this axis.
    nodes : jnp.ndarray, shape (n,)
        Strictly ascending node coordinates.
    populated : jnp.ndarray, shape (n,)
        Boolean, True where the node holds data.

    Returns
    -------
    jnp.ndarray, shape (n,)
        Weights summing to one when any node is populated, zero otherwise.

    Notes
    -----
    JIT/grad/vmap safe. Both divisions are guarded so the unselected branch never
    produces a NaN in the backward pass.
    """
    below = populated & (nodes <= x)
    above = populated & (nodes > x)
    has_lo = jnp.any(below)
    has_hi = jnp.any(above)
    lo = jnp.where(has_lo, jnp.max(jnp.where(below, nodes, -jnp.inf)), 0.0)
    hi = jnp.where(has_hi, jnp.min(jnp.where(above, nodes, jnp.inf)), 0.0)
    both = has_lo & has_hi
    span = jnp.where(both, hi - lo, 1.0)
    t = jnp.where(both, (x - lo) / span, jnp.where(has_hi, 1.0, 0.0))
    is_lo = (below & (nodes == lo)).astype(nodes.dtype)
    is_hi = (above & (nodes == hi)).astype(nodes.dtype)
    return (1.0 - t) * is_lo + t * is_hi


def _kernel_or_bracket(
    weights: jnp.ndarray, nodes: jnp.ndarray, x: jnp.ndarray, populated: jnp.ndarray
) -> jnp.ndarray:
    """Kernel weights where their support is populated, bracket weights otherwise.

    The kernel's own weights are used when every node with a nonzero kernel weight is
    populated. Otherwise the query is interpolated between the populated brackets.
    ``populated`` may carry leading batch dimensions; the decision is per row.
    """
    covered = jnp.all(populated | (weights == 0.0), axis=-1, keepdims=True)
    bracket = jax.vmap(lambda row: _bracket_weights(x, nodes, row))(
        populated.reshape(-1, populated.shape[-1])
    ).reshape(populated.shape)
    return jnp.where(covered, weights, bracket)


def _masked_contract(
    grid: jnp.ndarray,
    weights_per_axis: list[jnp.ndarray],
    population_mask: jnp.ndarray,
    axes: tuple[jnp.ndarray, ...],
    point: tuple,
) -> jnp.ndarray:
    """Contract a 3-D grid over populated cells, interpolating across masked gaps (#2575).

    The velocity axis is unmasked, so its kernel weights apply directly. On the B and
    density axes the query is resolved per row: where the kernel stencil reaches only
    populated nodes the kernel weights are used, and where it reaches a masked node the
    query is interpolated linearly between the populated brackets (edge-held when one
    side has none). A row with no populated cell carries no weight. Shape-only NaN is
    returned only when the mask holds no populated cell at all.

    Parameters
    ----------
    grid : jnp.ndarray
        Shape (n_v, n_b, n_density, n_trailing). Unpopulated cells may hold any value;
        they are excluded before contraction.
    weights_per_axis : list[jnp.ndarray]
        Kernel weights per axis, shapes (n_v,), (n_b,), (n_density,).
    population_mask : jnp.ndarray
        Shape (n_density, n_b), 1.0 populated / 0.0 unpopulated.
    axes : tuple[jnp.ndarray, ...]
        Node coordinates per axis (velocity, B, density).
    point : tuple
        Query coordinates (velocity, B, density).

    Returns
    -------
    jnp.ndarray
        Shape (n_trailing,). NaN when no cell is populated.

    Notes
    -----
    JIT/grad/vmap safe. The brackets use the physical node coordinates, so non-uniform
    axes are handled. Owner ruling 2026-10-09 (#2575): bracket interpolation supersedes
    the #2435 mask semantics.
    """
    n_axes = len(weights_per_axis)
    if n_axes != 3:
        raise ValueError(
            "population_mask expects a 3-D interpolation grid with leading dims "
            f"(n_v, n_b, n_density); got {n_axes} interpolation axes."
        )
    _, n_b, n_n = grid.shape[:3]
    n_density, n_b_mask = population_mask.shape
    if (n_b_mask, n_density) != (n_b, n_n):
        raise ValueError(
            f"population_mask shape {population_mask.shape} = (n_density, n_b) is "
            f"inconsistent with grid leading dims {grid.shape[:3]} = (n_v, n_b, n_density): "
            f"expected (n_b, n_density) = ({n_b}, {n_n})."
        )
    w_v, w_b, w_n = weights_per_axis
    populated = population_mask.T > 0.0  # (n_b, n_density)
    row_valid = jnp.any(populated, axis=1)  # (n_b,)

    # Density weights per B row: a (n_b, n_density).
    a = _kernel_or_bracket(jnp.broadcast_to(w_n, populated.shape), axes[2], point[2], populated)
    # B weights over rows that hold any data at this density.
    b_w = _kernel_or_bracket(w_b, axes[1], point[1], row_valid)

    grid_m = jnp.where(populated.reshape((1, n_b, n_n) + (1,) * (grid.ndim - 3)), grid, 0.0)
    x_b = jnp.einsum("vbn...,bn->vb...", grid_m, a)
    y = jnp.tensordot(b_w, x_b, axes=([0], [1]))
    out = jnp.tensordot(w_v, y, axes=([0], [0]))
    return jnp.where(jnp.any(populated), out, jnp.nan)


@functools.partial(jax.jit, static_argnames=("index_space_interp",))
def interp_nd_triweight(
    grid: jnp.ndarray,
    axes: tuple[jnp.ndarray, ...],
    edges: tuple[jnp.ndarray, ...],
    point: tuple,
    scatters: tuple | None = None,
    index_space_interp: bool | None = None,
    on_out_of_grid: str = "clamp",
    population_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """N-dimensional smooth interpolation via triweight kernel.

    Interpolates a grid over all dimensions using the triweight kernel
    (Hearin et al. 2023). Returns C²-continuous gradients, critical for
    gradient-based inference.

    The grid can have any shape; the trailing dimension is preserved.
    For example, a shape (*grid_dims, n_filters) returns shape (n_filters).

    Parameters
    ----------
    grid : jnp.ndarray
        Shape (*grid_dims, ...). Grid to interpolate. All leading dimensions
        are interpolation axes; trailing dimensions are preserved.
    axes : tuple[jnp.ndarray, ...]
        One axis per interpolation dimension. axes[i] has shape (grid_dims[i],).
    edges : tuple[jnp.ndarray, ...]
        Precomputed bin edges from edges_for_grid(), one per axis.
    point : tuple
        Query point coordinates. point[i] is a scalar on axis i.
    scatters : tuple or None
        Kernel bandwidths per axis. If None, uses 0.5 * (axis[i+1] - axis[i])
        for each axis (half grid spacing). Recommended for smooth inference.
    index_space_interp : bool or None
        Whether to use index-space interpolation for non-uniform axes.
        Passed through to :func:`compute_grid_weights`. See its documentation
        for details. Default None (see compute_grid_weights).
    on_out_of_grid : str
        Behavior when any dimension's triweight kernel integrates to zero
        (query entirely outside grid bounds on that axis). Default ``"clamp"``
        (clip to edge value, zero gradient outside). See :func:`compute_grid_weights`
        for alternatives. Issue #895.
    population_mask : jnp.ndarray or None
        Optional 2D population mask shape (n_density, n_b) with 1.0 for
        populated cells and 0.0 for unpopulated. Only for 3-D grids whose
        leading dims are (velocity, B-field, density); an inconsistent shape
        raises ``ValueError``. Along the B and density axes a query whose
        kernel stencil reaches a masked cell is interpolated linearly between
        the populated nodes that bracket it, and a query with populated cells
        on one side only holds the nearest populated node (#2575). NaN is
        returned only when the mask holds no populated cell at all. Default
        None (no masking; the contraction is bit-identical to a build without
        this argument).

    Returns
    -------
    jnp.ndarray
        Interpolated value(s). Shape is (...,) where (...) is the trailing
        dimensions of grid (all after the interpolation axes).

    Notes
    -----
    The triweight kernel integrates the CDF between bin edges, giving
    smooth weights that transition across grid nodes. This is superior to
    piecewise-linear interpolation, which has discontinuous first derivatives.

    **Non-uniform axis handling (I6, #1851)**: For explicitly non-uniform grids
    (e.g. Fritz tau, Nenkova tau), pass ``index_space_interp=True`` to use the
    corrected index-space path. This eliminates the nearest-neighbor degeneracy
    and produces smooth gradients throughout the grid range. The interpolant is
    C2 within intervals and C0 at nodes where adjacent spacings differ.

    **Population masking (#2066, #2435, #2575)**: Pass ``population_mask`` to
    interpolate a zero-filled sparse grid over its populated cells. Zeroing
    unpopulated cells without renormalizing leaves kernel weights that still
    sum to one over the whole axis, so every value is scaled by the populated
    weight fraction; that was #2435 (Hb-normalized MAPPINGS line ratios read
    0.7135 instead of 1.0). The masked path therefore never mixes an unpopulated
    cell into the result. Where the kernel stencil on the B or density axis
    reaches only populated nodes, the kernel weights apply. Where it reaches a
    masked node, the query is interpolated between the populated brackets
    (#2575), so a query between two populated nodes across a gap returns their
    linear interpolant, and a query with populated cells on one side holds the
    nearest one. NaN is returned only when no cell is populated. The velocity
    axis is unmasked and always uses its kernel weights.
    """
    n_dims = len(axes)

    # Compute scatters if not provided
    if scatters is None:
        scatters_computed = []
        for ax in axes:
            dax = ax[1] - ax[0]  # First spacing (assumes uniform)
            scatters_computed.append(0.5 * dax)
        scatters = tuple(scatters_computed)

    # Compute weights along each axis
    weights_per_axis = []
    for i in range(n_dims):
        w = compute_grid_weights(
            point[i],
            axes[i],
            scatter=scatters[i],
            edges=edges[i],
            index_space_interp=index_space_interp,
            on_out_of_grid=on_out_of_grid,
        )
        weights_per_axis.append(w)

    if population_mask is None:
        return _tensor_contract(grid, weights_per_axis)
    return _masked_contract(grid, weights_per_axis, population_mask, axes, point)


def _bcast_axis0(vec: jnp.ndarray, ndim: int) -> jnp.ndarray:
    """Reshape a length-k vector to broadcast against an array's leading axis."""
    return vec.reshape((vec.shape[0],) + (1,) * (ndim - 1))


# Each width is a relative width of a smoothstep in a dimensionless ratio,
# not a tolerance on values.
_PCHIP_GATE_WIDTH_INTERIOR = 1e-4  # secant-ratio gate: small/big secant
_PCHIP_GATE_WIDTH_EDGE = 5e-4  # edge slope in units of the boundary secant
_PCHIP_GATE_WIDTH_ANGLE = 1e-4  # bounded cosine-like angle between the unconstrained edge
# slope d and the boundary secant m0; zero when they point
# opposite ways


def _inverse_scale(*arrays: jnp.ndarray) -> jnp.ndarray:
    """Reciprocal of the largest ``|a|`` of the arrays (1 where that is not finite and normal).

    Multiplying the arrays by it brings the largest into (0, 1] at any data scale, so
    ratios, products and the harmonic mean are formed on O(1) numbers whatever the
    unit of the table (a column of SED values around 1e-35 is not zeroed by an
    absolute floor). The maximum is stop-gradiented: a constant for autodiff, so the
    normalization never adds a kink to the gradient. (``jnp.frexp`` would give an exact
    power of two but its batching rule mis-shapes the exponent under ``vmap``.)
    """
    s = jnp.abs(arrays[0])
    for a in arrays[1:]:
        s = jnp.maximum(s, jnp.abs(a))
    s = jax.lax.stop_gradient(s)
    ok = (s >= jnp.finfo(s.dtype).tiny) & jnp.isfinite(s)
    return jnp.where(ok, 1.0 / jnp.where(ok, s, 1.0), 1.0)


def _smoothstep(u: jnp.ndarray) -> jnp.ndarray:
    """Cubic smoothstep on ``[0, 1]``; zero derivative at both ends."""
    # The clip is the definition of a smoothstep (0 below the gate, 1 above it), not a
    # guard: ``u`` is a ratio over a gate width and is out of [0, 1] by design.
    c = jnp.clip(u, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def _smooth_interior_slope(
    w1: jnp.ndarray, w2: jnp.ndarray, d_left: jnp.ndarray, d_right: jnp.ndarray
) -> jnp.ndarray:
    """Shared interior-tangent implementation: smoothed Fritsch-Carlson interior tangent.

    Parameters
    ----------
    w1, w2 : jnp.ndarray
        Already-broadcast weights (2*h_next+h_prev and h_next+2*h_prev).
    d_left, d_right : jnp.ndarray
        Secants from the node to its left and right neighbors.

    Returns
    -------
    jnp.ndarray
        Interior tangent, zero where secants change sign or are degenerate.

    Notes
    -----
    Every comparison is dimensionless: both secants are first rescaled by
    the reciprocal of the larger magnitude (:func:`_inverse_scale`), which brings
    the larger magnitude to 1, so a column of tiny values (SED units, e.g. 1e-35)
    gets the same gated tangent as the same column at unit scale, in float32 as
    well as float64. The one dtype constant is ``eps**2`` on the normalized
    ratio ``r``: below it the gate smoothstep is under 1e-20 of the tangent, and
    the guard keeps ``w1/ln`` finite in forward and reverse mode.
    """
    # Monotonicity: both secants share the same strict sign (sign tests on the
    # unscaled values, so they cannot be affected by the rescale).
    mono = ((d_left > 0.0) & (d_right > 0.0)) | ((d_left < 0.0) & (d_right < 0.0))
    # Rescale both secants by the same factor: their ratio and the harmonic mean
    # are then computed on numbers in (0, 1] at any data scale, and the result
    # is scaled back.
    inv = _inverse_scale(d_left, d_right)
    ln = d_left * inv
    rn = d_right * inv
    # Gate on the dimensionless ratio small / big over the interior gate width.
    big = jnp.maximum(jnp.abs(ln), jnp.abs(rn))
    small = jnp.minimum(jnp.abs(ln), jnp.abs(rn))
    r = jnp.where(mono, small / jnp.where(big > 0.0, big, 1.0), 0.0)
    # eps**2 is the one dtype constant in these gates: for r at or below it the
    # gate smoothstep(r / width) contributes under 1e-20 of the tangent, and
    # switching the tangent off there keeps w1/ln + w2/rn bounded in the reverse
    # pass (one secant up to ~eps^-2 times the other).
    act = mono & (r > jnp.finfo(r.dtype).eps ** 2)
    # Safe denominators: where the gate is inactive, replace secants with 1.0
    # so w1/ln_safe + w2/rn_safe = w1 + w2 > 0 and the reverse pass stays
    # finite (no 0*inf = NaN).
    ln_s = jnp.where(act, ln, 1.0)
    rn_s = jnp.where(act, rn, 1.0)
    # Weighted harmonic mean of the bracketing secants, in rescaled units.
    harmonic_n = (w1 + w2) / (w1 / ln_s + w2 / rn_s)
    interior_n = jnp.where(act, harmonic_n * _smoothstep(r / _PCHIP_GATE_WIDTH_INTERIOR), 0.0)
    return interior_n / inv


def _smooth_edge_slope(
    h0: jnp.ndarray, h1: jnp.ndarray, m0: jnp.ndarray, m1: jnp.ndarray, *, fence: bool = False
) -> jnp.ndarray:
    """Shape-preserving one-sided endpoint slope (smoothed Fritsch & Carlson 1980).

    The original limiter of Fritsch & Carlson (1980) zeroes the slope at a local
    extremum and caps it at 3x the boundary secant; both switches are hard, so
    the gradient of the interpolant jumps when the data cross one. This is an
    approximation of that limiter: each switch is replaced by a cubic smoothstep
    over a relative width (``_PCHIP_GATE_WIDTH_EDGE`` in units of the boundary
    secant; ``_PCHIP_GATE_WIDTH_ANGLE`` smooths the extremum/cap switch through
    m0 = 0 and is the same gate in float32 and float64). The slope is then
    C1 in the data, and differs from SciPy's ``PchipInterpolator`` ``_edge_case``
    only inside the gate bands (it supplies the derivative alone, see
    :func:`_with_smooth_gradient`). ``h0, h1`` are the two boundary interval widths
    (scalars); ``m0, m1`` are the corresponding secant slopes (arrays).
    ``fence=True`` keeps the two products apart under jit, so a jitted program
    returns the eager bits (XLA otherwise contracts the canceling difference
    into an FMA, which moves the slope by about 1e-13 relative).

    Every comparison is dimensionless: ``d`` and ``m0`` are rescaled by
    the reciprocal of the larger magnitude (:func:`_inverse_scale`), so the extremum, cap and
    angle gates see the same numbers for a column of SED-scale values (1e-35)
    as at unit scale, in float32 as well as float64. The ratio ``r`` is clipped
    to +-1e6, which both bounds the gate arguments and turns an
    overflow-to-inf ratio into +-1e6, so no separate isfinite guard is needed.
    """
    p = (2.0 * h0 + h1) * m0
    q = h0 * m1
    if fence:
        p, q = jax.lax.optimization_barrier((p, q))
    d = (p - q) / (h0 + h1)
    inv = _inverse_scale(d, m0)
    dn = d * inv
    mn = m0 * inv
    live = mn != 0.0  # a zero boundary secant is the only dead case
    # d in units of m0. Beyond +-1e6 every gate below is saturated (r <= 0 gives 0, r >= 3
    # gives the 3x cap), so the clip changes no result; it only keeps an overflow to inf out
    # of the arithmetic.
    r = jnp.clip(dn / jnp.where(live, mn, 1.0), -1e6, 1e6)
    g_lo = r * _smoothstep(r / _PCHIP_GATE_WIDTH_EDGE)
    g_hi = 3.0 - (3.0 - g_lo) * _smoothstep((3.0 - g_lo) / _PCHIP_GATE_WIDTH_EDGE)
    den = dn * dn + mn * mn
    den_ok = den > 0.0
    c = jnp.where(
        den_ok, dn * mn / jnp.where(den_ok, den, 1.0), 0.0
    )  # c is defined as 0 where both d and m0 vanish; inv cancels in it
    w = _smoothstep(c / _PCHIP_GATE_WIDTH_ANGLE)
    return jnp.where(live, m0 * g_hi * w, 0.0)


# The smooth gates above never set a value: the public tangents below return the hard
# SciPy limiter and borrow only the derivative of the smooth one (#3434 keeps reads
# SciPy-exact; #4154 keeps the gradient continuous).
def _hard_interior_slope(w1, w2, d_left, d_right):
    """SciPy's interior tangent (weighted harmonic mean, zero unless the secants share a sign).

    Evaluated on secants rescaled by their larger magnitude, so the value is the same at any
    data scale; the double ``where`` keeps the reverse pass finite.
    """
    inv = _inverse_scale(d_left, d_right)
    ln0 = d_left * inv
    rn0 = d_right * inv
    # The sign test is made on the rescaled secants, the numbers the harmonic mean is formed
    # from: a denormal secant that the backend flushes to zero in the rescale is then also
    # "not monotone" here, instead of dividing by a signed zero (inf - inf).
    mono = ((ln0 > 0.0) & (rn0 > 0.0)) | ((ln0 < 0.0) & (rn0 < 0.0))
    ln = jnp.where(mono, ln0, 1.0)
    rn = jnp.where(mono, rn0, 1.0)
    harmonic_n = (w1 + w2) / (w1 / ln + w2 / rn)
    return jnp.where(mono, harmonic_n, 0.0) / inv


def _hard_edge_slope(h0, h1, m0, m1, fence=False):
    """SciPy's one-sided endpoint slope: zero at an extremum, 3x the boundary secant at the cap."""
    p = (2.0 * h0 + h1) * m0
    q = h0 * m1
    if fence:
        p, q = jax.lax.optimization_barrier((p, q))
    d = (p - q) / (h0 + h1)
    inv = _inverse_scale(d, m0)
    dn, mn, m1n = d * inv, m0 * inv, m1 * inv
    opposite = ((mn > 0.0) & (m1n < 0.0)) | ((mn < 0.0) & (m1n > 0.0))
    capped = opposite & (jnp.abs(dn) > 3.0 * jnp.abs(mn))
    same_side = ((dn > 0.0) & (mn > 0.0)) | ((dn < 0.0) & (mn < 0.0))
    return jnp.where(same_side, jnp.where(capped, 3.0 * m0, d), 0.0)


def _with_smooth_gradient(hard, smooth):
    """``hard`` in value, the gradient of ``smooth`` (the gates only shape the derivative)."""

    @jax.custom_jvp
    def f(*args):
        return hard(*args)

    @f.defjvp
    def f_jvp(primals, tangents):
        return hard(*primals), jax.jvp(smooth, primals, tangents)[1]

    return f


_pchip_interior_slope = _with_smooth_gradient(_hard_interior_slope, _smooth_interior_slope)
_edge_slope_fenced = _with_smooth_gradient(
    lambda h0, h1, m0, m1: _hard_edge_slope(h0, h1, m0, m1, True),
    lambda h0, h1, m0, m1: _smooth_edge_slope(h0, h1, m0, m1, fence=True),
)
_edge_slope_plain = _with_smooth_gradient(
    lambda h0, h1, m0, m1: _hard_edge_slope(h0, h1, m0, m1, False),
    lambda h0, h1, m0, m1: _smooth_edge_slope(h0, h1, m0, m1, fence=False),
)


def _pchip_edge_slope(h0, h1, m0, m1, *, fence: bool = False):
    """Endpoint slope: SciPy's value, smoothed-gate gradient."""
    return (_edge_slope_fenced if fence else _edge_slope_plain)(h0, h1, m0, m1)


def _pchip_slopes(x: jnp.ndarray, y: jnp.ndarray, *, fence: bool = False) -> jnp.ndarray:
    """Monotone Hermite slopes at each node (Fritsch & Carlson 1980).

    Parameters
    ----------
    x : jnp.ndarray, shape (n,)
        Strictly ascending node coordinates.
    y : jnp.ndarray, shape (n, *rest)
        Node values; interpolation is over the leading axis.
    fence : bool, optional
        Keep the endpoint products apart under jit (see :func:`_pchip_edge_slope`).

    Returns
    -------
    jnp.ndarray, shape (n, *rest)
        Per-node tangents that make the piecewise cubic monotone (no overshoot)
        on monotone data and C¹ in the query coordinate. The **values** are
        SciPy's ``PchipInterpolator`` tangents (the hard Fritsch & Carlson (1980)
        limiter). The **derivative with respect to the data** is that of a smoothed
        limiter, so it does not jump when the data cross a switch: each hard switch
        is replaced by a smoothstep and the tangent of the read is the jvp of the
        smoothed version (:func:`_with_smooth_gradient`). The two differ only inside
        the gate bands: interior secant ratio ``small / big`` below
        ``_PCHIP_GATE_WIDTH_INTERIOR``, edge slope within ``_PCHIP_GATE_WIDTH_EDGE``
        (in units of the boundary secant) of zero or of the 3x cap, and the angle
        gate ``_PCHIP_GATE_WIDTH_ANGLE``. There the gradient is that of the smooth
        surrogate, not of the hard value.
    """
    h = jnp.diff(x)  # (n-1,)
    delta = jnp.diff(y, axis=0) / _bcast_axis0(h, y.ndim)  # (n-1, *rest)
    if x.shape[0] == 2:
        # Two nodes: the only monotone cubic is the secant line.
        return jnp.broadcast_to(delta, y.shape)

    h_prev = h[:-1]  # (n-2,)
    h_next = h[1:]  # (n-2,)
    d_left = delta[:-1]  # (n-2, *rest)
    d_right = delta[1:]  # (n-2, *rest)

    w1 = _bcast_axis0(2.0 * h_next + h_prev, y.ndim)
    w2 = _bcast_axis0(h_next + 2.0 * h_prev, y.ndim)

    interior = _pchip_interior_slope(w1, w2, d_left, d_right)  # (n-2, *rest)

    first = _pchip_edge_slope(h[0], h[1], delta[0], delta[1], fence=fence)
    last = _pchip_edge_slope(h[-1], h[-2], delta[-1], delta[-2], fence=fence)

    return jnp.concatenate([first[None], interior, last[None]], axis=0)


def extrapolation_band(x):
    """Outer bound of the numerical-gap band past a table: half an end spacing out.

    ``extrapolate=True`` continues an edge cell only across this band. A query
    past it is held at the band edge, so an overhang that is not a numerical gap
    (more than half a node spacing) is never extrapolated into.

    Parameters
    ----------
    x : array_like, shape (n,)
        Strictly ascending node coordinates, ``n >= 2``.

    Returns
    -------
    lo, hi : float
        ``x[0] - (x[1] - x[0]) / 2`` and ``x[-1] + (x[-1] - x[-2]) / 2``.
    """
    return x[0] - 0.5 * (x[1] - x[0]), x[-1] + 0.5 * (x[-1] - x[-2])


def _clamp_to_hull(xq, lo, hi):
    """Hold ``xq`` at the node hull ``[lo, hi]`` with a derivative of 1 on the closed hull.

    Outside the hull the value is held at the edge node (derivative 0), exactly
    as ``jnp.clip`` does. Unlike ``jnp.clip``, the derivative is NOT halved on
    the boundary itself: ``jnp.clip`` splits the tie at ``xq == lo`` or
    ``xq == hi`` between the clamp and the identity, so a parameter sitting
    exactly on an outermost node lost half its gradient there.
    """
    return jnp.where(xq < lo, lo, jnp.where(xq > hi, hi, xq))


def _pchip_eval_axis0(x: jnp.ndarray, y: jnp.ndarray, xq, *, extrapolate: bool = False):
    """Evaluate the monotone-cubic interpolant at ``xq`` over axis 0.

    ``extrapolate=False`` (the default, and what the tensor-product path uses)
    clamps queries to ``[x[0], x[-1]]``, so outside the table the value is held
    at the boundary node. ``extrapolate=True`` lets the edge cubic continue past
    the end nodes, which is what the ProSpect ``spline`` SFH relies on.
    """
    n = x.shape[0]
    slopes = _pchip_slopes(x, y)

    # ``jnp.clip`` splits its tie gradient 1/2 at each bound, which halves the
    # derivative at a boundary node. Clamping with ``where`` keeps the full
    # one-sided slope there and still returns zero outside the table.
    if extrapolate:
        xq_c = xq
    else:
        xq_c = jnp.where(xq < x[0], x[0], jnp.where(xq > x[-1], x[-1], xq))
    i = jnp.clip(jnp.searchsorted(x, xq_c) - 1, 0, n - 2)
    xi = x[i]
    h = x[i + 1] - xi
    t = (xq_c - xi) / h
    t2 = t * t
    t3 = t2 * t

    # Cubic Hermite basis functions.
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2

    return h00 * y[i] + h10 * h * slopes[i] + h01 * y[i + 1] + h11 * h * slopes[i + 1]


def _linear_eval_axis0(x: jnp.ndarray, y: jnp.ndarray, xq) -> jnp.ndarray:
    """Evaluate the piecewise-linear interpolant at scalar ``xq`` over axis 0.

    C0, not C1: which is the point. Where the tabulated function has a genuine
    kink and a knot sits on it, a cubic's two-sided slope estimate straddles the
    corner and degrades to O(h); linear interpolation has no slope to get wrong.
    """
    n = x.shape[0]
    xq_c = _clamp_to_hull(xq, x[0], x[-1])
    i = jnp.clip(jnp.searchsorted(x, xq_c) - 1, 0, n - 2)
    h = x[i + 1] - x[i]
    t = (xq_c - x[i]) / jnp.where(h > 0.0, h, 1.0)  # guard a degenerate cell
    return (1.0 - t) * y[i] + t * y[i + 1]


#: Per-axis evaluators selectable via ``interp_nd_pchip(..., kinds=...)``.
_EVAL_AXIS0 = {"pchip": _pchip_eval_axis0, "linear": _linear_eval_axis0}


def pchip_interp_1d(
    x: jnp.ndarray,
    y: jnp.ndarray,
    xq: jnp.ndarray,
    *,
    extrapolate: bool = False,
) -> jnp.ndarray:
    """Monotone piecewise-cubic (PCHIP) interpolation of a 1-D table.

    The single 1-D PCHIP entry point for the package. Shape-preserving tangents
    follow Fritsch & Carlson (1980) [1]_ with SciPy's boundary rule, so the
    result matches :class:`scipy.interpolate.PchipInterpolator` to round-off,
    passes exactly through every node, and never overshoots on monotone data.

    Parameters
    ----------
    x : array_like, shape (n,)
        Strictly ascending node coordinates [any consistent unit].
    y : array_like, shape (n,)
        Node values [any unit].
    xq : array_like, shape (m,)
        Query coordinates, same unit as ``x``. Need not be sorted.
    extrapolate : bool, optional
        If ``False`` (default), queries outside ``[x[0], x[-1]]`` are clamped to
        the boundary node value. If ``True``, the edge cubic continues past the
        end nodes.

    Returns
    -------
    ndarray, shape (m,)
        Interpolated values [same unit as ``y``].

    Notes
    -----
    **JIT/grad/vmap compatible**: yes. Interior tangents are the *weighted*
    harmonic mean of the two bracketing secants,

    .. math::

        \\frac{w_0 + w_1}{w_0/\\delta_0 + w_1/\\delta_1}, \\quad
        w_0 = 2h_1 + h_0, \\quad w_1 = h_1 + 2h_0,

    where :math:`h_i` are the interval widths and :math:`\\delta_i` the secant
    slopes. The weights matter only on a **non-uniform** grid: dropping them
    reduces to the unweighted harmonic mean, which is a silent error wherever
    the nodes are not equally spaced.

    The division inputs are gated on the same monotonicity condition as the
    output (the "double ``where``" pattern). Gating only the output lets the
    denominator pass through zero on non-monotonic data, and the discarded
    ``inf`` then forms ``0 * inf = NaN`` in the reverse pass.

    References
    ----------
    .. [1] F. N. Fritsch and R. E. Carlson, "Monotone Piecewise Cubic
       Interpolation," SIAM J. Numer. Anal., 17(2), 238-246 (1980).
       https://doi.org/10.1137/0717021

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> x = jnp.array([0.0, 1.0, 2.0, 3.0])
    >>> y = jnp.array([0.0, 1.0, 3.0, 6.0])
    >>> pchip_interp_1d(x, y, jnp.array([0.0, 1.5, 3.0]))
    Array([0.        , 1.86666667, 6.        ], dtype=float64)
    """
    return _pchip_eval_axis0(x, y, xq, extrapolate=extrapolate)


def pchip_interp_local(
    x: jnp.ndarray, table, xq, *, reduce=None, extrapolate: bool = False
) -> jnp.ndarray:
    """Monotone cubic (PCHIP) read of one query off a table's leading axis, 4-node stencil.

    Gives the same value as :func:`pchip_interp_1d` applied column by column
    (clamped outside ``[x[0], x[-1]]`` unless ``extrapolate``) while touching only
    the four rows that bracket ``xq``: the tangents of the two bracketing nodes depend only on
    their neighbors, so the table is never contracted or differentiated
    whole. That keeps the cost of a read independent of the node count, which
    is what a free-redshift z-table of 250+ nodes needs.

    Parameters
    ----------
    x : array_like, shape (n,)
        Strictly ascending node coordinates, ``n >= 4``; need not be uniform.
    table : array_like, shape (n, ...) or tuple of such
        Node values; interpolation is over the leading axis. A tuple gives
        several tables sharing the axis, which ``reduce`` combines.
    xq : float
        Query coordinate, same unit as ``x``.
    reduce : callable, optional
        Applied to the four bracketing rows of each table (arrays of shape
        ``(4, ...)``) before the tangents are formed, and returning one array
        of shape ``(4, ...)``. It lets a caller contract axes that do not
        depend on ``x`` (population weights) first, so the cubic is formed on
        the contracted quantity actually consumed and costs nothing per
        contracted element. The interpolant is then the cubic of the reduced
        node values.
    extrapolate : bool, optional
        If ``False`` (default), ``xq`` is clamped to ``[x[0], x[-1]]`` and the
        value is held at the boundary node. If ``True``, the edge cubic continues
        past the end nodes, but only across the numerical-gap band of half an end
        spacing (:func:`extrapolation_band`); past that band the value is held at
        the band edge. Use it when the query's prior overhangs the table by a
        numerical gap. Nodes and interior values are identical either way.

    Returns
    -------
    ndarray, shape (...)
        Interpolant at ``xq``, exact at every node, :math:`C^1` in ``xq``.

    Notes
    -----
    **JIT/grad/vmap compatible**: yes. The stencil start is an integer and
    carries no tangent; the derivative flows through the Hermite basis and the
    tangents (Fritsch & Carlson 1980 [1]_, as in :func:`pchip_interp_1d`).

    References
    ----------
    .. [1] F. N. Fritsch and R. E. Carlson, "Monotone Piecewise Cubic
       Interpolation," SIAM J. Numer. Anal., 17(2), 238-246 (1980).
       https://doi.org/10.1137/0717021
    """
    n = x.shape[0]
    if n < 4:
        raise ValueError(f"pchip_interp_local needs at least 4 nodes, got {n}")
    if extrapolate:
        xq_c = _clamp_to_hull(xq, *extrapolation_band(x))
    else:
        xq_c = _clamp_to_hull(xq, x[0], x[-1])
    # Integer node indices: ``lax.clamp`` keeps them out of the float-floor guard
    # that ``jnp.clip(..., 0, ...)`` on a value would belong to.
    pos = jnp.searchsorted(x, xq_c) - 1
    i = jax.lax.clamp(jnp.zeros_like(pos), pos, jnp.full_like(pos, n - 2))
    start = jax.lax.clamp(jnp.zeros_like(i), i - 1, jnp.full_like(i, n - 4))
    xs = jax.lax.dynamic_slice_in_dim(x, start, 4, axis=0)
    tables = table if isinstance(table, tuple) else (table,)
    rows = tuple(jax.lax.dynamic_slice_in_dim(t, start, 4, axis=0) for t in tables)
    ys = reduce(*rows) if reduce is not None else rows[0]
    # The cubic is positively homogeneous in the node values (secants, the
    # harmonic-mean tangents and the endpoint caps all scale with y), so it is
    # formed on each column divided by its own stencil maximum and scaled back:
    # identical in exact arithmetic, value and gradient. Physical-unit tables sit
    # at ~1e-13 to 1e-24, where the harmonic mean's reverse pass would square a
    # ~1e21 reciprocal sum past float32's range and return NaN (#2749).
    scale = jax.lax.stop_gradient(jnp.max(jnp.abs(ys), axis=0))
    scale = jnp.where(scale > 0.0, scale, 1.0)
    ys = ys / scale
    jc = i - start  # the bracketing cell's lower node within the stencil
    slopes = _pchip_slopes(xs, ys)
    x0, x1 = xs[jc], xs[jc + 1]
    h = x1 - x0
    t = (xq_c - x0) / h
    t2 = t * t
    t3 = t2 * t
    return scale * (
        (2.0 * t3 - 3.0 * t2 + 1.0) * ys[jc]
        + (t3 - 2.0 * t2 + t) * h * slopes[jc]
        + (-2.0 * t3 + 3.0 * t2) * ys[jc + 1]
        + (t3 - t2) * h * slopes[jc + 1]
    )


def _pchip_options(axes, kinds, extrapolate):
    """Resolve and validate the per-axis ``kinds`` and ``extrapolate`` of a PCHIP read."""
    if kinds is None:
        kinds = ("pchip",) * len(axes)
    elif len(kinds) != len(axes):
        raise ValueError(f"kinds has {len(kinds)} entries but there are {len(axes)} axes")
    unknown = set(kinds) - set(_EVAL_AXIS0)
    if unknown:
        raise ValueError(f"unknown interpolation kind(s) {sorted(unknown)}; expected pchip/linear")
    if extrapolate is None:
        extrapolate = (False,) * len(axes)
    elif len(extrapolate) != len(axes):
        raise ValueError(
            f"extrapolate has {len(extrapolate)} entries but there are {len(axes)} axes"
        )
    if any(e and k == "linear" for e, k in zip(extrapolate, kinds, strict=True)):
        raise ValueError("extrapolate is only defined for pchip axes")

    return kinds, extrapolate


def interp_nd_pchip(
    grid: jnp.ndarray,
    axes: tuple[jnp.ndarray, ...],
    point: tuple,
    kinds: tuple[str, ...] | None = None,
    extrapolate: tuple[bool, ...] | None = None,
) -> jnp.ndarray:
    """N-dimensional node-exact monotone-cubic (PCHIP) interpolation.

    Unlike the triweight *smoother* (:func:`interp_nd_triweight`), this is an
    *interpolant*: it passes exactly through the tabulated nodes while keeping
    C¹-continuous gradients. The per-axis tangents use the Fritsch & Carlson
    (1980) shape-preserving (monotone) rule, so the cubic never overshoots,
    safe even on sparse, nearest-neighbor-filled grids where a natural cubic
    spline would ring. Applied separably as a tensor product, one axis at a
    time.

    Use this for tabulated libraries whose feature position (e.g. an SED peak
    wavelength) shifts sharply across the grid, where the triweight kernel's
    neighbor-averaging would smear the feature. The cost relative to triweight
    is that gradients are only C¹ (not C²).

    Parameters
    ----------
    grid : jnp.ndarray, shape (*grid_dims, *trailing)
        Values to interpolate. The leading ``len(axes)`` dimensions are the
        interpolation axes; all trailing dimensions are preserved.
    axes : tuple[jnp.ndarray, ...]
        One strictly-ascending coordinate vector per interpolation dimension;
        ``axes[i]`` has shape ``(grid_dims[i],)``.
    point : tuple
        Query coordinates, one scalar per axis.
    extrapolate : tuple of bool, optional
        Per axis: continue the end cubic past the first and last node instead
        of clipping the query to them. Only valid for ``'pchip'`` axes.
        Default: clip on every axis.
    kinds : tuple of {'pchip', 'linear'}, optional
        Interpolation kind per axis, in the same order as ``axes``. Defaults to
        PCHIP on every axis. Select ``'linear'`` for an axis whose tabulated
        function has C0 kinks at (some of) its knots: PCHIP's two-sided tangent
        estimate straddles such a corner and the neighboring cells inherit an
        O(1) slope error, so the local interpolation error decays only as O(h).
        A linear interpolant with knots on the kinks converges normally. Applies
        only where the kink locations are known and gridded; on a smooth axis,
        or a kinked axis whose knots miss the kinks, PCHIP is the better choice.

    Returns
    -------
    jnp.ndarray, shape (*trailing,)
        Interpolated values. At an exact node the tabulated value is returned
        to floating-point precision.

    Raises
    ------
    ValueError
        If ``kinds`` has the wrong length or names an unknown kind.

    Notes
    -----
    **JIT-compatible**: yes; pure ``jnp`` ops with gathers on traced indices.

    **Gradient-safe**: yes, C¹ in the query coordinates; guarded divisions in
    the slope computation keep the VJP finite at flat segments.

    **Cost**: each axis contributes a window of at most four nodes around its
    cell (its bracketing nodes and their tangent neighbors), so the read costs
    ``prod(4 per axis) * trailing`` and does not grow with the node count. The
    tangents are the full-axis Fritsch-Carlson tangents, not an approximation.

    Queries are clipped to the grid extent (no extrapolation beyond the
    boundary nodes) unless ``extrapolate`` is set for that axis. An
    extrapolated PCHIP axis continues its end cubic past the boundary node,
    so a query a hair outside the table (a parameter prior that reaches
    ``cos(90 deg)`` against a stored node of ``6e-17``) keeps a nonzero
    derivative instead of the zero that clipping returns there. The end cubic
    is the same one that interpolates the table, so nodes and the interior are
    unchanged.

    References
    ----------
    .. [1] F. N. Fritsch & R. E. Carlson, "Monotone Piecewise Cubic
       Interpolation," SIAM J. Numer. Anal. 17, 238 (1980).
       DOI: 10.1137/0717021.
    """
    kinds, extrapolate = _pchip_options(axes, kinds, extrapolate)
    stencils = [
        _axis_stencil(ax, p, kind, bool(ext))
        for ax, p, kind, ext in zip(axes, point, kinds, extrapolate, strict=True)
    ]
    return _evaluate_stencils(grid, stencils, kinds)


def interp_nd_pchip_points(
    grid: jnp.ndarray,
    axes: tuple[jnp.ndarray, ...],
    points,
    kinds: tuple[str, ...] | None = None,
    extrapolate: tuple[bool, ...] | None = None,
) -> jnp.ndarray:
    """Evaluate :func:`interp_nd_pchip` at a stack of query points in one traced read.

    Parameters
    ----------
    grid : jnp.ndarray, shape (*grid_dims, *trailing)
        Values to interpolate, as for :func:`interp_nd_pchip`.
    axes : tuple[jnp.ndarray, ...]
        One strictly-ascending coordinate vector per interpolation dimension.
    points : array_like, shape (n_points, n_axes)
        Query coordinates, one row per point.
    kinds, extrapolate : tuple, optional
        As for :func:`interp_nd_pchip`, shared by every point.

    Returns
    -------
    jnp.ndarray, shape (n_points, *trailing)
        ``out[i]`` equals ``interp_nd_pchip(grid, axes, points[i], kinds, extrapolate)``.

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes, the same C1 cubic as
    :func:`interp_nd_pchip`, evaluated per point under :func:`jax.vmap`. The stencil
    read is traced once for any number of points, so a caller that needs several
    queries on one table does not multiply the lowered program by the query count.
    """
    kinds, extrapolate = _pchip_options(axes, kinds, extrapolate)

    def _one(point):
        stencils = [
            _axis_stencil(ax, p, kind, bool(ext))
            for ax, p, kind, ext in zip(axes, point, kinds, extrapolate, strict=True)
        ]
        return _evaluate_stencils(grid, stencils, kinds)

    return jax.vmap(_one)(jnp.asarray(points))


#: Nodes per axis that the local PCHIP read gathers: the two bracketing nodes
#: plus one neighbor on each side, which is all their tangents read.
_STENCIL_NODES = 4


class _AxisStencil(NamedTuple):
    """One axis's local read: a window of nodes and the query inside it."""

    xs: jnp.ndarray  # window node coordinates, shape (m,)
    start: jnp.ndarray  # index of the window's first node on the full axis
    cell: jnp.ndarray  # lower node of the bracketing cell, relative to the window
    xq: jnp.ndarray  # query coordinate after this axis's clamp or extrapolation rule
    m: int  # window length, min(_STENCIL_NODES, n)


def _axis_stencil(ax: jnp.ndarray, p, kind: str, extrapolate: bool) -> _AxisStencil:
    """Locate the cell and the 4-node window of one axis for a query.

    The cell and clamp follow :func:`_pchip_eval_axis0` (``extrapolate=False``
    clips the query to the node hull; ``True`` leaves it to the end cubic).
    ``kind='linear'`` clamps with :func:`_clamp_to_hull`, as
    :func:`_linear_eval_axis0` does. The window starts one node below the cell
    and is shifted to stay inside the axis, so for ``n >= 4`` it always holds
    the two cell nodes and their tangent neighbors. For ``n < 4`` the window is
    the whole axis.
    """
    n = ax.shape[0]
    m = min(_STENCIL_NODES, n)
    if kind == "linear":
        xq = _clamp_to_hull(p, ax[0], ax[-1])
    elif extrapolate:
        xq = p
    else:
        # ``where``, not ``jnp.clip``: a clip halves the derivative on the boundary.
        xq = _clamp_to_hull(p, ax[0], ax[-1])
    pos = jnp.searchsorted(ax, xq) - 1
    i = jax.lax.clamp(jnp.zeros_like(pos), pos, jnp.full_like(pos, n - 2))
    start = jax.lax.clamp(jnp.zeros_like(i), i - 1, jnp.full_like(i, n - m))
    return _AxisStencil(
        xs=jax.lax.dynamic_slice_in_dim(ax, start, m, axis=0),
        start=start,
        cell=i - start,
        xq=xq,
        m=m,
    )


def _evaluate_stencils(grid: jnp.ndarray, stencils, kinds) -> jnp.ndarray:
    """Gather the ``prod(m)`` hypercube of windows, then reduce it axis by axis.

    Each reduction is the one-axis Hermite (or linear) read of
    :func:`_pchip_eval_axis0`, but its tangents come from the window, not from
    the whole axis. A node's tangent reads only its neighbors, so the window
    gives the full-axis tangents at the two cell nodes. Each slice of the other
    axes is reduced the same way, so this is the same tensor-product read at a
    cost that does not grow with the node count.
    """
    sub = grid
    for axis, st in enumerate(stencils):
        sub = jax.lax.dynamic_slice_in_dim(sub, st.start, st.m, axis=axis)
    reduced = sub
    for st, kind in zip(stencils, kinds, strict=True):
        reduced = _window_eval_axis0(st, reduced, kind)
    return reduced


def _window_nodes(yn, xs, cell):
    """The cell's two node values and two tangents ``(y0, y1, m0, m1)`` for one window."""
    slopes = _pchip_slopes(xs, yn)

    def at(a, i):
        return jax.lax.dynamic_index_in_dim(a, i, axis=0, keepdims=False)

    return at(yn, cell), at(yn, cell + 1), at(slopes, cell), at(slopes, cell + 1)


def _cell_coordinate(xs, cell, xq):
    """Cell width ``h`` and normalized coordinate ``t`` of the query."""
    x0 = xs[cell]
    h = xs[cell + 1] - x0
    return h, (xq - x0) / h


def _hermite_value(nodes, h, t):
    """Hermite cubic as weights times node values.

    Exactly ``y0`` at ``t = 0`` and ``y1`` at ``t = 1`` (the weights are 0 and 1 there),
    which is the node-exactness the lookups promise.
    """
    y0, y1, m0, m1 = nodes
    t2 = t * t
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * h * m0
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * h * m1
    )


def _hermite_difference_form(nodes, h, t):
    """The same cubic in the node difference, and its derivative in ``t``; for tangents only.

    The weights-times-values form is exact at the nodes, but its reverse pass forms
    ``ct * y0`` and ``ct * y1`` against opposite-sign weight derivatives and subtracts two
    large products. Next to a node where the slope is ~1e3 times smaller than the values (the
    face-on edge of the Fritz library) float32 round-off in each product is amplified by that
    ratio: -2e-3 on d/d(psy) at psy = 89.96 (#3182), while the forward mode, which combines the
    weight derivatives first, was exact to 2e-5. Forming ``y1 - y0`` before any product removes
    the large terms. Its value is not node-exact (up to 2e-7 of the node scale in float32 at
    ``t = 1``), so only the tangent of :func:`_scaled_window_cubic` is taken through it.
    """
    y0, y1, m0, m1 = nodes
    d = y1 - y0
    hm0 = h * m0
    hm1 = h * m1
    c2 = 3.0 * d - 2.0 * hm0 - hm1
    c3 = hm0 + hm1 - 2.0 * d
    return y0 + t * (hm0 + t * (c2 + t * c3)), hm0 + t * (2.0 * c2 + 3.0 * t * c3)


@jax.custom_jvp
def _scaled_window_cubic(ys, scale, xs, cell, xq):
    """``scale * cubic(ys / scale)`` for a power-of-two ``scale`` of shape ``(1, ...)``."""
    h, t = _cell_coordinate(xs, cell, xq)
    return scale[0] * _hermite_value(_window_nodes(ys / scale, xs, cell), h, t)


def _scaled_window_cubic_jvp(primals, tangents):
    """Tangent in which the scale cancels exactly instead of being divided back out.

    The cubic is positively homogeneous of degree one in the node values, so the
    derivative with respect to a node value is the scale-free derivative of the unit
    cubic, and only the derivative with respect to the query (or the node coordinates)
    carries the scale. Autodiff of ``scale * cubic(ys / scale)`` would form the node
    cotangent as ``(ct * scale) * weights / scale``, and for a table of ~1e-37 (float32)
    or ~1e-300 (float64) the middle product underflows.

    The limiter is evaluated once: the cubic is linear in ``(y0, y1, m0, m1)``, so the data
    tangent is the cubic of their tangents, and the tangents ``m0, m1`` do not depend on the
    query. Second derivatives then differentiate one copy of it (#3884).
    """
    ys, scale, xs, cell, xq = primals
    d_ys, _, d_xs, _, d_xq = tangents
    yn = ys / scale
    h, t = _cell_coordinate(xs, cell, xq)
    if isinstance(d_ys, SymbolicZero):
        nodes = _window_nodes(yn, xs, cell)
        tangent = None
    else:
        nodes, d_nodes = jax.jvp(lambda y: _window_nodes(y, xs, cell), (yn,), (d_ys,))
        tangent = _hermite_difference_form(d_nodes, h, t)[0]
    value = scale[0] * _hermite_value(nodes, h, t)
    if tangent is None:
        tangent = jnp.zeros_like(value)
    if not isinstance(d_xq, SymbolicZero):
        tangent = tangent + scale[0] * (_hermite_difference_form(nodes, h, t)[1] * (d_xq / h))
    if not isinstance(d_xs, SymbolicZero):

        def at_axis(axis):
            h_a, t_a = _cell_coordinate(axis, cell, xq)
            return _hermite_difference_form(_window_nodes(yn, axis, cell), h_a, t_a)[0]

        tangent = tangent + scale[0] * jax.jvp(at_axis, (xs,), (d_xs,))[1]
    return value, tangent


_scaled_window_cubic.defjvp(_scaled_window_cubic_jvp, symbolic_zeros=True)


def _window_eval_axis0(st: _AxisStencil, ys: jnp.ndarray, kind: str) -> jnp.ndarray:
    """Evaluate one window along axis 0 of ``ys`` at the stencil's query."""
    if kind == "linear":
        x0 = st.xs[st.cell]
        h = st.xs[st.cell + 1] - x0
        y0 = jax.lax.dynamic_index_in_dim(ys, st.cell, axis=0, keepdims=False)
        y1 = jax.lax.dynamic_index_in_dim(ys, st.cell + 1, axis=0, keepdims=False)
        t = (st.xq - x0) / jnp.where(h > 0.0, h, 1.0)
        return (1.0 - t) * y0 + t * y1
    # The cubic is positively homogeneous in the node values, so it is formed on each
    # column divided by a power of two near its window peak and scaled back: the
    # harmonic-mean test multiplies two secants, so a table of ~1e19 per-Lsun values
    # overflows float32 and one of ~1e-20 underflows it. A power of two is exact in
    # binary floating point. The exponent is held in [-(maxexp - 3), maxexp - 3] so both the
    # scale and its reciprocal are normal numbers: a divide that XLA lowers to a multiply by
    # the reciprocal returns 0 when that reciprocal is subnormal (measured for a peak of
    # 5e307 in float64), which a plain ``maxexp - 1`` clamp would still allow.
    peak = jax.lax.stop_gradient(jnp.max(jnp.abs(ys), axis=0, keepdims=True))
    usable = jnp.isfinite(peak) & (peak > 0.0)
    _, exponent = jnp.frexp(jnp.where(usable, peak, 1.0))
    limit = jnp.finfo(ys.dtype).maxexp - 3
    exponent = jnp.clip(exponent, -limit, limit)
    scale = jnp.ldexp(jnp.ones_like(peak), exponent)
    return _scaled_window_cubic(ys, scale, st.xs, st.cell, st.xq)


def _library_axis_query(ax: jnp.ndarray, p, extrapolate: bool):
    """Map one query coordinate onto the table for :func:`library_lookup`.

    The coordinate is clamped, not the value, so the lookup stays continuous.
    With ``extrapolate`` the coordinate is held at the outer edge of the
    numerical band ``[x[0] - h_lo/2, x[-1] + h_hi/2]``, and the end cubic is
    evaluated there: a query inside the band is extrapolated, and one beyond it
    takes the band-edge value. Without it the coordinate is held at the node hull
    ``[x[0], x[-1]]``. Both are ``where`` selections, never ``jnp.clip``, so no
    derivative is halved on a boundary.
    """
    if extrapolate:
        lo, hi = extrapolation_band(ax)
    else:
        lo, hi = ax[0], ax[-1]
    return jnp.where(p < lo, lo, jnp.where(p > hi, hi, p))


def library_lookup_points(grid, axes, points, extrapolate):
    """Batched :func:`library_lookup` (no population mask): one traced read for many points.

    Parameters
    ----------
    grid : jnp.ndarray, shape (*grid_dims, *trailing)
        Tabulated values, as for :func:`library_lookup`.
    axes : tuple[jnp.ndarray, ...]
        One ascending coordinate vector per axis.
    points : array_like, shape (n_points, n_axes)
        Query coordinates, one row per point.
    extrapolate : tuple of bool
        Per-axis extrapolation flags, as for :func:`library_lookup`.

    Returns
    -------
    jnp.ndarray, shape (n_points, *trailing)
        ``out[i]`` equals ``library_lookup(grid, axes, points[i], extrapolate)``.

    Notes
    -----
    Singleton axes are peeled exactly as :func:`library_lookup` peels them, and each
    query is clamped by the same :func:`_library_axis_query` rule. The stencil read is
    traced once for all points (#3884).
    """
    keep = [i for i, ax in enumerate(axes) if ax.shape[0] > 1]
    if len(keep) < len(axes):
        grid = grid[tuple(slice(None) if i in keep else 0 for i in range(len(axes)))]
        axes = tuple(axes[i] for i in keep)
        extrapolate = tuple(extrapolate[i] for i in keep)
        points = jnp.asarray(points)[:, keep]
        if not axes:
            return jnp.broadcast_to(grid, (jnp.shape(points)[0], *grid.shape))
    rows = jnp.asarray(points)
    queries = jnp.stack(
        [
            jnp.stack(
                [
                    _library_axis_query(ax, row[i], bool(ext))
                    for i, (ax, ext) in enumerate(zip(axes, extrapolate, strict=True))
                ]
            )
            for row in rows
        ]
    )
    return interp_nd_pchip_points(grid, axes, queries, extrapolate=(True,) * len(axes))


def library_lookup(
    grid: jnp.ndarray,
    axes: tuple[jnp.ndarray, ...],
    point: tuple,
    *,
    extrapolate: tuple[bool, ...] | None = None,
    population_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Evaluate a template library at ``point``: the one entry point for lookups (#2861).

    Every fitted-parameter template-library lookup goes through here. It is
    node-exact monotone-cubic (PCHIP, :func:`interp_nd_pchip`): the value at a
    stored node is the stored value, and the interpolant is shape-preserving.
    The triweight smoother is deliberately not used here, because it averages
    across neighboring nodes and so does not reproduce the table.

    Parameters
    ----------
    grid : jnp.ndarray, shape (*grid_dims, *trailing)
        Tabulated values. The leading ``len(axes)`` dimensions are the axes.
    axes : tuple of jnp.ndarray
        One strictly ascending node vector per axis; ``axes[i]`` has shape
        ``(grid_dims[i],)``.
    point : tuple
        Query coordinate, one scalar per axis.
    extrapolate : tuple of bool, optional
        Per axis. ``True`` (the default on every axis) extrapolates the end cubic
        across a numerical gap (a prior within half an end spacing of the node
        hull) and holds the coordinate at the band edge beyond it, so the value is
        continuous at the band edge. ``False`` holds the coordinate at the node
        hull. Physical gaps are reported at build time by
        :data:`tengri.components.grid_support.GRID_SUPPORT`; this function does
        not read that registry.
    population_mask : jnp.ndarray, optional, shape (grid_dims[2], grid_dims[1])
        Three-axis grids only (velocity, B, density). 1.0 where the (density, B) cell
        is populated, 0.0 where it is not (#2575). The read then uses populated nodes
        only and holds at the populated hull on the masked axes; ``extrapolate`` must
        be ``False`` for those axes. See :mod:`tengri.utils.masked_pchip`.

    Returns
    -------
    jnp.ndarray, shape (*trailing,)
        Interpolated values.

    Raises
    ------
    ValueError
        If ``extrapolate`` does not have one entry per axis.

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes. The value is continuous
    everywhere. The derivative is nonzero inside the numerical band and zero beyond
    its outer edge, and it is one-sided (not halved) on the outermost node. An axis
    with a single node is constant: the lookup returns the table along it and its
    derivative is zero.
    """
    if extrapolate is None:
        # A population mask holds every axis but the first at the populated hull.
        first_only = (True,) + (False,) * (len(axes) - 1)
        extrapolate = first_only if population_mask is not None else (True,) * len(axes)
    elif len(extrapolate) != len(axes):
        raise ValueError(
            f"extrapolate has {len(extrapolate)} entries but there are {len(axes)} axes"
        )
    if population_mask is not None:
        if any(extrapolate[1:]):
            raise ValueError("masked axes (B, density) hold at the populated hull; use False")
        from tengri.utils.masked_pchip import masked_pchip_lookup  # lazy: module imports us

        return masked_pchip_lookup(grid, axes, point, population_mask, bool(extrapolate[0]))
    # A one-node axis carries no shape to interpolate: its table is the value, the query
    # cannot move it, and the derivative along it is zero. Peel it before the PCHIP read,
    # which needs two nodes per axis.
    keep = [i for i, ax in enumerate(axes) if ax.shape[0] > 1]
    if len(keep) < len(axes):
        grid = grid[tuple(slice(None) if i in keep else 0 for i in range(len(axes)))]
        axes = tuple(axes[i] for i in keep)
        point = tuple(point[i] for i in keep)
        extrapolate = tuple(extrapolate[i] for i in keep)
        if not axes:
            return grid
    queries = tuple(
        _library_axis_query(ax, p, bool(ext))
        for ax, p, ext in zip(axes, point, extrapolate, strict=True)
    )
    # The queries are already held to their band, so the end cubic is read as is.
    return interp_nd_pchip(grid, axes, queries, extrapolate=(True,) * len(axes))


def resample_template(
    wave_out: jnp.ndarray,
    wave_in: jnp.ndarray,
    flux_in: jnp.ndarray,
    *,
    left: float = 0.0,
    right: float = 0.0,
    log_flux: bool = True,
) -> jnp.ndarray:
    """Resample a tabulated template onto a wavelength grid, in log space.

    Interpolates linearly in :math:`\\log \\lambda` and (by default) in
    :math:`\\log F`, i.e. a power law between adjacent nodes:

    .. math::

        F(\\lambda) = F_i \\left(\\frac{\\lambda}{\\lambda_i}\\right)^{s_i},
        \\qquad
        s_i = \\frac{\\ln(F_{i+1}/F_i)}{\\ln(\\lambda_{i+1}/\\lambda_i)}

    where :math:`\\lambda` is wavelength [Angstrom], :math:`F` the tabulated
    quantity (any units; returned unchanged), and :math:`s_i` the local
    log-log slope [dimensionless].

    Template libraries are stored on coarse, log-spaced wavelength grids and
    evaluated on a much finer model grid: SKIRTOR v3 is 136 points
    (:math:`R \\sim 7`) against model grids oversampling it ~150x. SED tails
    (Rayleigh-Jeans, modified blackbody, synchrotron) are power laws, which
    this form reproduces exactly at any sampling density. Interpolating
    linearly in linear :math:`\\lambda` instead lays a straight chord across a
    convex curve, so it overestimates one-sidedly; that bias reaches 3.3 % in
    the 70 and 160 micron bands for SKIRTOR v3.

    Parameters
    ----------
    wave_out : array_like, shape (n_out,)
        Query wavelengths [Angstrom]. Need not be sorted.
    wave_in : array_like, shape (n_in,)
        Native template wavelengths [Angstrom], strictly ascending.
    flux_in : array_like, shape (n_in,)
        Tabulated values at ``wave_in`` (any units).
    left, right : float, optional
        Values returned below ``wave_in[0]`` and above ``wave_in[-1]``.
        Default 0.0 for both, matching an SED template that has no support
        outside its tabulated range. Pass 1.0 for a multiplicative factor.
    log_flux : bool, optional
        Interpolate in log flux (default True). Set False for signed
        quantities, where the log is undefined; log wavelength is still used.

    Returns
    -------
    ndarray, shape (n_out,)
        Resampled values, in the units of ``flux_in``.

    Notes
    -----
    **JIT-compatible**: yes; pure ``jnp`` ops with gathers on traced indices.

    **Gradient-safe**: yes. Intervals with a non-positive endpoint fall back to
    linear-in-flux, gated with the double-``where`` pattern so the discarded
    ``log`` branch never forms ``0 * inf`` in the VJP.

    Exact at the native nodes to floating-point precision, and never overshoots
    the two bracketing node values.

    Precision: the node and query wavelengths and the flux are promoted to the
    x64 dtype before any log or product, and the result is cast back to the
    promoted input dtype. A float32 log rounds to about one ulp, which the
    bracket coordinate amplifies by 1/(node spacing in log). With x64 disabled
    the promotion is a no-op, so float32-only inputs stay float32 there. A
    float32 flux below about 1e-38 is read as zero by XLA before this function
    sees it, so the store itself must be float64 to keep that tail.

    The promotion is a dtype cast only, so JIT, ``grad`` and ``vmap`` are
    unchanged, and float64 inputs give bit-identical output.
    """
    out_dtype = jnp.result_type(flux_in, wave_in, wave_out)
    compute = jax.dtypes.canonicalize_dtype(jnp.float64)
    wave_in = jnp.asarray(wave_in, dtype=compute)
    wave_out = jnp.asarray(wave_out, dtype=compute)
    flux_in = jnp.asarray(flux_in, dtype=compute)

    n = wave_in.shape[0]
    lx = jnp.log(wave_in)
    lxq = jnp.log(wave_out)

    i = jnp.clip(jnp.searchsorted(lx, lxq) - 1, 0, n - 2)
    x0, x1 = lx[i], lx[i + 1]
    y0, y1 = flux_in[i], flux_in[i + 1]

    h = x1 - x0
    t = jnp.clip((lxq - x0) / jnp.where(h > 0.0, h, 1.0), 0.0, 1.0)

    linear = y0 + t * (y1 - y0)
    if log_flux:
        # Gate the log INPUTS on the same condition as the output (double-where):
        # feeding a non-positive endpoint to log() yields -inf, and the outer
        # where() would then form 0 * inf = NaN in the reverse pass.
        both_pos = (y0 > 0.0) & (y1 > 0.0)
        y0_safe = jnp.where(both_pos, y0, 1.0)
        y1_safe = jnp.where(both_pos, y1, 1.0)
        ly0 = jnp.log(y0_safe)
        out = jnp.where(both_pos, jnp.exp(ly0 + t * (jnp.log(y1_safe) - ly0)), linear)
    else:
        out = linear

    out = jnp.where(wave_out < wave_in[0], left, out)
    out = jnp.where(wave_out > wave_in[-1], right, out)
    return out.astype(out_dtype)


#: ``|u|`` below which :func:`loglog_integral` uses the Taylor series of ``expm1(u) / u``.
_LOGLOG_SERIES_U = 0.05


def loglog_integral(
    x: jnp.ndarray, y: jnp.ndarray, *, weight_power: float = 0.0, nonpositive: str = "interpolant"
) -> jnp.ndarray:
    """Integrate ``y`` over ``x`` treating each segment as a power law.

    The integral of the interpolant :func:`resample_template` builds, so a
    template normalized with this function still integrates to the same value
    after resampling. Over one segment, with
    :math:`s = \\ln(y_1/y_0) / \\ln(x_1/x_0)`:

    .. math::

        \\int_{x_0}^{x_1} y_0 (x/x_0)^{s}\\, dx
        = x_0 y_0 \\, a \\, \\frac{e^{u} - 1}{u},
        \\qquad a = \\ln\\frac{x_1}{x_0}, \\quad u = a + \\ln\\frac{y_1}{y_0}

    Written with ``expm1(u)/u`` rather than the textbook
    :math:`(x_1 y_1 - x_0 y_0)/(s+1)` because that form is 0/0 at
    :math:`s = -1`: a real case, since :math:`\\nu F_\\nu` flat is exactly
    :math:`s = -1`.

    On a segment with a non-positive endpoint (a zero or negative node value,
    which a template can carry exactly) :func:`resample_template` does not use
    the log-log law: it falls back to the quantity ``F`` linear in
    :math:`t = \\ln x`. With :math:`y = F \\, x^{\\text{weight\\_power}}` that
    segment integrates the exact integral of ``F`` linear in ``t``, so the
    contract holds for every segment, not only the positive ones.

    Parameters
    ----------
    x : array_like, shape (n,)
        Monotonic, strictly positive abscissa (wavelength [Angstrom] or
        frequency [Hz]). Descending ``x`` returns a negative integral, matching
        ``jnp.trapezoid``, so existing ``-trapezoid(lnu, nu)`` call sites keep
        their sign convention.
    y : array_like, shape (n,)
        Values at ``x`` (any units).
    weight_power : float, optional
        ``y = F * x**weight_power`` where ``F`` is the quantity
        :func:`resample_template` interpolates (default 0.0, so ``y`` itself is
        the interpolated quantity). A weighted integrand such as
        :math:`L_\nu c / \\lambda^2` is passed as ``y = L_\\nu c / x^2`` with
        ``weight_power = -2.0`` without changing ``y``.

    nonpositive : {"interpolant", "trapezoid"}, optional
        How a segment with a non-positive endpoint is integrated. ``"interpolant"`` (default)
        is the exact integral of what :func:`resample_template` builds there. ``"trapezoid"``
        is the trapezoid in ``x`` of ``y``, the rule pcigale uses on its native grids; a path
        that reproduces pcigale (the SKIRTOR polar reference ``R``) keeps it.

    Returns
    -------
    ndarray, shape ()
        The integral, in units of ``x`` times ``y``.

    Notes
    -----
    **JIT-compatible**: yes.

    **Gradient-safe**: yes; segments with a non-positive endpoint integrate ``F``
    linear in ``t = ln x`` under a double-``where``, so the discarded branch
    cannot form ``0 * inf`` in the VJP.
    """
    x0, x1 = x[:-1], x[1:]
    y0, y1 = y[:-1], y[1:]

    positive = (y0 > 0.0) & (y1 > 0.0)
    y0_safe = jnp.where(positive, y0, 1.0)
    y1_safe = jnp.where(positive, y1, 1.0)

    a = jnp.log(x1 / x0)
    u = a + jnp.log(y1_safe) - jnp.log(y0_safe)
    # expm1(u)/u = sum_k u^k / (k + 1)!. For |u| < 0.05 the series to u^7 is exact to double
    # precision (the first dropped term, u^8 / 9!, is 1.1e-16 at |u| = 0.05), and it has no 1 / u
    # in its derivative: the VJP of ``expm1(u) / u`` forms ``cot * x y a / u^2`` before the
    # cancellation, which overflows float32 for a cotangent of ~1e14 at |u| ~ 1e-3 (#2767).
    small = jnp.abs(u) < _LOGLOG_SERIES_U
    u_safe = jnp.where(small, 1.0, u)
    series = 1.0 + u * (
        1.0 / 2.0
        + u
        * (
            1.0 / 6.0
            + u
            * (
                1.0 / 24.0
                + u * (1.0 / 120.0 + u * (1.0 / 720.0 + u * (1.0 / 5040.0 + u / 40320.0)))
            )
        )
    )
    ratio = jnp.where(small, series, jnp.expm1(u_safe) / u_safe)

    power_law = x0 * y0_safe * a * ratio

    # Non-positive segments: y = F * x**weight_power with F linear in t = ln x,
    # exactly the interpolant resample_template builds there. With q = weight_power + 1,
    # m = (F1 - F0) / a and P0, P1 = x0**q, x1**q:
    #   I = F0 * P0 E0 + m * P0 E1,  P0 E0 = (P1 - P0) / q,  P0 E1 = (a P1 - P0 E0) / q.
    # P1 = x0**q * exp(q a) is formed as a power, never as exp(q a) beside x0**q, so a wide
    # ln x span with a large q cannot overflow an intermediate the product would have kept finite.
    # A zero-width segment (a repeated node, as on a publication grid) integrates to 0: its
    # slope m = (F1 - F0) / a is 0 / 0, so it leaves the fallback branch altogether.
    p = float(weight_power)
    q = p + 1.0
    F0 = y0 * jnp.power(x0, -p)
    F1 = y1 * jnp.power(x1, -p)
    wide = (~positive) & (a != 0.0)
    F0_safe = jnp.where(wide, F0, 1.0)
    F1_safe = jnp.where(wide, F1, 1.0)
    a_safe = jnp.where(wide, a, 1.0)
    x0_safe = jnp.where(wide, x0, 1.0)
    x1_safe = jnp.where(wide, x1, 1.0)

    if q == 0.0:
        # weight_power = -1: dx / x = dt, the integral of F dt on [0, a].
        P0E0 = a_safe
        P0E1 = 0.5 * a_safe * a_safe
    else:
        P0 = jnp.power(x0_safe, q)
        P1 = jnp.power(x1_safe, q)
        z = q * a_safe
        small = jnp.abs(z) < _LOGLOG_SERIES_U
        E0_series = (
            P0 * a_safe * (1.0 + z * (1.0 / 2.0 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0))))
        )
        E1_series = (
            P0
            * a_safe
            * a_safe
            * (1.0 / 2.0 + z * (1.0 / 3.0 + z * (1.0 / 8.0 + z * (1.0 / 30.0 + z / 144.0))))
        )
        E0_formula = (P1 - P0) / q
        E1_formula = (a_safe * P1 - E0_formula) / q
        P0E0 = jnp.where(small, E0_series, E0_formula)
        P0E1 = jnp.where(small, E1_series, E1_formula)

    m = (F1_safe - F0_safe) / a_safe
    fallback = F0_safe * P0E0 + m * P0E1

    if nonpositive == "trapezoid":
        fallback = 0.5 * (y0 + y1) * (x1 - x0)
    elif nonpositive != "interpolant":
        raise ValueError(f"nonpositive must be 'interpolant' or 'trapezoid', got {nonpositive!r}.")
    return jnp.sum(jnp.where(positive, power_law, jnp.where(wide, fallback, 0.0)))


def _pchip_slice(ax: jnp.ndarray, table: jnp.ndarray, axis_idx: int, value) -> jnp.ndarray:
    """Evaluate the PCHIP lookup of ``table`` at ``value`` along ``axis_idx``.

    PCHIP is nonlinear in the node values (its slopes are limited by the data),
    so the collapse evaluates the interpolant on the data itself rather than
    contracting with a fixed weight vector. The query goes through the same
    coordinate mapping as :func:`library_lookup`, so a collapsed axis and a
    lookup along it agree.
    """
    query = _library_axis_query(ax, value, True)
    moved = jnp.moveaxis(table, axis_idx, 0)
    return _pchip_eval_axis0(ax, moved, query, extrapolate=True)


def slice_fixed_axes(
    preint: PreintegratedGrid | PreintegratedLines,
    fixed: dict[int, float],
) -> PreintegratedGrid | PreintegratedLines:
    """Collapse fixed axes in a preintegrated grid via the node-exact PCHIP lookup (#2861).

    When a grid parameter is fixed (not free during inference), its axis
    can be collapsed at init time.  This reduces the grid dimensionality
    and makes runtime interpolation cheaper.

    For example, if a CLOUDY grid has axes (logZ, log_age, logU) and
    logU is Fixed(-3.0), calling ``slice_fixed_axes(preint, {2: -3.0})``
    returns a grid with axes (logZ, log_age): the logU axis is removed
    by PCHIP-interpolating to -3.0.

    Works for both PreintegratedGrid and PreintegratedLines.

    Parameters
    ----------
    preint : PreintegratedGrid or PreintegratedLines
        The preintegrated data to slice.
    fixed : dict[int, float]
        Mapping of axis index → fixed value.  Axes are numbered from 0.
        E.g. ``{2: -3.0}`` collapses axis 2 at value -3.0.

    Returns
    -------
    PreintegratedGrid or PreintegratedLines
        New object with reduced dimensionality.  Axes and edges for the
        fixed dimensions are removed.
    """
    if not fixed:
        return preint

    axes = list(preint.axes)
    edges = list(preint.edges)

    # Handle PreintegratedGrid (has phot and moment)
    if isinstance(preint, PreintegratedGrid):
        phot = preint.phot
        moment = preint.moment
        lyc_phot = preint.lyc_phot
        nolyc_phot = preint.nolyc_phot
        sub_phot = preint.subband_phot
        sub_waves = preint.subband_waves
        sub_waves_rest = preint.subband_waves_rest
        num_rest = preint.subband_num_rest
        # A quadrature node is a RATIO, λ_k = ∫λSw / ∫Sw, and the weighted mean
        # of ratios is not the ratio of weighted means. Interpolate the node's
        # numerator (λ_k·Φ_k) and denominator (Φ_k) separately and divide at the
        # end: that reproduces the centroid of the interpolated template exactly,
        # where averaging the nodes directly would bias them.
        sub_num = None if sub_waves is None else sub_waves * sub_phot
        sub_num_rest = None if sub_waves_rest is None else sub_waves_rest * sub_phot

        # Process in reverse order so axis indices remain valid after each slice
        for axis_idx in sorted(fixed.keys(), reverse=True):
            value = fixed[axis_idx]
            ax = axes[axis_idx]

            # Evaluate along this axis; the axis is removed and the others keep
            # their order, as the old contraction did.
            phot = _pchip_slice(ax, phot, axis_idx, value)

            if moment is not None:
                moment = _pchip_slice(ax, moment, axis_idx, value)

            if lyc_phot is not None:
                lyc_phot = _pchip_slice(ax, lyc_phot, axis_idx, value)

            if nolyc_phot is not None:
                nolyc_phot = _pchip_slice(ax, nolyc_phot, axis_idx, value)

            if num_rest is not None:
                num_rest = _pchip_slice(ax, num_rest, axis_idx, value)

            if sub_phot is not None:
                sub_phot = _pchip_slice(ax, sub_phot, axis_idx, value)
                sub_num = _pchip_slice(ax, sub_num, axis_idx, value)
                sub_num_rest = _pchip_slice(ax, sub_num_rest, axis_idx, value)

            # Remove from axes and edges lists
            axes.pop(axis_idx)
            edges.pop(axis_idx)

        if sub_phot is not None:
            # Where a template has no flux in a sub-band the node is multiplied by
            # zero, so its value cannot change the result: but it is still fed
            # through the dust law, which goes as 1/λ. A zero node there yields
            # inf/NaN that survives into the GRADIENT even though the forward value
            # is finite. Fall back to the filter's effective wavelength: finite,
            # positive, and physically sane.
            live = sub_phot != 0.0
            safe = jnp.where(live, sub_phot, 1.0)
            sub_waves = jnp.where(live, sub_num / safe, preint.effective_wavelengths[:, None])
            sub_waves_rest = jnp.where(
                live, sub_num_rest / safe, preint.effective_wavelengths_rest[:, None]
            )

        return dataclasses.replace(
            preint,
            phot=phot,
            moment=moment,
            axes=tuple(axes),
            edges=tuple(edges),
            subband_phot=sub_phot,
            subband_waves=sub_waves,
            subband_waves_rest=sub_waves_rest,
            subband_num_rest=num_rest,
            lyc_phot=lyc_phot,
            nolyc_phot=nolyc_phot,
        )

    # Handle PreintegratedLines (has line_filter_weights)
    elif isinstance(preint, PreintegratedLines):
        line_filter_weights = preint.line_filter_weights

        # Process in reverse order
        for axis_idx in sorted(fixed.keys(), reverse=True):
            value = fixed[axis_idx]
            ax = axes[axis_idx]

            # Contract line_filter_weights along this axis.
            # Shape (*grid_dims, n_lines, n_filters) → (*reduced_grid_dims, n_lines, n_filters)
            # Note: axis_idx indexes the grid dimensions (not n_lines or n_filters)
            line_filter_weights = _pchip_slice(ax, line_filter_weights, axis_idx, value)

            # Remove from axes and edges lists
            axes.pop(axis_idx)
            edges.pop(axis_idx)

        return PreintegratedLines(
            line_filter_weights=line_filter_weights,
            axes=tuple(axes),
            edges=tuple(edges),
        )

    else:
        raise TypeError(f"Unsupported type: {type(preint)}")
