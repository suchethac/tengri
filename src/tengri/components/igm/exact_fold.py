# SPDX-License-Identifier: BSD-3-Clause
r"""Exact IGM fold of the sub-band photometry tensors, fixed and free redshift.

The node fold multiplies each sub-band integral by the transmission at the
sub-band's node, which forms :math:`\langle S\rangle\langle T\rangle` where the
integral needs :math:`\langle S T\rangle`. Where Ly-alpha falls inside a
sub-band that product is badly wrong (tens of percent in the dropout band). The
exact fold instead integrates the transmission inside the bandpass integral:

.. math::

   R_{k}(z) = \frac{\int_{k} S(\lambda)\,T_\mathrm{IGM}(\lambda (1+z), z)\,
                    T_b(\lambda (1+z))\,w\,d\lambda}
                   {\int_{k} S(\lambda)\,T_b(\lambda (1+z))\,w\,d\lambda},

where :math:`S` is an SSP template [erg/s/Hz], :math:`T_\mathrm{IGM}` the IGM
transmission [dimensionless], :math:`T_b` the filter response, :math:`w` the
bandpass weight of the filter convention, and :math:`k` a sub-band of
:func:`tengri.utils.grid_interp.subband_quadrature`. The folded tensor is the
sub-band tensor times :math:`R`.

The ratio is only meaningful against a table built with the **same partition**:
the same ``K``, the same forced Lyman-limit edge (``lyc_gate``) and the same
bandpass weight (``convention``). All three are explicit arguments here, never
defaults, because a mismatch keeps the shapes equal and fails silently.

Build-time only: numpy, eager float64.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from tengri.utils.band_projection import BandSpec, project_bands
from tengri.utils.physics_constants import LYMAN_LIMIT_AA

__all__ = ["SubbandFold", "subband_fold", "subband_fold_table"]

TABLE_FIELDS = ("phi", "num_rest")


class SubbandFold(NamedTuple):
    """The exact fold of one sub-band tensor.

    Attributes
    ----------
    ratio : ndarray, shape (..., n_filters, n_chunks)
        With-IGM over bare sub-band integral [dimensionless].
    nodes_rest : ndarray, same shape
        Flux-weighted centroid of each chunk WITH the IGM inside [Angstrom], rest
        frame: where the light that survives the IGM sits, which is where a dust
        screen multiplying it must be evaluated. NaN for bands the IGM cannot
        reach (their node is the bare one) and the bare node wherever the IGM
        removes a chunk entirely.
    phi : ndarray, same shape
        The folded sub-band integral itself, ``int_k S T_IGM T_b w / int T_b w``:
        linear in the template, so it has a native-slope sibling of its own (#3541).
        NaN for bands the IGM cannot reach.
    num_rest : ndarray, same shape
        The folded rest-frame numerator ``int_k lambda_rest S T_IGM T_b w / int T_b w``
        [Angstrom], linear in the template. NaN for bands the IGM cannot reach.
    """

    ratio: np.ndarray
    nodes_rest: np.ndarray
    phi: np.ndarray
    num_rest: np.ndarray

    # Table-backed folds omit ratio and nodes_rest; per-z folds retain all four.


def _transmission(igm_model, wave_rest, z):
    """IGM transmission on the rest grid, evaluated at observed wavelengths."""
    from tengri.components.igm import igm_absorption

    # The one frame conversion: T_IGM takes observed-frame wavelength, the SSP
    # grid is rest-frame, and preintegrate_grid expects rest-frame templates.
    return np.asarray(
        igm_absorption(
            wave_rest * (1.0 + z), z, igm_patchy=False, igm_model=igm_model, use_dla=False
        ),
        dtype=np.float64,
    )


def _transmission_table(igm_model, wave_rest, z_grid):
    """:func:`_transmission` on every z node, one chunked ``vmap`` over z.

    Batching the z axis replaces ``n_z`` eager op-by-op evaluations with
    compiled calls. Each row equals :func:`_transmission` at that node to
    floating-point roundoff. The z axis is mapped in chunks of
    :func:`~tengri.utils.batching.vmap_chunked` so the peak transient stays
    bounded (#3153).

    Parameters
    ----------
    igm_model : str
        Transmission law passed to :func:`igm_absorption`.
    wave_rest : ndarray, shape (n_wave,)
        Rest-frame wavelengths [Angstrom].
    z_grid : ndarray, shape (n_z,)
        Redshift nodes [dimensionless].

    Returns
    -------
    ndarray, shape (n_z, n_wave)
        IGM transmission [dimensionless, 0-1], float64.
    """
    import jax.numpy as jnp

    from tengri.components.igm import igm_absorption
    from tengri.utils.batching import vmap_chunked

    wave_rest_j = jnp.asarray(wave_rest, dtype=jnp.float64)

    def _one(z):
        return igm_absorption(
            wave_rest_j * (1.0 + z), z, igm_patchy=False, igm_model=igm_model, use_dla=False
        )

    table = vmap_chunked(_one)(jnp.asarray(z_grid, dtype=jnp.float64))
    return np.asarray(table, dtype=np.float64)


#: Template nodes kept beyond each edge of the touched span (#2769). The union
#: grid's straddle node and the linear bracket of each read sit one source node
#: outside the filter support; the margin keeps both, with room to spare.
_SLICE_MARGIN = 2


def _touched_slice(wave_rest, filter_waves, z, lyc_gate):
    """Half-open ``[lo, hi)`` range of SSP nodes the reached filters' quadratures read.

    The span is the rest-frame extent of the filters. Under ``lyc_gate`` the
    Lyman limit is included: the edge-aware resampling brackets 912 A through
    the template nodes on either side of it, and the bracket's index is taken
    from the sliced grid, so the bracket must survive the slice. The zero-width
    edge nodes read those same two nodes even when the filters do not reach the
    edge, so this holds for every reached filter.
    """
    span_lo = min(float(np.min(fw)) for fw in filter_waves) / (1.0 + z)
    span_hi = max(float(np.max(fw)) for fw in filter_waves) / (1.0 + z)
    if lyc_gate:
        span_lo = min(span_lo, LYMAN_LIMIT_AA)
        span_hi = max(span_hi, LYMAN_LIMIT_AA)
    lo = max(int(np.searchsorted(wave_rest, span_lo)) - _SLICE_MARGIN, 0)
    hi = min(
        int(np.searchsorted(wave_rest, span_hi, side="right")) + _SLICE_MARGIN, wave_rest.size
    )
    return lo, hi


def _absorbed_filters(transmission, wave_rest, z, filter_waves):
    """Indices of filters whose support reaches wavelengths the IGM absorbs.

    ``T < 1`` only blueward of Ly-alpha, so a filter lying wholly redward of the
    last absorbed template node sees identical integrands with and without the
    IGM and its ratio is exactly one. The bound is the first *unabsorbed* node
    after the last absorbed one: the quadrature interpolates templates linearly
    between nodes, so the segment up to it still carries the absorption.
    """
    absorbed = np.nonzero(transmission < 1.0)[0]
    if absorbed.size == 0:
        return []
    bound_obs = wave_rest[min(absorbed[-1] + 1, wave_rest.size - 1)] * (1.0 + z)
    return [i for i, fw in enumerate(filter_waves) if float(np.min(fw)) < bound_obs]


def _host_inputs(ssp_data, filters):
    """Float64 host copies of the SSP grid and the filter curves, converted once.

    A JAX ``ssp_flux`` is a device array: converting it per call is a full
    device-to-host copy, so :func:`subband_fold_table` calls this once per table.
    """
    from tengri.utils.grid_interp import transpose_templates

    wave_rest = np.asarray(ssp_data.ssp_wave, dtype=np.float64)
    templates_T = transpose_templates(np.asarray(ssp_data.ssp_flux, dtype=np.float64))
    filter_arrays = [
        (np.asarray(fw, dtype=np.float64), np.asarray(ft, dtype=np.float64)) for fw, ft in filters
    ]
    return wave_rest, templates_T, filter_arrays


def subband_fold(
    ssp_data,
    bands,
    z,
    *,
    igm_model,
    transmission=None,
    wave_rest=None,
    templates_T=None,
    filter_arrays=None,
) -> SubbandFold:
    """Exact-to-bare ratio of the sub-band integrals, and the with-IGM nodes, at one z.

    Parameters
    ----------
    ssp_data : SSPData
        Template grid, ``ssp_flux`` shape ``(n_met, n_age, n_wave)`` [erg/s/Hz/Msun].
    bands : BandSpec
        The spec of the table the ratio multiplies: filter curves (observed frame
        [Angstrom], [dimensionless]), bandpass weight, base sub-band count ``K`` (without
        the extra chunk the Lyman gate adds) and whether that table carries the forced
        Lyman-limit edge (``K + 1`` chunks).
    z : float
        Redshift [dimensionless].
    igm_model : str
        Transmission law passed to :func:`igm_absorption`.
    transmission : array_like, shape (n_wave,), optional
        IGM transmission on ``ssp_data.ssp_wave`` at ``z`` [dimensionless]. When
        None it is evaluated here; :func:`subband_fold_table` passes precomputed
        rows so the z axis is batched once rather than per node.
    wave_rest, templates_T, filter_arrays : optional
        Float64 host copies from :func:`_host_inputs`, passed by
        :func:`subband_fold_table` so a table converts them once rather than per
        node. ``wave_rest`` is ``ssp_data.ssp_wave``, ``templates_T`` is
        ``ssp_data.ssp_flux`` in the transposed ``(n_wave, n_templates)`` layout
        (#2769) and ``filter_arrays`` the ``(wave, trans)`` pairs of ``filters``.
        Each is derived from the arguments above when None.

    Returns
    -------
    SubbandFold
        Arrays of shape ``(n_met, n_age, n_filters, n_chunks)``, ``n_chunks =
        K + 1`` under ``lyc_gate`` else ``K``. The ratio is zero where the bare
        integral is zero (no flux either way) and exactly one for filters the
        IGM cannot reach.
    """
    filters = list(zip(*bands.filters, strict=True))
    n_subbands, lyc_gate, convention = bands.subbands, bands.lyc_gate, bands.convention
    if wave_rest is None or templates_T is None or filter_arrays is None:
        wave_rest, templates_T, filter_arrays = _host_inputs(ssp_data, filters)
    filter_waves = [fw for fw, _ in filter_arrays]
    filter_trans = [ft for _, ft in filter_arrays]
    n_chunks = n_subbands + 1 if lyc_gate else n_subbands

    lead = tuple(np.shape(ssp_data.ssp_flux)[:-1])
    shape = (*lead, len(filters), n_chunks)
    ratio = np.ones(shape, dtype=np.float64)
    nodes = np.full(shape, np.nan, dtype=np.float64)
    phi = np.full(shape, np.nan, dtype=np.float64)
    num_rest = np.full(shape, np.nan, dtype=np.float64)
    if transmission is None:
        transmission = _transmission(igm_model, wave_rest, z)
    else:
        transmission = np.asarray(transmission, dtype=np.float64)
    reached = _absorbed_filters(transmission, wave_rest, z, filter_waves)
    if not reached:
        return SubbandFold(ratio, nodes, phi, num_rest)

    # Only the SSP nodes the reached filters' quadratures read are multiplied
    # and stacked (#2769): everything outside the slice is never indexed, so the
    # result is bit-identical to the full-grid quadrature.
    lo, hi = _touched_slice(wave_rest, [filter_waves[i] for i in reached], z, lyc_gate)
    wave_sl = wave_rest[lo:hi]
    src_T_sl = templates_T[lo:hi]
    transmission_sl = transmission[lo:hi]
    # Bare and folded templates share every filter, union grid, weight and
    # partition, so one quadrature over a stacked template axis yields both. The
    # stack is a single concatenate of the sliced rows (bare columns, then folded).
    stacked_T = np.concatenate([src_T_sl, src_T_sl * transmission_sl[:, None]], axis=1)
    spec = BandSpec(
        filters=([filter_waves[i] for i in reached], [filter_trans[i] for i in reached]),
        convention=convention,
        n_subbands=n_subbands,
        lyc_gate=lyc_gate,
    )
    # dl_cm stays 1: a constant factor of both integrals, it cancels in the ratio.
    grid = project_bands(stacked_T, wave_sl, spec, z, grid_dims=(2, *lead))
    sub_phot = np.asarray(grid.subband_phot, dtype=np.float64)
    sub_nodes = np.asarray(grid.subband_waves_rest, dtype=np.float64)
    sub_num = np.asarray(grid.subband_num_rest, dtype=np.float64)
    bare, folded = sub_phot[0], sub_phot[1]
    bare_nodes, folded_nodes = sub_nodes[0], sub_nodes[1]
    ratio[..., reached, :] = np.where(bare != 0.0, folded / np.where(bare != 0.0, bare, 1.0), 0.0)
    nodes[..., reached, :] = np.where(folded != 0.0, folded_nodes, bare_nodes)
    # The folded integrals are the linear objects: each is its own quadrature of the
    # template, so the native-slope sibling is the same quadrature on S (#3541). The
    # ratio to the bare integral is nonlinear in the flux and is not stored.
    phi[..., reached, :] = folded
    num_rest[..., reached, :] = sub_num[1]
    return SubbandFold(ratio, nodes, phi, num_rest)


def subband_fold_table(ssp_data, bands, z_grid, *, igm_model) -> SubbandFold:
    """:func:`subband_fold` on every node of a z grid, content-cached.

    The table is a build-time constant of (SSP grid, filters, z grid, partition,
    IGM law), so it is persisted beside the photometry z-table under
    ``~/.cache/tengri_precomp`` and memoized in process; see
    ``tengri.components.igm._subband_cache`` for the key and the knobs.

    Parameters
    ----------
    ssp_data, bands, igm_model
        As :func:`subband_fold`.
    z_grid : array_like, shape (n_z,)
        Redshift nodes of the z-table the folded integrals use.

    Returns
    -------
    SubbandFold
        ``ratio`` and ``nodes_rest`` are ``None``; ``phi`` and ``num_rest`` have
        shape ``(n_z, n_met, n_age, n_filters, n_chunks)``. The per-z
        :func:`subband_fold` keeps all four fields.
    """
    from tengri.components.igm import _subband_cache

    z_grid = np.asarray(z_grid, dtype=np.float64)
    if z_grid.size == 0:
        raise ValueError("subband_fold_table: z_grid is empty, so there is no table to build")
    filters = list(zip(*bands.filters, strict=True))
    key = _subband_cache.exact_fold_key(ssp_data, bands, z_grid, igm_model=igm_model)
    cached = _subband_cache.memo_get(key)
    if cached is None:
        # TABLE_FIELDS stacked on axis 0, then (n_z, n_met, n_age, n_filters, n_chunks).
        cached = _subband_cache.load(
            key,
            prefix=_subband_cache.EXACT_FOLD_PREFIX,
            expected_shape=(
                len(TABLE_FIELDS),
                z_grid.size,
                *np.shape(ssp_data.ssp_flux)[:-1],  # (n_met[, n_alpha], n_age)
                len(filters),
                None,
            ),
        )
        if cached is not None:
            _subband_cache.memo_put(key, cached)
    if cached is not None:
        cached = np.asarray(cached)
        return SubbandFold(None, None, cached[0], cached[1])

    wave_rest, templates_T, filter_arrays = _host_inputs(ssp_data, filters)
    transmissions = _transmission_table(igm_model, wave_rest, z_grid)
    table = None
    for i, (z, transmission_z) in enumerate(zip(z_grid, transmissions)):
        fold = subband_fold(
            ssp_data,
            bands,
            float(z),
            igm_model=igm_model,
            transmission=transmission_z,
            wave_rest=wave_rest,
            templates_T=templates_T,
            filter_arrays=filter_arrays,
        )
        if table is None:
            table = np.empty((len(TABLE_FIELDS), z_grid.size, *fold.phi.shape), dtype=np.float64)
        for k, name in enumerate(TABLE_FIELDS):
            table[k, i] = getattr(fold, name)
        del fold
    # One array on disk: (2, n_z, ...) = (phi, num_rest).
    _subband_cache.memo_put(key, table)
    _subband_cache.store(key, table, prefix=_subband_cache.EXACT_FOLD_PREFIX)
    return SubbandFold(None, None, table[0], table[1])
