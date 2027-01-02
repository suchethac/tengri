# SPDX-License-Identifier: BSD-3-Clause
r"""Sub-band averages of the parameter-dependent IGM factor.

The fast photometry holds, per sub-band, the light the mean IGM lets through. A patchy
damping wing or a damped Lyman-alpha absorber multiplies that light by a factor that
varies strongly inside one sub-band next to Ly-alpha, so one value at the sub-band's
centroid is not its average: a DLA of :math:`\log N_{\rm HI} = 21` at :math:`z = 7` read
F090W 72 % too bright that way. Nor is the average over the filter alone: young templates
carry a Ly-alpha line that holds much of the light next to the break. Here the factor is
averaged over each age's own spectrum, on the template nodes the exact path integrates on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.lyc import LYMAN_LIMIT_AA
from tengri.utils.band_projection import BandSpec
from tengri.utils.filter_convention import FilterConvention, filter_weight, filter_weight_np
from tengri.utils.grid_interp import subband_edges

__all__ = ["RESOLVED_BELOW_AA", "SubbandGeometry", "subband_factor_mean", "subband_geometry"]

#: Points of the uniform grid, added to the filter's own nodes, on which the equal-mass
#: sub-band edges are located.
_EDGE_GRID = 2048

#: Gauss-Legendre points per piece of a grid cell. The filter curve is the only factor that
#: is not linear there; two points leave 1e-3 in a band next to Ly-alpha, four leave 3e-4.
_POINTS = 4

#: Smallest share of light a sub-band average is formed from.
_LIVE_FLOOR = 1e-20

#: Rest wavelength [Angstrom] up to which the spectrum is resolved. Redward the factor is
#: smooth over a sub-band and its value at the sub-band's node is its average.
RESOLVED_BELOW_AA = 3000.0


@dataclass(frozen=True, eq=False)
class SubbandGeometry:
    """Filter curves and sub-band edges, observed frame.

    Attributes
    ----------
    edges : ndarray, shape (n_filters, K+1)
        Equal-filter-mass sub-band edges [Angstrom], without the Lyman-limit edge.
    filter_waves, filter_trans : ndarray, shape (n_filters, max_len)
        Filter curves [Angstrom], [dimensionless], padded by repeating the last point.
    convention : FilterConvention
        Bandpass weight.
    lyc_gate : bool
        Whether the photometry table carries the Lyman limit as an extra edge.
    n_resolved : int
        Leading nodes of the model's rest grid, through :data:`RESOLVED_BELOW_AA`.
    """

    edges: np.ndarray
    filter_waves: np.ndarray
    filter_trans: np.ndarray
    convention: FilterConvention
    lyc_gate: bool
    n_resolved: int


def subband_geometry(bands: BandSpec, wave_rest: Any) -> SubbandGeometry:
    """The partition the photometry tables of ``bands`` were built on.

    Parameters
    ----------
    bands : BandSpec
        The observation's band spec, with at least one sub-band.
    wave_rest : array_like, shape (n_wave,)
        The model's rest wavelength grid [Angstrom].

    Returns
    -------
    SubbandGeometry
        Host arrays.

    Notes
    -----
    **JIT-compatible**: no; build-time numpy.
    """
    waves = [np.asarray(w, dtype=np.float64) for w in bands.filters[0]]
    trans = [np.asarray(t, dtype=np.float64) for t in bands.filters[1]]
    edges = []
    for w, t in zip(waves, trans, strict=True):
        grid = np.union1d(w, np.linspace(w[0], w[-1], _EDGE_GRID))
        weight = np.interp(grid, w, t) * filter_weight_np(grid, bands.convention)
        edges.append(subband_edges(grid, weight, bands.subbands))
    n = max(w.size for w in waves)
    return SubbandGeometry(
        edges=np.stack(edges),
        filter_waves=np.stack([np.pad(w, (0, n - w.size), mode="edge") for w in waves]),
        filter_trans=np.stack([np.pad(t, (0, n - t.size), mode="edge") for t in trans]),
        convention=bands.convention,
        lyc_gate=bands.lyc_gate,
        n_resolved=int(np.searchsorted(np.asarray(wave_rest), RESOLVED_BELOW_AA, side="right")),
    )


def subband_factor_mean(
    geometry: SubbandGeometry,
    z: Any,
    wave_rest: Any,
    spectra: Any,
    transmission: Any,
    factor: Any,
    factor_at_node: Any,
) -> jnp.ndarray:
    r"""Average of the factor over the light each age sends through each sub-band.

    .. math::

        \langle F\rangle_{abk} =
        \frac{\int_{bk} S_a\,F\,T_{\rm mean}\,T_b\,w\,d\lambda}
             {\int_{bk} S_a\,T_{\rm mean}\,T_b\,w\,d\lambda}

    The light is linear between template nodes, as in the build-time fold this average
    multiplies. A cell that a sub-band edge cuts is shared the same way in both; weighting
    whole node cells instead mixes the two sides of the Ly-alpha step (#4433).

    Parameters
    ----------
    geometry : SubbandGeometry
        From :func:`subband_geometry`.
    z : float or jax.Array
        Source redshift; may be traced.
    wave_rest : array_like, shape (n_wave,)
        Ascending rest wavelengths [Angstrom], through :data:`RESOLVED_BELOW_AA`.
    spectra : ndarray, shape (n_age, n_wave)
        Spectrum of each age, in any one unit of :math:`L_\nu`.
    transmission, factor : ndarray, shape (n_wave,)
        Mean IGM transmission and the factor on ``wave_rest`` [dimensionless].
    factor_at_node : ndarray, shape (n_age, n_filters, n_chunks)
        The factor at each sub-band's node [dimensionless], returned where a sub-band
        reaches past ``wave_rest`` or holds no light.

    Returns
    -------
    ndarray, shape (n_age, n_filters, n_chunks)
        Dimensionless. ``n_chunks`` is ``K``, or ``K + 1`` with the Lyman-limit edge.

    Notes
    -----
    **JIT-compatible**: yes; differentiable in ``z``, the spectra and the factor.
    """
    edges = jnp.asarray(geometry.edges)
    if geometry.lyc_gate:
        limit = jnp.clip(LYMAN_LIMIT_AA * (1.0 + z), edges[:, :1], edges[:, -1:])
        edges = jnp.sort(jnp.concatenate([edges, limit], axis=1), axis=1)
    wave = jnp.asarray(wave_rest, dtype=edges.dtype) * (1.0 + z)
    # The part of each grid cell inside each sub-band, and the two linear shares on it.
    start = jnp.clip(wave[:-1], edges[:, :-1, None], edges[:, 1:, None])
    stop = jnp.clip(wave[1:], edges[:, :-1, None], edges[:, 1:, None])
    width = wave[1:] - wave[:-1]
    width = jnp.where(width > 0.0, width, 1.0)  # two nodes may coincide in float32
    points, shares = np.polynomial.legendre.leggauss(_POINTS)
    weight = jnp.zeros((*start.shape[:2], wave.shape[0]), dtype=edges.dtype)
    for point, share in zip((0.5 * (points + 1.0)).tolist(), (0.5 * shares).tolist(), strict=True):
        at = start + (stop - start) * point
        response = jax.vmap(lambda x, fw, ft: jnp.interp(x, fw, ft, left=0.0, right=0.0))(
            at, jnp.asarray(geometry.filter_waves), jnp.asarray(geometry.filter_trans)
        )
        part = share * (stop - start) * response * filter_weight(at, geometry.convention)
        right = (at - wave[:-1]) / width
        weight = weight.at[..., :-1].add(part * (1.0 - right)).at[..., 1:].add(part * right)
    peak = jnp.max(spectra, axis=1, keepdims=True)
    light = spectra / jnp.where(peak > 0.0, peak, 1.0) * transmission
    total = jnp.einsum("aw,fkw->afk", light, weight)
    passed = jnp.einsum("aw,fkw->afk", light * factor, weight)
    resolved = (total > _LIVE_FLOOR) & (edges[:, 1:] <= wave[-1])
    return jnp.where(resolved, passed / jnp.where(resolved, total, 1.0), factor_at_node)
