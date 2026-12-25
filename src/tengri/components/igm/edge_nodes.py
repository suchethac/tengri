# SPDX-License-Identifier: BSD-3-Clause
r"""IGM transmission as node weights of a band integral, exact across Lyman alpha.

The mean IGM transmission steps at rest-frame 1215.67 Angstrom, inside one cell of the
rest grid, and that cell often holds a bright Ly-alpha line. A band integral on the grid
nodes multiplies the spectrum by the transmission *at* the two nodes around the step, so it
sees a ramp across the cell where the curve has a step, and the flux of the band is off by
the ramp's error times the line: 1 to 7 % for young templates.

The spectrum between two nodes is the linear interpolant of its node values, so the light
transmitted through a cell is a weighted sum of those two values. The weights are the
averages of :math:`T` over each node's interpolation share, computed here for the cell that
holds the step.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np

from tengri.components.igm.dla import _WL_LYA
from tengri.components.igm.igm import igm_absorption

__all__ = ["edge_node_transmission", "mean_igm_node_transmission"]

#: Gauss-Legendre points on each side of the step. A damping wing is steep but smooth there.
_POINTS = 4


def edge_node_transmission(
    transmission: jnp.ndarray,
    wave_rest: jnp.ndarray,
    curve: Callable[[jnp.ndarray], jnp.ndarray],
) -> jnp.ndarray:
    r"""Replace the two node values around Ly-alpha by their share-weighted averages.

    With the step at fraction :math:`s` of the cell :math:`[\lambda_j, \lambda_{j+1}]` of
    width :math:`h`, and :math:`t` the position in the cell,

    .. math::

        a_0 = 2\int_0^1 (1 - t)\,T\,dt, \qquad a_1 = 2\int_0^1 t\,T\,dt,

    each integral split at :math:`s`. A node's weight also covers its other cell, of width
    :math:`h_l` (:math:`h_r`), where :math:`T` is smooth and keeps its node value:

    .. math::

        T_j \to \frac{h_l T_j + h a_0}{h_l + h}, \qquad
        T_{j+1} \to \frac{h_r T_{j+1} + h a_1}{h_r + h}.

    Parameters
    ----------
    transmission : ndarray, shape (n_wave,)
        ``curve(wave_rest)`` [dimensionless].
    wave_rest : ndarray, shape (n_wave,)
        Ascending rest wavelengths [Angstrom].
    curve : callable
        Transmission [dimensionless] at rest wavelengths [Angstrom], shape-preserving on
        1-D input.

    Returns
    -------
    ndarray, shape (n_wave,)
        Node weights [dimensionless]. Unchanged when the step, or a neighboring cell of
        the one that holds it, lies outside the grid.

    Notes
    -----
    **JIT/grad/vmap-safe.** Use the result to weight a spectrum that is integrated through
    a band. It is not the transmission at the two wavelengths: a spectrum shown or read
    pixel by pixel needs ``transmission`` itself.
    """
    n = wave_rest.shape[0]
    if n < 4:
        return transmission
    found = jnp.searchsorted(wave_rest, _WL_LYA, side="left") - 1
    j = jnp.clip(found, 1, n - 3)
    left, w0, w1, right = (wave_rest[j + k] for k in (-1, 0, 1, 2))
    h = w1 - w0
    s = jnp.clip((_WL_LYA - w0) / h, 0.0, 1.0)
    x, q = np.polynomial.legendre.leggauss(_POINTS)
    unit, share = jnp.asarray(0.5 * (x + 1.0)), jnp.asarray(0.5 * q)
    t = jnp.concatenate([s * unit, s + (1.0 - s) * unit])
    dt = jnp.concatenate([s * share, (1.0 - s) * share])
    inside = curve(w0 + h * t)
    a0 = 2.0 * jnp.sum(dt * (1.0 - t) * inside)
    a1 = 2.0 * jnp.sum(dt * t * inside)
    t0, t1 = transmission[j], transmission[j + 1]
    new0 = ((w0 - left) * t0 + h * a0) / (w1 - left)
    new1 = ((right - w1) * t1 + h * a1) / (right - w0)
    ok = found == j
    pair = jnp.where(ok, jnp.stack([new0, new1]), jnp.stack([t0, t1]))
    return transmission.at[jnp.stack([j, j + 1])].set(pair.astype(transmission.dtype))


def mean_igm_node_transmission(wave_rest, z, igm_model: str) -> jnp.ndarray:
    """Mean-IGM transmission as node weights of a band integral.

    Parameters
    ----------
    wave_rest : array_like, shape (n_wave,)
        Ascending rest wavelengths [Angstrom].
    z : float or jax.Array
        Source redshift [dimensionless].
    igm_model : str
        Transmission law passed to :func:`igm_absorption`.

    Returns
    -------
    ndarray, shape (n_wave,)
        :func:`edge_node_transmission` of the mean IGM, without patchy or DLA terms
        [dimensionless].

    Notes
    -----
    **JIT/grad/vmap-safe.**
    """

    def curve(wave):
        return igm_absorption(
            wave * (1.0 + z), z, igm_patchy=False, igm_model=igm_model, use_dla=False
        )

    wave_rest = jnp.asarray(wave_rest)
    return edge_node_transmission(curve(wave_rest), wave_rest, curve)
