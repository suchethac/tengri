# SPDX-License-Identifier: BSD-3-Clause
"""Canonical time-window-averaged SFR helper.

The forward model exposes a single quantity ``_sfr_current`` to all
SFR-driven downstream components (radio, X-ray, nebular Q_H scaling).
Historically this was set to ``sfr[-1]``: the SFR at the boundary of
whichever lookback grid happened to be in scope. That convention silently
returned an "old SFR" rather than a recent one for non-constant SFHs
because the canonical lookback grid runs ``[1 Myr -> 13.8 Gyr]`` and the
last index is the **oldest** bin, not the most recent.

This module provides the canonical replacement: a time-weighted average
of SFR over the most recent ``window_yr`` years (default 10 Myr,
matching the radio / H-alpha / X-ray timescale of Murphy et al. 2011).
"""

from __future__ import annotations

import jax.numpy as jnp


def time_weighted_sfr(
    sfr: jnp.ndarray,
    lbt_grid: jnp.ndarray,
    window_yr: float = 1e7,
) -> jnp.ndarray:
    r"""Mean SFR over the last ``window_yr`` years: the mass formed in the window over its length.

    .. math::

        \langle\mathrm{SFR}\rangle_{T}
            = \frac{1}{T}\int_0^{T} \mathrm{SFR}(t)\,dt

    with :math:`T` = ``window_yr`` [yr] and SFR(t) [Msun/yr] the linear
    interpolant of the history, held flat at its first node back to lookback 0
    (the grid starts at its first node, 1 Myr on the default grid). The window
    edge is a partial cell. This is the same integral
    :func:`~tengri.components.stellar.component.support_mass` takes over the
    whole history, so a constant SFR returns its level and a burst of mass
    :math:`M` inside the window returns :math:`M / T` (#3228).

    Parameters
    ----------
    sfr : array_like, shape (n_grid,)
        SFR(t) on the lookback-time grid [Msun/yr].
    lbt_grid : array_like, shape (n_grid,)
        Lookback-time grid, **ascending** (oldest bin last) [yr].
    window_yr : float, optional
        Time window over which to average [yr]. Default ``1e7`` (10 Myr),
        matching the Murphy+2011 radio-SFR / H-alpha / X-ray timescale.

    Returns
    -------
    scalar ndarray
        Mean SFR over the window [Msun/yr]. A window shorter than the first
        node returns ``sfr[0]``.

    Notes
    -----
    **JIT-compatible**: yes, ``jnp.where`` + ``jnp.interp`` on a fixed-shape
    array (no boolean indexing). Differentiable in ``sfr``.

    **Physical interpretation**: 10 Myr is the canonical SFR-tracer
    timescale for radio free-free / synchrotron, X-ray HMXB, and
    H-alpha-derived SFR; 100 Myr (``window_yr=1e8``) is the standard
    Kennicutt 1998 / FUV-continuum window.

    References
    ----------
    .. [1] Murphy, E. J., et al. 2011, "Calibrating Extinction-free
       Star Formation Rate Diagnostics with 33 GHz Free-free Emission
       in NGC 6946", ApJ, 737, 67.
       https://doi.org/10.1088/0004-637X/737/2/67
       arXiv:1105.4877.
    .. [2] Kennicutt, R. C., & Evans, N. J. 2012, "Star Formation in
       the Milky Way and Nearby Galaxies", ARA&A, 50, 531.
       https://doi.org/10.1146/annurev-astro-081811-125610.
    """
    sfr = jnp.asarray(sfr)
    t = jnp.asarray(lbt_grid)
    inside = t <= window_yr
    t_c = jnp.where(inside, t, window_yr)
    s_c = jnp.where(inside, sfr, jnp.interp(window_yr, t, sfr))
    mass = jnp.trapezoid(s_c, t_c) + s_c[0] * t_c[0]
    return mass / window_yr


__all__ = ["time_weighted_sfr"]
