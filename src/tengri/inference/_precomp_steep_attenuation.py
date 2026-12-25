# SPDX-License-Identifier: BSD-3-Clause
"""The steepest attenuation corner of a prior, for the LUT-bias advisory.

``WavePrecomp`` evaluates the dust screen at ``n_subbands`` points inside each filter.
Across a UV band a steep, deep screen changes faster than that sampling resolves, so
the LUT's error there grows well past its quoted accuracy (two-component TEA, slope
-2.5, GALEX FUV at z = 0.1: 7.81 % at the default, 0.39 % at ``n_subbands=32``). The
central-parameter probe of ``_warn_if_lut_bias_amplified`` in ``inference/fitter.py``
never reaches that point, because a prior's median is a mild curve. That advisory
also evaluates the LUT and the exact photometry at the corner built here and prices
the difference in noise units, ``|lut - exact| / sigma``: one estimate and one
threshold for the LUT's accuracy wherever it is probed.
"""

from __future__ import annotations

import numpy as np

#: Attenuation-depth parameters, pushed to the upper prior edge.
_DEPTH_PREFIX = "dust_tau"
#: Curve-shape parameters whose lower prior edge is the steepest curve: a more
#: negative power-law slope or ``delta``, a smaller ``R_V``.
_STEEP_AT_LOWER = ("dust_tea_slope", "dust_slope", "dust_delta", "dust_Rv")


def _edge(dist, upper: bool) -> float:
    """The prior edge of ``dist``; two standard units out when it is unbounded."""
    lo, hi = dist.bounds
    edge = hi if upper else lo
    if edge is not None and np.isfinite(edge):
        return float(edge)
    return float(dist.unstandardize(2.0 if upper else -2.0))


def steepest_attenuation_corner(spec, central: dict) -> dict | None:
    """Return ``central`` moved to the prior's steepest attenuation, or None.

    Every free ``dust_tau*`` goes to its prior's upper edge and every free steepness
    parameter to its steep edge. None when no depth is free: a fixed screen is the same
    at every point of the prior, so the central probe already sees it.
    """
    # A tied parameter moves with its source, so the corner is set on the source.
    free = {n: n for n in spec.free_params}
    ties = {t: s for t, s in getattr(spec, "mirrors", {}).items() if s in free}
    steep = {n: s for n, s in {**free, **ties}.items() if n.startswith(_STEEP_AT_LOWER)}
    depths = {n: s for n, s in {**free, **ties}.items() if n.startswith(_DEPTH_PREFIX)}
    if not depths:
        return None
    corner = dict(central)
    for name in steep.values():
        corner[name] = _edge(spec.get_distribution(name), upper=False)
    for name in depths.values():
        corner[name] = _edge(spec.get_distribution(name), upper=True)
    return corner


def corner_lut_error(exact_model, lut_model, central: dict):
    """Absolute LUT photometry error at the steepest attenuation corner, per band.

    Parameters
    ----------
    exact_model, lut_model : SEDModel
        The model and its ``WavePrecomp`` clone; any other pair returns None.
    central : dict
        Free parameters at the prior medians, the point the corner starts from.

    Returns
    -------
    (ndarray, ndarray, dict) or None
        ``|lut - exact|`` and the exact photometry, each shape (n_bands,)
        [erg/s/cm^2/Hz], at the corner, and the corner itself.
    """
    if not getattr(getattr(lut_model, "approx", None), "wave_precomp", False):
        return None
    corner = steepest_attenuation_corner(exact_model.spec, central)
    if corner is None:
        return None
    exact = np.asarray(exact_model.predict_photometry(corner), dtype=float).reshape(-1)
    lut = np.asarray(lut_model.predict_photometry(corner), dtype=float).reshape(-1)
    return np.abs(lut - exact), exact, corner


def corner_clause(corner: dict) -> str:
    """The attenuation parameters of ``corner`` as ``name=value`` text for a message."""
    return ", ".join(
        f"{name}={corner[name]:.4g}"
        for name in sorted(corner)
        if name.startswith((_DEPTH_PREFIX, *_STEEP_AT_LOWER))
    )
