# SPDX-License-Identifier: BSD-3-Clause
"""Accuracy check of the WavePrecomp photometry at the prior's steepest attenuation.

``WavePrecomp`` evaluates the dust screen at ``n_subbands`` points inside each filter.
Across a UV band a steep, deep screen changes faster than that sampling resolves, so
the LUT's error there grows well past its quoted accuracy (two-component TEA, slope
-2.5, GALEX FUV at z = 0.1: 7.81 % at the default, 0.39 % at ``n_subbands=32``). The
central-parameter probe of ``_warn_if_lut_bias_amplified`` in ``inference/fitter.py``
never reaches that point, because a prior's median is a mild curve. This check
evaluates the exact and the LUT photometry once at the steepest corner of the
attenuation prior and warns when a band that still carries flux is off by more than
:data:`STEEP_CORNER_BIAS`.
"""

from __future__ import annotations

import logging

import numpy as np

from tengri.config.exceptions import PrecompBiasWarning, TengriError, warn_measured

logger = logging.getLogger(__name__)

#: Relative photometry error of the LUT against the exact path that warns [-].
STEEP_CORNER_BIAS = 1e-3
#: A band below this fraction of its dust-free flux is not reported [-]: its
#: relative error is large on a flux no measurement resolves.
STEEP_CORNER_KEPT = 1e-6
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


def steepest_attenuation_corner(spec, central: dict) -> tuple[dict, dict] | None:
    """Return ``(corner, dust_free)`` parameter dicts, or None without a free depth.

    ``corner`` takes ``central`` with every free ``dust_tau*`` at its prior's upper
    edge and every free steepness parameter at the steep edge; ``dust_free`` is the
    same point with every free ``dust_tau*`` at 0, the reference a band's kept flux
    fraction is measured against.
    """
    depths = [n for n in spec.free_params if n.startswith(_DEPTH_PREFIX)]
    if not depths:
        return None
    corner = dict(central)
    for name in spec.free_params:
        if name.startswith(_DEPTH_PREFIX):
            corner[name] = _edge(spec.get_distribution(name), upper=True)
        elif name.startswith(_STEEP_AT_LOWER):
            corner[name] = _edge(spec.get_distribution(name), upper=False)
    dust_free = {**corner, **dict.fromkeys(depths, 0.0)}
    return corner, dust_free


def _band_names(model) -> tuple[str, ...]:
    observation = getattr(model, "observation", None)
    photometry = getattr(observation, "photometry", None)
    return tuple(getattr(photometry, "names", ()) or ())


def warn_if_steep_attenuation_biased(exact_model, lut_model, central: dict, *, surface: str):
    """Warn when the LUT photometry misses the exact path at the steepest corner.

    One exact, one LUT and one dust-free exact forward. Advisory: a forward that
    cannot run at the corner is logged and the fit proceeds.

    Parameters
    ----------
    exact_model : SEDModel
        The model the LUT clone was resolved from.
    lut_model : SEDModel
        Its ``WavePrecomp`` clone; any other approximation is not checked.
    central : dict
        Free parameters at the prior medians, the point the corner starts from.
    surface : str
        The fitting surface named in the warning.

    Returns
    -------
    dict or None
        ``{"band", "bias", "kept", "corner"}`` of the worst reported band, or None.
    """
    approx = getattr(lut_model, "approx", None)
    if not getattr(approx, "wave_precomp", False):
        return None
    points = steepest_attenuation_corner(exact_model.spec, central)
    if points is None:
        return None
    corner, dust_free = points
    try:
        exact = np.asarray(exact_model.predict_photometry(corner), dtype=float)
        lut = np.asarray(lut_model.predict_photometry(corner), dtype=float)
        free = np.asarray(exact_model.predict_photometry(dust_free), dtype=float)
    except TengriError:
        logger.warning("Steep-attenuation LUT check skipped for %s.", surface, exc_info=True)
        return None
    tiny = np.finfo(float).tiny
    bias = np.abs(lut - exact) / np.maximum(np.abs(exact), tiny)
    kept = exact / np.maximum(np.abs(free), tiny)
    reported = np.where(kept > STEEP_CORNER_KEPT, bias, 0.0)
    band = int(np.argmax(reported))
    if not reported[band] > STEEP_CORNER_BIAS:
        return None
    names = _band_names(exact_model)
    label = names[band] if band < len(names) else f"band {band}"
    at = ", ".join(
        f"{name}={corner[name]:.4g}"
        for name in sorted(corner)
        if name.startswith((_DEPTH_PREFIX, *_STEEP_AT_LOWER))
    )
    warn_measured(
        f"{surface}: at the steepest attenuation the prior allows ({at}), the "
        f"WavePrecomp photometry of {label} is off the exact path by {bias[band]:.2%} "
        f"(the band keeps {kept[band]:.2e} of its dust-free flux). The LUT samples the "
        f"dust screen at n_subbands={approx.n_subbands} points per filter, too few for a curve "
        f"this steep. Use approx=WavePrecomp(n_subbands=32) or approx=None.",
        PrecompBiasWarning,
        stacklevel=3,
        forward_bias=float(bias[band]),
        kept_fraction=float(kept[band]),
        worst_channel=band,
    )
    return {"band": band, "bias": float(bias[band]), "kept": float(kept[band]), "corner": corner}
