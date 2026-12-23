# SPDX-License-Identifier: BSD-3-Clause
"""Band-table and term-shape adapter for the analytic radio components.

Registered in :mod:`tengri.forward.precompute.registry` for the
three radio components in :mod:`tengri.components.radio.radio`, and consumed
through the band-table path (``BAND_SLOTS`` / ``band_table``) and the term
shape tables (``term_shape_table``):

1. **radio_synchrotron**: star-forming synchrotron via the Bell+2003 fixed-q
   far-IR/radio correlation.  One free axis: ``radio_alpha_sf`` (spectral index).
2. **radio_freefree**: thermal bremsstrahlung from HII regions, Murphy+2011
   calibration.  One free axis: ``radio_alpha_ff``.
3. **radio_agn_jet**: radio-loudness scaled AGN jet power law.  One free
   axis: ``radio_alpha_agn``.

Each component has a multiplicative scalar runtime input (``L_ir`` for SF
synchrotron and free-free, ``L_agn_bol`` for AGN jet) plus its spectral-index
axis.  Each term is tabulated at unit amplitude over its axis; the component
applies the luminosity amplitude at runtime.

.. note::

   For the present pure power-law radio models the spectrum is closed-form,
   so the runtime path (``radio_sfr_bell2003``, ``radio_freefree``,
   ``radio_agn``) is already cheap; these tables serve the band-projected
   photometry path (``approx=WavePrecomp()``) only.

References
----------
.. [1] E. F. Bell, "Estimating star formation rates from infrared and radio
   luminosities: The origin of the radio-infrared correlation," ApJ, 586, 794
   (2003). https://doi.org/10.1086/367829
.. [2] E. J. Murphy et al., "Calibrating extinction-free star formation rate
   diagnostics with 33 GHz free-free emission in NGC 6946," ApJ, 737, 67
   (2011). https://doi.org/10.1088/0004-637X/737/2/67
.. [3] P. F. Hopkins et al., "An observational determination of the bolometric
   quasar luminosity function," ApJ, 654, 731 (2007).
   https://doi.org/10.1086/509629
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np

from tengri.components.radio.radio import (
    radio_agn as _radio_agn,
    radio_freefree as _radio_freefree,
    radio_sfr_bell2003 as _radio_synchrotron,
)
from tengri.forward.precompute import reach_axes
from tengri.utils.filter_convention import FilterConvention

# Each radio sub-model precomputes along one parameter axis.
AXIS_PARAMS_SYNCHROTRON = ("radio_alpha_sf",)
AXIS_PARAMS_FREEFREE = ("radio_alpha_ff",)
AXIS_PARAMS_AGN_JET = ("radio_alpha_agn",)

# Protocol-required dict form for multi-model module.
AXIS_PARAMS: dict[str, tuple[str, ...]] = {
    "radio_synchrotron": AXIS_PARAMS_SYNCHROTRON,
    "radio_freefree": AXIS_PARAMS_FREEFREE,
    "radio_agn_jet": AXIS_PARAMS_AGN_JET,
}


def _axis(
    param_name: str,
    supplied: Any,
    literal: np.ndarray,
    parameters: Any,
) -> np.ndarray:
    """Node axis of ``param_name``: the supplied one checked against the reach, or the hull.

    The default is ``literal`` widened to the parameter's reach (``reach_axes.hull_axis``).
    """
    literal = np.asarray(literal, dtype=np.float64)
    support = reach_axes.active_support(
        param_name, parameters, (float(literal.min()), float(literal.max()))
    )
    if supplied is None:
        return reach_axes.hull_axis(literal, support)
    axis = np.asarray(supplied, dtype=np.float64)
    reach_axes.check_user_axis(param_name, axis, support)
    return axis


#: Shape parameters each radio term's table depends on, per registry key. A free one outside
#: the table's own axis declines the table: its shape would move under a fixed table.
TERM_SHAPE_PARAMS: dict[str, tuple[str, ...]] = {
    "radio_synchrotron": ("radio_alpha_sf",),
    "radio_freefree": ("radio_alpha_ff", "radio_T_e"),
    "radio_agn_jet": ("radio_alpha_agn", "radio_log_nu_cut"),
}


def _term_shape_fn(model: str, fixed: Mapping[str, float], wave: Any):
    """Unit-amplitude shape of one term as a function of its axis value(s).

    The amplitude-carrying inputs are set to 1: the table is normalized at ``lam_ref``, so
    any scale cancels. Shape parameters outside the axis are read from ``fixed``.
    """
    if model == "radio_synchrotron":
        return lambda values: _radio_synchrotron(wave, L_ir=1.0, alpha_sf=float(values[0]))
    if model == "radio_freefree":
        return lambda values: _radio_freefree(
            wave, 1.0, T_e=float(fixed["radio_T_e"]), alpha_ff=float(values[0])
        )
    return lambda values: _radio_agn(
        wave,
        1.0,
        radio_loudness=0.0,
        alpha_agn=float(values[0]),
        log_nu_cut=float(fixed["radio_log_nu_cut"]),
    )


def term_shape_table(
    *,
    wave: Any,
    filter_waves_padded: Any,
    filter_trans_padded: Any,
    redshift: float,
    parameters: Any,
    model: str,
    term: str | None = None,
    convention: FilterConvention,
) -> dict | None:
    """Shape-only band table of one radio term, built through the shared normalizer.

    Parameters
    ----------
    wave : ndarray, shape (n_wave,)
        Rest-frame wavelength grid [Angstrom] the term is evaluated on at predict.
    filter_waves_padded, filter_trans_padded : ndarray, shape (n_filters, max_len)
        Padded observed-frame filter curves.
    redshift : float
        The single ``Fixed`` redshift [dimensionless].
    parameters : Parameters
        Model spec; supplies the free set and the fixed values of the non-axis shape parameters.
    model : str
        Registry key: ``"radio_synchrotron"``, ``"radio_freefree"`` or ``"radio_agn_jet"``.
    term : str, optional
        The emitter term the table serves. Accepted for the call shared with the X-ray
        adapter; each radio key carries exactly one term, so it is not read.

    Returns
    -------
    dict or None
        ``tengri.components._term_shape_table.build_term_shape_table`` output, or ``None``
        when a shape parameter other than the axis is free (the table would be wrong).

    Notes
    -----
    **JIT-compatible**: no, build-time NumPy and JAX integrals.
    """
    from tengri.components._term_shape_table import build_term_shape_table

    axis = AXIS_PARAMS[model][0]
    free = set(parameters.free_params)
    if free & (set(TERM_SHAPE_PARAMS[model]) - {axis}):
        return None
    fixed = parameters.get_fixed_values()
    literal = {
        "radio_synchrotron": np.linspace(0.5, 1.0, 8, dtype=np.float64),
        "radio_freefree": np.linspace(-0.2, 0.0, 6, dtype=np.float64),
        "radio_agn_jet": np.linspace(0.4, 1.2, 8, dtype=np.float64),
    }[model]
    nodes = _axis(axis, None, literal, parameters)
    return build_term_shape_table(
        _term_shape_fn(model, fixed, jnp.asarray(wave)),
        {axis: nodes},
        wave,
        filter_waves_padded,
        filter_trans_padded,
        redshift,
        convention=convention,
    )


#: Band-table slots this adapter provides, read through :func:`band_table`.
BAND_SLOTS: tuple[str, ...] = ("term_band_response", "term_shape_table")


def band_table(ctx, *, component: str, slot: str):
    """Build one term slot of ``component``: the rank-1 band response or the shape tables."""
    from tengri.components._term_response_table import term_band_table

    return term_band_table(ctx, component=component, slot=slot)
