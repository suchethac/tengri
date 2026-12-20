# SPDX-License-Identifier: BSD-3-Clause
"""Band-table and term-shape adapter for the analytic X-ray components.

Registered in :mod:`tengri.forward.precompute.registry` for the
three X-ray emitters in :mod:`tengri.components.xray.xray`, and consumed
through the band-table path (``BAND_SLOTS`` / ``band_table``) and the term
shape tables (``term_shape_table``):

1. **xray_xrb**: high- and low-mass X-ray binaries (HMXB+LMXB), Grimm+2003
   and Gilfanov+2004 calibrations.  Free axes: ``xray_gamma_hmxb``,
   ``xray_gamma_lmxb``.
2. **xray_corona**; AGN corona via the α_OX relation (Lusso+2010 / Just+2007).
   Free axes: ``xray_gamma_agn``, ``xray_delta_alpha_ox``.
3. **xray_corona_lopez24**; AGN corona via the α_IRX relation (López+2024,
   Yang+2022 anisotropy).  Free axes: ``xray_gamma_agn``, ``xray_alpha_irx``.

Each term is tabulated at unit amplitude over its shape axis; the component
applies the luminosity amplitude at runtime.  The hot-gas term has no shape
parameter.

.. note::

   The current X-ray models are closed-form power-law-with-cutoff spectra,
   so the runtime path is already cheap; these tables serve the band-projected
   photometry path (``approx=WavePrecomp()``) only.

References
----------
.. [1] G. Grimm, M. Gilfanov, and R. Sunyaev, "High-mass X-ray binaries as a
   star formation rate indicator in distant galaxies," MNRAS, 339, 793 (2003).
   https://doi.org/10.1046/j.1365-8711.2003.06224.x
.. [2] M. Gilfanov, "Low-mass X-ray binaries as a stellar mass indicator for
   the host galaxy," MNRAS, 349, 146 (2004).
   https://doi.org/10.1111/j.1365-2966.2004.07473.x
.. [3] E. Lusso et al., "The X-ray to optical-UV luminosity ratio of X-ray
   selected type 1 AGN in XMM-COSMOS," A&A, 512, A34 (2010).
   https://doi.org/10.1051/0004-6361/200913298
.. [4] I. E. Lopez et al., "A CIGALE module tailored (not only) for
   low-luminosity active galactic nuclei," A&A, 692, A209 (2024).
   arXiv:2404.16938. https://doi.org/10.1051/0004-6361/202450510
.. [5] G. Yang et al., "Fitting AGN/Galaxy X-Ray-to-radio SEDs with CIGALE
   and Improvement of the Code," ApJ, 927, 192 (2022).
   https://doi.org/10.3847/1538-4357/ac4971
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np

from tengri.components.xray.xray import (
    xray_agn_corona as _xray_corona,
    xray_agn_corona_lopez24 as _xray_corona_lopez24,
    xray_hotgas as _xray_hotgas,
    xray_xrb_terms as _xray_xrb_terms,
)
from tengri.forward.precompute import reach_axes
from tengri.utils.filter_convention import FilterConvention
from tengri.utils.physics_constants import C_AA as _C_AA

AXIS_PARAMS_XRB = ("xray_gamma_hmxb", "xray_gamma_lmxb")
AXIS_PARAMS_CORONA = ("xray_gamma_agn", "xray_delta_alpha_ox")
AXIS_PARAMS_CORONA_LOPEZ24 = ("xray_gamma_agn", "xray_alpha_irx")

AXIS_PARAMS: dict[str, tuple[str, ...]] = {
    "xray_xrb": AXIS_PARAMS_XRB,
    "xray_corona": AXIS_PARAMS_CORONA,
    "xray_corona_lopez24": AXIS_PARAMS_CORONA_LOPEZ24,
}

_LOG_L12_REF = float(np.log10(1.0e30 * _C_AA / 1.2e5))  # log10 nu L_nu(12 um) [dex re erg/s]


_DEFAULT_GRIDS = {
    "xray_xrb": (
        np.linspace(1.7, 2.3, 5, dtype=np.float64),
        np.linspace(1.4, 1.9, 5, dtype=np.float64),
    ),
    "xray_corona": (
        np.linspace(1.5, 2.3, 6, dtype=np.float64),
        np.linspace(-1.8, -1.0, 6, dtype=np.float64),
    ),
    "xray_corona_lopez24": (
        np.linspace(1.5, 2.3, 6, dtype=np.float64),
        np.linspace(0.0, 0.6, 6, dtype=np.float64),
    ),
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


#: Shape parameters each X-ray term's table depends on, per term and registry key. The term's own
#: axis is one of them; any other listed parameter that is free declines the table. The hot-gas
#: term has no shape parameter: its photon index and cutoff are fixed inside the component. The
#: XRB terms carry no ``xray_E_cut``: the component never passes the corona's cutoff to them
#: (Yang+2020 fixes the XRB cutoff at 100 keV, ``xray.XRB_E_CUT_KEV``, #2944).
TERM_SHAPE_PARAMS: dict[str, dict[str, tuple[str, ...]]] = {
    "xray_xrb": {
        "hmxb": ("xray_gamma_hmxb",),
        "lmxb": ("xray_gamma_lmxb",),
        "hotgas": (),
    },
    "xray_corona": {"agn": ("xray_gamma_agn", "xray_E_cut", "xray_log_nh")},
    "xray_corona_lopez24": {"agn": ("xray_gamma_agn", "xray_E_cut", "xray_log_nh")},
}

#: The table axis of each term: a parameter name, or None for a term with no shape axis.
TERM_AXIS: dict[str, dict[str, str | None]] = {
    "xray_xrb": {"hmxb": "xray_gamma_hmxb", "lmxb": "xray_gamma_lmxb", "hotgas": None},
    "xray_corona": {"agn": "xray_gamma_agn"},
    "xray_corona_lopez24": {"agn": "xray_gamma_agn"},
}

#: Reference luminosity of the unit-amplitude shape evaluations; the table is normalized at
#: ``lam_ref``, so any positive value cancels.
_L_2500_UNIT = 1.0e30  # erg/s/Hz


def _term_shape_fn(term: str, model: str, fixed: Mapping[str, float], wave: Any):
    """Unit-amplitude shape of one X-ray term as a function of its axis value (or ``()``).

    Uses the component's own spectral functions with the amplitude-carrying inputs set to unity.
    """
    if model == "xray_xrb":
        if term == "hotgas":
            return lambda values: _xray_hotgas(wave, sfr=1.0)
        free_slot = "gamma_hmxb" if term == "hmxb" else "gamma_lmxb"
        held_slot = "gamma_lmxb" if term == "hmxb" else "gamma_hmxb"
        held_param = "xray_gamma_lmxb" if term == "hmxb" else "xray_gamma_hmxb"

        # The other photon index is not read by this term. A free one is absent from ``fixed``,
        # so it takes the midpoint of its literal grid; the value cannot reach the term.
        held_default = float(np.mean(_DEFAULT_GRIDS["xray_xrb"][1 if term == "hmxb" else 0]))
        held_value = float(fixed[held_param]) if held_param in fixed else held_default

        # No ``E_cut``: the component's XRB terms take the model's own fixed cutoff, so the table
        # must too. Passing the corona's ``xray_E_cut`` here built a 300 keV table against a 100
        # keV exact path (4.4% at 2-20 A, #2944).
        def _xrb(values):
            gammas = {free_slot: float(values[0]), held_slot: held_value}
            return _xray_xrb_terms(
                wave,
                sfr=1.0,
                stellar_mass=1.0e10,
                **gammas,
            )[term]

        return _xrb
    if model == "xray_corona":
        return lambda values: _xray_corona(
            wave,
            l_2500_30deg_erg_hz=_L_2500_UNIT,
            gamma=float(values[0]),
            E_cut=float(fixed["xray_E_cut"]),
            delta_alpha_ox=0.0,
            apply_anisotropy=False,
            log_nh=float(fixed["xray_log_nh"]),
        )
    return lambda values: _xray_corona_lopez24(
        wave,
        log_l_12um_erg=_LOG_L12_REF,
        alpha_irx=0.3,
        gamma=float(values[0]),
        E_cut=float(fixed["xray_E_cut"]),
        apply_anisotropy=False,
        log_nh=float(fixed["xray_log_nh"]),
    )


def term_shape_table(
    *,
    wave: Any,
    filter_waves_padded: Any,
    filter_trans_padded: Any,
    redshift: float,
    parameters: Any,
    model: str,
    term: str,
    convention: FilterConvention,
) -> dict | None:
    """Shape-only band table of one X-ray term, built through the shared normalizer.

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
        Registry key: ``"xray_xrb"``, ``"xray_corona"`` or ``"xray_corona_lopez24"``.
    term : str
        The emitter term: ``"hmxb"``, ``"lmxb"``, ``"hotgas"`` (under ``"xray_xrb"``) or
        ``"agn"`` (under a corona key).

    Returns
    -------
    dict or None
        ``tengri.components._term_shape_table.build_term_shape_table`` output, or ``None``
        when a non-axis shape parameter of this term is free (the table would be wrong).

    Notes
    -----
    **JIT-compatible**: no, build-time NumPy and JAX integrals.
    """
    from tengri.components._term_shape_table import build_term_shape_table

    axis = TERM_AXIS[model][term]
    free = set(parameters.free_params)
    if free & (set(TERM_SHAPE_PARAMS[model][term]) - ({axis} if axis else set())):
        return None
    fixed = parameters.get_fixed_values()
    if axis is None:
        axes: dict[str, np.ndarray] = {}
    else:
        slot = AXIS_PARAMS[model].index(axis)
        literal = _DEFAULT_GRIDS[model][slot]
        axes = {axis: _axis(axis, None, literal, parameters)}
    return build_term_shape_table(
        _term_shape_fn(term, model, fixed, jnp.asarray(wave)),
        axes,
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
