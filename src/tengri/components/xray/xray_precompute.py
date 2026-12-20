# SPDX-License-Identifier: BSD-3-Clause
"""Precompute adapter for analytic X-ray components.

Implements :class:`~tengri.forward.precompute.protocol.PrecomputeModule` for
three X-ray emitters in :mod:`tengri.components.xray.xray`:

1. **xray_xrb**: high- and low-mass X-ray binaries (HMXB+LMXB), Grimm+2003
   and Gilfanov+2004 calibrations.  Free axes: ``xray_gamma_hmxb``,
   ``xray_gamma_lmxb``.
2. **xray_corona**; AGN corona via the α_OX relation (Lusso+2010 / Just+2007).
   Free axes: ``xray_gamma_agn``, ``xray_delta_alpha_ox``.
3. **xray_corona_lopez24**; AGN corona via the α_IRX relation (López+2024,
   Yang+2022 anisotropy).  Free axes: ``xray_gamma_agn``, ``xray_alpha_irx``.

Each model is L-linear in its scalar luminosity input (SFR×stellar_mass for
XRBs; L_agn_bol for corona; l_12um for the López24 corona).  Auto-collapses
Fixed axes via ``slice_fixed_axes``.

.. note::

   The current X-ray models are closed-form power-law-with-cutoff spectra,
   so the runtime path is already cheap. These precompute adapters exist to
   establish the ``(scale, *axes) -> photometry`` contract that tabulated
   future models (e.g. Comptonization tables, reflection grids, ionized
   absorber transmission cubes) will need; benchmark before assuming a
   speedup over the analytic runtime path.  See
   ``bench/scripts/benchmark_precompute_analytic.py``.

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
    xray_xrb as _xray_xrb,
    xray_xrb_terms as _xray_xrb_terms,
)
from tengri.forward.precompute import reach_axes
from tengri.forward.precompute.templates import (
    build_template_photometry_lookup,
    collapse_fixed_axes,
    precompute_template_photometry,
)
from tengri.utils.filter_convention import FilterConvention
from tengri.utils.grid_interp import PreintegratedGrid
from tengri.utils.host_array import device_table, host_array
from tengri.utils.physics_constants import C_AA as _C_AA

AXIS_PARAMS_XRB = ("xray_gamma_hmxb", "xray_gamma_lmxb")
AXIS_PARAMS_CORONA = ("xray_gamma_agn", "xray_delta_alpha_ox")
AXIS_PARAMS_CORONA_LOPEZ24 = ("xray_gamma_agn", "xray_alpha_irx")

AXIS_PARAMS: dict[str, tuple[str, ...]] = {
    "xray_xrb": AXIS_PARAMS_XRB,
    "xray_corona": AXIS_PARAMS_CORONA,
    "xray_corona_lopez24": AXIS_PARAMS_CORONA_LOPEZ24,
}

# Standard rest-frame wavelength grid covering 0.01–100 keV plus an optical tail.
# 0.01 keV ≈ 124 Å; 100 keV ≈ 0.124 Å.
_WAVE_REST = host_array(np.logspace(-1.0, 4.0, 1024, dtype=np.float64))  # 0.1 to 1e4 Å

# Reference scales chosen to keep the L-linear runtime rescaling well-conditioned.
_SFR_REF = 1.0  # Msun/yr
_MSTAR_REF = 1.0e10  # Msun
_LBOL_REF = 1.0e44  # erg/s
_LOG_L12_REF = float(np.log10(1.0e30 * _C_AA / 1.2e5))  # log10 nu L_nu(12 um) [dex re erg/s]


def _build_grid_xrb(
    filter_waves: list,
    filter_trans: list,
    redshift: float,
    gamma_h_grid: np.ndarray,
    gamma_l_grid: np.ndarray,
    *,
    convention: FilterConvention,
) -> PreintegratedGrid:
    gamma_h_grid = np.asarray(gamma_h_grid, dtype=np.float64)
    gamma_l_grid = np.asarray(gamma_l_grid, dtype=np.float64)
    templates = np.empty((gamma_h_grid.size, gamma_l_grid.size, _WAVE_REST.size), dtype=np.float64)
    for i, gh in enumerate(gamma_h_grid):
        for j, gl in enumerate(gamma_l_grid):
            templates[i, j] = np.asarray(
                _xray_xrb(
                    device_table(_WAVE_REST),
                    sfr=_SFR_REF,
                    stellar_mass=_MSTAR_REF,
                    gamma_hmxb=float(gh),
                    gamma_lmxb=float(gl),
                )
            )
    return precompute_template_photometry(
        templates=templates,
        wave_rest=np.asarray(_WAVE_REST),
        filter_waves=[np.asarray(fw, dtype=np.float64) for fw in filter_waves],
        filter_trans=[np.asarray(ft, dtype=np.float64) for ft in filter_trans],
        axes=(gamma_h_grid, gamma_l_grid),
        redshift=redshift,
        dl_cm=1.0,
        energy_normalize=False,
        units="lnu",
        convention=convention,
    )


def _build_grid_corona(
    filter_waves: list,
    filter_trans: list,
    redshift: float,
    gamma_grid: np.ndarray,
    alpha_ox_grid: np.ndarray,
    *,
    convention: FilterConvention,
) -> PreintegratedGrid:
    gamma_grid = np.asarray(gamma_grid, dtype=np.float64)
    alpha_ox_grid = np.asarray(alpha_ox_grid, dtype=np.float64)
    # Convert reference L_bol → L_2500_30deg via BC_2500 = 5.15 (Shen+2008 3000 Å, at 2500 Å).
    # The runtime parameter xray_delta_alpha_ox is a delta offset to the Just+2007
    # empirical prior at this L_2500. The grid axis is now indexed by delta
    # values (not absolute), so the grid lookup directly uses xray_delta_alpha_ox
    # as the axis coordinate. Internally, we compute the prior to apply.
    _NU_2500 = 1.199e15  # Hz
    _BC_2500 = 5.15  # Shen+2008 3000 A value, applied at 2500 A (approximation)
    L_2500_REF = _LBOL_REF / (_BC_2500 * _NU_2500)  # erg/s/Hz
    # Steffen+2006 relation (quoted by Just+2007, Eq. 2) at L_2500_REF.
    alpha_ox_prior = -0.137 * np.log10(L_2500_REF) + 2.638
    # Interpret the grid axis as delta_alpha_ox (offset to the prior)
    delta_alpha_ox_axis = alpha_ox_grid - alpha_ox_prior
    templates = np.empty((gamma_grid.size, alpha_ox_grid.size, _WAVE_REST.size), dtype=np.float64)
    for i, g in enumerate(gamma_grid):
        for j, daox in enumerate(delta_alpha_ox_axis):
            templates[i, j] = np.asarray(
                _xray_corona(
                    device_table(_WAVE_REST),
                    l_2500_30deg_erg_hz=L_2500_REF,
                    gamma=float(g),
                    delta_alpha_ox=float(daox),
                    # Templates are anchored at the Yang+2020 30° reference
                    # (anisotropy factor exactly 1). The inclination factor
                    # is a wavelength-independent scalar: consumers fold
                    # xray_anisotropy(1, cos_inc) into the runtime scale
                    # alongside l_2500/L_2500_REF (#980).
                    apply_anisotropy=False,
                )
            )
    return precompute_template_photometry(
        templates=templates,
        wave_rest=np.asarray(_WAVE_REST),
        filter_waves=[np.asarray(fw, dtype=np.float64) for fw in filter_waves],
        filter_trans=[np.asarray(ft, dtype=np.float64) for ft in filter_trans],
        axes=(gamma_grid, delta_alpha_ox_axis),
        redshift=redshift,
        dl_cm=1.0,
        energy_normalize=False,
        units="lnu",
        convention=convention,
    )


def _build_grid_corona_lopez24(
    filter_waves: list,
    filter_trans: list,
    redshift: float,
    gamma_grid: np.ndarray,
    alpha_irx_grid: np.ndarray,
    *,
    convention: FilterConvention,
) -> PreintegratedGrid:
    gamma_grid = np.asarray(gamma_grid, dtype=np.float64)
    alpha_irx_grid = np.asarray(alpha_irx_grid, dtype=np.float64)
    templates = np.empty((gamma_grid.size, alpha_irx_grid.size, _WAVE_REST.size), dtype=np.float64)
    for i, g in enumerate(gamma_grid):
        for j, ai in enumerate(alpha_irx_grid):
            templates[i, j] = np.asarray(
                _xray_corona_lopez24(
                    device_table(_WAVE_REST),
                    log_l_12um_erg=_LOG_L12_REF,
                    gamma=float(g),
                    alpha_irx=float(ai),
                    apply_anisotropy=False,  # 30°-anchored, like _build_grid_corona (#980)
                )
            )
    return precompute_template_photometry(
        templates=templates,
        wave_rest=np.asarray(_WAVE_REST),
        filter_waves=[np.asarray(fw, dtype=np.float64) for fw in filter_waves],
        filter_trans=[np.asarray(ft, dtype=np.float64) for ft in filter_trans],
        axes=(gamma_grid, alpha_irx_grid),
        redshift=redshift,
        dl_cm=1.0,
        energy_normalize=False,
        units="lnu",
        convention=convention,
    )


_BUILDERS = {
    "xray_xrb": _build_grid_xrb,
    "xray_corona": _build_grid_corona,
    "xray_corona_lopez24": _build_grid_corona_lopez24,
}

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


def precompute(
    filter_waves: list,
    filter_trans: list,
    redshift: float,
    parameters: Any,
    *,
    model: str = "xray_corona",
    axis_grids: tuple[np.ndarray, np.ndarray] | None = None,
    convention: FilterConvention,
) -> dict:
    """Build preintegrated X-ray grid; auto-collapse Fixed-parameter axes.

    Parameters
    ----------
    filter_waves, filter_trans : list[ndarray]
        Per-filter observed-frame wavelengths [Angstrom] and transmission curves.
    redshift : float
        Source redshift. [dimensionless]
    parameters : Parameters or None
        Parameters spec; used to detect Fixed axes via ``is_fixed``/``fixed_value``.
    model : str, keyword-only
        One of ``"xray_xrb"``, ``"xray_corona"``, ``"xray_corona_lopez24"``.
    axis_grids : tuple[ndarray, ndarray], optional
        Custom 2D grid axes; defaults match the documented validity ranges
        of the underlying physics functions.
    convention : FilterConvention, keyword-only
        Bandpass weight, the observation's (``BandSpec.convention``).

    Returns
    -------
    dict
        ``"grid_phot"`` (band fluxes), ``"axes"`` (free axes after auto-collapse),
        ``"_preint"`` (PreintegratedGrid).

    Notes
    -----
    **JIT-compatible**: no, build-time NumPy.
    """
    if model not in _BUILDERS:
        raise ValueError(f"Unknown X-ray model: {model!r}. Expected one of {sorted(_BUILDERS)}.")

    literal0, literal1 = _DEFAULT_GRIDS[model]
    user0, user1 = (None, None) if axis_grids is None else axis_grids
    a0 = _axis(AXIS_PARAMS[model][0], user0, literal0, parameters)
    if model == "xray_corona":
        # The alpha_ox grid is converted from absolute alpha_ox to delta_alpha_ox inside the
        # builder, so no unit-consistent reach applies to it and its literal stays.
        a1 = literal1 if user1 is None else np.asarray(user1, dtype=np.float64)
    else:
        a1 = _axis(AXIS_PARAMS[model][1], user1, literal1, parameters)
    preint = _BUILDERS[model](filter_waves, filter_trans, redshift, a0, a1, convention=convention)
    result = {
        "grid_phot": preint.phot,
        "axes": (jnp.asarray(a0), jnp.asarray(a1)),
        "_preint": preint,
    }

    collapsed, remaining, fixed = collapse_fixed_axes(
        preint, AXIS_PARAMS[model], parameters, origin=f"xray_precompute[{model}]"
    )
    if not fixed:
        return result

    return {
        "grid_phot": collapsed.phot,
        "axes": remaining,
        "_preint": collapsed,
        "_collapsed_axes": fixed,
    }


def build_lookup(preint: dict, *, model: str = "xray_corona"):
    """Build the runtime X-ray photometry lookup.

    Returned closure: ``(scale, *grid_params) -> photometry``.
    The runtime ``scale`` is the appropriate luminosity ratio (e.g.
    ``L_agn_bol / L_BOL_REF`` for corona).
    """
    if model not in AXIS_PARAMS:
        raise ValueError(f"Unknown X-ray model: {model!r}")
    return build_template_photometry_lookup(preint["_preint"])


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
