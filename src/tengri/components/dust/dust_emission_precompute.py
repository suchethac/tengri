# SPDX-License-Identifier: BSD-3-Clause
"""Precompute adapter for template-based dust IR emission models.

Implements :class:`~tengri.forward.precompute.protocol.PrecomputeModule` for
every template-based dust-emission model: DL07, Dale2014, DL14, Astrodust,
BOSA, THEMIS.  Analytic models (``modified_blackbody``, ``casey2012``) have no
precompute adapter and are evaluated at full wavelength resolution at runtime.

The module exposes:

- ``AXIS_PARAMS[model_name]``: ordered parameter names corresponding to grid
  axes, per dust-emission model.
- ``precompute(filter_waves, filter_trans, redshift, parameters, *, model_name)``
  builds the preintegrated grid, auto-collapsing axes whose parameter is
  :class:`~tengri.parameters.priors.Fixed`.
- ``build_lookup(preint, *, model_name)``: JIT-compiled ``(scale, *free) →
  phot`` runtime callable, with free-parameter count matching the collapsed axes.

DL07 has a gamma-weighted mixing of single-U and power-law components; the
adapter preintegrates both and mixes at runtime.  The remaining 5 template
families share a simpler generic code path.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tengri.forward.precompute.band_table import BandTable, Decline
from tengri.forward.precompute.templates import (
    build_template_photometry_lookup,
    precompute_template_photometry,
)
from tengri.utils.band_projection import project_bands
from tengri.utils.filter_convention import FilterConvention
from tengri.utils.grid_interp import (
    PreintegratedGrid,
    interp_nd_pchip,
    library_lookup,
    preintegrate_grid,
    slice_fixed_axes,
)
from tengri.utils.physics_constants import AA_TO_CM as _AA_TO_CM, C_CGS as _C_CGS

# Parameter names corresponding to grid axes, per dust-emission model. Order
# matters: axis i of the preintegrated grid maps to AXIS_PARAMS[model][i].
AXIS_PARAMS: dict[str, tuple[str, ...]] = {
    "draine_li2007": ("dust_qpah", "dust_umin"),
    "dl07": ("dust_qpah", "dust_umin"),  # alias
    "dale2014": ("dust_alpha_dale",),
    "draine_li2014": ("dust_qpah", "dust_umin", "dust_alpha_dl14"),
    "astrodust": ("dust_lgU",),
    "themis": ("dust_qhac", "dust_umin"),
    "bosa": ("dust_log_ssfr",),  # log_ltir is derived from L_absorbed at runtime
    "draine2021_pah": ("dust_lgU",),
}

# Per-model flag: pass ``energy_normalize=True`` to ``preintegrate_grid`` only
# for templates that are NOT pre-normalized by ∫L_ν dν=1 at load time. The
# four models marked ``False`` already enforce ∫L_ν dν=1 in their loaders
# (see ``components/dust/emission_templates.py``: load_dale2014_templates ~L612,
# load_astrodust_templates ~L847, load_bosa_templates ~L1202,
# load_themis_templates ~L1442): re-normalizing in precompute is an
# unnecessary round-trip. DL14 has no load-time normalization and relies on
# the precompute-time divide.
_GENERIC_ENERGY_NORMALIZE: dict[str, bool] = {
    # ``load_dale2014_templates`` returns raw L_λ: the runtime path
    # ``create_dale2014_from_grid`` normalizes per-template at factory
    # time. The hybrid path normalizes in ``preintegrate_grid`` instead.
    "dale2014": True,
    "draine_li2014": True,
    "astrodust": False,
    "bosa": False,
    "themis": False,
}


# ── DL07 / DL14 template photometry precomputation
# (Protocol-shaped entry points below wrap the original functions)


def precompute_dl07_photometry(
    templates: dict,
    filter_waves: list[jnp.ndarray],
    filter_trans: list[jnp.ndarray],
    redshift: float = 0.0,
    *,
    convention: FilterConvention,
) -> dict:
    """Pre-integrate DL07 templates through filter curves.

    For each (qpah, umin) grid point, compute the filter-integrated
    photometry of the mixed template
    ``j_nu = (1-gamma)*single_U + gamma*powerlaw``.
    Since gamma is a runtime parameter, we store single_U and powerlaw
    photometry separately and mix at runtime.

    Parameters
    ----------
    templates : dict
        DL07 template arrays with keys: ``single_u``, ``powerlaw``,
        ``wavelength``, ``umin_grid``, ``qpah_grid`` [erg/s/Hz or L_sun/Hz].
    filter_waves : list of array_like, shape (n_filt,)
        Filter wavelength arrays [Å].
    filter_trans : list of array_like, shape (n_filt,)
        Filter transmission curves [dimensionless].
    redshift : float
        Source redshift [dimensionless]. Default: 0.0.

    Returns
    -------
    dict with keys:
        ``"single_u_phot"``: ndarray, shape (n_qpah, n_umin, n_filters),
            photometry of single-U component [erg/s/Hz or L_sun/Hz].
        ``"powerlaw_phot"``: ndarray, shape (n_qpah, n_umin, n_filters),
            photometry of power-law component [erg/s/Hz or L_sun/Hz].
        ``"umin_grid"``: ndarray, shape (n_umin,), minimum radiation field
            intensity grid [dimensionless].
        ``"qpah_grid"``: ndarray, shape (n_qpah,), PAH fraction grid
            [dimensionless].

    Notes
    -----
    **JIT-compatible**: no, precomputation happens at factory time.

    **Gradient-safe**: no, precomputation is a offline preparation step.
    """
    single_u = templates["single_u"]  # (n_qpah, n_umin, n_wave)
    powerlaw = templates["powerlaw"]  # (n_qpah, n_umin, n_wave)
    tmpl_wave = templates["wavelength"]  # (n_wave,) Angstrom
    umin_grid = templates["umin_grid"]
    qpah_grid = templates["qpah_grid"]

    # Convert templates from L_lambda to L_nu (rest frame). The universal
    # ``preintegrate_grid(energy_normalize=True)`` branch then divides each
    # template by ∫ L_ν dν, mirroring the exact-path renormalization in
    # :func:`tengri.components.dust.emission_templates.create_dl07_from_grid`.
    wave_cm = np.asarray(tmpl_wave) * _AA_TO_CM
    lnu_single_u = np.asarray(single_u) * (wave_cm**2) / _C_CGS
    lnu_powerlaw = np.asarray(powerlaw) * (wave_cm**2) / _C_CGS

    single_u_preint = preintegrate_grid(
        templates=lnu_single_u,
        wave_rest=np.asarray(tmpl_wave),
        filter_waves=[np.asarray(fw) for fw in filter_waves],
        filter_trans=[np.asarray(ft) for ft in filter_trans],
        redshift=redshift,
        dl_cm=1.0,
        axes=(np.asarray(qpah_grid), np.asarray(umin_grid)),
        energy_normalize=True,
        convention=convention,
    )

    powerlaw_preint = preintegrate_grid(
        templates=lnu_powerlaw,
        wave_rest=np.asarray(tmpl_wave),
        filter_waves=[np.asarray(fw) for fw in filter_waves],
        filter_trans=[np.asarray(ft) for ft in filter_trans],
        redshift=redshift,
        dl_cm=1.0,
        axes=(np.asarray(qpah_grid), np.asarray(umin_grid)),
        energy_normalize=True,
        convention=convention,
    )

    return {
        "single_u_phot": single_u_preint.phot,
        "powerlaw_phot": powerlaw_preint.phot,
        "umin_grid": umin_grid,
        "qpah_grid": qpah_grid,
    }


def build_dl07_photometry_lookup(precomp: dict, grid_arrays: tuple | None = None):
    """Build a JIT-compiled DL07 photometry function from precomputed tables.

    Parameters
    ----------
    precomp : dict
        Output of ``precompute_dl07_photometry()``.
    grid_arrays : tuple or None
        Optional tuple of (single_u_phot, powerlaw_phot, umin_grid, qpah_grid)
        passed as JIT-traced inputs. When None, grids are closure-captured
        (backwards compatible).

    Returns
    -------
    callable
        Signature: ``(L_absorbed, dust_umin, dust_gamma_dl, dust_qpah,
        grid_arrays_traced=None) -> ndarray, shape (n_filters,)``.
        Returns filter-integrated L_ν [erg/s/Hz or L_sun/Hz] at each filter.

    Notes
    -----
    **JIT-compatible**: the returned callable is JIT-compiled via ``@jax.jit``.

    **Gradient-safe**: yes. Use for likelihood evaluation and inference.
    """
    single_u_phot_closure = jnp.asarray(precomp["single_u_phot"])
    powerlaw_phot_closure = jnp.asarray(precomp["powerlaw_phot"])
    umin_grid_closure = jnp.asarray(precomp["umin_grid"])
    qpah_grid_closure = jnp.asarray(precomp["qpah_grid"])
    axes_closure = (qpah_grid_closure, umin_grid_closure)

    @jax.jit
    def dl07_phot(
        L_absorbed,
        dust_umin,
        dust_gamma_dl,
        dust_qpah,
        grid_arrays_traced=None,
    ):
        """Compute DL07 dust emission photometry via triweight interpolation on precomputed grid.

        Parameters
        ----------
        L_absorbed : float
            Absorbed luminosity (scaling factor) [Lsun].
        dust_umin : float
            Minimum radiation field intensity [dimensionless].
        dust_gamma_dl : float
            Mixing fraction for power-law component (gamma parameter)
            [dimensionless, in [0, 1]].
        dust_qpah : float
            PAH mass fraction [dimensionless].
        grid_arrays_traced : tuple or None
            Optional JIT-traced (single_u_phot, powerlaw_phot, umin_grid,
            qpah_grid). When provided, these arrays are used instead of
            closure-captured versions.

        Returns
        -------
        ndarray, shape (n_filters,)
            Filter-integrated dust emission photometry [erg/s/Hz or L_sun/Hz].

        Notes
        -----
        **JIT-compatible**: yes, returned from jax.jit decorator.

        **Gradient-safe**: yes, triweight interpolation is C²-continuous.

        Performs 2D triweight interpolation in (qpah, umin) space on the
        precomputed grid, then mixes single-U and power-law components
        via the gamma parameter, and finally scales by L_absorbed.
        """
        # Use traced arrays if provided, else fall back to closure
        if grid_arrays_traced is not None:
            single_u_phot, powerlaw_phot, umin_grid, qpah_grid = grid_arrays_traced
            axes = (qpah_grid, umin_grid)
        else:
            single_u_phot = single_u_phot_closure
            powerlaw_phot = powerlaw_phot_closure
            umin_grid = umin_grid_closure
            qpah_grid = qpah_grid_closure
            axes = axes_closure

        point = (dust_qpah, dust_umin)
        # 2D PCHIP lookup (node-exact, #2861)
        single = library_lookup(single_u_phot, axes, point)
        power = library_lookup(powerlaw_phot, axes, point)
        # Mix single-U and power-law via gamma
        phot = (1.0 - dust_gamma_dl) * single + dust_gamma_dl * power
        # Scale by absorbed luminosity
        return L_absorbed * phot

    return dl07_phot


# ── Astrodust / THEMIS: DL07-shaped (single_u + powerlaw, qX × umin) ───
#
# The Astrodust+PAH (Hensley & Draine 2023) and THEMIS (Jones+2017) loaders
# return ``single_u`` and ``powerlaw`` arrays of shape (n_q, n_umin, n_wave),
# pre-normalized to ``∫L_ν dν = 1`` per template at load time. The runtime
# exact path mixes the two via ``j_ν = (1-γ)·single_u + γ·powerlaw`` then
# scales by ``L_absorbed`` (CMB contrast applied at the wavelength level is
# omitted from the hybrid path: same approximation as DL07).


def _node_bolometric(template_lnu: np.ndarray, tmpl_wave_aa: np.ndarray) -> np.ndarray:
    """Per-node frequency integral ``∫ L_ν dν`` for an L_ν template grid.

    ``template_lnu`` has shape ``(..., n_wave)``; returns the bolometric over the
    leading axes. Integrates over increasing frequency (the ``-`` flips the sign
    introduced by the ascending-wavelength / descending-frequency ordering),
    matching the exact-path energy balance in ``emission_templates.py``.
    """
    nu = _C_CGS / (np.asarray(tmpl_wave_aa) * _AA_TO_CM)  # Hz, descending
    return -np.trapezoid(np.asarray(template_lnu), nu, axis=-1)


def _precompute_dl07_like_photometry(
    templates: dict,
    filter_waves: list[jnp.ndarray],
    filter_trans: list[jnp.ndarray],
    *,
    q_key: str,
    wave_key: str,
    redshift: float = 0.0,
    powerlaw_weight: np.ndarray | None = None,
    convention: FilterConvention,
) -> dict:
    """Shared precompute for DL07-shape models (Astrodust, THEMIS).

    The exact runtime path forms ``mix = (1-γ)·single_u + γ·W·powerlaw`` and then
    renormalizes it to ``L_absorbed`` by its own frequency integral. By linearity
    the filter photometry is therefore
    ``L_abs·[(1-γ)·single_phot + γ·power_phot] / [(1-γ)·single_bol + γ·power_bol]``,
    so we store *both* the (un-normalized) filter photometry and the per-node
    bolometric integral of each component, and bake the PDR luminosity weight
    ``W(U_min)`` into the power-law template here. THEMIS carries its real
    ∫powerlaw/∫single_u ratio in the template itself (``W = 1``); Astrodust /
    DL14 use the analytic DL07 Eq. 33 ``R`` (passed via ``powerlaw_weight``).

    ``energy_normalize`` is intentionally **off**: normalizing each template to
    unit integral would discard the relative single_u↔powerlaw luminosity that
    the energy balance depends on (the #571/#572/#574 PDR-weight family).

    Parameters
    ----------
    templates : dict
        Loader output with ``single_u``, ``powerlaw``, ``umin_grid``,
        the q-axis grid (``qpah_grid`` or ``qhac_grid``), and the
        wavelength array (``wavelength`` or ``wavelength_aa``).
    q_key : str
        Key for the second grid axis (``"qpah_grid"`` or ``"qhac_grid"``).
    wave_key : str
        Key for the wavelength array (``"wavelength"`` or ``"wavelength_aa"``).
    powerlaw_weight : ndarray or None
        Per-``U_min`` PDR luminosity weight ``W(U_min)`` (shape ``(n_umin,)``)
        baked into the power-law template. ``None`` ⇒ ``W = 1`` (THEMIS).
    """
    single_u = np.asarray(templates["single_u"])
    powerlaw = np.asarray(templates["powerlaw"])
    tmpl_wave = np.asarray(templates[wave_key])
    umin_grid = np.asarray(templates["umin_grid"])
    q_grid = np.asarray(templates[q_key])
    # Mirror the exact THEMIS closure (create_themis_from_grid): the shipped
    # THEMIS grid stores qhac in FSPS scaling (CIGALE x 100/2.2). Relabel an
    # FSPS-scaled qhac axis to the user-facing CIGALE convention so this hybrid
    # path interpolates in the same units as the exact path: otherwise the two
    # disagree and the qhac default clips to the grid minimum here. Guarded on
    # the axis max so CIGALE-unit and Astrodust qpah grids are untouched.
    if q_key == "qhac_grid" and float(np.max(q_grid)) > 0.5:
        q_grid = q_grid * (2.2 / 100.0)

    if powerlaw_weight is not None:
        # Bake W(U_min) per node: powerlaw[q, umin, :] *= W[umin].
        powerlaw = powerlaw * np.asarray(powerlaw_weight)[None, :, None]

    single_bol = _node_bolometric(single_u, tmpl_wave)  # (n_q, n_umin)
    power_bol = _node_bolometric(powerlaw, tmpl_wave)  # (n_q, n_umin)

    single_u_preint = preintegrate_grid(
        templates=single_u,
        wave_rest=tmpl_wave,
        filter_waves=[np.asarray(fw) for fw in filter_waves],
        filter_trans=[np.asarray(ft) for ft in filter_trans],
        redshift=redshift,
        dl_cm=1.0,
        axes=(q_grid, umin_grid),
        energy_normalize=False,
        convention=convention,
    )
    powerlaw_preint = preintegrate_grid(
        templates=powerlaw,
        wave_rest=tmpl_wave,
        filter_waves=[np.asarray(fw) for fw in filter_waves],
        filter_trans=[np.asarray(ft) for ft in filter_trans],
        redshift=redshift,
        dl_cm=1.0,
        axes=(q_grid, umin_grid),
        energy_normalize=False,
        convention=convention,
    )

    return {
        "single_u_phot": single_u_preint.phot,
        "powerlaw_phot": powerlaw_preint.phot,
        "single_u_bol": jnp.asarray(single_bol),
        "powerlaw_bol": jnp.asarray(power_bol),
        "umin_grid": umin_grid,
        "q_grid": q_grid,
    }


def _build_dl07_like_lookup(precomp: dict, grid_arrays: tuple | None = None):
    """Shared JIT lookup for DL07-shape models. Signature matches DL07:
    ``(L_absorbed, dust_umin, dust_gamma_dl, dust_q, grid_arrays_traced=None)``.

    Uses C²-continuous triweight interpolation via the shared
    :func:`interp_nd_triweight` helper. Smooth gradients are required for
    NIFTy VI / HMC / Hessian-based inference; the resulting ~3-5%
    hybrid-vs-exact bias is below typical dust-template systematic
    uncertainty (~10-30%).

    Parameters
    ----------
    precomp : dict
        Precomputed photometry data from precompute function.
    grid_arrays : tuple or None
        Optional tuple of (single_u_phot, powerlaw_phot, q_grid, umin_grid)
        to be passed as JIT-traced inputs. When None, grids are closure-captured.
    """
    single_u_phot_closure = jnp.asarray(precomp["single_u_phot"])
    powerlaw_phot_closure = jnp.asarray(precomp["powerlaw_phot"])
    single_u_bol_closure = jnp.asarray(precomp["single_u_bol"])
    powerlaw_bol_closure = jnp.asarray(precomp["powerlaw_bol"])
    umin_grid_closure = jnp.asarray(precomp["umin_grid"])
    q_grid_closure = jnp.asarray(precomp["q_grid"])
    axes_closure = (q_grid_closure, umin_grid_closure)

    @jax.jit
    def phot_fn(L_absorbed, dust_umin, dust_gamma_dl, dust_q, grid_arrays_traced=None):
        # Use traced arrays if provided, else fall back to closure. The
        # per-node bolometric integrals are fixed template constants (not part
        # of the threaded grid tuple), so they are always closure-captured.
        single_u_bol = single_u_bol_closure
        powerlaw_bol = powerlaw_bol_closure
        if grid_arrays_traced is not None:
            single_u_phot, powerlaw_phot, q_grid, umin_grid = grid_arrays_traced
            axes = (q_grid, umin_grid)
        else:
            single_u_phot = single_u_phot_closure
            powerlaw_phot = powerlaw_phot_closure
            q_grid = q_grid_closure
            umin_grid = umin_grid_closure
            axes = axes_closure

        point = (dust_q, dust_umin)
        single = library_lookup(single_u_phot, axes, point)
        power = library_lookup(powerlaw_phot, axes, point)
        s_bol = library_lookup(single_u_bol, axes, point)
        p_bol = library_lookup(powerlaw_bol, axes, point)
        g = dust_gamma_dl
        # Energy balance: L_abs · mix_phot / ∫mix dν (the powerlaw already
        # carries its PDR luminosity weight W from precompute time).
        num = (1.0 - g) * single + g * power
        den = (1.0 - g) * s_bol + g * p_bol
        return L_absorbed * num / den

    return phot_fn


def precompute_astrodust_photometry(
    templates: dict,
    filter_waves: list[jnp.ndarray],
    filter_trans: list[jnp.ndarray],
    redshift: float = 0.0,
    *,
    convention: FilterConvention,
) -> dict:
    """Pre-integrate Astrodust+PAH templates (Hensley & Draine 2023).

    See :func:`_precompute_dl07_like_photometry`. Free param at runtime is
    ``dust_qpah``. The power-law (PDR) template is unit-normalized at load time,
    so its DL07 Eq. 33 luminosity weight ``R(U_min, U_max, α=2)`` is baked in
    here per ``U_min`` (matching the exact runtime path).
    """
    from tengri.components.dust.emission_templates import _pdr_luminosity_weight

    umin_grid = np.asarray(templates["umin_grid"])
    r_power = np.asarray(_pdr_luminosity_weight(umin_grid, umin_grid[-1], 2.0))
    return _precompute_dl07_like_photometry(
        templates,
        filter_waves,
        filter_trans,
        q_key="qpah_grid",
        wave_key="wavelength_aa",
        redshift=redshift,
        powerlaw_weight=r_power,
        convention=convention,
    )


def build_astrodust_photometry_lookup(precomp: dict):
    """Build JIT-compiled Astrodust photometry lookup.

    Signature: ``(L_absorbed, dust_umin, dust_gamma_dl, dust_qpah)``.
    """
    return _build_dl07_like_lookup(precomp)


def precompute_draine2021_pah_photometry(
    templates: Any,
    filter_waves: list[jnp.ndarray],
    filter_trans: list[jnp.ndarray],
    redshift: float = 0.0,
    *,
    starlight: str = "mMMP",
    ionization: str = "st",
    size_distribution: str = "std",
    slab: bool = False,
    convention: FilterConvention,
) -> dict:
    r"""Pre-integrate Draine+2021 PAHspec templates through filter curves.

    Slices the 6-D PAHspec grid to a 1-D :math:`\lg U` axis at the
    chosen ``(starlight, ionization, size_distribution, slab)``
    configuration, converts :math:`\nu P_\nu` to :math:`L_\nu`, and
    pre-integrates through filters.  The result has the same
    photometry-grid shape as DL07 / Astrodust precomputes, with a
    single runtime free parameter :math:`\lg U`.

    Parameters
    ----------
    templates : Draine2021PAHTemplates
        Loader output from :func:`load_draine2021_pahspec_templates`.
    filter_waves, filter_trans : list of array_like
        Filter curves (observed-frame Å, dimensionless).
    redshift : float
        Source redshift; defaults to rest-frame photometry.
    starlight, ionization, size_distribution, slab :
        Categorical PAHspec axes to slice.  See
        :class:`tengri.components.dust.Draine2021PAHIRConfig`
        for valid values.

    Returns
    -------
    dict
        Keys: ``single_u_phot`` (shape ``(n_filt, n_lgU)``),
        ``lgU_grid`` (shape ``(n_lgU,)``),
        ``wavelength_aa`` (template wave grid in Å).

    Notes
    -----
    **JIT-compatible**: no, file I/O and template slicing happen at
    factory time.
    """
    from tengri.components.dust.emission_templates import Draine2021PAHTemplates

    if not isinstance(templates, Draine2021PAHTemplates):
        raise TypeError(
            "precompute_draine2021_pah_photometry expects a "
            "Draine2021PAHTemplates instance from "
            "load_draine2021_pahspec_templates"
        )

    if starlight not in templates.starlight_names:
        raise ValueError(
            f"starlight={starlight!r} not in template grid {templates.starlight_names}"
        )
    if ionization not in templates.ion_names:
        raise ValueError(f"ionization={ionization!r} not in {templates.ion_names}")
    if size_distribution not in templates.size_names:
        raise ValueError(f"size_distribution={size_distribution!r} not in {templates.size_names}")

    i_sl = templates.starlight_names.index(starlight)
    i_ion = templates.ion_names.index(ionization)
    i_size = templates.size_names.index(size_distribution)
    slab_arr = np.asarray(templates.slab)
    matches = np.where(slab_arr == bool(slab))[0]
    if matches.size == 0:
        raise ValueError(f"slab={slab} not present (have slab={slab_arr})")
    i_slab = int(matches[0])

    nu_pnu = np.asarray(
        templates.nu_pnu_total[i_sl, i_slab, :, i_ion, i_size, :]
    )  # (n_lgU, n_wave_um)
    wave_um = np.asarray(templates.wavelength_um)
    wave_aa = wave_um * 1.0e4  # to Angstrom
    # nu = c / lam_cm.  L_nu = (nu*P_nu) / nu = (nu*P_nu) * lam_cm / c.
    lam_cm = wave_um * 1.0e-4
    L_nu_template = nu_pnu * lam_cm[None, :] / _C_CGS  # (n_lgU, n_wave) erg/s/Hz/H

    lgU_grid = np.asarray(templates.lgU)

    preint = preintegrate_grid(
        templates=L_nu_template,
        wave_rest=wave_aa,
        filter_waves=[np.asarray(fw) for fw in filter_waves],
        filter_trans=[np.asarray(ft) for ft in filter_trans],
        redshift=redshift,
        dl_cm=1.0,
        axes=(lgU_grid,),
        energy_normalize=True,
        convention=convention,
    )

    return {
        "single_u_phot": preint.phot,  # (n_filt, n_lgU)
        "lgU_grid": lgU_grid,
        "wavelength_aa": wave_aa,
        "starlight": starlight,
        "ionization": ionization,
        "size_distribution": size_distribution,
        "slab": bool(slab),
    }


def build_draine2021_pah_photometry_lookup(precomp: dict):
    r"""Build JIT-compiled photometry lookup for Draine+2021 PAHspec.

    The returned callable has signature
    ``(L_absorbed, dust_lgU) -> photometry``: linearly interpolates the
    pre-integrated photometry grid in :math:`\lg U` (clipped to the
    template support [0, 7]) and rescales by ``L_absorbed`` so the
    integrated bolometric output equals the absorbed luminosity passed
    in.

    Parameters
    ----------
    precomp : dict
        Output of :func:`precompute_draine2021_pah_photometry`.

    Returns
    -------
    callable
        JIT-compiled function ``(L_absorbed, dust_lgU) -> ndarray``.
    """
    phot = jnp.asarray(precomp["single_u_phot"])  # (n_lgU, n_filt)
    lgU_grid = jnp.asarray(precomp["lgU_grid"])

    @jax.jit
    def _lookup(L_absorbed, dust_lgU):
        lgU = jnp.clip(dust_lgU, lgU_grid[0], lgU_grid[-1])
        # Per-filter linear interpolation along the lgU axis.
        # phot has shape (n_lgU, n_filt); vmap over the filter axis (=1).
        per_filt = jax.vmap(
            lambda col: jnp.interp(lgU, lgU_grid, col),
            in_axes=1,
        )(phot)
        return L_absorbed * per_filt

    return _lookup


def precompute_themis_photometry(
    templates: dict,
    filter_waves: list[jnp.ndarray],
    filter_trans: list[jnp.ndarray],
    redshift: float = 0.0,
    *,
    convention: FilterConvention,
) -> dict:
    """Pre-integrate THEMIS templates (Jones+2017). Free param: ``dust_qhac``."""
    return _precompute_dl07_like_photometry(
        templates,
        filter_waves,
        filter_trans,
        q_key="qhac_grid",
        wave_key="wavelength_aa",
        redshift=redshift,
        convention=convention,
    )


def build_themis_photometry_lookup(precomp: dict):
    """Build JIT-compiled THEMIS photometry lookup.

    Signature: ``(L_absorbed, dust_umin, dust_gamma_dl, dust_qhac)``.
    """
    return _build_dl07_like_lookup(precomp)


# ── DL14: DL07 + extra alpha axis on the powerlaw component ───────────


def precompute_dl14_photometry(
    templates: dict,
    filter_waves: list[jnp.ndarray],
    filter_trans: list[jnp.ndarray],
    redshift: float = 0.0,
    *,
    convention: FilterConvention,
) -> dict:
    """Pre-integrate DL14 templates (Draine+2014).

    DL14 stores ``single_u`` of shape (n_qpah, n_umin, n_wave) and
    ``powerlaw`` of shape (n_qpah, n_umin, n_alpha, n_wave). The runtime
    exact path renormalizes the mixed template by ``∫L_ν dν`` per call;
    here we pre-normalize each grid point at precompute time.

    Free params at runtime: ``dust_umin``, ``dust_gamma_dl``, ``dust_qpah``,
    ``dust_alpha_dl14``.
    """
    single_u = np.asarray(templates["single_u"])  # (n_qpah, n_umin, n_wave)
    powerlaw = np.asarray(templates["powerlaw"])  # (n_qpah, n_umin, n_alpha, n_wave)
    tmpl_wave = np.asarray(templates["wavelength"])
    umin_grid = np.asarray(templates["umin_grid"])
    qpah_grid = np.asarray(templates["qpah_grid"])
    alpha_grid = np.asarray(templates["alpha_grid"])

    # Keep the *raw* single↔power templates (``energy_normalize=False``) and
    # store per-node bolometric integrals so the lookup can energy-balance
    # ``L_abs · mix_phot / ∫mix dν`` exactly as the runtime path does (#572).
    # The DL14 Eq. 33 PDR luminosity weight ``R(U_min, U_max, α)`` is applied
    # *analytically at runtime* (not baked here): baking it would make the
    # power-law vary steeply with α and the lookup's triweight interpolation
    # would smooth it, whereas the exact path applies R at the query point.
    single_bol = _node_bolometric(single_u, tmpl_wave)  # (n_qpah, n_umin)
    power_bol = _node_bolometric(powerlaw, tmpl_wave)  # (n_qpah, n_umin, n_alpha)

    single_u_preint = preintegrate_grid(
        templates=single_u,
        wave_rest=tmpl_wave,
        filter_waves=[np.asarray(fw) for fw in filter_waves],
        filter_trans=[np.asarray(ft) for ft in filter_trans],
        redshift=redshift,
        dl_cm=1.0,
        axes=(qpah_grid, umin_grid),
        energy_normalize=False,
        convention=convention,
    )
    powerlaw_preint = preintegrate_grid(
        templates=powerlaw,
        wave_rest=tmpl_wave,
        filter_waves=[np.asarray(fw) for fw in filter_waves],
        filter_trans=[np.asarray(ft) for ft in filter_trans],
        redshift=redshift,
        dl_cm=1.0,
        axes=(qpah_grid, umin_grid, alpha_grid),
        energy_normalize=False,
        convention=convention,
    )

    return {
        "single_u_phot": single_u_preint.phot,
        "powerlaw_phot": powerlaw_preint.phot,
        "single_u_bol": jnp.asarray(single_bol),
        "powerlaw_bol": jnp.asarray(power_bol),
        "umin_grid": umin_grid,
        "qpah_grid": qpah_grid,
        "alpha_grid": alpha_grid,
    }


def build_dl14_photometry_lookup(precomp: dict, grid_arrays: tuple | None = None):
    """Build JIT-compiled DL14 photometry lookup.

    Signature: ``(L_absorbed, dust_umin, dust_gamma_dl, dust_qpah,
    dust_alpha_dl14, grid_arrays_traced=None)``.

    C²-continuous triweight interpolation in (qpah, umin) for single_u
    and (qpah, umin, alpha) for the powerlaw component, via the shared
    :func:`interp_nd_triweight` helper.

    Parameters
    ----------
    precomp : dict
        Precomputed photometry data.
    grid_arrays : tuple or None
        Optional tuple of (single_u_phot, powerlaw_phot, qpah_grid, umin_grid,
        alpha_grid) passed as JIT-traced inputs. When None, grids are
        closure-captured.
    """
    from tengri.components.dust.emission_templates import (
        _DL14_UMAX_POWERLAW,
        _pdr_luminosity_weight,
    )

    single_u_phot_closure = jnp.asarray(precomp["single_u_phot"])
    powerlaw_phot_closure = jnp.asarray(precomp["powerlaw_phot"])
    single_u_bol_closure = jnp.asarray(precomp["single_u_bol"])
    powerlaw_bol_closure = jnp.asarray(precomp["powerlaw_bol"])
    umin_grid_closure = jnp.asarray(precomp["umin_grid"])
    qpah_grid_closure = jnp.asarray(precomp["qpah_grid"])
    alpha_grid_closure = jnp.asarray(precomp["alpha_grid"])

    @jax.jit
    def phot_fn(
        L_absorbed,
        dust_umin,
        dust_gamma_dl,
        dust_qpah,
        dust_alpha_dl14,
        grid_arrays_traced=None,
    ):
        # Use traced arrays if provided, else fall back to closure. Only the
        # phot grids and the parameter axes are needed: the linear interp below
        # works directly off the grids, so no triweight bin-edges are built.
        if grid_arrays_traced is not None:
            single_u_phot, powerlaw_phot, qpah_grid, umin_grid, alpha_grid = grid_arrays_traced
        else:
            single_u_phot = single_u_phot_closure
            powerlaw_phot = powerlaw_phot_closure
            qpah_grid = qpah_grid_closure
            umin_grid = umin_grid_closure
            alpha_grid = alpha_grid_closure

        # Linear (bi/trilinear) interpolation over the parameter grid: the same
        # scheme the exact runtime path uses, so the precomputed filter
        # photometry matches it exactly (linear interpolation commutes with the
        # filter integral). interp_nd_triweight (the smooth-gradient kernel used
        # by the 2D models) is not node-exact and over the steep DL14 α axis
        # leaves a multi-percent bias.
        def _idx_frac(grid, x):
            x = jnp.clip(x, grid[0], grid[-1])
            n = grid.shape[0]
            i = jnp.clip(jnp.searchsorted(grid, x) - 1, 0, n - 2)
            f = (x - grid[i]) / (grid[i + 1] - grid[i])
            return i, f

        iq, fq = _idx_frac(qpah_grid, dust_qpah)
        iu, fu = _idx_frac(umin_grid, dust_umin)
        ia, fa = _idx_frac(alpha_grid, dust_alpha_dl14)

        def _bilinear(grid_data):  # leading axes (q, umin)
            return (
                (1.0 - fq) * (1.0 - fu) * grid_data[iq, iu]
                + (1.0 - fq) * fu * grid_data[iq, iu + 1]
                + fq * (1.0 - fu) * grid_data[iq + 1, iu]
                + fq * fu * grid_data[iq + 1, iu + 1]
            )

        def _trilinear(grid_data):  # leading axes (q, umin, alpha)
            def _bilin_at(ia_):
                return (
                    (1.0 - fq) * (1.0 - fu) * grid_data[iq, iu, ia_]
                    + (1.0 - fq) * fu * grid_data[iq, iu + 1, ia_]
                    + fq * (1.0 - fu) * grid_data[iq + 1, iu, ia_]
                    + fq * fu * grid_data[iq + 1, iu + 1, ia_]
                )

            return (1.0 - fa) * _bilin_at(ia) + fa * _bilin_at(ia + 1)

        single = _bilinear(single_u_phot)
        power = _trilinear(powerlaw_phot)
        s_bol = _bilinear(single_u_bol_closure)
        p_bol = _trilinear(powerlaw_bol_closure)
        # DL14 Eq. 33 PDR luminosity weight at the (analytic-exact) query point.
        r_power = _pdr_luminosity_weight(dust_umin, _DL14_UMAX_POWERLAW, dust_alpha_dl14)
        g = dust_gamma_dl
        # Energy balance: L_abs · mix_phot / ∫mix dν.
        num = (1.0 - g) * single + g * r_power * power
        den = (1.0 - g) * s_bol + g * r_power * p_bol
        return L_absorbed * num / den

    return phot_fn


# ── BOSA: log_ltir derived from L_absorbed at runtime ────────────────


def precompute_bosa_photometry(
    templates: dict,
    filter_waves: list[jnp.ndarray],
    filter_trans: list[jnp.ndarray],
    redshift: float = 0.0,
    *,
    convention: FilterConvention,
) -> dict:
    """Pre-integrate BOSA templates (Boquien & Salim 2021).

    BOSA's grid is indexed by (log L_TIR, log sSFR) where both axes affect
    template *shape*. Runtime: ``log_ltir = log10(L_absorbed)`` selects the
    L_TIR slice (so it's a derived axis, not free), ``dust_log_ssfr`` is
    the free parameter, and the resulting normalized template is multiplied
    by ``L_absorbed`` for absolute scaling.
    """
    spectra = np.asarray(templates["spectra"])  # (n_ltir, n_ssfr, n_wave)
    tmpl_wave = np.asarray(templates["wavelength_aa"])
    log_ltir_grid = np.asarray(templates["log_ltir_grid"])
    log_ssfr_grid = np.asarray(templates["log_ssfr_grid"])

    preint = preintegrate_grid(
        templates=spectra,
        wave_rest=tmpl_wave,
        filter_waves=[np.asarray(fw) for fw in filter_waves],
        filter_trans=[np.asarray(ft) for ft in filter_trans],
        redshift=redshift,
        dl_cm=1.0,
        axes=(log_ltir_grid, log_ssfr_grid),
        energy_normalize=True,
        convention=convention,
    )
    return {
        "phot": preint.phot,
        "log_ltir_grid": log_ltir_grid,
        "log_ssfr_grid": log_ssfr_grid,
    }


def build_bosa_photometry_lookup(precomp: dict, grid_arrays: tuple | None = None):
    """Build JIT-compiled BOSA photometry lookup.

    Signature: ``(L_absorbed, dust_log_ssfr, grid_arrays_traced=None)``.
    ``log_ltir`` is derived internally as ``log10(L_absorbed)``.

    Parameters
    ----------
    precomp : dict
        Precomputed photometry data.
    grid_arrays : tuple or None
        Optional tuple of (phot, log_ltir_grid, log_ssfr_grid) passed as
        JIT-traced inputs. When None, grids are closure-captured.
    """
    phot_closure = jnp.asarray(precomp["phot"])
    log_ltir_grid_closure = jnp.asarray(precomp["log_ltir_grid"])
    log_ssfr_grid_closure = jnp.asarray(precomp["log_ssfr_grid"])
    axes_closure = (log_ltir_grid_closure, log_ssfr_grid_closure)

    @jax.jit
    def phot_fn(L_absorbed, dust_log_ssfr, grid_arrays_traced=None):
        # Use traced arrays if provided, else fall back to closure
        if grid_arrays_traced is not None:
            phot, log_ltir_grid, log_ssfr_grid = grid_arrays_traced
            axes = (log_ltir_grid, log_ssfr_grid)
        else:
            phot = phot_closure
            log_ltir_grid = log_ltir_grid_closure
            log_ssfr_grid = log_ssfr_grid_closure
            axes = axes_closure

        log_ltir = jnp.log10(jnp.maximum(L_absorbed, 1.0e-30))
        shape_phot = library_lookup(phot, axes, (log_ltir, dust_log_ssfr))
        return L_absorbed * shape_phot

    return phot_fn


# ── Dale 2014: single-grid (alpha), linear interpolation matching exact ─


def precompute_dale2014_photometry(
    templates: dict,
    filter_waves: list[jnp.ndarray],
    filter_trans: list[jnp.ndarray],
    redshift: float = 0.0,
    *,
    convention: FilterConvention,
) -> dict:
    """Pre-integrate Dale+2014 templates through filter curves.

    Dale templates are L_ν, pre-normalized at load (∫L_ν dν=1) per the h5
    ``spectra_unit`` attribute. Free param at runtime is ``dust_alpha_dale``.
    """
    spectra = np.asarray(templates["spectra"])  # (n_alpha, n_wave)
    tmpl_wave = np.asarray(templates["wavelength_aa"])
    alpha_grid = np.asarray(templates["alpha_grid"])

    preint = preintegrate_grid(
        templates=spectra,
        wave_rest=tmpl_wave,
        filter_waves=[np.asarray(fw) for fw in filter_waves],
        filter_trans=[np.asarray(ft) for ft in filter_trans],
        redshift=redshift,
        dl_cm=1.0,
        axes=(alpha_grid,),
        energy_normalize=True,
        convention=convention,
    )
    return {"phot": preint.phot, "alpha_grid": alpha_grid}


def build_dale2014_photometry_lookup(precomp: dict, grid_arrays: tuple | None = None):
    """Build JIT-compiled Dale 2014 photometry lookup.

    Signature: ``(L_absorbed, dust_alpha_dale, grid_arrays_traced=None)``.
    Uses C²-continuous triweight interpolation in alpha via the shared
    :func:`interp_nd_triweight` helper.

    Parameters
    ----------
    precomp : dict
        Precomputed photometry data.
    grid_arrays : tuple or None
        Optional tuple of (phot, alpha_grid) passed as JIT-traced inputs.
        When None, grids are closure-captured.
    """
    phot_closure = jnp.asarray(precomp["phot"])
    alpha_grid_closure = jnp.asarray(precomp["alpha_grid"])
    axes_closure = (alpha_grid_closure,)

    @jax.jit
    def phot_fn(L_absorbed, dust_alpha_dale, grid_arrays_traced=None):
        # Use traced arrays if provided, else fall back to closure
        if grid_arrays_traced is not None:
            phot, alpha_grid = grid_arrays_traced
            axes = (alpha_grid,)
        else:
            phot = phot_closure
            alpha_grid = alpha_grid_closure
            axes = axes_closure

        shape_phot = library_lookup(phot, axes, (dust_alpha_dale,))
        return L_absorbed * shape_phot

    return phot_fn


# ── Free-shape table (WavePrecomp, registry) ───────────────────────


def _dale2014_path() -> str:
    """Path of the dale2014 template library, searched in the closure's order."""
    from tengri._data_setup import find_data_str

    for fname in ("dale2014_templates.h5", "dale2014_templates_v2.h5"):
        path = find_data_str(fname)
        if path is not None:
            return path
    raise ValueError("dale2014 templates are not on disk")


#: Log-spaced points on the library's span at which the free-shape table's spectra are sampled.
_SHAPE_EVAL_POINTS = 4000


def _shape_templates(model: str) -> dict:
    """Raw template arrays of ``model`` for the free-shape table; the loader is the bespoke one."""
    from tengri.components.dust.emission_templates import load_dale2014_templates

    if model != "dale2014":
        raise ValueError(f"no free-shape table for dust model {model!r}")
    return load_dale2014_templates(_dale2014_path())


def _dale2014_node_spectra(alpha_nodes: np.ndarray, wave_aa: np.ndarray) -> np.ndarray:
    """Dale SF spectra at each alpha node, taken from the registered closure itself.

    Row ``k`` is the closure's emission at ``L_absorbed = 1`` on ``wave_aa``, so the table's
    nodes are the closure's own normalized spectra and not a re-derivation of them. The closure
    normalizes on the grid it is evaluated on, so the nodes carry the normalization of ``wave_aa``.

    Parameters
    ----------
    alpha_nodes : ndarray, shape (n_alpha,)
        Radiation-field slopes [dimensionless] at which the closure is evaluated.
    wave_aa : ndarray, shape (n_wave,)
        Wavelength grid the closure is evaluated and normalized on [Angstrom].

    Returns
    -------
    ndarray, shape (n_alpha, n_wave)
        Closure L_nu [L_nu units per unit L_absorbed].
    """
    from tengri.components.dust.emission_templates import create_dale2014_from_grid

    closure = create_dale2014_from_grid(_dale2014_path())
    wave = jnp.asarray(wave_aa)
    return np.stack(
        [
            np.asarray(closure(wave, 1.0, dust_alpha_dale=float(a)), dtype=np.float64)
            for a in alpha_nodes
        ]
    )


def precompute_shape(
    filter_waves: list,
    filter_trans: list,
    redshift: float,
    parameters: Any,
    *,
    model: str,
    convention: FilterConvention,
) -> dict:
    """Band fluxes of a template dust model over its free shape axes, for a linear lookup.

    The axis is the library's own alpha grid. Each node is the closure's emission at that alpha,
    integrated through the filters, so the table holds the closure's values at its nodes and
    linear interpolation in alpha reproduces the closure between them.

    Parameters
    ----------
    filter_waves, filter_trans : list of array_like
        Filter curves (observed frame) [Angstrom], [dimensionless].
    redshift : float
        Source redshift [dimensionless].
    parameters : Parameters or None
        Parameter specification; a ``Fixed`` shape axis is rejected.
    model : str
        Dust emission model key (``"dale2014"``).

    Returns
    -------
    dict
        ``"_preint"`` (PreintegratedGrid), ``"_phot"`` (ndarray, linear flux),
        ``"_collapsed_axes"``.
    """
    from tengri.forward.precompute.templates import collapse_fixed_axes

    templates = _shape_templates(model)
    native = np.asarray(templates["wavelength_aa"], dtype=np.float64)
    alpha = np.asarray(templates["alpha_grid"], dtype=np.float64)
    # The band integrals need a grid finer than the library's: on the library grid the far-IR
    # trapezoid is 8 % high at 500 um. The closure normalizes on the grid it is evaluated on,
    # so the nodes are normalized on this same fine grid.
    wave = np.logspace(np.log10(native[0]), np.log10(native[-1]), _SHAPE_EVAL_POINTS)
    preint = preintegrate_grid(
        templates=_dale2014_node_spectra(alpha, wave),
        wave_rest=wave,
        filter_waves=[np.asarray(fw, dtype=np.float64) for fw in filter_waves],
        filter_trans=[np.asarray(ft, dtype=np.float64) for ft in filter_trans],
        redshift=redshift,
        dl_cm=1.0,
        axes=(alpha,),
        energy_normalize=False,
        convention=convention,
    )
    _, _, fixed = collapse_fixed_axes(preint, AXIS_PARAMS[model], parameters, origin=model)
    if fixed:
        raise ValueError(f"{model} free-shape table cannot collapse a Fixed shape axis")
    return {
        "_preint": preint,
        "_phot": np.asarray(preint.phot, dtype=np.float64),
        "_collapsed_axes": {},
    }


def table_arrays(preint: dict, model: str) -> dict:
    """The arrays a lookup of ``model`` reads, as a pytree that rides through ``jax.jit``.

    Parameters
    ----------
    preint : dict
        Output of :func:`precompute_shape`.
    model : str
        Template dust model name.

    Returns
    -------
    dict
        ``{"phot": (*n_axes, n_filters), "axes": {param_name: (n_nodes,)}}``.
    """
    collapsed = preint.get("_collapsed_axes", {})
    names = tuple(n for i, n in enumerate(AXIS_PARAMS[model]) if i not in collapsed)
    return {
        "phot": jnp.asarray(preint["_phot"]),
        "axes": {n: jnp.asarray(ax) for n, ax in zip(names, preint["_preint"].axes)},
    }


def lookup_from_table(table: dict, model: str, L_absorbed, *free_axis_values):
    """Band-averaged L_nu [erg/s/Hz] from :func:`table_arrays` data; traceable under ``jax.jit``.

    Linear in the axis: the closure is linear in alpha to ~2e-5 between library nodes. A
    monotone cubic in ln flux misses the 1e-3 contract at the same nodes (3e-3).

    Parameters
    ----------
    table : dict
        Output of :func:`table_arrays`.
    model : str
        Template dust model name.
    L_absorbed : float
        Amplitude multiplying the unit-luminosity band fluxes [erg/s].
    *free_axis_values : float
        Values of the table's axes, in ``AXIS_PARAMS[model]`` order.

    Returns
    -------
    ndarray, shape (n_filters,)
        ``L_absorbed`` times the linear interpolant of the band fluxes.
    """
    names = tuple(n for n in AXIS_PARAMS[model] if n in table["axes"])
    axes = tuple(table["axes"][n] for n in names)
    phot = table["phot"]
    if not axes:
        return L_absorbed * phot.ravel()
    query = tuple(free_axis_values)
    return L_absorbed * interp_nd_pchip(phot, axes, query, kinds=("linear",) * len(axes))


# ── Protocol-shaped entry points (new in restructure) ─────────────


def _auto_collapse(preint: PreintegratedGrid, axis_params, parameters) -> PreintegratedGrid:
    """Collapse grid axes whose corresponding prior is Fixed.

    Shared helper for every dust-IR adapter. Returns the input grid unchanged
    if no axis params are fixed.

    Parameters
    ----------
    preint : PreintegratedGrid
        Preintegrated photometry grid.
    axis_params : tuple[str, ...]
        Ordered parameter names corresponding to grid axes [dimensionless].
    parameters : Parameters or None
        Parameter specification for prior queries.

    Returns
    -------
    PreintegratedGrid
        Grid with axes corresponding to Fixed priors collapsed and removed.

    Notes
    -----
    **JIT-compatible**: no, helper for factory-time preprocessing.

    **Gradient-safe**: no, operates on factory-time data structures.
    """
    if parameters is None or not axis_params:
        return preint

    # Parameters' fixed-prior introspection API varies across the in-flight
    # parameter-routing refactor: prefer the canonical ``is_fixed/fixed_value``
    # pair but degrade gracefully if a different shape is in scope.
    if not hasattr(parameters, "is_fixed") or not hasattr(parameters, "fixed_value"):
        return preint

    fixed: dict[int, float] = {}
    for i, pname in enumerate(axis_params):
        if parameters.is_fixed(pname):
            fixed[i] = float(parameters.fixed_value(pname))
    if not fixed:
        return preint
    return slice_fixed_axes(preint, fixed)


def precompute(
    filter_waves: list,
    filter_trans: list,
    redshift: float,
    parameters: Any,
    *,
    model_name: str | None = None,
    model: str | None = None,
    templates: dict | None = None,
    grid: np.ndarray | None = None,
    axes: tuple[np.ndarray, ...] | None = None,
    wavelength: np.ndarray | None = None,
    units: str = "lnu",
    convention: FilterConvention,
) -> Any:
    """Build preintegrated grid for a template-based dust-emission model.

    Auto-collapses any axis whose corresponding ``AXIS_PARAMS[model_name]``
    entry is :class:`~tengri.parameters.priors.Fixed` in ``parameters``.

    Parameters
    ----------
    filter_waves : list of array_like, shape (n_filt,)
        Filter wavelength curves (observed frame) [Å].
    filter_trans : list of array_like, shape (n_filt,)
        Filter transmission curves (observed frame) [dimensionless].
    redshift : float
        Source redshift [dimensionless]; filter integrals bake this in.
    parameters : Parameters or None
        Parameter specification. Used only to detect which AXIS_PARAMS are Fixed.
    model_name : str
        One of the keys in :data:`AXIS_PARAMS`.
    templates : dict, optional
        Required for DL07 (``{"single_u"``, ``"powerlaw"``, ``"wavelength"``,
        ``"umin_grid"``, ``"qpah_grid"}``) [erg/s/Hz].
    grid : ndarray, optional
        Template grid array, shape ``(*grid_dims, n_wave)`` [erg/s/Hz or L_sun/Hz].
        Required for generic path (Dale2014/DL14/Astrodust/BOSA/THEMIS).
    axes : tuple[ndarray, ...], optional
        Grid axis coordinate arrays [various dimensionless units].
        Required for generic path.
    wavelength : ndarray, optional
        Template wavelength array [Å]. Required for generic path.
    units : {"lnu", "llam"}
        Template flux units [dimensionless]; ``"llam"`` triggers L_λ → L_ν conversion.

    Returns
    -------
    dict or PreintegratedGrid
        Precomputed photometry data. For DL07, returns a plain dict (not a
        :class:`PreintegratedGrid`); the ``build_lookup`` function accepts both.

    Notes
    -----
    **JIT-compatible**: no, precomputation happens at factory time.

    **Gradient-safe**: no, precomputation is an offline preparation step.
    """
    if model is not None:
        return precompute_shape(
            filter_waves, filter_trans, redshift, parameters, model=model, convention=convention
        )
    if model_name is None:
        raise ValueError("precompute requires model_name (or model for a free-shape table)")
    if model_name in ("draine_li2007", "dl07"):
        if templates is None:
            raise ValueError("DL07 precompute requires 'templates' dict")
        return precompute_dl07_photometry(
            templates, filter_waves, filter_trans, redshift=redshift, convention=convention
        )

    # Generic template path (Dale2014, DL14, Astrodust, BOSA, THEMIS)
    if grid is None or wavelength is None or axes is None:
        raise ValueError(
            f"{model_name} precompute requires 'grid', 'wavelength', and 'axes' kwargs"
        )
    preint = precompute_template_photometry(
        templates=grid,
        wave_rest=wavelength,
        filter_waves=filter_waves,
        filter_trans=filter_trans,
        axes=axes,
        redshift=redshift,
        dl_cm=1.0,
        energy_normalize=_GENERIC_ENERGY_NORMALIZE.get(model_name, True),
        units=units,
        convention=convention,
    )
    return _auto_collapse(preint, AXIS_PARAMS.get(model_name, ()), parameters)


def build_lookup(preint, *, model_name: str):
    """Build JIT lookup for a dust-emission precompute result.

    Dispatches on ``model_name`` because DL07's mixing signature differs from
    the generic single-template path.

    Parameters
    ----------
    preint : dict or PreintegratedGrid
        Precomputed photometry grid from ``precompute()``.
    model_name : str
        Dust model identifier (same as used in ``precompute()``).

    Returns
    -------
    callable
        JIT-compiled photometry lookup function. Signature depends on ``model_name``.

    Notes
    -----
    **JIT-compatible**: the returned callable is JIT-compiled.

    **Gradient-safe**: yes. Use for likelihood evaluation and inference.
    """
    if model_name in ("draine_li2007", "dl07"):
        return build_dl07_photometry_lookup(preint)
    if model_name == "astrodust":
        return build_astrodust_photometry_lookup(preint)
    if model_name == "themis":
        return build_themis_photometry_lookup(preint)
    if model_name == "draine_li2014":
        return build_dl14_photometry_lookup(preint)
    if model_name == "bosa":
        return build_bosa_photometry_lookup(preint)
    if model_name == "dale2014":
        return build_dale2014_photometry_lookup(preint)
    if model_name == "draine2021_pah":
        return build_draine2021_pah_photometry_lookup(preint)
    return build_template_photometry_lookup(preint)


#: Band-table slots this adapter provides, read through :func:`band_table`.
BAND_SLOTS: tuple[str, ...] = ("emission_band_response", "emission_shape_table")


#: Second probe luminosity [erg/s] for the additive-emitter homogeneity check in
#: :func:`_emission_band_response`. A physically plausible L_IR
#: (~1e44 erg/s ≈ 2.6e10 Lsun, a LIRG), paired with the L=1 unit probe. An emitter
#: whose template *shape* depends on luminosity (BOSA: L_TIR–sSFR) fails to scale
#: between the two and is refused a constant band response.
_L_IR_PROBE = 1.0e44

#: log10 of :data:`_L_IR_PROBE` [dex], the form float32 can hold.
_LOG10_L_IR_PROBE = 44.0


def _declared_input_names(component) -> frozenset[str]:
    """Names of the optional inputs a component declares, in one spelling.

    Dust-emission components keep ``optional_inputs`` as a dict (its keys are the
    names); a :class:`SEDModelComponent` exposes a method returning ``DerivedKey``
    tuples (each with a ``.name``). Both forms are normalized to plain strings so a
    caller can test for one name regardless of which form the emitter uses (#2553).
    """
    declared = getattr(component, "optional_inputs", None)
    if callable(declared):
        declared = declared()
    if declared is None:
        return frozenset()
    return frozenset(getattr(key, "name", key) for key in declared)


def _emission_band_response(ctx):
    """Build-time filter-integrated dust-IR response per unit ``L_ir``.

    CIGALE's ``dl2014``/``dale2014`` normalize the IR template to unit
    luminosity and scale by ``dust.luminosity`` (emission = ``L_dust ×
    template``); the band fluxes are therefore ``L_ir × R`` with ``R`` the
    template's per-filter integral. When the emission *shape* (``dust_T``,
    ``dust_beta_ir``, ``dust_epsilon_mbb``) is fixed, ``R`` depends only on
    the redshift the model is evaluated at (the filters sit at
    ``lambda / (1 + z)`` in the rest frame). It is tabulated over the model's
    redshift range, uniform in ``ln(1+z)``, and returned as
    ``{"ln1pz": (n_z,), "values": (n_z, n_filter), "rest_values": (n_filter,)}``
    (``rest_values`` is the same probe at z = 0, #2559) so
    :meth:`DustSEDComponent.apply` replaces the per-call dense filter
    integral (#622) with ``L_ir × R(z)``, ``R`` interpolated at the
    evaluation redshift. A single ``Fixed`` redshift gives a one-node table.

    A free redshift, and a ``catalog_z_range`` redshift that is a
    per-galaxy runtime value while the spec carries a placeholder, both use
    this path. Returns a ``Decline`` when the emission shape is free (keep the
    per-call integral).
    """
    chain = ctx.chain
    response = None
    emitter = next(
        (c for c in chain if getattr(c, "name", "") == "dust_emission"),
        None,
    )
    stellar = next((c for c in chain if c.name == "stellar"), None)
    st = getattr(stellar, "_state", None)
    fw_pad = getattr(st, "phot_fw_padded", None)
    ft_pad = getattr(st, "phot_ft_padded", None)

    # ALLOWLIST, not a denylist. R is a function of z alone only if the emission
    # *shape* is fixed. Gating on "no free param from a known shape-param set"
    # fails DANGEROUS when a param is missing from that set (dust_log_ssfr was);
    # gating on "no free dust_* param outside the known attenuation knobs" fails
    # SAFE, an unrecognized free parameter simply disables the optimization.
    # ``redshift`` is deliberately NOT in this gate: R is tabulated over it.
    free = set(ctx.spec.free_params)
    free_dust = {p for p in free if p.startswith("dust_")}
    shape_free = bool(free_dust - ctx.atten_free_ok)

    if (
        emitter is not None
        and ctx.wave_precomp
        and not shape_free
        and fw_pad is not None
        and ft_pad is not None
        and hasattr(emitter, "predict")
        and hasattr(emitter, "slice_params")
    ):
        from tengri.components._z_response import build_z_table, single_node
        from tengri.observation.photometry import lnu_filter_integral_batch
        from tengri.utils.scale import apply_log10_scale

        fixed = {k: jnp.asarray(v) for k, v in ctx.spec.get_fixed_values().items()}
        wave = ctx.wave
        nodes = ctx.z_nodes
        single = nodes is None
        if single:
            # One Fixed redshift: a single node, at the spec value (no other
            # redshift can reach this model).
            nodes = single_node(fixed["redshift"], wave.dtype)
        zeros = jnp.zeros_like(wave)

        # An emitter may read its budget through the log form ``log_L_ir`` (the
        # float32-safe one). When it declares that input, the probe passes it
        # alongside ``L_ir``; otherwise the probe would see the -inf default and
        # return an all-zero SED (#2553).
        accepts_log_l_ir = "log_L_ir" in _declared_input_names(emitter)

        # ``apply`` evaluates a proportional emitter at ``L_ir = 1`` and re-applies
        # the luminosity in log space, because 1e44 erg/s is inf in float32. The
        # high probe is evaluated the same way, in both precisions.
        factored = getattr(emitter, "factors_l_ir", False)

        def _template_at(z, luminosity, log_luminosity):
            # Slice with the component's OWN rule, the same one apply() uses. A
            # precompute that slices differently silently builds R from default
            # template parameters and returns confidently wrong IR photometry.
            # The redshift rides in ``p`` because a template may read it
            # (the CMB temperature floor); it is the NODE redshift here.
            p = emitter.slice_params({**fixed, "redshift": z})
            budget = {"L_ir": luminosity}
            if accepts_log_l_ir:
                budget["log_L_ir"] = jnp.asarray(log_luminosity)
            sed, _ = emitter.predict(p, zeros, wave, **budget)
            return sed

        # HOMOGENEITY CHECK. The band response is exact only because an additive
        # emitter is linear (degree-1 homogeneous) in its luminosity:
        #
        #     sed(L) = L * S_unit(lambda)   =>   int sed(L) R_f = L * int S_unit R_f
        #
        # Not every IR model obeys this. BOSA parameterizes its template by
        # (L_TIR, sSFR), so its *shape* is a function of L_ir, probing it at
        # L_ir = 1 erg/s samples a template ~44 dex from anything physical and
        # builds a response that is wrong by ~13% in W4. Luminosity-dependent
        # shapes (L-T relations) are common in IR SED models, so verify the
        # property rather than maintaining a list of which models have it:
        # probe at two luminosities and require the SED to scale.
        def _probe_is_live(sed):
            return jnp.all(jnp.isfinite(sed)) & jnp.any(sed != 0.0)

        def _probe_at(z):
            """Return ``(live, ok)`` for the two probes at redshift ``z``.

            ``live``: both probe SEDs are finite and not identically zero. A zero
            SED satisfies ``allclose(0, k * 0)`` vacuously, so it must be caught
            here, not by the homogeneity test. ``ok``: live, and the SED scales
            linearly between the two luminosities.
            """
            lo = _template_at(z, 1.0, 0.0)
            hi = _template_at(z, 1.0 if factored else _L_IR_PROBE, _LOG10_L_IR_PROBE)
            if factored:
                hi = apply_log10_scale(hi, _LOG10_L_IR_PROBE)
            live = _probe_is_live(lo) & _probe_is_live(hi)
            # 1e-10 in float64; in float32 the rounding of a 44 dex exponent
            # (about 1e-5) sets the floor. ``atol`` covers the far tail, which
            # underflows in float32 at L = 1 and not at the high probe.
            rtol = max(1e-10, 1e3 * float(jnp.finfo(hi.dtype).eps))
            scaled = apply_log10_scale(lo, _LOG10_L_IR_PROBE)
            atol = 1e-20 * jnp.max(jnp.abs(hi))
            return live, live & jnp.allclose(hi, scaled, rtol=rtol, atol=atol)

        zero_probe_reason = (
            "the probe SED is identically zero or contains non-finite values; "
            "the emitter did not reach its emission budget (e.g., a required "
            "log-luminosity input was not provided)"
        )
        z_first = fixed["redshift"] if single else jnp.expm1(nodes[0])
        # One traced program for the two probe SEDs (#2914): evaluated eagerly,
        # the template's primitives dispatched ~60 XLA compiles per build, each
        # below the persistent cache's floor. The verdicts are two booleans.
        live_first, ok_first = jax.jit(_probe_at)(z_first)
        if not bool(live_first):
            # FAIL-SAFE. A dead probe is not evidence of homogeneity: the emitter
            # was never activated, so decline and let the exact integral run.
            return Decline(zero_probe_reason)
        if not bool(ok_first):
            # Record WHY, or the refusal is invisible. Every gate a caller
            # can re-check from outside is satisfied here, so
            # precompute_engagement_report reported "unknown reason (gate
            # conditions appear satisfied)" and the natural next move --
            # widening the gate -- is the one that produces silently wrong
            # IR photometry (#2497, #2485).
            return Decline(
                "dust emission template is not homogeneous in L_ir: its shape "
                "depends on luminosity, so a constant per-filter response "
                "cannot represent it"
            )

        # Decline band response when diffuse screen is active: the emission
        # passes through the dust screen, so the effective response depends
        # on the diffuse dust transmission T(λ), which varies with wavelength
        # and cannot be factored into a constant per-filter response.
        if ctx.dust_ir_diffuse_screen:
            return Decline(
                "the IR emission passes through the diffuse screen "
                "(dust_emission diffuse_screen=True), so its band response depends on tau"
            )

        # The radio block normalizes on the luminosity inside an IR window
        # (``radio.sf.ir_window``). The dust SED is ``L_ir * S_unit``, so the window
        # luminosity is ``L_ir * f`` with ``f`` the unit template's window integral:
        # an O(1) constant of the fixed shape, tabulated here in log space. The
        # radio block then reads a scalar, as it reads ``L_ir``, instead of
        # integrating the dust SED on the full grid on every call. A window the
        # rest grid does not span is left out, so the radio block's own check
        # raises at evaluation.
        from tengri.components.radio.component import IR_WINDOWS_AA
        from tengri.utils.sed_quantities import log10_band_luminosity

        w_lo, w_hi = float(jnp.min(wave)), float(jnp.max(wave))
        windows = {
            name: edges
            for name, edges in IR_WINDOWS_AA.items()
            if edges is not None and w_lo <= edges[0] and w_hi >= edges[1]
        }

        convention = ctx.bands.convention

        def _node(z):
            unit = _template_at(z, 1.0, 0.0)
            live, ok = _probe_at(z)
            return {
                "R": lnu_filter_integral_batch(
                    unit, wave, fw_pad, ft_pad, z, convention=convention
                ),
                "live": live,
                "ok": ok,
                "log_window_fraction": {
                    name: log10_band_luminosity(unit, wave, lo, hi)
                    for name, (lo, hi) in windows.items()
                },
            }

        built = build_z_table(_node, nodes, fixed["redshift"] if single else None)
        if not bool(jnp.all(built["values"]["live"])):
            return Decline(zero_probe_reason)
        if not bool(jnp.all(built["values"]["ok"])):
            return Decline(
                "dust emission template is not homogeneous in L_ir at every "
                "redshift of the model's range, so a per-filter response "
                "cannot represent it"
            )
        # The rest band sits at z = 0 (``phot_rest_fnu``), so the same unit-luminosity
        # probe is integrated through the filters at z = 0 (#2559). The homogeneity
        # check above already covers the template, so it is not repeated here.
        # One traced program (#2914); the grids ride in as arguments so XLA does
        # not constant-fold the union-grid sort of a baked filter array. Evaluated
        # eagerly, the template and the per-filter sort dispatched ~60 compiles.
        rest_values = jax.jit(
            lambda w, fw, ft: lnu_filter_integral_batch(
                _template_at(0.0, 1.0, 0.0), w, fw, ft, 0.0, convention=ctx.bands.convention
            )
        )(wave, fw_pad, ft_pad)
        response = {
            "ln1pz": built["ln1pz"],
            "values": built["values"]["R"],
            "rest_values": rest_values,
            "log_window_fraction": built["values"]["log_window_fraction"],
        }

    if response is None:
        return Decline(
            _dust_gate_decline_reason(
                emitter, ctx.wave_precomp, free_dust - ctx.atten_free_ok, fw_pad, ft_pad
            )
        )
    return BandTable(response)


def _dust_gate_decline_reason(emitter, wave_precomp, shape_free, fw_pad, ft_pad) -> str:
    """Name the first failed condition of the dust band-response gate."""
    if emitter is None:
        return "no dust emission component configured"
    if not wave_precomp:
        return "approx=WavePrecomp() not enabled"
    if shape_free:
        return f"free dust shape parameters: {sorted(shape_free)}"
    if fw_pad is None or ft_pad is None:
        return "the padded filter curves are absent, so no band response can be built"
    return "the dust emitter lacks predict/slice_params, so it cannot be probed"


def _filter_weights(ctx, bands, redshift):
    """Matrix ``W`` with ``project_bands(sed, ctx.wave, bands, redshift) == W @ sed``.

    The filter integral is linear in the SED, so at one redshift it is this fixed matrix,
    equal to its Jacobian at any SED.

    Returns
    -------
    ndarray, shape (n_filter, n_wave)
        Weights [dimensionless]: ``L_nu`` on the grid to band-averaged ``L_nu``.
    """
    wave = jnp.asarray(ctx.wave)
    return jax.jacrev(lambda sed: project_bands(sed, wave, bands, redshift))(jnp.ones_like(wave))


def _emission_shape_table(ctx):
    """Band fluxes of the dust emission when its shape parameters are free.

    :func:`_emission_band_response` is exact but needs every shape parameter fixed.
    With ``dust_T``, ``dust_beta_ir``, ``dust_alpha_mir`` or ``dust_lambda_0_um`` free
    the band flux depends on them, and the component would integrate the filters on every
    call. The registry adapter for the emitter's ``precompute_key`` tabulates the band
    fluxes over those axes at build, spanning the priors, and the component reads the table
    at the current shape parameters (``EmissionComponent._shape_table_phot``).

    An emitter without such an adapter, or with a free parameter that is not one of its axes,
    gets the filter integral itself as a matrix instead (``"weights"``, see
    :func:`_filter_weights`): the component still evaluates its template on every call, and
    multiplies it by the weights (#708). This is exact to rounding for any emission shape.

    Both forms hold at one redshift, so the table is built only for a single ``Fixed``
    redshift. Returns the adapter's ``table_arrays`` dict (its band array and ``"axes"``)
    with a ``"rest"`` entry holding the same arrays for the adapter at z = 0, the rest band
    the photometry publishes beside the observed one (#2559), so a free-shape predict
    integrates no filter. Arrays only, so it threads through ``jit``; a ``Decline`` with the
    reason otherwise.
    """
    chain = ctx.chain
    table = None
    reason = None
    emitter = next((c for c in chain if getattr(c, "name", "") == "dust_emission"), None)
    key = getattr(emitter, "precompute_key", None)
    stellar = next((c for c in chain if getattr(c, "name", "") == "stellar"), None)
    st = getattr(stellar, "_state", None)
    free_dust = {p for p in ctx.spec.free_params if p.startswith("dust_")}

    if emitter is None or not ctx.wave_precomp:
        reason = "no dust emission component, or approx=WavePrecomp() not enabled"
    elif getattr(st, "phot_fw_padded", None) is None:
        reason = "no padded filter curves"
    elif ctx.dust_ir_diffuse_screen:
        reason = "diffuse_screen is set"
    elif not (free_dust - ctx.atten_free_ok):
        reason = "the emission shape is fixed; the exact band response applies"
    elif ctx.z_nodes is not None:
        reason = "the table is built at one redshift and the redshift is not Fixed"
    else:
        from tengri.forward.precompute import registry

        redshift = float(ctx.spec.get_fixed_values()["redshift"])
        module = None if key is None else registry.resolve(key)
        axes = set() if module is None else set(module.AXIS_PARAMS[key])
        amplitude = set(getattr(emitter, "lookup_amplitude_params", ()))
        if module is None or free_dust - ctx.atten_free_ok - axes - amplitude:
            # Same two integrals the component runs per call without a table: no Lyman-limit
            # step in the observed band, the bands as they are at z = 0.
            table = {
                "weights": _filter_weights(ctx, ctx.bands.replace(lyc_gate=False), redshift),
                "rest": {"weights": _filter_weights(ctx, ctx.bands, 0.0)},
            }
        else:
            filter_args = (
                [np.asarray(w, dtype=np.float64) for w in ctx.bands.filters[0]],
                [np.asarray(t, dtype=np.float64) for t in ctx.bands.filters[1]],
            )
            preint = module.precompute(
                *filter_args, redshift, ctx.spec, model=key, convention=ctx.bands.convention
            )
            rest_preint = module.precompute(
                *filter_args, 0.0, ctx.spec, model=key, convention=ctx.bands.convention
            )
            table = {
                **module.table_arrays(preint, key),
                "rest": module.table_arrays(rest_preint, key),
            }

    if table is None:
        return Decline(reason)
    return BandTable(table)


def band_table(ctx, *, component: str, slot: str):
    """Build one band-table slot of the dust emission, or the refusal that says why it is absent.

    The two slots are the exact per-filter response and the free-shape table; see
    :func:`_emission_band_response` and :func:`_emission_shape_table`.
    """
    builders = {
        "emission_band_response": _emission_band_response,
        "emission_shape_table": _emission_shape_table,
    }
    return builders[slot](ctx)
