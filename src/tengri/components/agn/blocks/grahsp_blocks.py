# SPDX-License-Identifier: BSD-3-Clause
"""GRAHSP (Buchner+ 2024) block adapters for the composable AGN runner.

Wraps the existing :mod:`tengri.components.agn.grahsp` pure functions in the
block-protocol signature so they are interchangeable with non-GRAHSP
implementations of the same pipeline stage.

Importing this module side-effects all 5 block registrations.

Identifier convention
---------------------
Block names within each category mirror the upstream module names::

    disc          → ``"grahsp_sbpl"``     (smooth bending power-law BBB)
    nlr           → ``"grahsp"``          (Netzer 1990 narrow Gaussians)
    blr           → ``"grahsp"``          (Netzer 1990 broad Gaussians)
    feii          → ``"grahsp"``          (Bruhweiler+Verner 2008 forest)
    torus         → ``"grahsp"``          (cool+hot log-Gaussian + Si)
    attenuation   → ``"grahsp_biatten"``  (SMC-like broken PL)

All free parameters retain the ``agn_grahsp_*`` prefix from
``tengri.parameters._builders``.
"""

from __future__ import annotations

import math as _math

import jax.numpy as jnp
from jax import Array

from tengri.components.agn._params import (
    DEFAULT_AGN_GRAHSP_A_BC,
    DEFAULT_AGN_GRAHSP_A_FEII,
    DEFAULT_AGN_GRAHSP_A_LINES,
    DEFAULT_AGN_GRAHSP_COOL_LAM_UM,
    DEFAULT_AGN_GRAHSP_COOL_WIDTH,
    DEFAULT_AGN_GRAHSP_CUTOFF_NM,
    DEFAULT_AGN_GRAHSP_EBV,
    DEFAULT_AGN_GRAHSP_EBV_AGN,
    DEFAULT_AGN_GRAHSP_FCOV,
    DEFAULT_AGN_GRAHSP_HOT_FCOV,
    DEFAULT_AGN_GRAHSP_HOT_LAM_UM,
    DEFAULT_AGN_GRAHSP_HOT_WIDTH,
    DEFAULT_AGN_GRAHSP_LINEWIDTH_KMS,
    DEFAULT_AGN_GRAHSP_NETZER_LOG_MBH,
    DEFAULT_AGN_GRAHSP_NETZER_LOG_MDOT,
    DEFAULT_AGN_GRAHSP_NETZER_SPIN,
    DEFAULT_AGN_GRAHSP_PLBENDLOC_NM,
    DEFAULT_AGN_GRAHSP_PLBENDWIDTH,
    DEFAULT_AGN_GRAHSP_PLSLOPE,
    DEFAULT_AGN_GRAHSP_SI,
    DEFAULT_AGN_GRAHSP_TOR_CUTOFF_UM,
    DEFAULT_AGN_GRAHSP_TOR_TEMP,
    DEFAULT_AGN_GRAHSP_UVSLOPE,
)
from tengri.components.agn.blocks._protocol import register_agn_block
from tengri.components.agn.grahsp.attenuation import attenuation_factors
from tengri.components.agn.grahsp.balmer import balmer_continuum
from tengri.components.agn.grahsp.bbb import floor_disc_xray, sbpl_bbb
from tengri.components.agn.grahsp.lines import feii_forest, gaussian_lines
from tengri.components.agn.grahsp.publication import bolometric_unit_nm
from tengri.components.agn.grahsp.templates import load_grahsp_templates
from tengri.components.agn.grahsp.torus import (
    floor_si_feature,
    si_feature,
    torus_dust_continuum,
    torus_mn12_continuum,
    torus_mn12_si,
)
from tengri.utils.physics_constants import L_SUN as LSUN_ERG
from tengri.utils.scale import apply_log10_scale, representable_floor

__all__: list[str] = []  # blocks are registered via decorators; no public API

#: log10(L_sun) [dex re erg/s], precomputed in Python float64 (#1206 §D).
_LOG10_LSUN_ERG: float = _math.log10(LSUN_ERG)


# ──────────────────────────────────────────────────────────────────────
# Unit-l5100 disc spectra (shared with the recipe-level normalization)
# ──────────────────────────────────────────────────────────────────────


def sbpl_unit_fn(
    *,
    uvslope: float,
    plslope: float,
    plbendloc_nm: float,
    plbendwidth: float,
    cutoff_nm: float,
):
    """Unit-l5100 SBPL disc, X-ray floored, as ``unit_fn(wave_nm) -> L_lambda [erg/s/nm]``."""

    def unit_fn(w_nm):
        # GRAHSP has no X-ray physics: floor the disc below the alpha_ox corona's blue edge
        # so this composable disc block does not double-count with the corona (#1168).
        spec = sbpl_bbb(
            wave_nm=w_nm,
            l5100=1.0,
            uvslope=uvslope,
            plslope=plslope,
            plbendloc_nm=plbendloc_nm,
            plbendwidth=plbendwidth,
            cutoff_nm=cutoff_nm,
        )
        return floor_disc_xray(w_nm, spec)

    return unit_fn


def netzer_unit_fn(templates, *, log_mbh: float, spin: float, log_mdot: float):
    """Unit-l5100 Netzer disc at (log M, a, log Mdot), X-ray floored, as a ``unit_fn``."""
    from tengri.components.agn.grahsp.disc import netzer_disc_interp

    def unit_fn(w_nm):
        # Interpolated disc at the given mass, spin, Eddington ratio, normalized to
        # lambda*L_lambda(5100 A) = 1 erg/s, with the X-ray floor (#1168).
        spec = netzer_disc_interp(
            wave_nm=w_nm,
            l5100=1.0,
            disc_wave_nm=templates.disc_wave_nm,
            disc_lumin=templates.disc_lumin,
            disc_m=templates.disc_m,
            disc_a=templates.disc_a,
            disc_mdot=templates.disc_mdot,
            log_mbh=log_mbh,
            spin=spin,
            log_mdot=log_mdot,
        )
        return floor_disc_xray(w_nm, spec)

    return unit_fn


# ──────────────────────────────────────────────────────────────────────
# Shared disc normalization helper
# ──────────────────────────────────────────────────────────────────────


def _disc_log_l5100(
    unit_fn,
    node_arrays,
    agn_log_lbol: float,
    agn_grahsp_log_l5100: float | None,
    **_params,
) -> Array:
    r"""Compute log10(L_lambda(5100A)) for disc blocks.

    Normalizes a unit-spectrum disc (``unit_fn`` at l5100=1.0) to either:
    - The requested bolometric luminosity (if agn_grahsp_log_l5100 is None)
    - An explicit value with float32 shape-hint pre-shift (if agn_grahsp_log_l5100 is set)

    Parameters
    ----------
    unit_fn : callable
        ``unit_fn(wave_nm) -> L_lambda [erg/s/nm]`` of the disc at l5100 = 1.
    node_arrays : sequence of array_like
        Template wavelength nodes [nm] of the disc (empty for the analytic BBB).
    agn_log_lbol : float
        Reference bolometric luminosity [dex(L_sun)].
    agn_grahsp_log_l5100 : float or None
        Explicit log10(L_lambda(5100A) / (erg/s)), or None to compute from bolometric.
    **_params
        Extra parameters; used to extract agn_log_lbol_shape (float32 pre-shift value).

    Returns
    -------
    log_l5100 : array_like
        log10(L_lambda(5100A) / (erg/s)).
    """
    if agn_grahsp_log_l5100 is None:
        # Normalize by the requested bolometric luminosity above the Lyman limit.
        l_bol_unit = bolometric_unit_nm(unit_fn, node_arrays)
        # log10(target) = agn_log_lbol + log10(L_sun); log10(l5100) =
        # log10(target) - log10(l_bol_unit). Never materializes the linear
        # target (~1e42-1e47, #1206 §D).
        log_l5100 = (
            jnp.asarray(agn_log_lbol)
            + _LOG10_LSUN_ERG
            - jnp.log10(jnp.maximum(l_bol_unit, representable_floor(1e-300)))
        )
    else:
        # ``agn_log_lbol`` here may be the runner's SAFE REFERENCE value
        # rather than the true one (component.py's float32 shape-hint
        # scheme, #1206): it hands every block ``agn_log_lbol_shape`` (the
        # true value) alongside the reference ``agn_log_lbol``, then
        # rescales the WHOLE block output by
        # ``10**(agn_log_lbol_shape - agn_log_lbol)`` afterward. An
        # explicit ``agn_grahsp_log_l5100`` is decoupled from
        # ``agn_log_lbol`` entirely, so without this it would not be
        # covered by that rescale and would overflow float32 on its own
        # (measured: L_lambda(5100A) ~ 1e39-1e42 at typical priors, past
        # the 3.4e38 ceiling). Pre-shifting by the SAME offset here means
        # the caller's rescale restores the true l5100 exactly, reusing
        # the existing mechanism rather than adding a second one.
        agn_log_lbol_shape = _params.get("agn_log_lbol_shape", agn_log_lbol)
        log_l5100 = jnp.asarray(agn_grahsp_log_l5100) - (
            jnp.asarray(agn_log_lbol_shape) - jnp.asarray(agn_log_lbol)
        )
    return log_l5100


# ──────────────────────────────────────────────────────────────────────
# GRAHSP disc block: smooth bending power-law BBB (Ryde 1999)
# ──────────────────────────────────────────────────────────────────────


@register_agn_block(
    "disc",
    "grahsp_sbpl",
    citation="Buchner et al. 2024, arXiv:2405.19297",
    status="production",
    short_doc="GRAHSP smooth bending power-law BBB continuum",
)
def grahsp_sbpl_disc_block(
    wavelength: Array,
    agn_log_lbol: float,
    *,
    agn_grahsp_log_l5100: float | None = None,
    agn_grahsp_uvslope: float = DEFAULT_AGN_GRAHSP_UVSLOPE,
    agn_grahsp_plslope: float = DEFAULT_AGN_GRAHSP_PLSLOPE,
    agn_grahsp_plbendloc_nm: float = DEFAULT_AGN_GRAHSP_PLBENDLOC_NM,
    agn_grahsp_plbendwidth: float = DEFAULT_AGN_GRAHSP_PLBENDWIDTH,
    agn_grahsp_cutoff_nm: float = DEFAULT_AGN_GRAHSP_CUTOFF_NM,
    **_params,
) -> Array:
    r"""GRAHSP smooth bending power-law BBB as a disc-stage block.

    If ``agn_grahsp_log_l5100`` is unset (``None``), normalize so the integral above
    upstream's 91.1753 nm cut (``BBB_BOL_CUT_NM``) matches ``10**agn_log_lbol * L_sun``; the
    sub-cut share lies outside that bolometric. Otherwise use the explicit ``λL_λ(5100Å)``
    value. In a composable recipe the runner passes the explicit value, unless one is given,
    set from the disc and the selected GRAHSP lines together (``grahsp_recipe_log_l5100``).

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength [Å].
    agn_log_lbol : float
        :math:`\log_{10}(L_{\rm bol}/L_\odot)`.
    agn_grahsp_log_l5100 : float, optional
        ``log10(lambda*L_lambda(5100A) / (erg/s))``. **Breaking, no alias
        (#1206 §D)**: replaces the linear ``agn_grahsp_l5100``
        (``LogUniform(1e42, 1e47)``), whose bare value is ``inf`` in float32
        before any physics runs. ``None`` triggers automatic normalization
        from ``agn_log_lbol``.
    agn_grahsp_uvslope, agn_grahsp_plslope, agn_grahsp_plbendloc_nm, \
agn_grahsp_plbendwidth, agn_grahsp_cutoff_nm
        SBPL shape parameters; see :func:`sbpl_bbb`.

    Returns
    -------
    L_lambda : ndarray, shape (n_wave,)
        Disc :math:`L_\lambda` [erg/s/Å].
    """
    wave_aa = jnp.asarray(wavelength)
    wave_nm = wave_aa * 0.1

    unit_fn = sbpl_unit_fn(
        uvslope=agn_grahsp_uvslope,
        plslope=agn_grahsp_plslope,
        plbendloc_nm=agn_grahsp_plbendloc_nm,
        plbendwidth=agn_grahsp_plbendwidth,
        cutoff_nm=agn_grahsp_cutoff_nm,
    )

    L_lambda_unit_nm = unit_fn(wave_nm)
    # Normalization integral on the component's own grid (the analytic BBB has no nodes).
    log_l5100 = _disc_log_l5100(
        unit_fn,
        (),
        agn_log_lbol=agn_log_lbol,
        agn_grahsp_log_l5100=agn_grahsp_log_l5100,
        **_params,
    )

    # ``l5100`` itself (~1e42-1e47 erg/s) is past float32's 3.4e38 ceiling as a
    # bare value; apply_log10_scale folds it into the O(1) shape array
    # instead of forming ``L_lambda_unit_nm * l5100`` directly (#1206 §D).
    L_lambda_nm = apply_log10_scale(L_lambda_unit_nm, log_l5100)
    # nm grid output -> Å grid: L_lambda[erg/s/Å] = L_lambda[erg/s/nm] / 10.
    return L_lambda_nm * 0.1


@register_agn_block(
    "disc",
    "grahsp_netzer",
    citation="Netzer & Trakhtenbrot 2014, MNRAS 438, 672; Buchner et al. 2024, arXiv:2405.19297",
    status="production",
    short_doc="GRAHSP Netzer & Trakhtenbrot 2014 disc templates",
    template_loader=load_grahsp_templates,
)
def grahsp_netzer_disc_block(
    wavelength: Array,
    agn_log_lbol: float,
    *,
    agn_grahsp_log_l5100: float | None = None,
    agn_grahsp_netzer_log_mbh: float = DEFAULT_AGN_GRAHSP_NETZER_LOG_MBH,
    agn_grahsp_netzer_spin: float = DEFAULT_AGN_GRAHSP_NETZER_SPIN,
    agn_grahsp_netzer_log_mdot: float = DEFAULT_AGN_GRAHSP_NETZER_LOG_MDOT,
    templates=None,
    **_params,
) -> Array:
    r"""GRAHSP Netzer & Trakhtenbrot 2014 disc templates as a disc-stage block.

    Interpolates between 16 pre-computed disc spectra on a grid defined by:
    - Black hole mass M: (6, 7, 8, 9) [dex(M_sun)]
    - Spin a: (0.0, 0.998) [dimensionless]
    - Eddington ratio Mdot: (0.03, 0.3) [erg/s units]

    Interpolation is multilinear between the nearest grid nodes. At each of the
    16 nodes, the output equals the component API's ``netzer_disc`` spectrum;
    between nodes, the output is differentiable and fittable. The disc
    satisfies :math:`\lambda L_\lambda(5100\,\mathrm{\AA}) = \mathrm{l5100}`,
    the convention of every other GRAHSP block (upstream GRAHSP's Netzer disc
    is 510 times brighter than its stated L5100; this block does not
    reproduce that).

    If ``agn_grahsp_log_l5100`` is unset (``None``), normalize so the integral above
    upstream's 91.1753 nm cut (``BBB_BOL_CUT_NM``) matches ``10**agn_log_lbol * L_sun``; the
    sub-cut share lies outside that bolometric. Otherwise use the explicit ``λL_λ(5100Å)``
    value (a composable recipe passes it, see the ``grahsp_sbpl`` block).

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength [Å].
    agn_log_lbol : float
        :math:`\log_{10}(L_{\rm bol}/L_\odot)`.
    agn_grahsp_log_l5100 : float, optional
        ``log10(lambda*L_lambda(5100A) / (erg/s))``. ``None`` triggers automatic
        normalization from ``agn_log_lbol``.
    agn_grahsp_netzer_log_mbh : float
        log10(M_BH / M_sun). Priors: Uniform(6.0, 9.0); default 8.0.
    agn_grahsp_netzer_spin : float
        Black hole spin parameter a. Priors: Uniform(0.0, 0.998); default 0.0.
    agn_grahsp_netzer_log_mdot : float
        log10(Eddington ratio). Priors: Uniform(log10(0.03), log10(0.3));
        default log10(0.3) = -0.5228787452803376.
    templates : GRAHSPTemplates, optional
        Pre-loaded template bundle threaded in via the runner's
        ``template_state``. When ``None`` (default), the block falls back to
        the lru_cache-backed :func:`load_grahsp_templates` for backwards
        compatibility: keeps the block usable as a standalone callable.

    Returns
    -------
    L_lambda : ndarray, shape (n_wave,)
        Disc :math:`L_\lambda` [erg/s/Å].
    """
    wave_aa = jnp.asarray(wavelength)
    wave_nm = wave_aa * 0.1

    if templates is None:
        templates = load_grahsp_templates()
    if templates.disc_wave_nm is None:
        raise ValueError(
            "GRAHSP template bundle lacks disc_wave_nm; regenerate with tools/build_grahsp_hdf5.py"
        )

    unit_fn = netzer_unit_fn(
        templates,
        log_mbh=agn_grahsp_netzer_log_mbh,
        spin=agn_grahsp_netzer_spin,
        log_mdot=agn_grahsp_netzer_log_mdot,
    )

    spec_unit_nm = unit_fn(wave_nm)
    # Normalization integral on the disc's own template nodes (never the caller's grid).
    log_l5100 = _disc_log_l5100(
        unit_fn,
        (templates.disc_wave_nm,),
        agn_log_lbol=agn_log_lbol,
        agn_grahsp_log_l5100=agn_grahsp_log_l5100,
        **_params,
    )

    # Scale by the computed l5100.
    L_lambda_nm = apply_log10_scale(spec_unit_nm, log_l5100)
    # nm grid output -> Å grid: L_lambda[erg/s/Å] = L_lambda[erg/s/nm] / 10.
    return L_lambda_nm * 0.1


# ──────────────────────────────────────────────────────────────────────
# GRAHSP NLR block: Netzer 1990 narrow Gaussians
# ──────────────────────────────────────────────────────────────────────


@register_agn_block(
    "nlr",
    "grahsp",
    citation="Buchner et al. 2024, arXiv:2405.19297",
    status="production",
    short_doc="GRAHSP Netzer 1990 narrow-line Gaussians",
)
def grahsp_nlr_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_grahsp_a_lines: float = DEFAULT_AGN_GRAHSP_A_LINES,
    agn_grahsp_linewidth_kms: float = DEFAULT_AGN_GRAHSP_LINEWIDTH_KMS,
    agn_type: int = 1,
    templates=None,
    **_params,
) -> Array:
    r"""GRAHSP narrow emission-line Gaussians as an nlr-stage block.

    Uses the disc's :math:`\lambda L_\lambda(5100\,\mathrm{\AA})` as the
    line-luminosity normalization reference (matching upstream §2.1.2).
    Returns the narrow-line component on the isotropic channel.

    Convention note (intentional block-specific deviation from ADR-0018 §3):
    ADR-0018 §3 states the *generic* NLR contract as isotropic normalization to
    the bolometric ``agn_log_lbol`` (followed by the ``analytic`` and
    ``synthesizer`` NLR blocks). This GRAHSP block instead normalizes to
    ``l5100_disc`` **by design**, to reproduce GRAHSP verbatim: upstream
    ``activatelines.py`` sets ``l_agn = agn.lum5100A / 510`` and
    ``l_broadlines = 0.02 * l_agn * Alines`` (narrow lines ``0.002 * l_agn``).
    Changing it to isotropic ``L_bol`` would break GRAHSP parity; NLR
    normalization is legitimately per-block (see the composable-AGN physics
    audit and ADR-0018 §3 clarification).

    Parameters
    ----------
    templates : GRAHSPTemplates, optional
        Pre-loaded template bundle threaded in via the runner's
        ``template_state``. When ``None`` (default), the block falls back to
        the lru_cache-backed :func:`load_grahsp_templates` for backwards
        compatibility: keeps the block usable as a standalone callable.
    """
    wave_aa = jnp.asarray(wavelength)
    wave_nm = wave_aa * 0.1
    if templates is None:
        templates = load_grahsp_templates()
    _, narrow = gaussian_lines(
        wave_nm=wave_nm,
        line_wave_nm=templates.line_wave_nm,
        line_broad=templates.line_broad,
        line_narrow_sy2=templates.line_narrow_sy2,
        line_narrow_liner=templates.line_narrow_liner,
        l5100=l5100_disc,
        a_lines=agn_grahsp_a_lines,
        linewidth_kms=agn_grahsp_linewidth_kms,
        agn_type=agn_type,
    )
    narrow_L_lambda = narrow * 0.1  # nm -> Å
    return jnp.zeros_like(narrow_L_lambda), narrow_L_lambda


# ──────────────────────────────────────────────────────────────────────
# GRAHSP BLR block: Netzer 1990 broad Gaussians
# ──────────────────────────────────────────────────────────────────────


@register_agn_block(
    "blr",
    "grahsp",
    citation="Buchner et al. 2024, arXiv:2405.19297",
    status="production",
    short_doc="GRAHSP Netzer 1990 broad-line Gaussians",
)
def grahsp_blr_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_grahsp_a_lines: float = DEFAULT_AGN_GRAHSP_A_LINES,
    agn_grahsp_linewidth_kms: float = DEFAULT_AGN_GRAHSP_LINEWIDTH_KMS,
    agn_grahsp_a_bc: float = DEFAULT_AGN_GRAHSP_A_BC,
    agn_type: int = 1,
    templates=None,
    **_params,
) -> Array:
    r"""GRAHSP broad emission-line Gaussians as a blr-stage block.

    Uses the disc's :math:`\lambda L_\lambda(5100\,\mathrm{\AA})` as the
    line-luminosity normalization reference (matching upstream §2.1.2).
    Returns the broad-line component as a bare maskable array.

    Parameters
    ----------
    agn_grahsp_a_bc : float
        Balmer continuum strength (dimensionless). Added to the broad-line
        spectrum when ``agn_type == 1`` (type-1 AGN). Set to 0.0 (default)
        for type-2 AGN (edge-on systems with obscured BLR).
    templates : GRAHSPTemplates, optional
        Pre-loaded template bundle threaded in via the runner's
        ``template_state``. When ``None`` (default), the block falls back to
        the lru_cache-backed :func:`load_grahsp_templates` for backwards
        compatibility: keeps the block usable as a standalone callable.
    """
    wave_aa = jnp.asarray(wavelength)
    wave_nm = wave_aa * 0.1
    if templates is None:
        templates = load_grahsp_templates()
    broad, _ = gaussian_lines(
        wave_nm=wave_nm,
        line_wave_nm=templates.line_wave_nm,
        line_broad=templates.line_broad,
        line_narrow_sy2=templates.line_narrow_sy2,
        line_narrow_liner=templates.line_narrow_liner,
        l5100=l5100_disc,
        a_lines=agn_grahsp_a_lines,
        linewidth_kms=agn_grahsp_linewidth_kms,
        agn_type=agn_type,
    )
    bc = (
        balmer_continuum(
            wave_nm=wave_nm,
            l5100=l5100_disc,
            a_bc=agn_grahsp_a_bc,
            linewidth_kms=agn_grahsp_linewidth_kms,
        )
        if agn_type == 1
        else jnp.zeros_like(wave_nm)
    )
    return (broad + bc) * 0.1  # nm -> Å


# ──────────────────────────────────────────────────────────────────────
# GRAHSP FeII block: Bruhweiler+Verner 2008 forest
# ──────────────────────────────────────────────────────────────────────


@register_agn_block(
    "feii",
    "grahsp",
    citation="Buchner et al. 2024, arXiv:2405.19297",
    status="production",
    short_doc="GRAHSP Bruhweiler & Verner 2008 FeII forest",
)
def grahsp_feii_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_grahsp_a_lines: float = DEFAULT_AGN_GRAHSP_A_LINES,
    agn_grahsp_a_feii: float = DEFAULT_AGN_GRAHSP_A_FEII,
    agn_type: int = 1,
    templates=None,
    **_params,
) -> Array:
    r"""GRAHSP Bruhweiler+Verner 2008 FeII forest as a feii-stage block.

    Parameters
    ----------
    agn_type : int
        ``1`` (broad-line AGN) emits the forest; ``2`` / ``3`` return zeros,
        as for the broad lines (FeII is broad-line-region emission).
    templates : GRAHSPTemplates, optional
        Same template-hoist contract as :func:`grahsp_blr_block`.
    """
    wave_aa = jnp.asarray(wavelength)
    wave_nm = wave_aa * 0.1
    if templates is None:
        templates = load_grahsp_templates()
    feii = feii_forest(
        wave_nm=wave_nm,
        template_wave_nm=templates.feii_wave_nm,
        template_lumin=templates.feii_lumin,
        l5100=l5100_disc,
        a_lines=agn_grahsp_a_lines,
        a_feii=agn_grahsp_a_feii,
        agn_type=agn_type,
    )
    return feii * 0.1


@register_agn_block(
    "feii",
    "grahsp_veroncetty",
    citation="Veron-Cetty, Joly & Veron 2004, A&A 417, 515; Buchner et al. 2024, arXiv:2405.19297",
    status="production",
    short_doc="GRAHSP Veron-Cetty & Joly 2004 FeII template",
)
def grahsp_veroncetty_feii_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_grahsp_a_lines: float = DEFAULT_AGN_GRAHSP_A_LINES,
    agn_grahsp_a_feii: float = DEFAULT_AGN_GRAHSP_A_FEII,
    agn_type: int = 1,
    templates=None,
    **_params,
) -> Array:
    r"""GRAHSP Veron-Cetty 2004 FeII template as a feii-stage block.

    Parameters
    ----------
    agn_type : int
        ``1`` (broad-line AGN) emits the forest; ``2`` / ``3`` return zeros,
        as for the broad lines (FeII is broad-line-region emission).
    templates : GRAHSPTemplates, optional
        Same template-hoist contract as :func:`grahsp_blr_block`.
    """
    wave_aa = jnp.asarray(wavelength)
    wave_nm = wave_aa * 0.1
    if templates is None:
        templates = load_grahsp_templates()
    if templates.feii_vc04_wave_nm is None:
        raise ValueError(
            "GRAHSP template bundle lacks feii_vc04; regenerate with tools/build_grahsp_hdf5.py"
        )
    feii = feii_forest(
        wave_nm=wave_nm,
        template_wave_nm=templates.feii_vc04_wave_nm,
        template_lumin=templates.feii_vc04_lumin,
        l5100=l5100_disc,
        a_lines=agn_grahsp_a_lines,
        a_feii=agn_grahsp_a_feii,
        agn_type=agn_type,
    )
    return feii * 0.1


# ──────────────────────────────────────────────────────────────────────
# GRAHSP torus block: cool + hot log-Gaussian + Si feature
# ──────────────────────────────────────────────────────────────────────


@register_agn_block(
    "torus",
    "grahsp",
    citation="Buchner et al. 2024, arXiv:2405.19297",
    status="production",
    short_doc="GRAHSP infrared torus with Si feature",
)
def grahsp_torus_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_grahsp_fcov: float = DEFAULT_AGN_GRAHSP_FCOV,
    agn_grahsp_si: float = DEFAULT_AGN_GRAHSP_SI,
    agn_grahsp_cool_lam_um: float = DEFAULT_AGN_GRAHSP_COOL_LAM_UM,
    agn_grahsp_cool_width: float = DEFAULT_AGN_GRAHSP_COOL_WIDTH,
    agn_grahsp_hot_lam_um: float = DEFAULT_AGN_GRAHSP_HOT_LAM_UM,
    agn_grahsp_hot_width: float = DEFAULT_AGN_GRAHSP_HOT_WIDTH,
    agn_grahsp_hot_fcov: float = DEFAULT_AGN_GRAHSP_HOT_FCOV,
    **_params,
) -> Array:
    r"""GRAHSP infrared torus as a torus-stage block.

    Combines :func:`torus_dust_continuum` with :func:`si_feature`; the Si
    contribution is clipped so the total dust :math:`L_\lambda` stays
    non-negative (mirroring upstream ``activategtorus.mask_negative``).
    """
    wave_aa = jnp.asarray(wavelength)
    wave_nm = wave_aa * 0.1
    cont = torus_dust_continuum(
        wave_nm=wave_nm,
        l5100=l5100_disc,
        fcov=agn_grahsp_fcov,
        cool_lam_um=agn_grahsp_cool_lam_um,
        cool_width=agn_grahsp_cool_width,
        hot_lam_um=agn_grahsp_hot_lam_um,
        hot_width=agn_grahsp_hot_width,
        hot_fcov=agn_grahsp_hot_fcov,
    )
    si = si_feature(
        wave_nm=wave_nm,
        l5100=l5100_disc,
        fcov=agn_grahsp_fcov,
        si=agn_grahsp_si,
    )
    si = floor_si_feature(si, cont)
    return (cont + si) * 0.1


@register_agn_block(
    "torus",
    "grahsp_mn12",
    citation="Mor & Netzer 2012, MNRAS 420, 526; Buchner et al. 2024, arXiv:2405.19297",
    status="production",
    short_doc="GRAHSP Mor & Netzer 2012 torus templates",
)
def grahsp_mn12_torus_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_grahsp_fcov: float = DEFAULT_AGN_GRAHSP_FCOV,
    agn_grahsp_si: float = DEFAULT_AGN_GRAHSP_SI,
    agn_grahsp_tor_temp: float = DEFAULT_AGN_GRAHSP_TOR_TEMP,
    agn_grahsp_tor_cutoff_um: float = DEFAULT_AGN_GRAHSP_TOR_CUTOFF_UM,
    templates=None,
    **_params,
) -> Array:
    r"""GRAHSP Mor & Netzer 2012 torus templates as a torus-stage block.

    Combines :func:`torus_mn12_continuum` with :func:`torus_mn12_si`; the Si
    contribution is clipped so the total dust :math:`L_\lambda` stays
    non-negative (mirroring upstream behavior).

    Normalization: :math:`\lambda L_\lambda(12\,\mu m) = 2.5\, f_{\rm cov}\, l5100`,
    the same as the Gaussian torus. Upstream GRAHSP's MN12 torus is 510 times
    brighter than that relation; tengri deliberately does not reproduce this
    (see :func:`torus_mn12_continuum`).

    Parameters
    ----------
    templates : GRAHSPTemplates, optional
        Pre-loaded template bundle threaded in via the runner's
        ``template_state``. When ``None`` (default), the block falls back to
        the lru_cache-backed :func:`load_grahsp_templates` for backwards
        compatibility: keeps the block usable as a standalone callable.
    """
    wave_aa = jnp.asarray(wavelength)
    wave_nm = wave_aa * 0.1
    if templates is None:
        templates = load_grahsp_templates()
    if templates.torus_mn12_wave_nm is None:
        raise ValueError(
            "GRAHSP template bundle lacks torus_mn12; regenerate with tools/build_grahsp_hdf5.py"
        )
    cont = torus_mn12_continuum(
        wave_nm=wave_nm,
        l5100=l5100_disc,
        fcov=agn_grahsp_fcov,
        tor_temp=agn_grahsp_tor_temp,
        tor_cutoff_um=agn_grahsp_tor_cutoff_um,
        mn12_wave_nm=templates.torus_mn12_wave_nm,
        mn12_avg=templates.torus_mn12_avg,
        mn12_lo=templates.torus_mn12_lo,
        mn12_hi=templates.torus_mn12_hi,
    )
    si = torus_mn12_si(
        wave_nm=wave_nm,
        l5100=l5100_disc,
        fcov=agn_grahsp_fcov,
        si=agn_grahsp_si,
        si_wave_nm=templates.torus_mn12_si_wave_nm,
        si_lumin=templates.torus_mn12_si_lumin,
    )
    si = floor_si_feature(si, cont)
    return (cont + si) * 0.1


# ──────────────────────────────────────────────────────────────────────
# GRAHSP attenuation block; SMC-like broken PL bi-attenuation
# ──────────────────────────────────────────────────────────────────────


@register_agn_block(
    "attenuation",
    "grahsp_biatten",
    citation="Buchner et al. 2024, arXiv:2405.19297",
    status="production",
    short_doc="GRAHSP SMC-like broken power-law bi-attenuation",
)
def grahsp_biatten_block(
    wavelength: Array,
    *,
    agn_grahsp_ebv: float = DEFAULT_AGN_GRAHSP_EBV,
    agn_grahsp_ebv_agn: float = DEFAULT_AGN_GRAHSP_EBV_AGN,
    **_params,
) -> Array:
    r"""GRAHSP SMC-like bi-attenuation as an attenuation-stage block.

    Returns the AGN-side multiplicative factor only (galaxy-side
    attenuation is the standard ``dust_*`` component's job: see the
    energy-balance discussion in :mod:`tengri.components.agn.grahsp.component`).
    """
    wave_aa = jnp.asarray(wavelength)
    wave_nm = wave_aa * 0.1
    _, factor_agn = attenuation_factors(
        wave_nm=wave_nm,
        ebv=agn_grahsp_ebv,
        ebv_agn=agn_grahsp_ebv_agn,
    )
    return factor_agn
