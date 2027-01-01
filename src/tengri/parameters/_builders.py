# SPDX-License-Identifier: BSD-3-Clause
"""Parameter registry builder and lazy bucket resolution.

This module contains the aggregator logic that converts component-owned
:class:`ParamDeclaration` tuples into the legacy 4-tuple bucket-dict format
consumed by :class:`~tengri.parameters.parameters.Parameters` and related code.

Prior to ADR-0005 migration completion, these functions remain the API bridge
between the canonical component parameter definitions and the remaining legacy
code paths.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable

from tengri.protocols.component import ParamDeclaration


def _bound_check_or_true(decl: ParamDeclaration):
    """Return the declaration's bound check, or an always-true check when it has none."""
    return decl.bound_check if decl.bound_check is not None else (lambda lo, hi: True)


def _bucket_from_declarations(
    decls: Iterable[ParamDeclaration],
) -> dict[str, tuple[str, object, str, object]]:
    """Adapter: component-owned :class:`ParamDeclaration` tuple → legacy
    4-tuple bucket dict consumed by :func:`_build_param_registry` and by
    :mod:`tengri.parameters.translate`.

    A ``bound_check`` of ``None`` is normalized to ``lambda lo, hi: True``
    so the downstream code that always calls the check stays branch-free.
    """
    return {
        d.name: (d.description, _bound_check_or_true(d), d.bound_error, d.prior) for d in decls
    }


# ── Lazy bucket resolution ──────────────────────────────────────────────────
#
# Component-owned ``PARAMS`` and sub-tuple declarations are imported lazily
# here to avoid circular imports: ``tengri.components/__init__.py`` eagerly
# loads every component subpackage, and some transitively re-enter
# :mod:`tengri.parameters`. Resolving on first access defers the import until
# this module has finished initializing.
#
# Maps legacy bucket name → (component module path, attribute name on that module).

_LAZY_DECL_SOURCES: dict[str, tuple[str, str]] = {
    "_RADIO_PARAMS": ("tengri.components.radio._params", "PARAMS"),
    "_XRAY_PARAMS": ("tengri.components.xray._params", "PARAMS"),
    "_AGN_PARAMS": ("tengri.components.agn._params", "PARAMS"),
    "_NEBULAR_PARAMS": ("tengri.components.nebular._params", "PARAMS"),
    "_DUST_EMISSION_PARAMS": ("tengri.components.dust._params", "PARAMS"),
    "_MOLECULAR_PARAMS": ("tengri.components.molecular._params", "PARAMS"),
    # PR4: dust attenuation + single-component dust + IGM patchy + DLA
    "_DUST_EXTRA_PARAMS": ("tengri.components.dust._params", "ATTENUATION_PARAMS"),
    "_SINGLE_COMPONENT_DUST_PARAMS": (
        "tengri.components.dust._params",
        "SINGLE_COMPONENT_PARAMS",
    ),
    "_IGM_CGM_PARAMS": ("tengri.components.igm._params", "PARAMS"),
    "_IGM_PATCHY_PARAMS": ("tengri.components.igm._params", "PATCHY_PARAMS"),
    "_IGM_MEAN_PARAMS": ("tengri.components.igm._params", "MEAN_PARAMS"),
    "_DLA_PARAMS": ("tengri.components.igm._params", "DLA_PARAMS"),
    # PR5: nebular sub-buckets + shock + stellar α/Fe
    "_CB19_PARAMS": ("tengri.components.nebular._params", "CB19_PARAMS"),
    "_GUTKIN16_PARAMS": ("tengri.components.nebular._params", "GUTKIN16_PARAMS"),
    "_ELINE_PARAMS": ("tengri.components.nebular._params", "ELINE_PARAMS"),
    "_CUE_IONSPEC_PARAMS": (
        "tengri.components.nebular._params",
        "CUE_IONSPEC_PARAMS",
    ),
    "_CUE_GAS_EXTRA_PARAMS": (
        "tengri.components.nebular._params",
        "CUE_GAS_EXTRA_PARAMS",
    ),
    "_SHOCK_PARAMS": ("tengri.components.nebular._params", "SHOCK_PARAMS"),
    "_ALPHA_FE_PARAMS": ("tengri.components.stellar._params", "ALPHA_FE_PARAMS"),
    "_EVOLVING_ALPHA_PARAMS": (
        "tengri.components.stellar._params",
        "EVOLVING_ALPHA_PARAMS",
    ),
    "_AGB_DUST_PARAMS": (
        "tengri.components.stellar.agb_dust_shell",
        "PARAMS",
    ),
}


def _resolve_lazy_bucket(name: str) -> dict:
    """Resolve a lazily-imported parameter bucket.

    Loads the component module and converts its declarations to the legacy
    4-tuple format.

    Until R41 (#2214) this also merged a per-bucket ``_LAZY_DECL_EXTRAS``
    table, which existed for exactly one entry: the ``neb_xid`` orphan, a
    second name for the Feltre NLR dust-to-metal grid axis the AGN block
    reads as ``agn_nlr_xi_d``. With one name for the axis there are no
    extras, and every bucket is now its component's own declarations.
    """
    src = _LAZY_DECL_SOURCES.get(name)
    if src is None:
        raise AttributeError(f"No lazy source for bucket {name!r}")
    module_path, attr = src
    mod = importlib.import_module(module_path)
    return _bucket_from_declarations(getattr(mod, attr))


# ── Non-SFH global declarations (canonical, component-owned) ───────────────
#
# Globals with no single component home: ``tengri.parameters._shared.PARAMS``
# (redshift, met_logzsol, sigma_v_kms, lsf_scale, line_flux_scaling) and the
# observation-layer noise declarations in ``observation/_params.py``
# (noise_frac_cal, noise_dof). Read directly by ``_build_param_registry``;
# the introspection registry walks the same tuples, so there is one source.

from tengri.observation import _params as _obs_params_module
from tengri.parameters import _shared as _shared_module

_NON_SFH_DECLARATIONS: tuple[ParamDeclaration, ...] = (
    *_shared_module.PARAMS,
    *_obs_params_module.PARAMS,
)


# ── Two-component dust parameters ───────────────────────────────────────────

from tengri.components.dust._params import ATTENUATION_TWO_COMPONENT_ONLY

# ── Settings keys (non-parameters) ─────────────────────────────────────────

# Settings keys that are not model parameters
SETTINGS_KEYS = frozenset(
    {
        "stochastic",
        "n_grid",
        "mean_sfh_type",
        # Nebular emission
        "nebular",
        "nebular_ssp",
        "nebular_cue",
        "neb_ionization",
        "cloudy_grid_path",
        "cue_weights_path",
        # Dust model & law
        "dust_model",
        "dust_approx",
        "dust_law",
        "dust_law_bc",
        "dust_law_diff",
        # Dust emission
        "dust_emission",
        "dl07_grid_path",
        # AGN
        "agn_model",
        # AGN block-recipe selectors (consumed by agn_model="composable")
        "agn_disc_block",
        "agn_nlr_block",
        "agn_blr_block",
        "agn_feii_block",
        "agn_torus_block",
        "agn_attenuation_block",
        # AGN composable-precompute axes: dict[param_name → np.ndarray grid].
        # When set with agn_model="composable", SEDModel builds the
        # composable_precompute lookup at construction time and threads
        # it through the hybrid kernel via PrecomputedData.
        "agn_axis_grids",
        # Radio & X-ray
        "radio",
        "xray",
        # Shock emission
        "shock",
        # H2 component settings
        "molecular_h2",
        "h2_t_low",
        "h2_t_eq",
        "h2_t_high",
        "h2_geometry",
        "h2_rates",
        # Metallicity mode (registry-based, replaces evolving_metallicity/chem_evol)
        "met_mode",
        # Older boolean flags (resolved to met_mode internally)
        "evolving_metallicity",
        "alpha_fe_evolving",
        "chem_evol",
        # Metallicity interpolation
        "met_interp",
        "lgmet_scatter",
        # Emission line fitting mode
        "eline_mode",  # "off", "marginalized", "fitted" (ELINE_MODES)
        "eline_groups",  # tuple of named kinematic groups (width + offset each)
    }
)


# ── Parameter registry builder ──────────────────────────────────────────────


def _build_param_registry(
    mean_sfh_type,
    nebular=False,
    dust_model="two_component",
    dust_screens=(),
    dust_nebular_screen="birth_cloud",
    dust_law_neb=None,
    dust_parameterization="tau_bc_diff",
    dust_emission=None,
    molecular_h2=False,
    agn_model=None,
    radio=False,
    xray=False,
    shock=False,
    agb_dust=False,
    igm_patchy=False,
    igm_mean=False,
    igm_cgm_logistic=False,
    dla=False,
    evolving_metallicity=False,
    alpha_fe_evolving=False,
    chem_evol=False,
    met_mode="delta",
    eline_mode="off",
    eline_groups=(),
):
    """Build the parameter registry for a given model configuration.

    Parameters
    ----------
    mean_sfh_type : list[str]
        SFH model components.
    nebular : bool or str
        Enable nebular parameters. True or "cloudy" adds neb_logU, neb_logZ_gas, neb_fesc.
    dust_model : str
        Dust geometry model: ``"two_component"`` (Charlot & Fall) or
        ``"single_component"`` (uniform screen).
    dust_nebular_screen : str
        The nebular screen choice; ``"own"`` registers ``dust_tau_neb`` (and
        age_binned's own-law shape parameters).
    dust_law_neb : str or None
        age_binned's own-screen law; ``None`` reads the youngest screen's law.
    dust_parameterization : str
        ``"tau_bc_diff"`` (default) registers the native pair; ``"tauv_mu"``
        registers ``dust_tau_v`` and ``dust_mu`` in its place (#3176).
    evolving_metallicity : bool
        If True, replace met_logzsol with met_logzsol_0 and met_logzsol_final.
    chem_evol : bool
        If True, derive Z(t) from SFH via gas-regulator model. Replaces
        met_logzsol with chem_yield, chem_eta_outflow, etc.

    Returns
    -------
    registry : dict
        param_name -> (description, bound_check, bound_error)
    defaults : dict
        param_name -> default Distribution
    """
    from tengri.components.stellar.sfh.met_registry import resolve_met
    from tengri.components.stellar.sfh.registry import resolve_sfh

    _, sfh_params, _, _ = resolve_sfh(mean_sfh_type)

    registry = {}
    defaults = {}

    # SFH params from registry
    for pname, pdef in sfh_params.items():
        registry[pname] = (pdef.description, pdef.bound_check, pdef.bound_error)
        defaults[pname] = pdef.default

    # Non-SFH global params (redshift, noise, sigma_v_kms; met_logzsol
    # is injected separately by the metallicity registry below).
    for decl in _NON_SFH_DECLARATIONS:
        if decl.name == "met_logzsol":
            continue
        registry[decl.name] = (decl.description, _bound_check_or_true(decl), decl.bound_error)
        defaults[decl.name] = decl.prior

    # Dust attenuation params (PR4: moved to components/dust/_params.py).
    # The two Charlot-Fall optical depths are skipped under the single-screen
    # models (``dust_model="single_component"`` and WG00 ``dust_model="wg00"``,
    # FSPS dust_type=3); ``dust_tau_v`` from ``_SINGLE_COMPONENT_DUST_PARAMS``
    # takes their place there.
    _is_single = dust_model in ("single_component", "wg00")
    _is_age_binned = dust_model == "age_binned"
    from tengri.components.dust._params import (
        ATTENUATION_NATIVE_TAU_ONLY,
        ATTENUATION_PARAMS,
        SINGLE_COMPONENT_PARAMS,
        TAUV_MU_PARAMS,
    )

    if _is_age_binned:
        # age_binned (#2528): N independent screens, one dust_tau_i / per-
        # screen law-param declaration each -- a per-build variable that the
        # static ATTENUATION_PARAMS table below cannot represent. Reuses
        # AgeBinnedDustComponent.declared_parameters() directly (the single
        # source of truth this grammar's _translate_age_binned also builds
        # on), rather than restating the indexed-declaration logic here.
        from tengri.components.dust.age_binned import (
            AgeBinnedDustComponent,
            AgeBinnedDustComponentConfig,
            age_binned_nebular_mode,
        )

        decls = AgeBinnedDustComponent(
            config=AgeBinnedDustComponentConfig(
                screens=tuple(dust_screens or ()),
                nebular_screen=age_binned_nebular_mode(dust_nebular_screen),
                law_neb=dust_law_neb,
            )
        ).declared_parameters()
        for decl in decls:
            check = decl.bound_check if decl.bound_check is not None else (lambda lo, hi: True)
            registry[decl.name] = (decl.description, check, decl.bound_error)
            defaults[decl.name] = decl.prior
    else:
        _tauv_mu = dust_parameterization == "tauv_mu" and not _is_single
        for decl in ATTENUATION_PARAMS:
            if _is_single and decl.name in ATTENUATION_TWO_COMPONENT_ONLY:
                continue
            if _tauv_mu and decl.name in ATTENUATION_NATIVE_TAU_ONLY:
                continue
            if decl.name == "dust_tau_neb" and dust_nebular_screen != "own":
                continue  # read only under nebular_screen='own' (#2625)
            check = decl.bound_check if decl.bound_check is not None else (lambda lo, hi: True)
            registry[decl.name] = (decl.description, check, decl.bound_error)
            defaults[decl.name] = decl.prior

        if _is_single:
            single_comp_bucket = _resolve_lazy_bucket("_SINGLE_COMPONENT_DUST_PARAMS")
            for pname, (desc, check, err, default) in single_comp_bucket.items():
                registry[pname] = (desc, check, err)
                defaults[pname] = default

        if _tauv_mu:
            # tau_v (the single-screen declaration, reused) and mu replace the pair.
            for decl in (*SINGLE_COMPONENT_PARAMS, *TAUV_MU_PARAMS):
                check = decl.bound_check if decl.bound_check is not None else (lambda lo, hi: True)
                registry[decl.name] = (decl.description, check, decl.bound_error)
                defaults[decl.name] = decl.prior

    # Metallicity params from registry (replaces ad-hoc evolving_metallicity/chem_evol)
    _, met_params, _, _ = resolve_met(met_mode)
    for pname, pdef in met_params.items():
        registry[pname] = (pdef.description, pdef.bound_check, pdef.bound_error)
        defaults[pname] = pdef.default

    # Nebular params (CLOUDY, Cue, or CB_19; not BakedIn/ssp/off).
    if nebular in ("cloudy", "cue", "cb19", "gutkin16"):
        nebular_bucket = _resolve_lazy_bucket("_NEBULAR_PARAMS")
        for pname, (desc, check, err, default) in nebular_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    # CB_19, alpha-Fe, shock, eline buckets are all resolved lazily.
    if nebular == "cb19":
        cb19_bucket = _resolve_lazy_bucket("_CB19_PARAMS")
        for pname, (desc, check, err, default) in cb19_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    if nebular == "gutkin16":
        gutkin16_bucket = _resolve_lazy_bucket("_GUTKIN16_PARAMS")
        for pname, (desc, check, err, default) in gutkin16_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    if alpha_fe_evolving:
        evolving_alpha_bucket = _resolve_lazy_bucket("_EVOLVING_ALPHA_PARAMS")
        for pname, (desc, check, err, default) in evolving_alpha_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default
    else:
        alpha_fe_bucket = _resolve_lazy_bucket("_ALPHA_FE_PARAMS")
        for pname, (desc, check, err, default) in alpha_fe_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    # (Dust attenuation extras now registered above with the rest of the
    # ATTENUATION_PARAMS tuple from components/dust/_params.py.)

    # Dust emission params (only when dust emission is enabled).
    if dust_emission:
        dust_emission_bucket = _resolve_lazy_bucket("_DUST_EMISSION_PARAMS")
        for pname, (desc, check, err, default) in dust_emission_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    # Molecular params (only when molecular H2 is enabled).
    if molecular_h2:
        molecular_bucket = _resolve_lazy_bucket("_MOLECULAR_PARAMS")
        for pname, (desc, check, err, default) in molecular_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    # AGN, radio, X-ray buckets are resolved lazily.
    if agn_model:
        agn_bucket = _resolve_lazy_bucket("_AGN_PARAMS")
        for pname, (desc, check, err, default) in agn_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    if radio:
        radio_bucket = _resolve_lazy_bucket("_RADIO_PARAMS")
        for pname, (desc, check, err, default) in radio_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    if xray:
        xray_bucket = _resolve_lazy_bucket("_XRAY_PARAMS")
        for pname, (desc, check, err, default) in xray_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    if shock:
        shock_bucket = _resolve_lazy_bucket("_SHOCK_PARAMS")
        for pname, (desc, check, err, default) in shock_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    if agb_dust:
        agb_dust_bucket = _resolve_lazy_bucket("_AGB_DUST_PARAMS")
        for pname, (desc, check, err, default) in agb_dust_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    # Patchy IGM + DLA buckets (PR4: now derived from components/igm).
    if igm_patchy:
        igm_patchy_bucket = _resolve_lazy_bucket("_IGM_PATCHY_PARAMS")
        for pname, (desc, check, err, default) in igm_patchy_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    # Mean-IGM opacity scale: declared exactly when the build evaluates a mean IGM
    # model (has_mean_igm), the condition under which _igm_kwargs reads it.
    if igm_mean:
        igm_mean_bucket = _resolve_lazy_bucket("_IGM_MEAN_PARAMS")
        for pname, (desc, check, err, default) in igm_mean_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    if igm_cgm_logistic:
        igm_cgm_bucket = _resolve_lazy_bucket("_IGM_CGM_PARAMS")
        for pname, (desc, check, err, default) in igm_cgm_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    if dla:
        dla_bucket = _resolve_lazy_bucket("_DLA_PARAMS")
        for pname, (desc, check, err, default) in dla_bucket.items():
            registry[pname] = (desc, check, err)
            defaults[pname] = default

    # A spectrum that fits lines reads every eline parameter. A model that only renders lines
    # (a line-rendering nebular backend, or the composable shock) declares just the default
    # kinematic pair (eline_sigma_kms, eline_delta_v_kms), which sets the width of its lines.
    from tengri.components.nebular._models import nebular_mode_renders_lines

    fits_lines = eline_mode in ("marginalized", "fitted")
    renders_lines = shock or (isinstance(nebular, str) and nebular_mode_renders_lines(nebular))
    if fits_lines or renders_lines:
        eline_bucket = _resolve_lazy_bucket("_ELINE_PARAMS")
        for pname, (desc, check, err, default) in eline_bucket.items():
            if fits_lines or pname in ("eline_sigma_kms", "eline_delta_v_kms"):
                registry[pname] = (desc, check, err)
                defaults[pname] = default

    if eline_mode in ("marginalized", "fitted"):
        from tengri.components.nebular._params import eline_group_params

        for group in eline_groups:
            group_bucket = _bucket_from_declarations(eline_group_params(group))
            for pname, (desc, check, err, default) in group_bucket.items():
                registry[pname] = (desc, check, err)
                defaults[pname] = default

    return registry, defaults
