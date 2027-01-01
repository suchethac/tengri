# SPDX-License-Identifier: BSD-3-Clause
"""Build orchestrator-compatible component chains from a single call.

Public-API helper that lets users assemble the ``run_components`` chain
from a flat set of keyword arguments without constructing each
:class:`SEDComponent` subclass by hand::

    from tengri.forward.component_factory import build_components
    from tengri.forward.orchestrator import run_components
    from tengri.protocols.component import ForwardState

    components = build_components(
        ssp_data=ssp,
        sfh_model="tsnorm",
        metallicity_model="ramp",
        dust_law_bc="calzetti",
        dust_emission_model="dale2014",
        agn_model="standard",
        use_radio=True,
        use_xray=True,
        use_igm=True,
    )
    state = run_components(components, ForwardState(wave=ssp.ssp_wave), params)

This is the **public-facing** orchestrator entry point for users who
want the raw component chain without a :class:`tengri.SEDModel`.
``SEDModel`` itself routes every prediction through the same
orchestrator internally; there is one forward path.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import jax.numpy as jnp

from tengri.components.agn.component import AGNSEDComponentConfig, _published_scalar

# Attenuator component CLASSES are resolved from _REGISTRY via the dispatch
# seam (single dispatch, #844), only their config dataclasses are imported here.
from tengri.components.dust.age_binned import (
    AgeBinnedDustComponentConfig,
    age_binned_nebular_mode,
)
from tengri.components.dust.component import (
    DustAttenuationSEDComponentConfig,
)
from tengri.components.dust.two_component import (
    DustSEDComponentConfig,
)
from tengri.components.dust.wg00_model import (
    WG00AttenuationSEDComponentConfig,
)

# Non-stellar component CLASSES (nebular/dust/radio/xray/igm/agn) are resolved
# from _REGISTRY via the dispatch seam (single dispatch, #844/#845), only their
# config dataclasses are imported. Stellar stays a direct import (the permanent
# exception: rich SFH+SSP orchestrator, never registry-dispatched).
from tengri.components.igm._models import DEFAULT_IGM_MODEL
from tengri.components.nebular._models import nebular_carries_freefree
from tengri.components.nebular.component import NebularSEDComponentConfig
from tengri.components.sed_model_component import _REGISTRY, SEDModelComponent
from tengri.components.stellar import StellarSEDComponent
from tengri.components.stellar.component import StellarSEDComponentConfig
from tengri.config.settings import CUE_FULL_CATALOG_DEFAULT
from tengri.protocols.component import SEDComponent

__all__ = [
    "IonizingQuantities",
    "RadioQuantities",
    "XRayQuantities",
    "build_components",
    "chain_summary",
    "state_to_emission_lines",
    "state_to_ionizing_quantities",
    "state_to_radio_quantities",
    "state_to_sed_components",
    "state_to_sed_quantities",
    "state_to_sfh_quantities",
    "state_to_xray_quantities",
]

# Tiny floor used as a zero-guard when computing ratios, sSFR, and
# weighted averages where the denominator can legitimately be exactly
# zero (no stellar mass, no AGN contribution, no UV luminosity, …).
# 1e-30 sits far below any physical magnitude in M⊙, erg/s, or
# photons/s encountered in SED fitting, well above the float64
# underflow boundary, and well below double-precision rounding noise.
_TINY = 1e-30


# Alias map: grammar types -> _REGISTRY keys
_EMISSION_TYPE_ALIASES = {
    "dl07": "draine_li2007",
    "dl07_tabulated": "draine_li2007",
    "dl14": "draine_li2014",
    "mbb": "modified_blackbody",
    "draine2021_pah": "draine2021_pah_ir",
}


# Domain → component-names mapping for error suggestion scoping.
#
# Derivation:
# - dust_emission: components with EmissionComponent base (auto-populated)
# - dust_attenuation: {single_component, two_component, wg00}
# - nebular: {nebular, shock}
# - agn: {agn, kd18_disc, powerlaw_disc, cat3d_wind, silva04, skirtor, skirtor_agnfitter}
# - radio: {radio, radio_dpl, radio_powerlaw}
# - xray: {xray, xray_aird, agn_xray_corona}
# - igm: {igm}
#
# Note: schreiber2016_ir does not route through _resolve_registry_component and
# is not included here. draine2021_pah_ir does: it is an EmissionComponent, so
# the auto-populated dust_emission set picks it up (and the
# ``draine2021_pah`` -> ``draine2021_pah_ir`` alias above resolves through it).
def _build_domain_membership_map() -> dict[str, set[str]]:
    """Build the domain → component-names map.

    Called once at module initialization to classify all registered
    components by their domain. dust_emission components are identified
    by their EmissionComponent base class; other domains are explicit.

    Notes
    -----
    EmissionComponent import is unconditional: both are in the same package
    (tengri.components) and a failure here is a real error, not a fallback case.
    """
    from tengri.components.dust.emission._component_base import EmissionComponent

    domain_membership: dict[str, set[str]] = {
        "dust_emission": set(),
        "dust_attenuation": {"single_component", "two_component", "wg00", "age_binned"},
        "molecular": {"molecular"},
        "nebular": {"nebular", "shock"},
        "agn": {
            "agn",
            "kd18_disc",
            "powerlaw_disc",
            "cat3d_wind",
            "silva04",
            "skirtor",
            "skirtor_agnfitter",
        },
        "radio": {"radio", "radio_dpl", "radio_powerlaw"},
        "xray": {"xray", "xray_aird", "agn_xray_corona"},
        "igm": {"igm"},
    }

    # Auto-populate dust_emission by base class
    for name, cls in _REGISTRY.items():
        try:
            if issubclass(cls, EmissionComponent):
                domain_membership["dust_emission"].add(name)
        except TypeError:
            # issubclass raises TypeError if cls is not a class
            pass

    return domain_membership


_DOMAIN_MEMBERSHIP = _build_domain_membership_map()


def _resolve_registry_component(
    domain: str,
    type_str: str,
    *,
    config: Any = None,
    **config_kwargs: Any,
) -> SEDModelComponent:
    """Resolve and construct a SEDModelComponent from the registry.

    Parameters
    ----------
    domain : str
        Component domain (e.g., "dust_emission"). Used for error messages.
    type_str : str
        Grammar type name, resolved via ``_EMISSION_TYPE_ALIASES`` to a
        registry key.
    config : SEDComponentConfig, optional
        Pre-constructed config object (not typically used for components).
    **config_kwargs
        Construction-time keyword arguments forwarded to the component's
        ``__init__``. For analytic/grid components, typically empty; some may
        accept data-path or backend overrides.

    Returns
    -------
    SEDModelComponent
        Instantiated component ready to thread into the orchestrator chain.

    Raises
    ------
    ValueError
        If ``type_str`` (after aliasing) is not found in ``_REGISTRY``. The
        error message lists only component names valid for ``domain`` (e.g.,
        a mistyped ``dust_emission`` component receives dust_emission
        suggestions, not igm/radio/xray). Close matches are suggested
        via :func:`difflib.get_close_matches` (cutoff=0.6).

    Notes
    -----
    This seam is construction-time only, never traced through JAX. Template
    HDF5 loading (for grid components) happens on first ``apply()`` invocation.

    **Contract marker**: #1521, domain-scoped error messages.
    """
    # Resolve grammar type → registry key via alias map
    registry_key = _EMISSION_TYPE_ALIASES.get(type_str, type_str)

    if registry_key not in _REGISTRY:
        # Collect available components **for this domain only**
        import difflib

        domain_names = sorted(_DOMAIN_MEMBERSHIP.get(domain, set()))

        # Try close matches first (typos, abbreviations)
        close_matches = difflib.get_close_matches(registry_key, domain_names, n=3, cutoff=0.6)

        # Build the error message
        if close_matches:
            suggestions = close_matches
        else:
            # No close matches; show the full domain list
            suggestions = domain_names

        # Special case: check if the name exists in DUST_EMISSION_MODELS
        # (template loader cache) but not in the registry. This means it's
        # available as a template loader but not as a forward component.
        extra_note = ""
        if domain == "dust_emission":
            from tengri.components.dust.emission import DUST_EMISSION_MODELS

            if registry_key in DUST_EMISSION_MODELS and registry_key not in _REGISTRY:
                extra_note = (
                    f" Note: {registry_key!r} exists in DUST_EMISSION_MODELS "
                    "(template loader cache) but is not a selectable forward component."
                )

        raise ValueError(
            f"{domain} component {registry_key!r} (resolved from grammar type "
            f"{type_str!r}) not found in registry. "
            f"Available {domain} names: {suggestions}{extra_note}"
        )

    # Instantiate the registered component class
    component_cls = _REGISTRY[registry_key]
    if config is not None:
        component = component_cls(config=config, **config_kwargs)
    else:
        component = component_cls(**config_kwargs)

    # Dust emission components (modified_blackbody, dale2014, etc.) publish to a
    # unified "dust_emission" key so they map to the canonical DerivedState
    # field. Override the instance name so _apply_precomp publishes to
    # "dust_emission_phot_lnu_precomp" instead of template-specific keys.
    if domain == "dust_emission":
        component.name = "dust_emission"

    return component


class RadioQuantities(NamedTuple):
    """Orchestrator-path mirror of the legacy
    :class:`tengri.forward.prediction.RadioProperties` accessor.

    Fields:

    - ``l_1p4ghz`` (erg/s/Hz), radio luminosity at 1.4 GHz, integrated
      from ``state.derived["sed_radio"]`` at 21 cm rest-frame.
    - ``l_thermal`` (erg/s/Hz), free-free thermal contribution
      computed from the published ``nion`` via
      :func:`tengri.utils.sed_quantities.compute_l_radio_thermal`.
    - ``l_nonthermal`` (erg/s/Hz), synchrotron component
      (l_1p4ghz − l_thermal).
    - ``q_ir``: FIR-radio correlation parameter from L_TIR and l_1p4ghz.

    All fields are JAX scalars; the NamedTuple is a JAX pytree.
    """

    l_1p4ghz: jnp.ndarray
    l_thermal: jnp.ndarray
    l_nonthermal: jnp.ndarray
    q_ir: jnp.ndarray


class XRayQuantities(NamedTuple):
    """Orchestrator-path mirror of the legacy
    :class:`tengri.forward.prediction.XRayProperties` accessor.

    Fields (**breaking, no alias, #1206 §B**: Lsun, not erg/s -- an AGN X-ray
    luminosity is ~1e40-1e45 erg/s, past float32's 3.4e38 ceiling):

    - ``l_x_xrb`` (Lsun), 2-10 keV luminosity of the emitted HMXB + LMXB terms
      (Fragos et al. 2013; SFR averaged over the last 100 Myr).
    - ``l_x_agn`` (Lsun), 2-10 keV luminosity of the emitted AGN corona; zero
      without an AGN.
    - ``l_x_total`` (Lsun), sum of the two.

    """

    l_x_xrb: jnp.ndarray
    l_x_agn: jnp.ndarray
    l_x_total: jnp.ndarray


class IonizingQuantities(NamedTuple):
    """Orchestrator-path mirror of the legacy
    :class:`tengri.forward.prediction.IonizingProperties` accessor.

    Fields:

    - ``xi_ion`` (Hz/erg), production efficiency Q_H over the mean L_nu in
      1000-1700 Å (the FUV band of ``compute_fuv_flux``).

    ``q_h`` (photons/s) was retired with no alias (#1206 §C): it overflows
    float32 at every physical ionizing rate. Read ``log_q_h`` from
    :func:`~tengri.forward.sed_model.SEDModel.predict_properties` instead
    (``q_h = 10**log_q_h``).
    """

    xi_ion: jnp.ndarray


def build_components(
    *,
    ssp_data: Any,
    # Stellar
    sfh_model: str = "tsnorm",
    field: bool = False,
    metallicity_model: str = "delta",
    n_grid: int = 256,
    lgmet_scatter: float = 0.1,
    lgmet_scatter_declared: bool = False,
    # Per-age [alpha/Fe] ramp (#2250): True makes the alpha bracket per SSP age.
    alpha_fe_evolving: bool = False,
    # SFH -> SSP age-weight kernel: "cic" (dense cloud-in-cell integrand),
    # "dsps" (DSPS's histogram kernel, 8x refined table), or None to auto-select.
    age_kernel: str | None = None,
    # Non-parametric SFH bin edges [Gyr]; None uses the model default (#1975).
    sfh_bin_edges_gyr: Any = None,
    # Metallicity-history bin edges [log Gyr]; None uses the model default (#2433).
    met_bin_edges_log_yr: Any = None,
    # GP-field parameterization: 1.0 = non-centered (shipped), a < 1 moves
    # amplitude dependence out of the xi -> SFH map (#1355).
    field_centering: float = 1.0,
    # GP-field kernel (``sfh_field_model``), shared with predict_sfh (#3790).
    field_model: str = "drw",
    # AGB circumstellar dust-shell weighting (#2534). Only set for a FREE
    # agb_dust_weight: the ratio template resampled onto ``ssp_data``'s own
    # (Z, age, wave) axes (see components/stellar/agb_dust_shell.py). A
    # Fixed weight is baked directly into ``ssp_data`` by the caller
    # (``SEDModel.__init__``) instead, so this stays None in that case.
    agb_dust_ratio: Any | None = None,
    # Nebular
    nebular_backend: str | None = "baked_in",
    nebular_backend_instance: Any | None = None,
    # When ``True`` (the default since #2239) and ``nebular_backend == "cue"``,
    # the orchestrator asks the Cue backend for the full ~138-species line
    # catalog; ``False`` narrows to the legacy 128-line CLOUDY/FSPS-matched
    # subset (the sole default before #2239, added by #303). This default is
    # a defensive fallback for direct callers of this function; the grammar
    # path always resolves it explicitly from ``Parameters.cue_full_catalog``.
    cue_full_catalog: bool = CUE_FULL_CATALOG_DEFAULT,
    # When ``True`` and ``nebular_backend == "cue"``, the nebular component
    # publishes ``nebular_line_frac`` (the line share of ``sed_nebular``) for
    # ``Spectroscopy(nebular_lines=False)``. Resolved from
    # ``Parameters.cue_publish_line_fraction`` on the grammar path.
    cue_publish_line_fraction: bool = False,
    # The model's observation: its kinematic groups set each rendered nebular line's
    # width and offset.
    observation: Any | None = None,
    # When ``True`` (spec has ``neb_dig_frac`` free or fixed nonzero),
    # both HII and DIG nebular components are evaluated and mixed (#2262).
    # When ``False`` (spec pins ``neb_dig_frac`` at the default 0.0),
    # only HII is evaluated. Resolved at build time by
    # ``_dig_may_be_active(spec)``. Like ``cue_full_catalog`` above, this
    # default is a defensive fallback for a direct caller of this function:
    # ``True`` never silently drops a caller's declared DIG physics (it costs
    # an extra evaluation instead), where ``False`` would. The grammar path
    # always resolves it explicitly from ``_dig_may_be_active(self.spec)``.
    dig_active: bool = True,
    # Shock nebular emission (MAPPINGS V), an ADDITIVE component that
    # composes with any photoionized ``nebular_backend`` (#851). Gated by
    # the top-level ``shock={...}`` grammar group / ``Parameters(shock=True)``.
    # ``shock_norm`` selects the relative (``"frac"``) or absolute
    # (``"lhalpha"``) Halpha normalization; the categorical knobs are static.
    use_shock: bool = False,
    shock_norm: str = "frac",
    shock_model: str = "mappings",
    shock_abundance: str = "solar",
    shock_component: str = "combined",
    # AGN
    agn_model: str | None = None,
    # Composable-AGN block selectors (only consulted when agn_model="composable").
    # They are static Python strings, threaded into the AGNSEDComponent's
    # config so the runner can pick the right per-stage callable at trace-
    # build time. For other AGN models the registered function absorbs
    # them via ``**kwargs`` and they have no effect.
    agn_disc_block: str = "none",
    agn_nlr_block: str = "none",
    agn_blr_block: str = "none",
    agn_torus_block: str = "none",
    agn_feii_block: str = "none",
    agn_attenuation_block: str = "none",
    agn_norm: str = "cigale_joint",
    agn_polar_law: str = "smc",
    agn_ir_frac_window: tuple = (0.0, 0.0),
    agn_disc_oa_at_default: bool = False,
    # Dust two-component
    dust_law_bc: str = "power_law",
    dust_law_diff: str = "power_law",
    dust_law_neb: str | None = None,
    # age_binned (#2528): N independent screens, each (law, lo, hi) in
    # log10(age/yr). Only consulted when dust_model="age_binned".
    dust_screens: tuple = (),
    # Per-source dust-screen choice (#2234 replacement). Only threaded
    # into DustSEDComponentConfig (the two_component atten_type below);
    # single_component/wg00/off never read them.
    dust_nebular_screen: str = "birth_cloud",
    dust_shock_screen: str = "diffuse",
    dust_agn_screen: str = "none",
    dust_law_overrides: dict | None = None,
    dust_lyman_cutoff_aa: float = 0.0,
    dust_lyc_reprocessed_by: str = "young",
    dust_lyc_in_energy_balance: bool = False,
    dust_lyc_escape_geometry: str = "screened",
    # Evaluation order of the two-component age mixture ("grouped" | "per_node").
    dust_age_mixture: str = "grouped",
    # Birth-cloud dispersal age [yr] (two_component) and the dispersal width
    # [dex] of every age edge (two_component and age_binned); 0 is the hard step.
    dust_t_birth_yr: float = 1e7,
    dust_transition_width_dex: float = 0.0,
    # Screen-depth parameterization of the two-component screens (#3176).
    dust_parameterization: str = "tau_bc_diff",
    dust_ir_diffuse_screen: bool = False,
    dust_ir_cmb: bool = False,
    dust_ir_md_over_mh: str = "jones2017",
    dust_emission_model: str = "modified_blackbody",
    astrodust_spinning_dust: bool = False,
    astrodust_f_cnm: float = 0.28,
    use_dust: bool = True,
    # Single-component dust (Calzetti-style screen). Picks
    # ``DustAttenuationSEDComponent`` instead of the two-component
    # ``DustSEDComponent``. ``dust_law_diff`` is reused as the screen law.
    dust_model: str = "two_component",
    # Shape parameters of the selected attenuation law that somebody actually
    # asked for (user-set or freed), resolved from spec provenance by
    # SEDModel._build_component_chain. Empty means "nobody asked", and each
    # law's own published default then stands, see
    # DustAttenuationSEDComponentConfig.live_shape_params (#1808).
    #
    # None means "no spec was consulted" and is NOT the same as empty: the
    # two-component screen keeps its historical pass-all in that case, since a
    # caller with no provenance to read cannot conclude that nobody asked
    # (#1833). The single screen treats both alike, passing nothing is its
    # historical behavior.
    dust_live_shape_params: frozenset[str] | None = None,
    # Total dust IR budget override (#2187-series): whether the caller
    # declared ``dust_log_L_ir`` (Fixed or free), resolved from spec
    # provenance by ``SEDModel._requested_dust_log_L_ir``. When True the
    # attenuation component's ``apply()`` replaces the energy-balance
    # ``log_L_ir = log_L_absorbed + log10(dust_eta_balance)`` outright with
    # ``dust_log_L_ir + LOG10_L_SUN``; ``log_L_absorbed`` (the absorbed
    # budget) is unaffected either way. False (default) is today's strict/
    # relaxed energy balance, unchanged.
    dust_log_l_ir_requested: bool = False,
    # Whether the HII-region dust-heating credit (#2539 item 3,
    # energy_balance.log10_add_fdust_credit) can ever be nonzero, resolved
    # from spec provenance by ``SEDModel._fdust_credit_active``: True when
    # ``neb_fdust_frac`` is FREE or Fixed at a nonzero value, False when it
    # is Fixed at exactly 0 or not declared at all (BakedIn backend, or no
    # nebular component built). False lets each attenuator's ``apply()``
    # skip forming the credit outright (one decision point, not per-
    # consumer guessing); True (default, including a component built
    # directly with no spec to ask) keeps the smooth combine, unchanged.
    dust_fdust_credit_active: bool = True,
    # Witt & Gordon (2000) screen (dust_model="wg00", FSPS dust_type=3).
    # Static structural selectors threaded into the WG00 screen component.
    wg00_dust_curve: str = "mw",
    wg00_geometry: str = "shell",
    wg00_structure: str = "homogeneous",
    # Molecular gas
    molecular_h2: bool = False,
    h2_t_low: float = 100.0,
    h2_t_eq: float = 1000.0,
    h2_t_high: float = 2000.0,
    h2_geometry: str = "screen",
    h2_rates: str = "wan2018",
    # Multiwavelength
    use_radio: bool = False,
    radio_sfr_mode: str = "bell2003",
    radio_agn_model: str = "powerlaw",
    radio_include_freefree: bool | None = None,
    radio_ir_window: str | None = None,
    radio_sf_nu_ref: float | None = None,
    radio_agn_loudness_ref: str = "4400",
    xray_model: str = "yang20",
    xray_alpha_ox_mode: str = "delta",
    use_xray: bool = False,
    use_igm: bool = False,
    igm_model: str = DEFAULT_IGM_MODEL,
    igm_patchy: bool = False,
    igm_cgm_logistic: bool = False,
    use_dla: bool = False,
) -> list[SEDComponent]:
    r"""Construct an ordered :class:`SEDComponent` list for the orchestrator.

    The component order is the **canonical pipeline order** (stellar,
    nebular, shock, dust, agn, radio, xray, igm), which any
    orchestrator-driven prediction should follow. This is the order
    :func:`~tengri.forward.orchestrator.topological_sort` derives from the
    declared cross-component inputs/outputs, not merely the order this
    function happens to ``.append()`` in below:

    1. ``StellarSEDComponent``, emits the stellar SED, publishes
       ``lnu_age``, ``ssp_ages_yr``, ``log_metallicity_history``,
       ``nion``, etc.
    2. ``NebularSEDComponent``, adds nebular emission to
       ``sed_intrinsic`` (no-op for the BakedIn backend).
    3. ``ShockNebular`` (optional, #851), adds MAPPINGS V shock emission,
       an additive component composing with any photoionized nebular
       backend.
    4. ``DustSEDComponent``, applies two-component attenuation to the
       per-age stellar cube; also attenuates the nebular continuum + line
       catalog, the shock SED, and the AGN SED when ``agn_screen != 'none'``,
       each per its own configured screen (``nebular_screen`` /
       ``shock_screen`` / ``agn_screen``, #2234, #2260); integrates absorbed
       luminosity, adds IR re-emission, publishes ``L_ir``.
    5. ``AGNSEDComponent``, adds AGN disc + torus + lines and publishes
       ``L_agn_bol``. With the default ``agn_screen="none"``, AGN light runs
       AFTER dust (CIGALE convention), unattenuated by the galaxy's own dust
       screens: the AGN component carries its own polar-dust screen instead.
       When ``agn_screen`` is ``"birth_cloud"`` or ``"diffuse"``, the sort
       moves AGN to run BEFORE dust instead (dust then declares ``sed_agn``
       an optional input), so the galaxy's dust screen also attenuates the
       AGN SED and the absorbed AGN power joins the energy balance
       (refused together with ``agn_norm="cigale_joint"``, #2260).
    6. ``RadioSEDComponent``, synchrotron, reads ``L_ir``,
       ``log_mstar``, ``L_agn_bol`` with documented fallbacks.
    7. ``XRaySEDComponent``, XRBs + AGN corona, reads ``sfr``,
       ``log_mstar``, ``L_agn_bol``.
    8. ``IGMSEDComponent``, multiplies ``sed_observed`` by Inoue+2014
       transmission (no-op if no observed-frame SED yet).

    Parameters
    ----------
    ssp_data : SSPData
        Stellar-population templates, required by stellar.
    sfh_model : str
        Registered SFH model, currently ``"tsnorm"`` or ``"dpl"``.
    field : bool
        Add a stochastic GP field on top of the mean SFH.
    metallicity_model : str
        ``"delta"`` (constant Z) or ``"ramp"`` (linear log10(Z) ramp).
    n_grid : int
        SFH lookback-time grid resolution.
    lgmet_scatter : float
        Gaussian σ in log10(Z) for the lognormal metallicity kernel [dex].
    lgmet_scatter_declared : bool
        True only when the user declared ``met_logzsol_scatter`` (#3434).
    age_kernel : str or None
        SFH→SSP age-weight kernel: ``"cic"`` (dense cloud-in-cell integrand),
        ``"dsps"`` (the same integration under its historical name, #2683), or
        ``None`` (default) to auto-select. See
        :class:`~tengri.components.stellar.component.StellarSEDComponentConfig`.
    nebular_backend : str | None
        ``"baked_in"`` (default), ``"cloudy_grid"``, ``"cb19"``,
        ``"gutkin16"``, ``"mappings"``, ``"cue"``, ``"shock"``, or ``None`` to omit
        nebular entirely.
    nebular_backend_instance : object | None
        Pre-constructed backend object for ``cloudy_grid`` / ``cb19`` /
        ``gutkin16`` / ``mappings`` / ``cue`` / ``shock`` (which need HDF5 / weights
        paths). Required for those backends.
    agn_model : str | None
        AGN model registry key (``"composable"`` or deprecated monolithic names
        like ``"kubota_done_full"``, …) or ``None`` to omit AGN.
    dust_law_bc, dust_law_diff : str
        Birth-cloud / diffuse-ISM attenuation-law registry keys.
    dust_law_neb : str or None
        Nebular birth-cloud attenuation-law key. ``None`` inherits
        ``dust_law_bc`` (nebular reddened like the youngest stars).
    dust_nebular_screen, dust_shock_screen, dust_agn_screen : str
        Per-source dust-screen choice (#2234 replacement): one of
        ``"birth_cloud"``, ``"diffuse"``, ``"none"``. Defaults
        ``"birth_cloud"`` / ``"diffuse"`` / ``"none"`` respectively. Only
        consulted when ``dust_model="two_component"``.
    dust_emission_model : str
        IR emission template registry key.
    use_dust : bool
        If ``False`` no dust component is added (no attenuation, no IR).
    use_radio, use_xray, use_igm : bool
        Add the corresponding adapter to the chain.
    radio_sf_nu_ref : float or None
        Frequency [Hz] at which ``radio_q_ir`` anchors the ``bell2003`` synchrotron
        (grammar key ``radio.sf.nu_ref``). ``None`` keeps Bell (2003)'s 1.4 GHz;
        ``"21cm"`` in the grammar gives CIGALE's 1.42758 GHz (#2762).
    radio_agn_loudness_ref : str
        AGN radio-loudness reference (grammar key ``radio.agn.loudness_ref``): ``"4400"``
        (default, the 4400 A disc luminosity) or ``"2500_30deg"`` (CIGALE's 2500 A at
        30 deg). The latter needs ``agn_model="composable"`` (#2663).
    radio_include_freefree : bool or None
        Murphy+2011 thermal free-free inclusion. ``None`` (default) means "auto":
        ``False`` when the declared nebular backend carries a free-free continuum
        (``"cue"``, ``"cloudy_grid"``; issue #2346), otherwise the
        :class:`RadioSEDComponentConfig` default rule (``True``; ``False`` for
        ``sfr_mode="bell2003_split"``). With ``None`` and an SSP flagged
        nebular-included (``ssp_data.nebular == "included"``) the term is kept but
        applies only from the SSP grid edge upward
        (``RadioSEDComponentConfig.freefree_wave_min``, #2574). Explicit ``True``/``False``
        always wins.
    radio_ir_window : str or None
        Rest-wavelength window of the dust-emission SED integrated to form the radio
        block's ``L_IR``: ``"total"`` (the dust power as published, CIGALE's convention),
        ``"tir"`` (8-1000 um) or ``"fir"`` (42.5-122.5 um, nominal IRAS band). ``None``
        (default) takes the selected star-formation model's own paper window. See
        :class:`RadioSEDComponentConfig` (``ir_window``, #2763).

    Returns
    -------
    list[SEDComponent]
        Ordered component list ready to feed
        :func:`tengri.forward.orchestrator.run_components`.

    Notes
    -----
    **JIT-compatible**: yes, the returned components flow through
    ``jax.jit`` once :class:`tengri.protocols.ForwardState` is registered
    as a pytree.

    The ``StellarSEDComponent`` carries ``ssp_data`` on its instance.
    All other adapters are stateless except their config knobs.
    """
    components: list[SEDComponent] = []

    # The attenuator's config is built FIRST: it is the ONE place that decides
    # which age boundaries the stellar component must publish exact
    # younger-than-boundary mass fractions for (and with what dispersal
    # width), so the stellar config below can carry them. Single-screen and
    # dust-free models request none and pay nothing.
    atten_type = None
    atten_config = None
    if use_dust:
        # Build the per-model attenuator config (parameterization). Class
        # SELECTION is single-dispatch: _resolve_registry_component looks the
        # attenuator up in _REGISTRY (registered in each attenuator module), so
        # build_components no longer hardcodes the component classes (#844).
        if dust_model == "wg00":
            atten_type = "wg00"
            atten_config = WG00AttenuationSEDComponentConfig(
                dust_curve=wg00_dust_curve,
                geometry=wg00_geometry,
                structure=wg00_structure,
                log_l_ir_requested=dust_log_l_ir_requested,
                lyc_in_energy_balance=dust_lyc_in_energy_balance,
                fdust_credit_active=dust_fdust_credit_active,
            )
        elif dust_model == "single_component":
            atten_type = "single_component"
            atten_config = DustAttenuationSEDComponentConfig(
                law=dust_law_bc,
                live_shape_params=frozenset(dust_live_shape_params or ()),
                log_l_ir_requested=dust_log_l_ir_requested,
                lyman_cutoff_aa=dust_lyman_cutoff_aa,
                lyc_in_energy_balance=dust_lyc_in_energy_balance,
                fdust_credit_active=dust_fdust_credit_active,
            )
        elif dust_model == "age_binned":
            atten_type = "age_binned"
            atten_config = AgeBinnedDustComponentConfig(
                screens=tuple(dust_screens),
                shock_screen=dust_shock_screen,
                nebular_screen=age_binned_nebular_mode(dust_nebular_screen),
                law_neb=dust_law_neb if dust_nebular_screen == "own" else None,
                transition_width_dex=dust_transition_width_dex,
                lyc_reprocessed_by=dust_lyc_reprocessed_by,
                lyc_in_energy_balance=dust_lyc_in_energy_balance,
                lyc_escape_geometry=dust_lyc_escape_geometry,
                fdust_credit_active=dust_fdust_credit_active,
            )
        else:
            atten_type = "two_component"
            _overrides = dust_law_overrides or {}
            atten_config = DustSEDComponentConfig(
                law_bc=dust_law_bc,
                law_diff=dust_law_diff,
                law_neb=dust_law_neb,
                nebular_screen=dust_nebular_screen,
                shock_screen=dust_shock_screen,
                agn_screen=dust_agn_screen,
                # #1833: without this the shared Fixed(0.0) dust_bump_strength /
                # dust_delta overwrote each law's published default. Only reaches
                # here from SEDModel, which is the only caller that knows who
                # asked; a direct build leaves it None and keeps pass-all.
                live_shape_params=dust_live_shape_params,
                bc_law_overrides=tuple(_overrides.get("bc", {}).items()),
                diff_law_overrides=tuple(_overrides.get("diff", {}).items()),
                neb_law_overrides=tuple(_overrides.get("neb", {}).items()),
                lyman_cutoff_aa=dust_lyman_cutoff_aa,
                lyc_reprocessed_by=dust_lyc_reprocessed_by,
                lyc_in_energy_balance=dust_lyc_in_energy_balance,
                lyc_escape_geometry=dust_lyc_escape_geometry,
                t_birth_yr=dust_t_birth_yr,
                parameterization=dust_parameterization,
                transition_width_dex=dust_transition_width_dex,
                log_l_ir_requested=dust_log_l_ir_requested,
                fdust_credit_active=dust_fdust_credit_active,
                age_mixture=dust_age_mixture,
            )

    # 1. Stellar (always required, it publishes the cross-component
    #    inputs that every later adapter reads).
    components.append(
        StellarSEDComponent(
            config=StellarSEDComponentConfig(
                sfh_model=sfh_model,
                field=field,
                metallicity_model=metallicity_model,
                n_grid=n_grid,
                alpha_fe_evolving=alpha_fe_evolving,
                lgmet_scatter=lgmet_scatter,
                lgmet_scatter_declared=lgmet_scatter_declared,
                age_kernel=age_kernel,
                field_centering=field_centering,
                field_model=field_model,
                sfh_bin_edges_gyr=sfh_bin_edges_gyr,
                met_bin_edges_log_yr=met_bin_edges_log_yr,
                age_boundaries_yr=tuple(getattr(atten_config, "age_boundaries_yr", ())),
                age_boundary_width_dex=float(getattr(atten_config, "age_boundary_width_dex", 0.0)),
                publish_interval_spectra=(
                    getattr(atten_config, "age_mixture", "per_node") == "grouped"
                ),
            ),
            ssp_data=ssp_data,
            agb_dust_ratio=agb_dust_ratio,
        )
    )

    # 2. Dust (optional), runs BEFORE AGN so the AGN component can
    # read ``state.derived["L_absorbed"]`` for the CIGALE-style
    # ``agn_power = L_abs × fracAGN/(1-fracAGN)`` cross-component
    # coupling (see ``agn/component.py`` and ``agn/_params.py:
    # agn_ir_frac``). Note: although appended here, the topological sort
    # places dust AFTER the nebular component (DustSEDComponent declares
    # ``sed_nebular`` an optional input) so the nebular continuum is
    # reddened by the HII-region dust, matching bagpipes/FSPS/CIGALE.
    # AGN/radio/xray SEDs are still passed through unattenuated by stellar
    # dust (they are added after dust runs).
    if use_dust:
        components.append(
            _resolve_registry_component("dust_attenuation", atten_type, config=atten_config)
        )

        # Energy-balanced IR re-emission. The two-component attenuator re-emits
        # inside its own apply(); the single-screen path (single_component AND
        # wg00 alike) publishes L_ir (absorbed UV/optical/NIR luminosity) and
        # relies on a downstream emission component to re-radiate it, without
        # one, L_ir is computed but never re-emitted, silently dropping the
        # dust IR (#565). The emission component reads L_ir as an optional
        # input and produces sed_dust_ir; the topological sort places it after
        # attenuation. Route through the same single dispatch seam.
        #
        # WG00 used to be excluded here ("keeps its historical behavior of
        # appending no separate emission component"): a user who built
        # dust_attenuation={'type': 'wg00', ...} alongside an EXPLICIT
        # dust_emission={'type': ..., ...} had that emission request silently
        # ignored -- wg00_model.py computed L_ir/L_absorbed correctly but
        # nothing ever consumed them, exactly the #565 defect this block
        # already fixes for single_component/two_component, left open for the
        # third type. No test pinned the exclusion (a wg00 build with a
        # dust_emission model configured had no coverage), and a user who does
        # not configure dust_emission is unaffected either way (the
        # `dust_emission_model is not None` guard below still gates it off,
        # matching every other attenuation type's default). Also the reason
        # dust_eta_balance's wiring in wg00_model.py could not be verified live
        # by measurement: L_ir had no downstream consumer to move.
        if dust_emission_model is not None:
            # Astrodust+PAH (HD23) supports optional spinning-dust (AME) emission
            # and phase-mix configuration. Other dust-emission models do not.
            emission_config = None
            emission_kwargs = {}
            if dust_emission_model == "astrodust":
                from tengri.components.dust.emission.templates.astrodust import (
                    AstrodustIRConfig,
                )

                emission_config = AstrodustIRConfig(
                    spinning_dust=astrodust_spinning_dust,
                    f_cnm=astrodust_f_cnm,
                )

            emission_component = _resolve_registry_component(
                "dust_emission", dust_emission_model, config=emission_config, **emission_kwargs
            )
            # Set the opt-in diffuse-screen attenuation flag (#2533)
            emission_component.diffuse_screen = dust_ir_diffuse_screen
            # Opt-in CMB heating / contrast of tabulated IR models (#2766).
            if dust_ir_cmb and not emission_component.cmb_supported:
                raise ValueError(
                    f"dust_ir_cmb=True with dust_emission {dust_emission_model!r}: this model "
                    "already applies the da Cunha et al. (2013) CMB heating and contrast "
                    "unconditionally (or has no CMB option); refusing to apply it twice."
                )
            emission_component.cmb = dust_ir_cmb
            if hasattr(emission_component, "md_over_mh"):
                emission_component.md_over_mh = dust_ir_md_over_mh
            components.append(emission_component)

    # 3b. Molecular (optional), H2 rotational line emission.
    # Added after dust emission so its lines are not attenuated by the
    # stellar dust screen (the screen is applied by the dust attenuation
    # component which runs before this). Like radio and X-ray, it adds
    # to sed_intrinsic after the screen has been applied.
    if molecular_h2:
        from tengri.components.molecular.h2_model import H2SEDComponent, H2SEDComponentConfig

        molecular_component = H2SEDComponent()
        molecular_component.observation = observation
        molecular_component.config = H2SEDComponentConfig(
            t_low=h2_t_low,
            t_eq=h2_t_eq,
            t_high=h2_t_high,
            geometry=h2_geometry,
            rates=h2_rates,
        )
        components.append(molecular_component)

    # 3c. Nebular (optional)
    if nebular_backend is not None:
        components.append(
            _resolve_registry_component(
                "nebular",
                "nebular",
                config=NebularSEDComponentConfig(
                    backend=nebular_backend,
                    cue_full_catalog=cue_full_catalog,
                    dig_active=dig_active,
                    publish_line_fraction=cue_publish_line_fraction,
                ),
                backend=nebular_backend_instance,
                observation=observation,
            )
        )

    # 3b. Shock (optional, #851), MAPPINGS V shock emission as a separate
    # additive component. Composes with the photoionized nebular backend
    # above: both accumulate into ``sed_intrinsic`` (so both are reddened by
    # the dust screen) and publish distinct diagnostic keys (``sed_nebular``
    # vs ``sed_shock``). Resolved through the single dispatch seam.
    if use_shock:
        from tengri.components.nebular.shock_model import ShockNebularConfig

        # ShockNebular is a SEDModelComponent (config lives as a class
        # attribute, not a constructor arg), so resolve the class through the
        # seam and set the per-model config as an instance attribute, the same
        # post-construction configuration pattern the seam uses for ``name``.
        shock_component_obj = _resolve_registry_component("nebular", "shock")
        shock_component_obj.observation = observation
        shock_component_obj.config = ShockNebularConfig(
            norm=shock_norm,
            model=shock_model,
            abundance=shock_abundance,
            component=shock_component,
        )
        components.append(shock_component_obj)

    # 4. AGN (optional), placed after dust so ``state.derived["L_absorbed"]``
    # is available for the CIGALE-coupled ``agn_ir_frac`` flow.
    if agn_model is not None:
        # NOTE (#721): ``dust_frac_agn`` (Dale2014's embedded quasar template) and
        # the composable AGN's ``agn_ir_frac`` are two distinct AGN surfaces, both
        # keyed off the same stellar ``L_absorbed``, using both with positive
        # values double-counts AGN MIR. A *value-aware* guard cannot live here:
        # ``build_components`` sees only structural selectors, not the resolved
        # ``dust_frac_agn``/``agn_ir_frac`` values (which may be FREE), so a
        # construction-time check would false-positive on legitimate models such
        # as ``recipes.composable_agn()`` (Dale2014 + composable AGN with
        # ``dust_frac_agn=0``). The value-aware guard therefore lives at
        # ``SEDModel.build`` (``_warn_agn_dust_double_count``), where the resolved
        # spec is available: it warns only when both surfaces are positive-active
        # (FREE, or Fixed > 0), emitting a filterable ``AGNDustDoubleCountWarning``
        # (ADR-0018 §5).
        # Dispatch through the single ``_REGISTRY`` seam, like every other
        # domain (nebular/radio/xray/dust). AGN is a *composite*, one
        # component whose config selects the disc/torus/nlr/blr/feii/atten
        # sub-blocks (ADR-0018), but its top-level dispatch is still a single
        # registered component (``_REGISTRY["agn"] = AGNSEDComponent``), so it
        # is routed and manifest-guarded uniformly (#846).
        components.append(
            _resolve_registry_component(
                "agn",
                "agn",
                config=AGNSEDComponentConfig(
                    model=agn_model,
                    agn_disc_block=agn_disc_block,
                    agn_nlr_block=agn_nlr_block,
                    agn_blr_block=agn_blr_block,
                    agn_feii_block=agn_feii_block,
                    agn_torus_block=agn_torus_block,
                    agn_attenuation_block=agn_attenuation_block,
                    agn_norm=agn_norm,
                    agn_polar_law=agn_polar_law,
                    agn_ir_frac_window=agn_ir_frac_window,
                    agn_disc_oa_at_default=agn_disc_oa_at_default,
                    agn_screened=dust_agn_screen != "none",
                ),
            )
        )

    # 5-7. Multiwavelength + IGM (each optional)
    if use_radio:
        from tengri.components.radio.component import RadioSEDComponentConfig

        # Resolve include_freefree=None to False if the declared nebular backend
        # carries a free-free continuum (Cue, CloudyGrid). One thermal term on
        # the whole grid; the nebular continuum owns it when it carries free-free
        # (issue #2346). On a nebular-included SSP the term starts at the SSP edge
        # (#2574).
        include_freefree = radio_include_freefree
        freefree_wave_min = None
        # One predicate for both radio thermal gates (#2962): the declared backend
        # name, or a backend object whose analytic tier supplies the free-free.
        nebular_carries_ff = nebular_carries_freefree(nebular_backend, nebular_backend_instance)
        if include_freefree is None:
            if nebular_carries_ff:
                include_freefree = False
            elif getattr(ssp_data, "nebular", "unknown") == "included":
                # A nebular-included SSP holds the nebular continuum inside its
                # flux up to the SSP grid edge, so the radio thermal term starts
                # at the edge: one thermal term below it, and the radio term
                # alone beyond, where the SSP has no flux (#2574). The
                # bell2003_split thermal law takes the same window (#2962).
                # The ``nebular`` stamp is the declaration Cue and CloudyGrid
                # read (#1014); the declared backend name cannot tell, because
                # ``neb={'type': 'none'}`` also builds a baked-in backend. An
                # unstamped grid keeps the term over its whole range.
                freefree_wave_min = float(jnp.max(jnp.asarray(ssp_data.ssp_wave)))

        if radio_agn_loudness_ref != "4400" and agn_model != "composable":
            from tengri.config.exceptions import ConfigError

            raise ConfigError(
                f"radio: loudness_ref={radio_agn_loudness_ref!r} reads the composable AGN's "
                "2500 A disc luminosity, which a monolithic AGN does not publish (it would "
                "fall back silently to the L_bol correction). Use agn={'type': 'composable', ...} "
                "or leave loudness_ref at its '4400' default."
            )
        radio_config = RadioSEDComponentConfig(
            sfr_mode=radio_sfr_mode,
            agn_radio_model=radio_agn_model,
            include_freefree=include_freefree,
            # q calibrates the total unless the user pinned ``freefree: False``,
            # which is the non-thermal (CIGALE) reading of q (#2590).
            q_is_total=radio_include_freefree is not False,
            freefree_wave_min=freefree_wave_min,
            ir_window=radio_ir_window,
            # One owner of the thermal emission: the split's own 10 % law
            # gives way to a nebular continuum that carries free-free (#2764).
            split_thermal=not (radio_sfr_mode == "bell2003_split" and nebular_carries_ff),
            **({} if radio_sf_nu_ref is None else {"sf_nu_ref": radio_sf_nu_ref}),
            agn_loudness_ref=radio_agn_loudness_ref,
        )
        if (
            radio_ir_window is None
            and radio_config.resolved_ir_window != "total"
            and dust_emission_model is None
        ):
            import warnings

            from tengri.config.exceptions import AdvisoryWarning

            warnings.warn(
                f"radio: the {radio_sfr_mode!r} model defaults to ir_window="
                f"{radio_config.resolved_ir_window!r}, but there is no dust_emission block to "
                "integrate, so the published total dust power L_ir is used instead. Add a "
                "dust_emission block, or set radio={'sf': {'ir_window': 'total'}} explicitly "
                "to silence this.",
                AdvisoryWarning,
                stacklevel=2,
            )
        components.append(_resolve_registry_component("radio", "radio", config=radio_config))

    if use_xray:
        from tengri.components.xray.component import XRaySEDComponentConfig

        # A name that registers its own component class builds that class.
        # ``xray_aird`` and ``agn_xray_corona`` each ship one -- with their own
        # config and their own ``predict`` -- and this resolved the key "xray"
        # unconditionally, passing the name as a config field instead.
        # ``XRaySEDComponent`` branches on ``config.model`` for ``lopez24`` and
        # falls through to the yang20 corona otherwise, so both names produced a
        # bit-identical SED to ``yang20``: #1684, the unfinished half of #1120,
        # which closed after adding the names to the grammar allowlist but not
        # here, turning that issue's loud ValueError into silence.
        #
        # Derived from the registry rather than a hand-written list, so a corona
        # registered later is wired by existing -- but only if the group can
        # actually feed it. A component is routed here only when its
        # ``parameter_prefix`` matches the prefix the ``xray`` group declares
        # its parameters under. ``xray_aird`` uses ``xray_`` and is fed;
        # ``agn_xray_corona`` declares ``gamma`` / ``e_cut`` /
        # ``delta_alpha_ox`` under ``agn_xray_``, which no group supplies, so
        # building it raises ``KeyError: 'gamma'`` inside ``predict``. Wiring it
        # means adding those names to the parameter space -- a public-surface
        # change, not a factory one -- so it stays on the shared component until
        # that is decided. Left on the shared component rather than swapped for
        # an internal KeyError; #1684 tracks the remaining half.
        _xray_cls = _REGISTRY.get(xray_model) if xray_model != "xray" else None
        if _xray_cls is not None and getattr(_xray_cls, "parameter_prefix", None) == "xray_":
            components.append(_resolve_registry_component("xray", xray_model))
        else:
            components.append(
                _resolve_registry_component(
                    "xray",
                    "xray",
                    config=XRaySEDComponentConfig(
                        model=xray_model, alpha_ox_mode=xray_alpha_ox_mode
                    ),
                )
            )
    if use_igm or use_dla:
        from tengri.components.igm.component import IGMSEDComponentConfig

        components.append(
            _resolve_registry_component(
                "igm",
                "igm",
                config=IGMSEDComponentConfig(
                    # 'none' disables the mean IGM when only a DLA is requested.
                    igm_model=igm_model if use_igm else "none",
                    igm_patchy=igm_patchy,
                    igm_cgm_logistic=igm_cgm_logistic,
                    use_dla=use_dla,
                ),
            )
        )

    from tengri.forward.orchestrator import topological_sort, validate_pipeline

    # ADR-0006: derive the dependency-respecting order from declared
    # publishes/requires. The sort is stable (preserves input order
    # among components with no ordering constraint), so the canonical
    # pipeline reproduces the previous hand-coded order byte-for-byte,
    # verified by tests/contract/test_topological_sort.py. This cited
    # tests/integration/test_derived_contract_snapshots.py until that file was
    # deleted in #1029; the SED-output half of the check went with it, so the
    # surviving guarantee is the ordering one.
    components = topological_sort(components)

    # ADR-0004: construction-time contract check. After the sort,
    # validate_pipeline's "out-of-order publisher" path becomes
    # dead code (the sort guarantees publisher-before-consumer);
    # the remaining checks are duplicate-publish and units mismatch.
    validate_pipeline(components)
    _warn_unfed_optional_pair(components)

    return components


def _warn_unfed_optional_pair(components: Sequence[SEDComponent]) -> None:
    """Warn when a component reads ``L_ir`` and ``L_agn_bol`` and neither is published.

    The optional-read fallback is 0.0, so a radio component with no dust
    (energy-balance L_ir) and no AGN (L_agn_bol) in the chain silently emits
    zero. The fallback is correct for the pipelines that legitimately omit both,
    so this is an advisory at build time rather than an error.
    """
    import warnings

    from tengri.config.exceptions import AdvisoryWarning
    from tengri.forward.orchestrator import _optional_inputs, _outputs

    pair = {"L_ir", "L_agn_bol"}
    published = {key.name for c in components for key in _outputs(c)}
    if pair & published:
        return
    for component in components:
        read = {key.name for key in _optional_inputs(component)}
        if pair <= read:
            warnings.warn(
                f"{type(component).__name__}: neither L_ir (dust) nor L_agn_bol (AGN) is "
                "in this chain, so the radio output is zero (both fall back to 0.0). "
                "Add a dust_attenuation/dust_emission block or an AGN block, or drop radio.",
                AdvisoryWarning,
                stacklevel=2,
            )


def chain_summary(components: Sequence[SEDComponent]) -> str:
    """Pretty-print a component chain for diagnostics.

    Returns a one-line ``→``-separated string of component names.
    Useful for log lines and error messages where the chain identity
    matters more than the parameter values.
    """
    return " → ".join(c.name for c in components)


# ─────────────────────────────────────────────────────────────────────
# ForwardState → legacy Quantities bridges
# ─────────────────────────────────────────────────────────────────────
#
# Build out the legacy ``SFHQuantities`` / ``SEDQuantities`` NamedTuples
# from a fresh :class:`ForwardState`. Lets users with code that
# expects the legacy types swap in the orchestrator path without
# rewriting downstream call sites. Full :class:`Prediction` parity
# (lines, radio, X-ray, ionizing-photon properties) is follow-up.


def state_to_sfh_quantities(state: Any):
    """Convert orchestrator :class:`ForwardState` → :class:`SFHQuantities`.

    Pulls the per-galaxy SFH derived quantities published by
    :class:`StellarSEDComponent` (``log_mstar``, ``log_mstar_formed``,
    ``sfr_10myr``, ``sfr_100myr``, ``sfh_grid_lbt_yr``, ``sfr_history``,
    ``log_metallicity_history``) and packages them in the legacy
    NamedTuple shape so existing code reading
    ``predict_sfh_quantities(...).stellar_mass`` keeps working when
    sourced from the orchestrator path.

    Parameters
    ----------
    state : ForwardState
        Output of :func:`run_components` on a chain that includes
        :class:`StellarSEDComponent`.

    Returns
    -------
    SFHQuantities
        ``stellar_mass``, ``stellar_mass_surviving``, ``sfr_100myr``,
        ``sfr_10myr``, ``ssfr``, ``mass_weighted_age_gyr``,
        ``mass_weighted_metallicity``.

    Notes
    -----
    Mass-weighted age and metallicity are computed from
    ``sfh_grid_lbt_yr`` × ``sfr_history`` (mass per bin) and
    ``log_metallicity_history``. ``ssfr`` uses the **surviving** mass
    in the denominator to match the legacy convention.

    **JIT-compatible**: yes, pure JAX.
    """
    from tengri.forward.prediction import SFHQuantities

    derived = state.derived
    log_mstar = jnp.asarray(derived["log_mstar"])
    log_mstar_formed = jnp.asarray(derived["log_mstar_formed"])
    # The *honest* surviving mass: NaN when the SSP grid has no mass-remaining
    # table, rather than ``log_mstar``'s silent fallback to the formed mass (which
    # asserts zero mass loss). ``predict_sfh_quantities`` already returned NaN
    # here; this path returned the formed mass, and the two had drifted apart
    # under one name (#1131). sSFR below keeps the fallback on purpose, see there.
    log_mstar_surviving = jnp.asarray(derived["log_mstar_surviving"])
    stellar_mass_surviving = jnp.power(10.0, log_mstar_surviving)
    stellar_mass = jnp.power(10.0, log_mstar_formed)

    sfh_lbt = jnp.asarray(derived["sfh_grid_lbt_yr"])
    sfr_history = jnp.asarray(derived["sfr_history"])
    log_z_history = jnp.asarray(derived["log_metallicity_history"])

    # Mass-weighted age on the SSP age grid, the stars the SED actually contains.
    # Integrating the raw SFH grid instead counts mass the SED truncates (an SFH
    # can form stars before the Big Bang at the model's redshift), and the two
    # answers differed by ~4.6% under this one name until #1131. Shared with the
    # property catalog and Prediction.sfh so they cannot drift apart again.
    from tengri.utils.conversions import log_z_abs_to_logzsol
    from tengri.utils.sed_quantities import compute_mass_weighted_age

    mw_age_gyr = compute_mass_weighted_age(
        jnp.asarray(derived["age_weights"]), jnp.asarray(derived["ssp_ages_yr"])
    )

    # Mass per SFH bin (∫ SFR dt locally), the weight for the mass-weighted metallicity.
    bin_widths = jnp.gradient(sfh_lbt)
    bin_mass = jnp.maximum(sfr_history * bin_widths, 0.0)
    # ``log_metallicity_history`` is absolute log10(Z), the SSP grid's
    # convention, and every user-facing metallicity is log10(Z/Zsun), so the
    # weighted mean is converted before it leaves. This publish point and
    # ``_mass_weighted_metallicity_fn`` are separate implementations of the
    # same average, pinned bit-equal by test_property_catalog, so they have to
    # convert together.
    from tengri.utils.sed_quantities import weighted_mean_or_nan

    mw_z = log_z_abs_to_logzsol(weighted_mean_or_nan(log_z_history, bin_mass))

    sfr_100myr = jnp.asarray(derived["sfr_100myr"])
    sfr_10myr = jnp.asarray(derived["sfr_10myr"])
    # sSFR keeps ``log_mstar``'s fallback: "how much mass survives" has no answer
    # without a mass-remaining table, but sSFR against the formed mass still does,
    # and going NaN here would be a regression. Same asymmetry as the ``ssfr``
    # property and as the method this replaces.
    ssfr = sfr_100myr / jnp.maximum(jnp.power(10.0, log_mstar), _TINY)

    return SFHQuantities(
        stellar_mass=stellar_mass,
        stellar_mass_surviving=stellar_mass_surviving,
        sfr_100myr=sfr_100myr,
        sfr_10myr=sfr_10myr,
        ssfr=ssfr,
        mass_weighted_age_gyr=mw_age_gyr,
        mass_weighted_metallicity=mw_z,
    )


def state_to_sed_quantities(state: Any):
    """Convert orchestrator :class:`ForwardState` → :class:`SEDQuantities`.

    Maps the directly-available SED quantities and computes the
    UV/break diagnostics from ``state.sed_intrinsic`` and
    ``state.wave``. Fields that the orchestrator does not yet publish
    or that require luminosity-weighting infrastructure are returned
    as ``NaN``, callers that need them should keep using
    :meth:`SEDModel.predict_sed_quantities` until the orchestrator
    bridge is extended.

    Parameters
    ----------
    state : ForwardState
        Output of :func:`run_components` on a chain that includes
        :class:`StellarSEDComponent` (and ideally
        :class:`DustSEDComponent` for ``l_tir`` / ``l_dust_absorbed``).

    Returns
    -------
    SEDQuantities
        ``l_bol``, ``l_tir``, ``l_dust_absorbed`` populated;
        UV-slope / Dn4000 / Balmer-break / M_UV / luminosity-weighted
        quantities returned as ``NaN`` until the legacy
        :func:`compute_uv_slope_beta` machinery is migrated (see
        ``docs/dev/TODO.md``).

    Notes
    -----
    **JIT-compatible**: yes, pure JAX.
    **Units**: bolometric luminosities returned in Lsun (matches the
    legacy NamedTuple convention).
    """
    from tengri.forward.prediction import SEDQuantities
    from tengri.utils.sed_quantities import (
        compute_balmer_break,
        compute_bolometric_luminosity,
        compute_dn4000,
        compute_fuv_flux,
        compute_irx,
        compute_l_tir,
        compute_log_uv_luminosity_1600,
        compute_m_uv,
        compute_nuv_flux,
        compute_rest_uv_color,
        compute_uv_slope_beta,
        derived_luminosity_lsun,
        derived_weights_peak_relative,
        weighted_mean_or_nan,
    )

    sed = state.sed_intrinsic
    if getattr(state, "sed_unit_log10", 0.0) != 0.0:
        sed = sed * 2.0**100
    wave = state.wave

    # Bolometric luminosity in Lsun. Wave is ascending, so nu is descending and
    # the signed area is negative; ``abs(...)`` recovers the positive luminosity.
    # Delegating to the canonical reduction keeps this bit-identical to the
    # ``l_bol`` property and folds 1/L_sun into the integral, so the ~1e43 erg/s
    # value is never formed (float32-safe, #1206).
    l_bol = jnp.abs(compute_bolometric_luminosity(sed, wave))

    # Dust-absorbed luminosity from the orchestrator's energy-balance
    # bookkeeping, exact match for legacy ``compute_l_dust_absorbed``.
    # Reads the ``log_L_absorbed`` companion when the chain publishes it: the
    # linear ``L_absorbed`` is ~3.6e43 erg/s and is ``inf`` in float32, while
    # the answer here (~9.5e9 Lsun) is representable, and the attenuator
    # computes the log form first anyway (#1837). ``log_L_absorbed``, not
    # ``log_L_ir``: the two agree only when ``dust_eta_balance == 1`` and no
    # ``dust_log_L_ir`` override is declared -- reading ``log_L_ir`` here
    # silently scaled this ABSORBED quantity by eta (#1837/#2187-series split).
    derived = state.derived
    l_dust_absorbed = derived_luminosity_lsun(derived, "L_absorbed", "log_L_absorbed")
    # L_TIR uses the legacy semantics (integration of the SED over the
    # 8–1000 μm window) for parity with ``predict_sed_quantities``,
    # not the orchestrator's energy-balance ``L_ir`` derived key;
    # the two agree when the wavelength grid extends to FIR but
    # differ on UV/optical-only grids (where the IR window is empty
    # and the energy-balance value lives outside the SED).
    l_tir = compute_l_tir(sed, wave)

    # UV / break diagnostics, pull from the legacy helpers, which
    # take ``(sed, wave)`` arrays directly.
    fuv = compute_fuv_flux(sed, wave)
    nuv = compute_nuv_flux(sed, wave)

    # IRX against the monochromatic 1600 A anchor (Meurer+99), the same
    # definition as the ``irx`` property. This used to read
    # ``compute_irx(l_tir, fuv * 2.998e15 / 1500.0)``, the speed of light 1000x
    # too small in [A/s], inflating IRX by exactly 3 dex. ``C_AA`` was already
    # imported in this very function. See #1131; the band-averaged FUV variant is
    # published separately as ``irx_fuv``.
    # The UV anchor is passed in the log domain: nu*L_nu(1600 A) is ~5e42 erg/s
    # and is not float32-representable at all, so the linear signature returned
    # NaN there for an IRX of order -0.8 dex (#1837).
    irx = compute_irx(l_tir, log_l_uv_erg=compute_log_uv_luminosity_1600(sed, wave))

    # Pre-dust stellar SED reconstructed from the per-age cube
    # ``lnu_age``, which StellarSEDComponent publishes before
    # DustSEDComponent overwrites ``sed_intrinsic``. If no per-age
    # cube is present (chain has no stellar component), fall back to
    # NaN.
    from tengri.utils.conversions import log_z_abs_to_logzsol as _log_z_abs_to_logzsol

    nan_scalar = jnp.asarray(jnp.nan)
    if "lnu_age" in derived:
        sed_stellar_intrinsic = jnp.sum(jnp.asarray(derived["lnu_age"]), axis=0)
        if getattr(state, "sed_unit_log10", 0.0) != 0.0:
            sed_stellar_intrinsic = sed_stellar_intrinsic * 2.0**100
        fuv_intrinsic = compute_fuv_flux(sed_stellar_intrinsic, wave)
        nuv_intrinsic = compute_nuv_flux(sed_stellar_intrinsic, wave)
    else:
        fuv_intrinsic = nan_scalar
        nuv_intrinsic = nan_scalar

    # Luminosity-weighted age and metallicity. Stellar publishes
    # ``L_age`` (bolometric luminosity per SSP age bin, erg/s) and
    # ``ssp_ages_yr`` (n_age,). For metallicity we use the SFH-grid
    # log_metallicity_history evaluated at each SSP age via linear
    # interpolation, the metallicity ramp is monotonic in lookback
    # time so this is sound for the supported (delta, ramp) modes.
    #
    # The weights are used only inside ``sum(x*w)/sum(w)``, so any common
    # factor cancels exactly. Normalizing by the peak bin keeps every weight in
    # [0, 1]: raw ``L_age`` peaks at ~3.3e42 erg/s, so 85 of 93 bins were
    # ``inf`` in float32 and ``ssp_ages_yr * L_age`` overflowed a second time on
    # top (~1e10 x). Both weighted means are of order 1 (#1837).
    if "L_age" in derived and "ssp_ages_yr" in derived:
        ssp_ages_yr = jnp.asarray(derived["ssp_ages_yr"])
        L_age = derived_weights_peak_relative(derived, "L_age", "log_L_age")
        lw_age_yr = weighted_mean_or_nan(ssp_ages_yr, L_age)
        lw_age_gyr = lw_age_yr / 1e9
        if "log_metallicity_history" in derived and "sfh_grid_lbt_yr" in derived:
            lz_per_ssp = jnp.interp(
                ssp_ages_yr,
                jnp.asarray(derived["sfh_grid_lbt_yr"]),
                jnp.asarray(derived["log_metallicity_history"]),
            )
            # Absolute log10(Z) on the grid → log10(Z/Zsun) on the way out;
            # mirrors ``_luminosity_weighted_metallicity_fn``.
            lw_z = _log_z_abs_to_logzsol(weighted_mean_or_nan(lz_per_ssp, L_age))
        else:
            lw_z = nan_scalar
    else:
        lw_age_gyr = nan_scalar
        lw_z = nan_scalar

    return SEDQuantities(
        l_bol=l_bol,
        l_tir=l_tir,
        l_dust_absorbed=l_dust_absorbed,
        irx=irx,
        uv_slope_beta=compute_uv_slope_beta(sed, wave),
        dn4000=compute_dn4000(sed, wave),
        balmer_break=compute_balmer_break(sed, wave),
        m_uv=compute_m_uv(sed, wave),
        fuv_flux=fuv,
        nuv_flux=nuv,
        fuv_flux_intrinsic=fuv_intrinsic,
        nuv_flux_intrinsic=nuv_intrinsic,
        rest_uv_color=compute_rest_uv_color(sed, wave),
        luminosity_weighted_age_gyr=lw_age_gyr,
        luminosity_weighted_metallicity=lw_z,
    )


def state_to_radio_quantities(state: Any) -> RadioQuantities:
    """Convert :class:`ForwardState` → :class:`RadioQuantities`.

    Reads ``state.derived["sed_radio"]`` (the radio-component-published
    SED in erg/s/Hz on the rest-frame wave grid) and interpolates at
    21 cm (= 1.4 GHz) to populate ``l_1p4ghz``. Thermal / non-thermal
    split uses the published ``log_nion`` and the log-domain
    :func:`tengri.utils.sed_quantities.compute_l_radio_thermal_from_log_qh`.

    Returns
    -------
    RadioQuantities
        ``l_1p4ghz``, ``l_thermal``, ``l_nonthermal``, ``q_ir``.

    Notes
    -----
    Returns ``NaN`` fields when the chain did not include
    :class:`RadioSEDComponent` (no ``L_radio`` published).
    """
    from tengri.forward._physical_state import publish_physical_state
    from tengri.utils.sed_quantities import (
        compute_l_radio_thermal_from_log_qh,
        compute_q_ir,
        derived_luminosity_lsun,
    )

    # A state still in the float32 SED unit would read L_1.4GHz 2**100 too small (#1388).
    state = publish_physical_state(state)
    derived = state.derived
    nan_scalar = jnp.asarray(jnp.nan)
    if "sed_radio" not in derived:
        return RadioQuantities(
            l_1p4ghz=nan_scalar,
            l_thermal=nan_scalar,
            l_nonthermal=nan_scalar,
            q_ir=nan_scalar,
        )
    from tengri.utils.physics_constants import WAVE_1P4GHZ_AA

    L_radio = jnp.asarray(derived["sed_radio"])  # erg/s/Hz on rest-frame wave grid
    wave = state.wave
    # 1.400 GHz continuum wavelength (FIR-radio correlation standard; Bell 2003,
    # Delvecchio+2021; NVSS surveys). NOT the 21 cm HI line (1.4204 GHz).
    l_1p4ghz = jnp.interp(WAVE_1P4GHZ_AA, wave, L_radio)

    log_nion = jnp.asarray(derived["log_nion"])
    l_thermal = compute_l_radio_thermal_from_log_qh(log_nion)
    l_nonthermal = l_1p4ghz - l_thermal

    # Same seam as ``l_dust_absorbed``: the linear ``L_ir`` is ~3.6e43 erg/s and
    # is ``inf`` in float32, while q_IR is a dex ratio of order 2 (#1837).
    l_tir_lsun = derived_luminosity_lsun(derived, "L_ir", "log_L_ir")
    q_ir = compute_q_ir(l_tir_lsun, l_1p4ghz)

    return RadioQuantities(
        l_1p4ghz=l_1p4ghz,
        l_thermal=l_thermal,
        l_nonthermal=l_nonthermal,
        q_ir=q_ir,
    )


def state_to_xray_quantities(state: Any) -> XRayQuantities:
    """Convert :class:`ForwardState` → :class:`XRayQuantities`.

    Reads the 2-10 keV luminosities the X-ray component publishes for the terms
    it emits (``log_L_x_xrb_2_10`` for HMXB + LMXB, ``log_L_x_agn_2_10`` for the
    corona), staying in the log domain throughout and converting to Lsun with
    one ``pow10`` -- the same float32-safe route the ``xray`` property group
    uses (#1206 §B), so the two stay bit-equal and both describe the emitted
    spectrum.

    Returns
    -------
    XRayQuantities
        ``l_x_xrb``, ``l_x_agn``, ``l_x_total`` [Lsun].
    """
    from tengri.utils.scale import LN10, pow10
    from tengri.utils.sed_quantities import LOG10_L_SUN

    derived = state.derived
    if "log_L_x_xrb_2_10" not in derived:
        from tengri.config.exceptions import ConfigError

        raise ConfigError(
            "X-ray quantities need the X-ray component, which this model does not "
            "carry: build it with `xray={'type': 'yang20'}` (or 'lopez24')."
        )
    log_l_x_xrb = jnp.asarray(derived["log_L_x_xrb_2_10"])
    log_l_x_agn = jnp.asarray(derived["log_L_x_agn_2_10"])

    from jax.scipy.special import logsumexp

    stacked = jnp.stack(jnp.broadcast_arrays(log_l_x_xrb, log_l_x_agn))
    log_l_x_total = logsumexp(LN10 * stacked, axis=0) / LN10

    return XRayQuantities(
        l_x_xrb=pow10(log_l_x_xrb - LOG10_L_SUN),
        l_x_agn=pow10(log_l_x_agn - LOG10_L_SUN),
        l_x_total=pow10(log_l_x_total - LOG10_L_SUN),
    )


def state_to_ionizing_quantities(state: Any) -> IonizingQuantities:
    """Convert :class:`ForwardState` → :class:`IonizingQuantities`.

    Computes ``xi_ion`` from ``log_nion`` using the log-domain helper for
    float32 safety. ``q_h`` (linear photons/s) was retired with no alias
    (#1206 §C); read ``log_q_h`` from
    :func:`~tengri.forward.sed_model.SEDModel.predict_properties` instead.

    Returns
    -------
    IonizingQuantities
        ``xi_ion``.
    """
    from tengri.forward._physical_state import publish_physical_state
    from tengri.utils.sed_quantities import compute_xi_ion_from_log_qh

    # xi_ion is a log-domain ratio of ``log_nion`` (physical) to the FUV L_nu: it needs the
    # physical SED, not the float32 hat (#1388).
    state = publish_physical_state(state)
    derived = state.derived
    nan_scalar = jnp.asarray(jnp.nan)

    sed = state.sed_intrinsic
    if sed is None:
        xi_ion = nan_scalar
    else:
        log_nion = jnp.asarray(derived["log_nion"])
        xi_ion = compute_xi_ion_from_log_qh(log_nion, sed, state.wave)

    return IonizingQuantities(xi_ion=xi_ion)


def state_to_sed_components(state: Any) -> dict:
    r"""Convert :class:`ForwardState` → per-component SED decomposition.

    Reads the per-component SED arrays every adapter publishes into
    ``state.derived`` under the ADR-0009 typed contract, the single
    source both :attr:`Prediction.sed.components
    <tengri.forward.prediction.SEDProperties.components>` and
    :meth:`Posterior.sed_components
    <tengri.inference.posterior.Posterior.sed_components>` decompose from.

    Parameters
    ----------
    state : ForwardState
        Output of :func:`run_components` on any component chain
        (missing components decompose to zeros).

    Returns
    -------
    dict
        ``wavelength`` (rest-frame grid [Angstrom], shape ``(n_wave,)``),
        plus per-component rest-frame :math:`L_\nu` [erg/s/Hz], each of
        shape ``(n_wave,)``:

        - ``sed_total``: accumulated post-chain total
          (``state.sed_intrinsic`` after every adapter ran);
        - ``sed_intrinsic``: stellar pre-attenuation,
          ``sum(lnu_age, axis=0)``;
        - ``sed_attenuated``: stellar post-attenuation
          (``sed_dust_attenuated``; without dust, the starlight left
          after the gas absorbs ionizing photons);
        - ``sed_nebular``, ``sed_shock``, ``sed_dust_ir``, ``sed_agn``,
          ``sed_molecular`` (H2 lines), ``sed_radio``, ``sed_xray``, each
          component's own published contribution (zeros when the component
          is absent). Nebular and shock light are given as they enter the
          SED, behind the dust screen where one applies.
        - ``sed_agn_disc``, ``sed_agn_torus``, ``sed_agn_lines``
          (nlr + blr + feii), ``sed_agn_polar``: the composable AGN
          runner's own per-sub-block rest-frame SEDs (task13,
          NAMING_CONTRACT §4b.5), summing exactly to ``sed_agn``. Zeros
          when the AGN component is absent OR uses a non-composable
          (monolithic) model, which has no separate sub-blocks to
          decompose.
        - ``sed_agn_lines_attenuated``: the AGN line light as it enters the
          SED (after the AGN's own screen and any host ``agn_screen``),
          the part of ``sed_agn`` the spectrum projection broadens with the
          instrument kernel alone (#2565); present for every AGN variant
          (zeros without lines), zeros when no AGN component is present.

    Notes
    -----
    **JIT-compatible**: yes, pure reads of published arrays with
    ``jnp`` fallbacks; no Python branching on traced values.
    """
    derived = state.derived
    wave = jnp.asarray(state.wave)
    zeros = jnp.zeros(wave.shape[0])

    # Stellar pre-attenuation: sum the per-age cube. Always present
    # because StellarSEDComponent is mandatory in every chain.
    lnu_age = derived["lnu_age"]
    sed_intrinsic_stellar = jnp.sum(jnp.asarray(lnu_age), axis=0)

    # Stellar post-attenuation. ``sed_dust_attenuated`` is the canonical
    # key (DustSEDComponent). When no dust adapter ran, only the gas removes
    # starlight: the ionizing photons the nebular component reprocessed.
    sed_attenuated_stellar = jnp.asarray(
        derived.get(
            "sed_dust_attenuated",
            sed_intrinsic_stellar * derived.get("lyc_transmission", 1.0),
        )
    )

    result = {
        "wavelength": wave,
        "sed_total": jnp.asarray(state.sed_intrinsic)
        if state.sed_intrinsic is not None
        else zeros,
        "sed_attenuated": sed_attenuated_stellar,
        "sed_intrinsic": sed_intrinsic_stellar,
        "sed_nebular": jnp.asarray(derived.get("sed_nebular", zeros)),
        "sed_shock": jnp.asarray(
            derived.get("sed_shock_attenuated", derived.get("sed_shock", zeros))
        ),
        "sed_dust_ir": jnp.asarray(derived.get("sed_dust_ir", zeros)),
        "sed_agn": jnp.asarray(derived.get("sed_agn", zeros)),
        "sed_agn_disc": jnp.asarray(derived.get("sed_agn_disc", zeros)),
        "sed_agn_torus": jnp.asarray(derived.get("sed_agn_torus", zeros)),
        "sed_agn_lines": jnp.asarray(derived.get("sed_agn_lines", zeros)),
        "sed_agn_lines_attenuated": jnp.asarray(derived.get("sed_agn_lines_attenuated", zeros)),
        "sed_agn_polar": jnp.asarray(derived.get("sed_agn_polar", zeros)),
        "sed_molecular": jnp.asarray(derived.get("sed_molecular", zeros)),
        "sed_radio": jnp.asarray(derived.get("sed_radio", zeros)),
        "sed_xray": jnp.asarray(derived.get("sed_xray", zeros)),
    }
    if getattr(state, "sed_unit_log10", 0.0) != 0.0:
        result = {
            key: value if key == "wavelength" else value * 2.0**100
            for key, value in result.items()
        }
    return result


def state_to_emission_lines(state: Any):
    """Convert :class:`ForwardState` → :class:`EmissionLines`.

    Reads the discrete line catalog
    ``state.derived["line_waves"]`` / ``state.derived["line_lums"]``
    published by :class:`NebularSEDComponent` (when the active backend is
    Cue or CloudyGrid) and extracts the 11 headline survey-diagnostic
    lines via the legacy nearest-wavelength matcher
    :func:`tengri.utils.sed_quantities.extract_line_luminosity`. The full
    backend catalog (~138 species for Cue; the CLOUDY/CB19/MAPPINGS grids
    carry far fewer) is also exposed via
    ``all_waves`` / ``all_lums`` for downstream lookups of species the
    headline NamedTuple does not name explicitly (HeII 1640, HeI 10830,
    [O III] 4363, ...).

    Dust attenuation: this helper returns the *intrinsic* line luminosities;
    it does not attenuate them. ``SEDModel.predict_emission_lines`` applies
    the dust screen afterward, via ``SEDModel._attenuate_line_catalog`` (which
    dispatches to the configured dust component's own
    ``attenuate_line_catalog``, #2223) when the chain published no
    already-attenuated catalog. Direct callers of this helper wanting
    observed values should go through ``model.predict_emission_lines``
    rather than reddening ``all_lums`` by hand.

    Returns
    -------
    EmissionLines
        Headline scalars (``halpha``, ``hbeta``, ``oiii_5007``, ...) plus
        the full ``all_waves`` / ``all_lums`` arrays, all in **[erg/s]**,
        passed through unconverted from ``state.derived["line_lums"]``, whose
        ``DerivedKey`` declares that unit and which
        :meth:`~tengri.forward.sed_model.SEDModel.predict_line_fluxes` consumes
        as such.

        This said "Lsun" until #1559. It was wrong then too, the bridge has
        never converted anything, and it was the documentation three backends
        were written against, which is how they came to publish [Lsun] into an
        [erg/s] key and emit line fluxes a factor 3.839e33 too faint.

    Raises
    ------
    ValueError
        If ``log_line_lums`` is not published and a line luminosity is +inf
        (float32 overflow in erg/s); rerun in float64 (JAX_ENABLE_X64=1).
        When ``log_line_lums`` is published this stays finite and no error
        is raised.

    Notes
    -----
    The overflow check runs only on concrete values: under
    ``jax.jit`` or ``jax.vmap`` tracing nothing is raised and the overflow
    comes back as inf.

    Returns all-NaN headlines and empty ``all_*`` arrays when the
    chain's nebular backend did not publish a line catalog (BakedIn:
    emission baked into SSP grid; shock: publishes a continuous line
    SED, not a discrete list). For those cases callers should query
    ``state.derived["sed_nebular"]`` and perform their own narrow-band
    integration.
    """
    from tengri.forward.prediction import EmissionLines, _refuse_line_overflow
    from tengri.utils.sed_quantities import KEY_LINES, extract_line_luminosity

    derived = state.derived
    nan_scalar = jnp.asarray(jnp.nan)
    empty = jnp.asarray([], dtype=jnp.float64)
    if "line_waves" not in derived or "line_lums" not in derived:
        # No discrete catalog published. Return all-NaN + empty all_*.
        kw = {
            k: nan_scalar
            for k in EmissionLines._fields
            if k not in ("all_waves", "all_lums", "all_log_lums")
        }
        return EmissionLines(all_waves=empty, all_lums=empty, all_log_lums=empty, **kw)

    line_waves = jnp.asarray(derived["line_waves"])
    line_lums = jnp.asarray(derived["line_lums"])
    log_lums = derived.get("log_line_lums")
    if log_lums is None:
        _refuse_line_overflow(line_lums, advice="run in float64 (JAX_ENABLE_X64=1)")
        log_lums = jnp.log10(line_lums)
    else:
        log_lums = jnp.asarray(log_lums)

    return EmissionLines(
        lya=extract_line_luminosity(line_waves, line_lums, KEY_LINES["lya"]),
        civ_1549=extract_line_luminosity(line_waves, line_lums, KEY_LINES["civ_1549"]),
        oii=extract_line_luminosity(line_waves, line_lums, KEY_LINES["oii"]),
        hbeta=extract_line_luminosity(line_waves, line_lums, KEY_LINES["hbeta"]),
        oiii_4959=extract_line_luminosity(line_waves, line_lums, KEY_LINES["oiii_4959"]),
        oiii_5007=extract_line_luminosity(line_waves, line_lums, KEY_LINES["oiii_5007"]),
        nii_6548=extract_line_luminosity(line_waves, line_lums, KEY_LINES["nii_6548"]),
        halpha=extract_line_luminosity(line_waves, line_lums, KEY_LINES["halpha"]),
        nii_6584=extract_line_luminosity(line_waves, line_lums, KEY_LINES["nii_6584"]),
        sii_6717=extract_line_luminosity(line_waves, line_lums, KEY_LINES["sii_6717"]),
        sii_6731=extract_line_luminosity(line_waves, line_lums, KEY_LINES["sii_6731"]),
        all_waves=line_waves,
        all_lums=line_lums,
        all_log_lums=log_lums,
    )


#: Declared dust-emission outputs published by dust emission backends but not
#: yet in the property catalog (#3144): key -> (units, doc).
#: ``log_L_ir_emergent`` is published only when ``dust_emission={'diffuse_screen': True}``;
#: ``L_ir_emission`` and ``dust_umean`` only by backends that declare them in their
#: ``outputs``.
_PUBLISHED_DUST_EMISSION_PROPERTIES = {
    "log_L_ir_emergent": (
        "dex",
        "log10 of the IR luminosity escaping the diffuse dust screen [dex re erg/s]",
    ),
    "L_ir_emission": (
        "erg/s",
        "IR luminosity re-emitted by the dust template [erg/s]",
    ),
    "dust_umean": (
        "",
        "mean starlight intensity <U> heating the dust, in units of the local "
        "ISRF [dimensionless]",
    ),
}


def _declares_output(component, key: str) -> bool:
    """Whether a chain component declares ``key`` among its cross-component outputs."""
    return key in {d.name for d in getattr(component, "_outputs_tuple", ())}


def _is_diffuse_screen(component) -> bool:
    """Whether the dust emission component applies the single-pass diffuse screen."""
    return bool(getattr(component, "diffuse_screen", False))


# Register dust emission properties in the property catalog (#3144)
# This runs after all component modules are imported, avoiding circular imports.
# Registered once under the ``dust_emission`` group name, which is the name the
# dust emission component carries in the forward chain whatever backend type is
# selected (the registry type name would not match the chain component name).
def _register_dust_emission_properties() -> None:
    from tengri.forward.properties import Property, register_properties

    predicates = {
        "log_L_ir_emergent": lambda c: (
            _declares_output(c, "log_L_ir_emergent") and _is_diffuse_screen(c)
        ),
        "L_ir_emission": lambda c: _declares_output(c, "L_ir_emission"),
        "dust_umean": lambda c: _declares_output(c, "dust_umean"),
    }

    register_properties(
        "dust_emission",
        {
            key: Property(
                units=units,
                group="dust_emission",
                doc=doc,
                fn=_published_scalar(key),
                available=predicates[key],
            )
            for key, (units, doc) in _PUBLISHED_DUST_EMISSION_PROPERTIES.items()
        },
    )


_register_dust_emission_properties()
