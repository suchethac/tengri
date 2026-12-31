# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Suchetha Cooray
# Parameter-transform conventions follow Prospector (Johnson et al. 2021)

"""Nested-dict model builder for parameter specification.

Provides a Bagpipes-style nested-dictionary interface to the Parameters
class. Instead of flat kwargs (e.g., ``sfh_dpl_alpha=..., sfh_dpl_beta=...``),
users can organize parameters into semantic groups::

    from tengri.parameters import parse_groups, FREE, Fixed, DEFAULT

    params = parse_groups(
        sfh={"type": "dpl", "all_params": FREE, "beta": 0.5},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        dust_emission={"type": "dale2014"},
        neb={"type": "cue"},
        redshift=FREE,
    )

The parser translates group structure and parameter overrides into a
canonical Parameters object via a two-pass algorithm:

**Pass 1** (structural translation): Map group names and type values to
model configuration kwargs (e.g., ``sfh['type'] = 'dpl'`` → ``mean_sfh_type='dpl'``).

**Pass 2** (parameter resolution): Declare a structural Parameters, then
for each declared parameter, decide its final prior/value by:

1. Checking for per-parameter override in the user's group dict.
2. Checking for a wildcard directive ('all_params': FREE / Fixed(DEFAULT)).
3. Using the registry's default (fixed at median for free defaults).

Parameters
----------
**kwargs : keyword arguments
    Model configuration. Keys are either group names (sfh, dust, neb, etc.),
    top-level settings (redshift, apply_igm), or both.

Returns
-------
Parameters
    A fully resolved Parameters object ready for use with SEDModel.

Raises
------
ValueError
    If unknown group key, unknown type value, or unknown sub-key is provided.

Navigation
----------
This file stays one module by design; use the ``# ── <section> ──``
marker lines to jump. In order:

- registry loading helpers and ``_valid_*_types()`` menus
- ``Constants``
- ``Main API``: ``parse_groups()``
- ``Internal helpers``: one ``_translate_<group>()`` per group (sfh,
  dust_attenuation, dust_emission, neb, shock, igm, radio, foreground, xray, agn),
  plus _translate_dust_retired for the old dust= form, then key validation and
  per-parameter resolution
- ``Inverse: Parameters to nested-dict form``: ``parameters_to_groups()``

Notes
-----
**Not JAX-traced**: Like Parameters itself, parse_groups is a pure Python
translator and cannot be called inside a JAX gradient tape.

**Wildcard semantics**: The 'all_params' key in a group dict applies a default
(FREE or Fixed(DEFAULT)) to all parameters in that group not explicitly
overridden. 'all_params' is the only accepted user-facing spelling; '*' is an
internal key the normalizer rewrites to, not a user input synonym.

**Sentinels**: FREE and DEFAULT are singleton objects that preserve identity
across copy and pickle operations.

References
----------
.. [1] Bagpipes model builder (Carnall et al., 2018, arXiv:1712.04452).

Examples
--------
>>> from tengri.parameters import parse_groups, FREE
>>> from tengri.parameters import Uniform
>>> params = parse_groups(
...     sfh={"type": "dpl", "all_params": FREE, "alpha": Uniform(0.5, 3.0)},
...     redshift=0.1,
... )
>>> "sfh_dpl_alpha" in params.free_params
True
"""

from __future__ import annotations

import difflib
import warnings
from collections.abc import Callable, Iterable, Mapping
from functools import cache, lru_cache
from typing import NamedTuple

from tengri.components.dust.foreground import FOREGROUND_LAWS
from tengri.components.dust.laws._registry import refuse_diffuse_only_law
from tengri.components.nebular._balmer_series import BALMER_SERIES_N_MAX_DEFAULT
from tengri.components.nebular.ionizing_spectrum import IONIZING_COMBINE_DEFAULT
from tengri.config.exceptions import (
    AdvisoryWarning,
    ConfigError,
    DefaultFixedParametersWarning,
    FreeRedshiftOnsetCeilingWarning,
    ParameterError,
    WildcardPartialFreeWarning,
    warn_measured,
)
from tengri.parameters._builders import _resolve_lazy_bucket
from tengri.parameters._dust_keys import (
    _SCREEN_DEFAULTS,
    DUST_TYPES_WITH_AGE_SPLIT,
    DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN,
    OVERRIDE_STEMS,
    SCREEN_SOURCES,
    SCREENS,
    full_to_short,
    normalize_dust_group_keys,
    per_screen_keys,
    reject_own_screen_keys,
    resolve_screen_choices,
    screen_keys,
    short_to_full,
    split_screen_suffix,
    validate_shape_requests,
)

# Re-exported so `parameters.groups.<name>` keeps resolving for every caller
# and test that already imports these from here (R35 moved the definitions to
# their own module; the import paths are unchanged).
from tengri.parameters.agn_ownership import (  # noqa: F401
    _AGN_CATEGORY_WIDE_COMPANION_PARAMS,
    _AGN_CONSUMES_CATEGORY,
    _AGN_IR_FRAC_LEGACY_SPELLINGS,
    _AGN_IR_FRAC_SPELLINGS,
    _AGN_PARTITION,
    _AGN_SUBBLOCK_COMPANION_KEY,
    _TORUS_REGISTRY_ALLOWED_DEVIATIONS,
    _agn_param_group,
    _agn_subblock_companion_params,
    _agn_subblock_declared_params,
    _fracagn_value_is_active,
    agn_cross_category_claims,
    check_agn_torus_registry_agreement,
    cigale_spelling_hint,
)
from tengri.parameters.opening_angle import RETIRED_OPENING_ANGLE
from tengri.parameters.parameters import CUE_FULL_CATALOG_DEFAULT, Parameters
from tengri.parameters.priors import (
    Distribution,
    Fixed,
    IsotropicInclination,
    Uniform,
    _is_default_fixed,
)
from tengri.parameters.sentinels import (
    DEFAULT,
    FREE,
    WILDCARD_ALIAS,
    WILDCARD_ALIAS_OTHER,
    WILDCARD_KEY,
    _Sentinel,
)
from tengri.parameters.timing import check_free_gyr_alias

__all__ = ["parameters_to_groups", "parse_groups"]


# Canonical fixed-default values that override the prior-midpoint rule
# (``registry_default.unstandardize(0.0)``) used by the wildcard-Fixed(DEFAULT)
# resolver. The midpoint is rarely what the user actually wants for a
# default: e.g. ``Uniform(-2.0, 0.2)`` for ``met_logzsol`` gives -0.9,
# which silently injected a ~0.85 dex Z offset in CIGALE comparisons
# (#412). Conventions here are chosen to match the canonical
# external-library defaults (FSPS / Bagpipes / Prospector).
_CANONICAL_FIXED_DEFAULTS: dict[str, float] = {
    # met_logzsol = log10(Z/Z⊙); 0.0 = solar; matches FSPS ``logzsol=0.0``
    # and Bagpipes ``metallicity=1.0 Z⊙``.
    "met_logzsol": 0.0,
    "met_logzsol_0": 0.0,
    "met_logzsol_final": 0.0,
    "met_logzsol_old": 0.0,
    "met_logzsol_young": 0.0,
    "met_logzsol_burst": 0.0,
    # Lognormal metallicity-scatter sigma [dex] (#506). Pinned to the historical
    # fixed ``config.lgmet_scatter`` (0.1) so ``*: Fixed(DEFAULT)`` delta models are
    # byte-unchanged; free it to fit the MDF width.
    "met_logzsol_scatter": 0.1,
}


_ALPHA_FE_PARAM = "met_alpha_fe"


#: The [alpha/Fe] parameters: the scalar and the per-age pair (#2250). Each is Fixed(0) by
#: default on every grid (owner ruling 2026-11-14); an explicit prior is honored and checked
#: against the grid's nodes.
_ALPHA_FE_PARAMS = ("met_alpha_fe", "met_alpha_fe_old", "met_alpha_fe_young")


def _alpha_fe_grid_hint(ssp_data, short_name: str = "alpha_fe") -> str:
    """Name the grid's [alpha/Fe] node range for a refusal, or ``""`` on a 3D grid."""
    import numpy as np

    from tengri.components.stellar.sps.dsps_wrapper import has_alpha_grid

    if ssp_data is None or not has_alpha_grid(ssp_data):
        return ""
    nodes = np.asarray(ssp_data.ssp_alpha_fe, dtype=float)
    return (
        f" For this grid: {short_name}: Uniform({nodes.min():g}, {nodes.max():g}), "
        "its [alpha/Fe] node range."
    )


def _check_alpha_fe_explicit_prior(resolved: dict, provenance: dict[str, str], ssp_data) -> None:
    """Refuse an explicit [alpha/Fe] prior that misses the grid; warn if it overhangs.

    Covers ``met_alpha_fe`` and the per-age pair ``met_alpha_fe_old`` / ``_young``.

    An explicit prior is always honored. A prior with no overlap with the grid's
    [alpha/Fe] nodes is refused by name; one that extends past them is kept and
    warned about once with :class:`GridSupportWarning`, naming the nodes.
    """
    import numpy as np

    from tengri.components.stellar.sps.dsps_wrapper import has_alpha_grid
    from tengri.config.exceptions import GridSupportWarning

    if ssp_data is None or not has_alpha_grid(ssp_data):
        return
    nodes = np.asarray(ssp_data.ssp_alpha_fe, dtype=float)
    g_lo, g_hi = float(nodes.min()), float(nodes.max())
    for name in _ALPHA_FE_PARAMS:
        dist = resolved.get(name)
        if dist is None or provenance.get(name) != "user_prior":
            continue
        d_lo, d_hi = dist.bounds
        if d_hi < g_lo or d_lo > g_hi:
            raise ParameterError(
                f"{name}: the prior Uniform({d_lo:g}, {d_hi:g}) does not overlap "
                f"the [alpha/Fe] nodes of the SSP grid ({g_lo:g}..{g_hi:g}), so every draw "
                "would be clipped onto an edge node. Choose a range inside the grid."
            )
        if d_lo < g_lo or d_hi > g_hi:
            warnings.warn(
                f"{name}: the prior Uniform({d_lo:g}, {d_hi:g}) extends past the "
                f"[alpha/Fe] nodes of the SSP grid ({g_lo:g}..{g_hi:g}); the part outside "
                "is clipped onto the edge nodes, so the prior mass there has no effect on "
                "the SED.",
                GridSupportWarning,
                stacklevel=3,
            )


def _expand_free(param_name: str, registry_default: Distribution) -> Distribution:
    """Resolve ``FREE`` for one parameter: its declared range, else the default.

    ``FREE`` used to resolve straight to ``registry_default``. For the ~half of
    the registry whose default is a ``Fixed`` scalar that silently freed
    nothing; the fit then ran with that physics pinned while the caller
    believed it was being sampled (#1264).

    Now a parameter may declare ``free_prior``: the admissible range to open up
    when asked to be free, normally the same range ``bound_check`` enforces.
    When it does, ``FREE`` genuinely frees. When it does not, this returns the
    Fixed default unchanged and
    :func:`_check_wildcard_freed_something` says so rather than pretending it
    worked; refusing outright when the group freed nothing, and warning with
    :class:`WildcardPartialFreeWarning` when it freed only a subset.

    Parameters
    ----------
    param_name : str
        Canonical (fully-prefixed) parameter name, e.g. ``"neb_logU"``.
    registry_default : Distribution
        The parameter's registry default.

    Returns
    -------
    Distribution
        ``free_prior`` when one is declared and the default is Fixed;
        otherwise ``registry_default`` unchanged.
    """
    if not registry_default.is_fixed:
        # Already free: FREE means "leave the registry's range alone".
        return registry_default
    # Local import: registry imports parse_groups (for recipe introspection),
    # so a module-level import here would close the cycle.
    from tengri.parameters.registry import registry

    record = registry().get(param_name)
    free_prior = getattr(record, "free_prior", None) if record is not None else None
    if record is None:
        free_prior = _eline_group_free_prior(param_name)
    return free_prior if free_prior is not None else registry_default


def _eline_group_free_prior(param_name: str) -> Distribution | None:
    """Free prior of a named kinematic group's width or offset, else ``None``.

    The group names come from the observation, so these parameters are declared
    per model by ``eline_group_params`` and are absent from the static registry.
    """
    for stem in ("eline_sigma_kms_", "eline_delta_v_kms_"):
        if param_name.startswith(stem):
            from tengri.components.nebular._params import eline_group_params

            for decl in eline_group_params(param_name[len(stem) :]):
                if decl.name == param_name:
                    return decl.free_prior
    return None


def _torus_has_opening_angle(structural_params) -> bool:
    """Whether the build's torus, or its self-contained AGN model, takes ``agn_oa_deg``."""
    from tengri.parameters.opening_angle import opening_default

    return opening_default(_opening_owner_of(structural_params)) is not None


def _opening_only_moves_edge(structural_params) -> bool:
    """Whether ``agn_oa_deg`` acts only as a step in this build, so a wildcard pins it (#4093)."""
    from tengri.parameters.opening_angle import opening_only_moves_edge

    return opening_only_moves_edge(
        _opening_owner_of(structural_params),
        getattr(structural_params, "agn_disc_block", None),
        getattr(structural_params, "agn_attenuation_block", None),
    )


def _opening_owner_of(structural_params) -> str | None:
    """The torus block, or the self-contained AGN model, whose opening angle the build reads."""
    from tengri.parameters.opening_angle import opening_owner

    return opening_owner(
        getattr(structural_params, "agn_model", None),
        getattr(structural_params, "agn_torus_block", "none"),
        getattr(structural_params, "agn_disc_block", "none"),
    )


def _default_fixed_value(param_name: str, registry_default: Distribution) -> float:
    """Pick the fixed value used when wildcard-Fixed(DEFAULT) collapses a free param.

    Resolution order:
    1. ``_CANONICAL_FIXED_DEFAULTS``: hand-curated per-name override for
       parameters whose name carries CIGALE / FSPS / Bagpipes conventions
       that take precedence over a generic prior default (e.g. ``met_logzsol``
       across the several stellar metallicity models).
    2. ``registry_default.default``: the per-declaration default set on the
       ``Distribution`` itself via #478 (``Uniform(lo, hi, default=...)``).
    3. ``ParameterDefaultMissingError``: every declared free parameter must
       carry one of the above. The pre-#478 fallback to
       ``registry_default.unstandardize(0.0)`` (the prior midpoint) is gone:
       for symmetric ranges the midpoint often coincided with the physical
       default (``Uniform(-2, 2)`` → 0.0 = solar for ``gas_logno``) but for
       skewed ranges it silently injected non-physical values (``Uniform(0, 5)``
       for ``gas_logn = log10(n_H/cm^-3)`` → 2.5 = 316 cm⁻³, three times the
       CIGALE-canonical 100 cm⁻³). Forcing an explicit default at the
       declaration site eliminates that class of silent footgun.
    """
    if param_name in _CANONICAL_FIXED_DEFAULTS:
        return _CANONICAL_FIXED_DEFAULTS[param_name]
    if registry_default.default is not None:
        return float(registry_default.default)
    # Defense-in-depth: the contract test
    # ``tests/contract/test_param_defaults.py`` enforces every declared
    # parameter carries an explicit ``default=``. If we get here it means
    # something slipped through (or the user constructed a Distribution by
    # hand without one). Warn loudly so the gap is visible in stderr / CI
    # logs, then fall back to the prior midpoint to keep introspection paths
    # (e.g. ``recipe_parameters`` invoked by ``builders/agn/atten.py`` at
    # import time) from crashing the whole package. The warning category is
    # ``UserWarning`` so it shows up by default; do not silence it without
    # adding the default at the declaration site.
    warn_measured(
        f"{param_name!r} has no curated default, so 'all_params': Fixed(DEFAULT) pins it at its "
        f"prior midpoint ({float(registry_default.unstandardize(0.0)):.4g}): "
        f"an arbitrary rather than physically motivated value. Pass an "
        f"explicit value for it in the group dict to silence this, or leave "
        f"it FREE. (Curating registry defaults is tracked in #1007.)",
        UserWarning,
        stacklevel=3,
        prior_midpoint=float(registry_default.unstandardize(0.0)),
    )
    return float(registry_default.unstandardize(0.0))


def _bare_default_error(param_name: str) -> ParameterError:
    """Build the error for a bare ``DEFAULT`` sentinel used as a parameter value.

    ``DEFAULT`` is only legal as the argument of ``Fixed(...)``. Used bare in
    a group dict (e.g. ``{"logzsol": DEFAULT}``, or as the ``'all_params'``
    wildcard, or as a top-level setting like ``redshift=DEFAULT``) it raises
    here rather than silently wrapping into ``Fixed(DEFAULT)`` on the
    caller's behalf: unlike ``FREE``/``Fixed(DEFAULT)``, ``DEFAULT`` alone is
    not a grammar directive.

    One message, reused everywhere a bare ``DEFAULT`` can appear, rather than
    several near-duplicate strings.
    """
    return ParameterError(
        f"{param_name!r}: bare DEFAULT is not a valid parameter value. "
        f"DEFAULT is only legal as the argument of Fixed(...); did you mean "
        f"Fixed(DEFAULT) (pin at the registry default)?"
    )


def _is_wildcard_disposition(x: object) -> bool:
    """Return True if ``x`` is a legal ``'all_params'``/``'*'`` disposition.

    True for ``FREE`` or an unresolved ``Fixed(DEFAULT)`` token.
    Always an explicit identity/type check, never ``x in (FREE, ...)``:
    ``Fixed`` is unhashable (no set membership), and tuple-``in`` falls back
    to ``==``, which is unnecessary to lean on when identity suffices.
    """
    return x is FREE or _is_default_fixed(x)


# Ensure SEDModelComponent subclasses are imported and registered.
# This populates _REGISTRY so the resolver can consult it.
def _ensure_registry_loaded() -> None:
    """Import all SEDModelComponent subclasses to populate _REGISTRY."""
    try:
        # Import key component modules to trigger __init_subclass__ registration
        import tengri.components.agn
        import tengri.components.dust
        import tengri.components.nebular
        import tengri.components.radio
        import tengri.components.xray

        # Force use of imports so they're not removed as unused
        _ = (
            tengri.components.agn,
            tengri.components.dust,
            tengri.components.nebular,
            tengri.components.radio,
            tengri.components.xray,
        )
    except ImportError:
        # If imports fail (missing dependencies), gracefully continue.
        # The registry just won't have those types available.
        pass


_ensure_registry_loaded()


# ── Constants ──────────────────────────────────────────────────────────────


#: Dust emission parameter names that belong to the 'dust.emission' subgroup.
_DUST_EMISSION_PARAM_NAMES = frozenset(_resolve_lazy_bucket("_DUST_EMISSION_PARAMS").keys())

#: Metallicity modes that accept a lookback-time bin ladder (met_bin_edges_log_yr).
_MET_LADDER_TYPES: tuple[str, ...] = ("bins", "bins_continuity")

#: Optional Cue nebular knobs beyond logU/logZ_gas: gas density / abundance
#: ratios (``gas_logn``, ``gas_logno``, ``gas_logco``) and the broken-power-law
#: ionizing-spectrum shape (``ionspec_index1..4``, ``ionspec_logLratio1..3``).
#: They carry ``None`` priors in the registry (registered only when the user
#: supplies them), so they are absent from a structural ``Parameters`` and the
#: partition. The nested-dict builder recognizes them as ``neb`` keys (when
#: ``type='cue'``) and forwards user-provided values to the flat constructor,
#: which registers them on demand (#653).
_OPTIONAL_NEB_PARAM_NAMES = frozenset(
    {
        *_resolve_lazy_bucket("_CUE_GAS_EXTRA_PARAMS").keys(),
        *_resolve_lazy_bucket("_CUE_IONSPEC_PARAMS").keys(),
    }
)


def _valid_sfh_types() -> frozenset[str]:
    """Return the set of accepted ``sfh.type`` values, derived from the registry.

    Mirrors ``SFH_REGISTRY.keys()`` minus
    :data:`~tengri.components.stellar.sfh.registry.UNVALIDATED_SFH_TYPES` so the
    dict-grammar validator and the auto-generated ``tengri.builders.sfh.*``
    factories share one source of truth (per ADR-0005 / ADR-0008) and only
    advertise SFHs that actually forward-model. Includes alias keys (``db``,
    ``dbp``) that point at the same spec. Looked up at call time so newly-
    registered SFHs (e.g. plugins) are picked up without re-importing.
    """
    from tengri.components.stellar.sfh.registry import (
        SFH_REGISTRY,
        UNVALIDATED_SFH_TYPES,
    )

    return frozenset(SFH_REGISTRY.keys()) - UNVALIDATED_SFH_TYPES


#: Valid dust model types.
_VALID_DUST_TYPES = {
    "two_component",
    "single_component",
    "wg00",
    "age_binned",
}

#: Valid ``shock={'type': ...}`` values. Named here rather than built inline
#: at the point of validation so :func:`tengri.list_shock_models` can derive
#: its menu from the very set the builder checks against; the menu and the
#: validator then cannot drift (the failure mode behind #1273 and #1276).
_VALID_SHOCK_TYPES = frozenset({"none", "mappings", "flury2025"})

#: Witt & Gordon (2000) structural selectors (dust_model="wg00", FSPS dust_type=3).
_WG00_DUST_CURVES = ("mw", "smc")
_WG00_GEOMETRIES = ("shell", "cloudy", "dusty")
_WG00_STRUCTURES = ("homogeneous", "clumpy")

#: Dust emission types that register lazily via ``register_*_tabulated``
#: helpers (template data loaded from HDF5 only on first call). These names
#: are valid even before any tabulated grid has been resolved, so they must
#: be unioned into the live ``DUST_EMISSION_MODELS`` view when the validator
#: builds its accepted set. Keeping them as a small, explicit constant
#: rather than introspecting the loader plumbing keeps the validator path
#: a pure function of static state.
_LAZY_DUST_EMISSION_TYPES = frozenset(
    {
        "dl07_tabulated",
        # AGNfitter-rX DH02_CE01 legacy cold-dust library: an engine-only
        # tabulated model registered lazily in DUST_EMISSION_MODELS (no
        # SEDModelComponent), so it is not discovered via the _REGISTRY
        # scan and must be declared here to be an accepted dust.emission type.
        "dh02_ce01",
    }
)


def _valid_dust_emission_types() -> frozenset[str]:
    """Return accepted ``dust.emission.type`` values, derived from the registry.

    Reads the ``_REGISTRY`` (populated by SEDModelComponent.__init_subclass__
    at import time) and returns names of all components whose ``outputs`` include
    ``"sed_dust_ir"``. This automatically picks up all dust emission components
    (modified_blackbody, dale2014, draine_li2007, etc.) without manual
    maintenance. Union with the alias map keys (e.g., draine2021_pah →
    draine2021_pah_ir) so grammar type names resolve correctly.

    A ``"*_ir"``-suffixed registry name that is only reachable as an alias
    *target* (never registered under its own short spelling, unlike
    ``draine_li2007``/``draine_li2014``/``modified_blackbody``, which keep
    their un-suffixed registry name directly valid alongside their ``dl07``/
    ``dl14``/``mbb`` aliases) is a ``SEDModelComponent`` parity mirror, not a
    grammar-facing engine name (see ``TestBuildResolverDustEmission`` and
    #738) -- it must be reached only through its alias, e.g.
    ``draine2021_pah`` for ``draine2021_pah_ir``. Excluding it here is what
    keeps ``_standalone_dust_emission_types`` and the ``dust_emission.type``
    grammar from also accepting the leaked internal spelling.

    Includes ``energy_balance_split`` (a registered two-temperature + AGN-IR
    component publishing ``sed_dust_ir``, Kokorev+2021; a real model, not a
    helper). Also includes ``_LAZY_DUST_EMISSION_TYPES`` (ADR-0005 / ADR-0008).
    """
    from tengri.components.sed_model_component import _REGISTRY
    from tengri.forward.component_factory import _EMISSION_TYPE_ALIASES

    # Registry names whose outputs include "sed_dust_ir" (getattr skips non-emission entries, #844)
    dust_ir_components = frozenset(
        name
        for name, cls in _REGISTRY.items()
        if "sed_dust_ir" in {o.name for o in getattr(cls, "_outputs_tuple", ())}
    )

    # Add alias keys (grammar names that map to registry names)
    alias_keys = frozenset(_EMISSION_TYPE_ALIASES.keys())

    # "*_ir" alias targets (e.g. draine2021_pah_ir) are internal component
    # names, not public grammar -- drop them even though their outputs
    # otherwise qualify them for dust_ir_components above.
    leaked_ir_targets = frozenset(
        value for value in _EMISSION_TYPE_ALIASES.values() if value.endswith("_ir")
    )

    return (dust_ir_components - leaked_ir_targets) | alias_keys | _LAZY_DUST_EMISSION_TYPES


def _dust_emission_component_class(emission_type: str):
    """Return the registered component class a ``dust_emission`` type names.

    Parameters
    ----------
    emission_type : str
        A grammar spelling, alias or registry key.

    Returns
    -------
    type or None
        The registered class, or ``None`` for a name that resolves only through
        the lazy loader cache (``dl07_tabulated``) and has no component.
    """
    from tengri.components.sed_model_component import _REGISTRY
    from tengri.forward.component_factory import _EMISSION_TYPE_ALIASES

    return _REGISTRY.get(_EMISSION_TYPE_ALIASES.get(emission_type, emission_type))


def _standalone_dust_emission_types() -> frozenset[str]:
    """Accepted ``dust_emission.type`` values that may be a model's only emitter.

    :func:`_valid_dust_emission_types` minus the **building blocks** — backends
    that emit a physically correct *piece* of the IR SED scaled by ``L_ir``
    without renormalizing to it, so that selecting one alone silently discards
    most of the absorbed energy. ``pah_drude`` re-emits a measured 1.8925e-04
    of ``L_ir``.

    Returns
    -------
    frozenset[str]
        Names ``SEDModel.build`` accepts for the ``dust_emission`` group.

    Notes
    -----
    Derived from ``EmissionComponent.energy_balanced`` on the registered class,
    not from a hand-written list here: a list is a second source of truth that
    goes stale in the direction nobody checks, and the flag also carries the
    reason to the component that owns it. A name with no registered class
    (loader-cache-only spellings) counts as standalone — nothing declares
    otherwise, and refusing on absent information would be a guess.
    """
    return frozenset(
        name
        for name in _valid_dust_emission_types()
        if getattr(_dust_emission_component_class(name), "energy_balanced", True)
    )


def _valid_nebular_types() -> frozenset[str]:
    """Derive accepted ``neb.type`` values from :data:`NEBULAR_MODELS`.

    Mirrors the IGM / radio / X-ray derivation (#355): the validator
    reads the runtime registry rather than maintaining a parallel
    hand-written set. Adding a new nebular backend = one
    ``register_nebular_model`` call in
    ``components/nebular/__init__.py``; this validator picks it up
    automatically. ADR-0005 / ADR-0008.
    """
    from tengri.components.nebular import NEBULAR_MODELS

    return frozenset(name for name, entry in NEBULAR_MODELS.items() if not entry.withheld)


def _valid_igm_types() -> frozenset[str]:
    """Derive accepted ``igm.type`` values from :data:`IGM_MODELS`.

    Following ADR-0005 / ADR-0008 (single source of truth), the
    grammar-layer validator views the runtime registry directly rather
    than maintaining a parallel hand-written set. Adding a new IGM
    transmission model = one ``register_igm_model`` call in
    ``components/igm/__init__.py``; this validator picks it up
    automatically.
    """
    from tengri.components.igm import IGM_MODELS

    return frozenset(IGM_MODELS.keys())


#: Map grammar-layer IGM names to the canonical form consumed by
#: :meth:`SEDModel._init_igm` (which only accepts ``'inoue'`` / ``'madau'``).
_IGM_TYPE_ALIASES = {
    "inoue14": "inoue",
    "inoue": "inoue",
    "madau": "madau",
    "meiksin06": "meiksin06",
    "asada25": "asada25",
}


def _valid_radio_types() -> frozenset[str]:
    """Derive accepted ``radio={'type': ...}`` values from :data:`RADIO_MODELS`
    and SEDModelComponent radio variants.

    RADIO_MODELS contains the legacy ``radio={'type': 'condon92'|'none'}``
    path; SEDModelComponent models like ``radio_powerlaw`` and ``radio_dpl``
    are also valid ``type`` values and must be discoverable to users.
    Both derive from the registry so the menu and the builder cannot drift
    (the failure mode behind #1120).
    """
    from tengri.components.radio import RADIO_MODELS
    from tengri.forward.component_factory import _REGISTRY

    # Legacy function-based models: 'condon92', 'none'
    valid_types = set(RADIO_MODELS.keys())

    # SEDModelComponent models: 'radio_powerlaw', 'radio_dpl'
    # Filter for components that start with 'radio_' to avoid including the
    # main 'radio' dispatcher component
    radio_component_models = {name for name in _REGISTRY if name.startswith("radio_")}
    valid_types.update(radio_component_models)

    return frozenset(valid_types)


def _valid_xray_types() -> frozenset[str]:
    """Derive accepted ``xray={'type': ...}`` values from :data:`XRAY_MODELS`
    and SEDModelComponent X-ray variants.

    XRAY_MODELS contains the function-based models (``simple``, ``lopez24``,
    ``yang20`` alias, ``none`` disable). SEDModelComponent models like
    ``xray_aird`` and ``agn_xray_corona`` are also valid ``type`` values and
    must be discoverable to users. Both derive from the registry so the menu
    and the builder cannot drift (the failure mode behind #1120).

    ``"yang20"`` is registered in :data:`XRAY_MODELS` as an alias of
    ``"simple"``: tengri's X-ray component already implements the
    Yang+2020 physics (alpha_ox corona + Morrison & McCammon 1983 N_H +
    Compton/Thomson scattering) -- only the user-facing name was
    missing. See ``components/xray/xray.py`` for the formulas.
    """
    from tengri.components.xray import XRAY_MODELS
    from tengri.forward.component_factory import _REGISTRY

    # Function-based models: 'none', 'simple', 'yang20', 'lopez24'
    valid_types = set(XRAY_MODELS.keys())

    # SEDModelComponent models: 'xray_aird', 'agn_xray_corona'
    # Filter for components that contain 'xray_' to include both xray-prefixed
    # and agn_xray components
    xray_component_models = {name for name in _REGISTRY if "xray_" in name}
    valid_types.update(xray_component_models)

    return frozenset(valid_types)


def _slot_laws(valid_laws, *, diffuse: bool) -> list[str]:
    """Return the laws a grammar slot may be offered as remedies in an error.

    Parameters
    ----------
    valid_laws : iterable of str
        Every accepted dust law name.
    diffuse : bool
        True for the ``law_diff`` slot, False for ``law``/``law_bc``/``law_neb``.

    Returns
    -------
    list of str
        The names the slot accepts, so a remedy never names a spelling the
        build refuses (the diffuse-only law on a birth-cloud slot, #3178).
    """
    from tengri.components.dust.laws._registry import names_legal_in_slot

    return names_legal_in_slot(sorted(valid_laws), diffuse_slot=diffuse)


def _valid_dust_laws() -> frozenset[str]:
    """Return accepted ``dust_attenuation.law`` values from the registry.

    Mirrors ``DUST_LAWS.keys()``, which the ``@register_dust_law`` decorator
    populates eagerly at import time of ``components.dust.attenuation``.
    No lazy-load wrinkle here (cf. dust emission), so the derivation is a
    direct view per ADR-0005 / ADR-0008.
    """
    from tengri.components.dust.attenuation import DUST_LAWS

    return frozenset(DUST_LAWS.keys())


def _names_accepted_anywhere() -> frozenset[str]:
    """Union of every value accepted by 21 of the 22 routed grammar validators.

    Consulted by :func:`_hint_for_unknown_name` (via
    :func:`tengri.citations.resolve.citation_key_hint`'s ``accepted_anywhere``
    parameter) so an orphaned citation key's hint can never name a value no
    validator would accept: several association tables key on an internal
    backend spelling (``cb19_grid``), an author-name alias
    (``stalevski``), or an inference-backend name (``mcmc_nuts``) that no
    ``SEDModel.build`` group validates, and naming one of those reads as an
    instruction the reader could actually type and cannot (#2429 opus review
    round 2, item 1).

    Derived from the same menu-deriving functions the validators themselves
    call (:func:`_valid_sfh_types`, :func:`_agn_block_types`, ...), never a
    hand-maintained list, so this set cannot drift from what
    :meth:`tengri.SEDModel.build` actually accepts. Looked up at call time,
    matching the "no caching" convention of the ``_valid_*`` functions it
    unions, so a newly-registered component is picked up immediately.

    **Deliberately excludes the 22nd routed site**, ``_check_dict_keys``
    (the per-group "Unknown key" validator): that site's ``valid_names`` is
    not a fixed, enumerable menu of physics-model *values* like the other 21
    -- it is a build-specific set of dict *key* names (structural keys such
    as ``'type'``/``'law'`` plus every parameter's short and full name for
    *that particular* ``SEDModel.build`` call), which varies with what the
    caller activated and is measured in the hundreds even for one build. No
    citation key ever targets a key name (a bibkey cites a registry
    selector *value*, e.g. ``'power_law'``, never the string ``'law'``
    itself), so there is nothing in that universe for this set to usefully
    include, and unioning a build-dependent, unstable set into a
    module-level constant-shaped union would be actively misleading (#2429
    opus review round 3, item 2).

    Returns
    -------
    frozenset[str]
        Every accepted SFH / dust-law / dust_emission / dust_attenuation /
        nebular / shock / IGM / X-ray / radio(sf, agn) / AGN(disc, torus,
        nlr, blr, feii, atten) / metallicity-mode / foreground-law /
        top-level-group-key / top-level-AGN-model name, unioned.
    """
    from tengri.components.agn.unified import AGN_MODELS, monolithic_agn_model_names
    from tengri.components.radio.component import AGN_RADIO_MODELS, SF_RADIO_MODELS
    from tengri.components.stellar.sfh.met_registry import MET_REGISTRY

    names: set[str] = set()
    names |= _valid_sfh_types()
    names |= _valid_dust_laws()
    names |= _valid_dust_emission_types()
    names |= _VALID_DUST_TYPES
    names |= _valid_nebular_types()
    names |= _VALID_SHOCK_TYPES
    names |= _valid_igm_types()
    names |= _valid_xray_types()
    names |= set(SF_RADIO_MODELS)
    names |= set(AGN_RADIO_MODELS)
    for category in ("disc", "torus", "nlr", "blr", "feii", "atten"):
        names |= _agn_block_types(category)
    names |= _VALID_AGN_ATTEN_LAWS
    names |= set(MET_REGISTRY.keys())
    names |= {k for k in _GROUP_STRUCTURAL_KEYS if "." not in k}
    names |= monolithic_agn_model_names() | set(AGN_MODELS) | {"none"}
    names |= _VALID_FOREGROUND_LAWS
    return frozenset(names)


def _hint_for_unknown_name(
    kind: str,
    name: str,
    valid_names: Iterable[str],
    *,
    keyword: str | None,
    n_suggestions: int = 2,
    alias_hint: str | None = None,
    suggestion_rewrite: dict[str, str] | None = None,
) -> str:
    """The " Did you mean: ...?" / citation-key hint fragment, leading space included.

    Computes the difflib (or alias) suggestion first, then asks
    :func:`tengri.citations.resolve.citation_key_hint` whether ``name`` is
    instead (or in addition) a known citation key -- that function appends
    the citation note after the difflib fallback rather than replacing it
    when the citation key is valid for some *other* group, so a real typo
    suggestion is never dropped in favor of a true-but-unhelpful observation
    (#2429 opus review M2).

    Shared by :func:`_unknown_name_error` and the handful of call sites whose
    surrounding message does not fit that function's fixed template (the AGN
    ``atten`` law detail line, the top-level group-key list, the top-level
    AGN model selector).

    Parameters
    ----------
    kind : str
        Type of thing being validated (e.g., "dust law").
    name : str
        The unknown name the user provided.
    valid_names : Iterable[str]
        Valid registry names for this category.
    keyword : str or None
        The parameter keyword (e.g., "law", "law_bc"); ``None`` when ``name``
        is a dict *key* rather than a value assigned via ``keyword=``, which
        suppresses the citation hint's "Use keyword='...'" remedy clause.
    n_suggestions : int
        Number of difflib suggestions to show (default 2).
    alias_hint : str | None
        If provided and in valid_names, use this as the suggestion instead
        of difflib. Used for alias maps like _NEBULAR_TYPE_HINTS.
    suggestion_rewrite : dict[str, str] | None
        Maps a raw difflib suggestion to the display text to show instead
        (e.g. ``{"smc_prevot": "law='prevot_smc'"}``), for a site where the
        nearest valid *name* is itself refused and would route the reader
        through a second hop to the same fix (#2420's AGN ``atten`` block).
        Suggestions with no entry pass through unchanged.

    Returns
    -------
    str
        The hint, prefixed with a space, or ``""`` if there is nothing to say.
    """
    from tengri.citations.resolve import citation_key_hint

    valid_list = list(valid_names)
    if alias_hint is not None and alias_hint in valid_list:
        fallback = f"Did you mean: {alias_hint}?"
    else:
        suggestions = difflib.get_close_matches(name, valid_list, n=n_suggestions, cutoff=0.6)
        if suggestion_rewrite:
            suggestions = [suggestion_rewrite.get(s, s) for s in suggestions]
        fallback = f"Did you mean: {', '.join(suggestions)}?" if suggestions else ""

    hint = citation_key_hint(
        name,
        valid_list,
        kind=kind,
        keyword=keyword,
        fallback=fallback,
        accepted_anywhere=_names_accepted_anywhere(),
    )
    return f" {hint}" if hint else ""


def _unknown_name_error(
    kind: str,
    name: str,
    valid_names: Iterable[str],
    *,
    keyword: str | None,
    extra: str = "",
    n_suggestions: int = 2,
    alias_hint: str | None = None,
    suggestion_rewrite: dict[str, str] | None = None,
) -> ValueError:
    """Build a ValueError for an unknown name, with citation key hints.

    When a user provides an unknown name (e.g., dust law), check if it's a
    known citation key and explain which registry entry it cites. Fall back
    to difflib suggestions if not a citation key.

    Parameters
    ----------
    kind : str
        Type of thing being validated (e.g., "dust law").
    name : str
        The unknown name the user provided.
    valid_names : Iterable[str]
        Valid registry names for this category.
    keyword : str or None
        The parameter keyword (e.g., "law", "law_bc"); ``None`` when ``name``
        is one element of a list-valued field (e.g. a composition entry)
        rather than a value a caller assigns via ``keyword=`` directly, so
        "Use keyword='...'" would misdirect the reader into replacing the
        whole field with a scalar.
    extra : str
        Extra information to append after the suggestion (e.g., " Available: ...").
    n_suggestions : int
        Number of difflib suggestions to show (default 2).
    alias_hint : str | None
        If provided and in valid_names, use this as the suggestion instead
        of difflib. Used for alias maps like _NEBULAR_TYPE_HINTS.
    suggestion_rewrite : dict[str, str] | None
        See :func:`_hint_for_unknown_name`.

    Returns
    -------
    ValueError
        An error message with citation hint or difflib suggestions.
    """
    hint = _hint_for_unknown_name(
        kind,
        name,
        valid_names,
        keyword=keyword,
        n_suggestions=n_suggestions,
        alias_hint=alias_hint,
        suggestion_rewrite=suggestion_rewrite,
    )
    return ValueError(f"Unknown {kind} '{name}'.{hint}{extra}")


def _agn_block_types(category: str) -> frozenset[str]:
    """Derive valid AGN block-type names for ``category`` from the registry.

    Previously each ``_VALID_AGN_*_TYPES`` set was hand-maintained, which
    silently drifted whenever a new block was registered without updating
    this file (#488's ``disc.skirtor`` / ``disc.schartmann2005`` /
    ``disc.adaf_lopez2024`` landed in :data:`AGN_BLOCKS` but were missing
    here, so the validator rejected them at build time with "Unknown
    agn_disc_block type 'skirtor'"). Derive from ``AGN_BLOCKS`` so the
    block-registration decorator is the single source of truth; the same
    fix pattern that closed the IGM ``meiksin06`` drift earlier.
    """
    # Force-import every block module so its ``@register_agn_block``
    # decorators have fired. Mirrors the eager imports done by AGN
    # ``unified.py`` at module-load time; safe to redo here.
    import tengri.components.agn.blocks.alternates
    import tengri.components.agn.blocks.atten
    import tengri.components.agn.blocks.blr
    import tengri.components.agn.blocks.disc
    import tengri.components.agn.blocks.feii
    import tengri.components.agn.blocks.grahsp_blocks
    import tengri.components.agn.blocks.nlr
    import tengri.components.agn.blocks.qsogen_blocks
    import tengri.components.agn.blocks.torus  # noqa: F401
    from tengri.components.agn.blocks._protocol import AGN_BLOCKS

    return frozenset(AGN_BLOCKS.get(category, {}).keys()) | {"none"}


#: Valid AGN disc block types (derived from ``AGN_BLOCKS['disc']``).
_VALID_AGN_DISC_TYPES = _agn_block_types("disc")

#: Valid AGN torus block types (derived from ``AGN_BLOCKS['torus']``).
_VALID_AGN_TORUS_TYPES = _agn_block_types("torus")

#: Valid AGN narrow-line region block types (derived from
#: ``AGN_BLOCKS['nlr']``).
_VALID_AGN_NLR_TYPES = _agn_block_types("nlr")

#: Valid AGN broad-line region block types (derived from ``AGN_BLOCKS['blr']``).
#: ``"qsogen"`` is one of those registrations (``qsogen_blocks.py``).
_VALID_AGN_BLR_TYPES = _agn_block_types("blr")

#: Valid AGN feii block types (derived from ``AGN_BLOCKS['feii']``: the
#: block-registration decorator is the single source of truth, so a new feii
#: block like ``boroson_green`` is picked up automatically without editing here).
_VALID_AGN_FEII_TYPES = _agn_block_types("feii")

#: Valid AGN attenuation block types (derived from ``AGN_BLOCKS['attenuation']``).
_VALID_AGN_ATTEN_TYPES = _agn_block_types("attenuation")

#: Mapping from AGN atten law names to the type names that wrap them.
#: When difflib suggests a law-wrapped type (e.g., smc_prevot), we suggest
#: the law form (e.g., law='prevot_smc') instead to avoid routing through
#: a type that would itself be refused with "no longer supported".
_AGN_ATTEN_LAW_TYPES: dict[str, str] = {"smc_prevot": "prevot_smc"}

#: Top-level groups whose ``type`` the round-trip must be able to emit even when
#: the group declares no parameters of its own. Exported (rather than inlined in
#: :func:`parameters_to_groups`) so the contract test's census is *derived* from
#: the emitter instead of retyped beside it.
_TOP_LEVEL_TYPED_GROUPS: frozenset[str] = frozenset(
    {
        "sfh",
        "dust_attenuation",
        "dust_emission",
        "neb",
        "shock",
        "igm",
        "radio",
        "xray",
        "agn",
        "agb_dust",
    }
)

#: AGN sub-block name -> the ``Parameters`` attribute holding its selected type.
#:
#: Read in BOTH directions: ``_translate_agn_composable`` writes these attributes
#: from ``agn={'torus': {'type': ...}}``, and ``_extract_group_type`` reads them
#: back on the round-trip. One table, so the parser and the emitter cannot
#: disagree about where a sub-block's choice is stored; they did, and the
#: emitter simply returned ``None`` for the whole family (#1777).
_AGN_BLOCK_TO_KWARG: dict[str, str] = {
    "disc": "agn_disc_block",
    "torus": "agn_torus_block",
    "nlr": "agn_nlr_block",
    "blr": "agn_blr_block",
    "feii": "agn_feii_block",
    "atten": "agn_attenuation_block",
}

#: Top-level kwargs that are not groups (passed through to Parameters).
_TOP_LEVEL_SETTINGS = {
    "redshift",
    "n_grid",
    # Emission-line velocity mode. Activating it (``"fixed"``/``"marginalized"``/
    # ``"fitted"``) registers the line-velocity params (``eline_sigma_kms``,
    # ``eline_delta_v_kms``). ``SEDModel.build`` auto-propagates this from a
    # ``Spectroscopy`` observation so it need not be set twice (#653).
    "eline_mode",
    # Names of the kinematic groups of ``LineTreatment(kinematics=...)``; each
    # registers ``eline_sigma_kms_<group>`` and ``eline_delta_v_kms_<group>`` (#3332).
    "eline_groups",
    # Line aperture factor of the model-centered emission-line prior; registered with
    # ``eline_mode`` and freed or pinned here (``FREE``, ``Fixed(...)``, a prior).
    "eline_aperture_frac",
    "sigma_v_kms",
    "lsf_scale",
    "line_flux_scaling",
}

#: Name stems of the emission-line kinematic parameters: the default group's pair and,
#: with a ``_<group>`` suffix, each named group's (#3332).
_ELINE_KINEMATIC_STEMS = ("eline_sigma_kms", "eline_delta_v_kms")


def _is_top_level_setting(key: str) -> bool:
    """True for a top-level setting or an emission-line kinematic parameter.

    The kinematic parameters belong to the observation's line fit, not to a physics
    group, so they are freed or pinned at top level like ``eline_aperture_frac``.
    """
    return key in _TOP_LEVEL_SETTINGS or key.startswith(_ELINE_KINEMATIC_STEMS)


#: Top-level kwargs that are SEDModel-only settings (silently ignored here).
#:
#: Some recipes (and user-facing nested dicts) carry build-time SEDModel
#: kwargs like ``approx=WavePrecomp()`` so that the same dict can be splatted
#: into either ``parse_groups(**d)`` (parameters only) or
#: ``SEDModel.build(**d)`` (parameters + model construction). These keys
#: are valid at the SEDModel layer but have no meaning for Parameters; we
#: drop them here rather than raise ``Unknown group key`` so the splat-both
#: pattern stays ergonomic.
_SEDMODEL_PASSTHROUGH = {
    "approx",
    "filters",
    "observation",
    "ssp_data",
}


# ── Main API ───────────────────────────────────────────────────────────────


def _normalize_wildcard_keys(group: object) -> object:
    """Rewrite the user-facing wildcard key spelling to internal ``'*'``.

    ``all_params`` (:data:`WILDCARD_ALIAS`) and its exact synonym
    ``other_params`` (:data:`WILDCARD_ALIAS_OTHER`) are the two spellings the
    grammar accepts; ``'*'`` is an internal detail and is refused on input.
    This normalizer rewrites whichever spelling the user wrote to the internal
    one once at the parser boundary, so every downstream site keeps operating
    on the single ``'*'`` invariant without that invariant ever being
    something a user has to know. Anything printing a normalized dict back to
    a user must undo this with :func:`_wildcard_keys_for_display`. Recurses
    through nested sub-block dicts (``dust.emission``, the ``agn.*``
    selectors, ``igm.dla``, ``radio.sf`` / ``radio.agn``, …); per-parameter
    values are never dicts, so recursing into every dict-valued entry is safe.

    Parameters
    ----------
    group : object
        A group dict (or any value). Non-dict values pass through unchanged.

    Returns
    -------
    object
        A new dict with ``all_params`` / ``other_params`` keys rewritten to
        ``'*'`` (the input is never mutated), or the original value if it is
        not a dict.

    Raises
    ------
    ValueError
        If a dict carries ``'*'`` at all -- the key is retired, whether or not
        ``all_params`` / ``other_params`` is present beside it. Also raised if
        a dict carries BOTH ``all_params`` and ``other_params`` -- they are
        synonyms for the same wildcard, so only one may be given.

    Notes
    -----
    **JIT-compatible**: no; pure Python, runs at build time only.
    """
    if not isinstance(group, dict):
        return group
    # One rule, whether or not the dict also carries a preferred spelling:
    # the advice for both cases is to drop the star. Keeping a separate
    # "you set both" branch would have to name ``'*'`` as an option to explain
    # itself, which is a retirement error teaching the retired form.
    if WILDCARD_KEY in group:
        raise ValueError(
            f"The wildcard key {WILDCARD_KEY!r} has been retired; the wildcard "
            f"is spelled {WILDCARD_ALIAS!r} (or its synonym {WILDCARD_ALIAS_OTHER!r}). "
            f"Write {{{WILDCARD_ALIAS!r}: FREE}} instead of {{{WILDCARD_KEY!r}: FREE}}."
        )
    # The two spellings set the same policy; giving both is a contradiction
    # in the making (which one wins?), not a redundancy to silently resolve.
    if WILDCARD_ALIAS in group and WILDCARD_ALIAS_OTHER in group:
        raise ValueError(
            f"{WILDCARD_ALIAS!r} and {WILDCARD_ALIAS_OTHER!r} are synonyms for the same "
            f"wildcard; give only one. Write {{{WILDCARD_ALIAS!r}: FREE}} or "
            f"{{{WILDCARD_ALIAS_OTHER!r}: FREE}}, not both."
        )
    normalized: dict[object, object] = {}
    for key, value in group.items():
        canonical_key = WILDCARD_KEY if key in (WILDCARD_ALIAS, WILDCARD_ALIAS_OTHER) else key
        normalized[canonical_key] = _normalize_wildcard_keys(value)
    return normalized


def _wildcard_keys_for_display(group: object) -> object:
    """Undo :func:`_normalize_wildcard_keys` for anything shown to a user.

    Normalization runs at the parser boundary, so every dict the translators
    hold already spells the wildcard ``'*'`` -- the internal key, which is
    refused on input. A message that formats such a dict verbatim therefore
    hands back a suggestion the parser rejects: exactly the retirement error
    that teaches the retired form. Render through this first.

    Parameters
    ----------
    group : object
        A group dict (or any value). Non-dict values pass through unchanged.

    Returns
    -------
    object
        A new dict with ``'*'`` keys rewritten to ``all_params`` (the input is
        never mutated), or the original value if it is not a dict.

    Notes
    -----
    **JIT-compatible**: no -- pure Python, runs at build time only.
    """
    if not isinstance(group, dict):
        return group
    return {
        (WILDCARD_ALIAS if key == WILDCARD_KEY else key): _wildcard_keys_for_display(value)
        for key, value in group.items()
    }


def parse_groups(**kwargs) -> Parameters:
    """Translate nested-dict model specification to Parameters.

    Parameters
    ----------
    **kwargs : keyword arguments
        Model configuration. Keys are group names (sfh, dust_attenuation,
        dust_emission, neb, igm, radio, xray, agn) or top-level settings
        (redshift, apply_igm, n_grid).
    ssp_data : SSPData, optional
        The SSP the model is built against. When ``neb={'type': 'cloudy'}``
        names no explicit ``grid``, its ``source`` isochrone tag
        (``"mist"``/``"prsc"``/``"pdva"``/``"bpss"``) is preferred when
        auto-resolving the packaged ``cloudy_grid_<tag>.h5``. Passed
        automatically by :meth:`~tengri.forward.sed_model.SEDModel.build`.

    Returns
    -------
    Parameters
        A fully initialized Parameters object ready for inference.

    Raises
    ------
    ValueError
        If an unknown group key, unknown type value, or unknown parameter
        name is provided. Also raised if both deprecated 'lines' and
        'nlr'/'blr' sub-blocks are provided under 'agn'.

    Notes
    -----
    **JIT-compatible**: no; this is a pure Python translator.

    **AGN blocks**: The composable AGN grammar supports independent
    ``nlr`` (narrow-line region) and ``blr`` (broad-line region) sub-blocks
    under the ``agn`` group. The deprecated ``lines`` sub-block is expanded
    to an (nlr, blr) pair with a ``DeprecationWarning``.

    Examples
    --------
    >>> from tengri.parameters import parse_groups, FREE
    >>> params = parse_groups(
    ...     sfh={"type": "dpl", "all_params": FREE},
    ...     redshift=0.1,
    ... )
    >>> assert "sfh_dpl_alpha" in params.free_params
    """
    # Private introspection escape hatch: popped before group parsing so it is
    # never mistaken for a group name.
    allow_empty_wildcard = bool(kwargs.pop("_allow_empty_wildcard", False))
    # The SSP a CLOUDY nebular grid auto-selects against (#2426), popped for
    # the same reason: SEDModel.build passes it through so the resolved grid
    # matches the SSP's isochrone, but it names no group and must never reach
    # _check_dict_keys as an unrecognized one. None (the default) is every
    # introspection caller and any direct parse_groups() call outside
    # SEDModel.build -- auto-resolution then falls back to its pre-#2426
    # behavior (see Parameters._default_cloudy_grid).
    ssp_data = kwargs.pop("ssp_data", None)
    # The build inputs, kept on the returned spec so that a model rebuilt at a
    # different Fixed redshift re-derives every redshift-dependent quantity
    # parse_groups computes (onset/age ceilings at age_at_z, nonparametric bin
    # edges scaled to age(z)) instead of keeping the first build's.
    parse_inputs = {**kwargs, "ssp_data": ssp_data}

    # Redshift is required, and the question asked here is whether the caller
    # PASSED it -- not what its value is. A value-based sentinel cannot answer
    # that: any object standing in for "absent" is also a legal prior. The one
    # tried first was ``Uniform(0.0, 10.0)``, which is the most natural photo-z
    # prior in this package's target science and compares equal to a user's own
    # ``Uniform(0, 10)`` with an identical repr. That left two silent failures,
    # one on each side of the identity check: compare with ``is`` and any path
    # that REBUILDS the default (a copy, a serializer, a to_groups round-trip)
    # yields a free z in [0, 10] fit where no redshift was given; tighten it to
    # ``==`` and every genuine photo-z fit over that range is refused as
    # missing. Presence has neither failure mode. Introspection callers pass
    # ``_allow_empty_wildcard`` and legitimately have no redshift.
    redshift_was_given = "redshift" in kwargs
    _refuse_string_value("redshift", "redshift", kwargs.get("redshift"))

    # ── Pass 0a: Normalize the preferred ``all_params`` wildcard alias ──
    # Rewrite ``all_params`` -> ``'*'`` in every group dict (and nested
    # sub-block) so all downstream logic operates on the single canonical key.
    kwargs = {key: _normalize_wildcard_keys(value) for key, value in kwargs.items()}
    # ── Pass 0b: Normalize the sfh 'field' modulator sub-block ─────────
    # Rewrite sfh={'type': t, 'field': {...}} → sfh={'type': [t, 'field'], ...}
    # so the stochastic field is reachable from the natural nested-dict idiom.
    # Runs after wildcard normalization, so a field sub-block written with the
    # ``all_params`` alias is already canonicalized to ``'*'`` before scoping.
    kwargs = _normalize_sfh_field(kwargs)

    # ── Pass 0c: Inject dust_attenuation={'type': 'none'} when omitted ───
    # Activate the homogenized "omitted = off" rule: when dust_attenuation
    # is absent and no old dust= form was given, treat it as {'type': 'none'}
    # (parity with every other optional physics block). Must happen before
    # _translate_structural so both structural and param resolution phases
    # see the injected dict.
    has_dust_old = "dust" in kwargs and isinstance(kwargs.get("dust"), dict)
    has_dust_atten_present = "dust_attenuation" in kwargs
    has_dust_atten = has_dust_atten_present and isinstance(kwargs.get("dust_attenuation"), dict)
    # Validate that if dust_attenuation is present, it's a dict (or None, which means unset).
    # A string like 'calzetti' (an attenuation law name) or any other non-dict scalar is an error.
    if (
        has_dust_atten_present
        and not has_dust_atten
        and kwargs.get("dust_attenuation") is not None
    ):
        dust_val = kwargs.get("dust_attenuation")
        raise ValueError(
            f"dust_attenuation must be a group dict, not {type(dust_val).__name__!r}. "
            f"Did you mean to specify an attenuation law? "
            f"Write dust_attenuation={{'type': 'single_component', 'law': {dust_val!r}, ...}} "
            f"or dust_attenuation={{'type': 'two_component', 'law': {dust_val!r}, ...}}; "
            f"got dust_attenuation={dust_val!r}."
        )
    if not has_dust_atten and not has_dust_old:
        kwargs["dust_attenuation"] = {"type": "none", "*": Fixed(DEFAULT)}
    elif (
        has_dust_atten
        and kwargs["dust_attenuation"].get("type") == "none"
        and "all_params" not in kwargs["dust_attenuation"]
        and "*" not in kwargs["dust_attenuation"]
    ):
        # User wrote dust_attenuation={'type': 'none'} explicitly without stating
        # 'all_params' disposition. Set it to the internal '*': Fixed(DEFAULT) so
        # the warning machinery doesn't complain about a missing disposition on an
        # empty-parameter group.
        kwargs["dust_attenuation"]["*"] = Fixed(DEFAULT)

    # ── Pass 0d: one spelling for dust_attenuation keys ─────────────────
    # Full registry names inside the group dict (dust_tau_bc, dust_law_bc,
    # dust_slope_bc) become the grammar stems (tau_bc, law_bc, slope_bc) before
    # ANY later pass reads the dict, so the structural translator, the two-screen
    # completeness check and _check_dict_keys all see one spelling. Before this
    # pass, {'tau_bc': ..., 'dust_tau_diff': ...} tripped a false "names
    # 'tau_bc' but not 'tau_diff'" because only the stem loop was consulted.
    if isinstance(kwargs.get("dust_attenuation"), dict):
        kwargs = {
            **kwargs,
            "dust_attenuation": normalize_dust_group_keys(
                kwargs["dust_attenuation"], _dust_group_accepted_keys()
            ),
        }

    # ── Pass 1: Translate structural choices ──────────────────────────

    structural_kwargs = _translate_structural(kwargs)

    # ── Pass 2: Resolve per-parameter values ──────────────────────────

    # Build a structural Parameters to get the declared parameter list.
    #
    # Advisories are silenced here: this spec exists only to enumerate which
    # parameters the selected components declare. Its values are registry
    # defaults that pass 2 has not resolved and grid-narrowing has not touched
    # yet, so any advisory it raises describes a state the caller never asked
    # for and is about to be superseded; it would report the *pre-narrowing*
    # range as a defect after that range has already been fixed (#1586).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AdvisoryWarning)
        # structural_kwargs has registry defaults; bypass validation (not user-provided).
        # Defer resource-path resolution (e.g., cloudy grid) so key validation can run
        # before grid-file existence check, allowing bogus keys to be reported before
        # "missing grid" errors (#2328).
        structural_params = Parameters(
            **structural_kwargs,
            _grammar_validated=True,
            _defer_resource_paths=True,
            _timing_keep_all=True,
        )

    # Partition declared params by owning group. ``met_*`` lands in
    # ``"stellar"`` when the user opted into the new top-level slot
    # (issue #311); otherwise it stays in ``"sfh"`` so the legacy
    # ``sfh={'*': Fixed(DEFAULT)}`` wildcard keeps cascading over met_* params
    # (preserves pre-#311 behavior for every fixture/recipe that didn't
    # pass a ``met={}`` block.
    dust_emission_active = structural_params.dust_emission is not None
    has_met_block = isinstance(kwargs.get("met"), dict)
    # ``met`` owns met_* when present (#1720), else ``sfh``; the pre-#311
    # default, kept so a legacy ``sfh={'*': Fixed(DEFAULT)}`` wildcard still cascades
    # over met_* for fixtures and recipes that pass no metallicity block.
    agn_model = structural_kwargs.get("agn_model")
    agn_flat = agn_model is not None and agn_model != "composable"
    param_partition = _partition_by_group(
        structural_params.all_params,
        dust_emission_active,
        met_group="met" if has_met_block else "sfh",
        agn_flat=agn_flat,
    )

    # Resolve each parameter's final distribution
    resolved_kwargs = dict(structural_kwargs)
    provenance: dict[str, str] = {}

    # #2426: read once here (not inside ``structural_kwargs``/pass 2's
    # enumeration spec, which defers grid resolution entirely) and carried
    # only on the final ``Parameters(**resolved_kwargs, ...)`` call below,
    # where auto-resolution actually runs.
    from tengri.parameters.parameters import _neb_isochrone_tag_from_ssp

    resolved_kwargs["ssp_isochrone_tag"] = _neb_isochrone_tag_from_ssp(ssp_data)

    # Which parameters each group's ``all_params: FREE`` may free, scoped to the
    # structural variant that group selected. Computed once, consulted once in
    # the resolve loop below; see :func:`_wildcard_scopes` for why every group
    # with a structural axis needs an entry and what happens when one lacks it.
    agn_ir_frac_active = _agn_ir_frac_explicit_and_active(kwargs.get("agn"))
    wildcard_scopes = _wildcard_scopes(
        structural_kwargs,
        structural_params,
        param_partition,
        agn_ir_frac_active=agn_ir_frac_active,
    )
    # A block that reads a name another category owns has it in its wildcard
    # scope, but the resolver looks for a parameter in its OWNING sub-block
    # dict, so the reading block's '*' would never be consulted. This maps such
    # a name to the category whose wildcard also governs it here (R36).
    agn_cross_claims = agn_cross_category_claims(
        {
            category: structural_kwargs.get(kwarg)
            for category, kwarg in _AGN_BLOCK_TO_KWARG.items()
            if structural_kwargs.get(kwarg)
        }
    )

    # Outcome of every *active* ``all_params: FREE`` wildcard, keyed by the
    # group it was written in. ``FREE`` resolves to the registry default, which
    # for most parameters is a ``Fixed`` scalar; so a wildcard can legally
    # resolve without freeing anything. That silently produces a model whose
    # physics is pinned at defaults while the user believes it is being fitted.
    # Collected here and adjudicated by ``_check_wildcard_freed_something``.
    wildcard_free_outcome: dict[str, list[tuple[str, bool]]] = {}

    # Track if we've emitted the met_* suppression warning for this parse (#1796).
    # Emit once per parse even if multiple met_* params are suppressed.
    met_suppression_warned = False

    for param_name in structural_params.all_params:
        group = param_partition.get(param_name, None)
        if group is None:
            # _structural or unknown; skip
            continue

        # Handle top-level parameters specially (sentinels, direct values)
        if group == "_toplevel":
            if param_name in kwargs:
                val = kwargs[param_name]
                # Resolve sentinels
                if val is FREE:
                    # An explicit, per-parameter FREE must be honored or refused
                    # -- never silently pinned (#2187 follow-up). Expand through
                    # the same free_prior lookup every other FREE resolution
                    # uses; if that still comes back Fixed, there is no
                    # declared range to open and the request cannot be
                    # honored.
                    toplevel_registry_default = structural_params.get_distribution(param_name)
                    expanded = _expand_free(param_name, toplevel_registry_default)
                    check_free_gyr_alias(param_name, FREE)
                    if expanded.is_fixed:
                        raise ParameterError(
                            f"{param_name!r}: FREE cannot be honored -- "
                            f"{param_name!r} has no declared free prior (its "
                            f"registry default is Fixed({expanded.value!r})). "
                            f"Pass an explicit prior instead, e.g. "
                            f"{param_name}=Uniform(lo, hi)."
                        )
                    resolved_kwargs[param_name] = expanded
                    provenance[param_name] = "user_free"
                elif _is_default_fixed(val):
                    # Fixed(DEFAULT) resolves through the same canonical-table
                    # path (#412) -- never a second one.
                    registry_default = structural_params.get_distribution(param_name)
                    if registry_default.is_fixed:
                        resolved_kwargs[param_name] = registry_default
                    else:
                        resolved_kwargs[param_name] = Fixed(
                            _default_fixed_value(param_name, registry_default)
                        )
                    provenance[param_name] = "user_fixed"
                elif val is DEFAULT:
                    raise _bare_default_error(param_name)
                else:
                    if isinstance(val, Distribution):
                        resolved_kwargs[param_name] = val
                        provenance[param_name] = "user_fixed" if val.is_fixed else "user_prior"
                    else:
                        resolved_kwargs[param_name] = Fixed(val)
                        provenance[param_name] = "user_fixed"
            continue

        # Get the group dict from the input for group-based parameters
        if group == "igm.dla":
            # DLA sub-block: prefer the new nested-dict form
            # ``igm={'dla': {'log_n_hi': ..., ...}}`` (closes #507), but
            # fall back to the flat form where the builder factories emit
            # ``igm={'dla': True, 'log_n_hi': ...}`` with the DLA params
            # at the same level as the ``dla`` flag.
            igm_dict = kwargs.get("igm") if isinstance(kwargs.get("igm"), dict) else {}
            dla_val = igm_dict.get("dla", False) if igm_dict else False
            group_dict = dla_val if isinstance(dla_val, dict) else igm_dict
        elif group == "agn" or group.startswith("agn."):
            # AGN params live in a two-level nest: shared (`agn` itself) and
            # five sub-blocks (`agn.disc`, `agn.torus`, `agn.lines`, `agn.feii`,
            # `agn.atten`). Users naturally place a shared parameter inside
            # a sub-block (`agn={'disc': {'agn_log_lbol': Uniform(...)}}`)
            # or (less commonly) a sub-block parameter at the top level.
            # Both should work. Build a merged search view across the
            # canonical location and the sibling locations; conflicts raise.
            group_dict = _build_agn_search_view(
                param_name,
                kwargs.get("agn", {}),
                group,
                wildcard_from=agn_cross_claims.get(param_name),
            )
        elif group == "radio.sf" or group == "radio.agn":
            # Radio sub-blocks: descend into radio={'sf': {...}} / {'agn': {...}}
            # (mirrors the dust.emission sub-group path above).
            radio_top = kwargs.get("radio")
            radio_top = radio_top if isinstance(radio_top, dict) else {}
            subkey = "sf" if group == "radio.sf" else "agn"
            sub = radio_top.get(subkey, {})
            group_dict = sub if isinstance(sub, dict) else {}
        elif group == "molecular.h2":
            # Molecular H2 sub-block: descend into molecular={'h2': {...}}
            molecular_top = kwargs.get("molecular")
            molecular_top = molecular_top if isinstance(molecular_top, dict) else {}
            sub = molecular_top.get("h2", {})
            group_dict = sub if isinstance(sub, dict) else {}
            # Every H2 parameter is free unless the sub-block says otherwise (owner, ADR-0025).
            if "*" not in group_dict:
                group_dict = {"*": FREE, **group_dict}
        else:
            group_dict = kwargs.get(group, {})

        # Determine final distribution
        if not isinstance(group_dict, dict):
            # Group was not a dict (or is a sub-key); use structural default
            continue

        # Special case: met_* parameters in sfh group (no met block) should be
        # pinned at Fixed defaults, not freed by sfh wildcard (#1796).
        # These params logically belong to "met" group. When there's an explicit
        # sfh override (e.g., sfh={'logzsol': Uniform(...)}) honor it with a
        # migration warning. Otherwise, treat as implicit Fixed(DEFAULT) wildcard.
        if group == "sfh" and param_name.startswith("met_"):
            short_name = _extract_short_name(param_name, group_dict)
            has_explicit_override = short_name in group_dict or param_name in group_dict

            if not has_explicit_override and group_dict.get("*") is FREE and not has_met_block:
                # sfh wildcard is FREE, but met_* should not be freed (no met
                # block means implicit Fixed(DEFAULT)). Override with Fixed(DEFAULT)
                # for this param.
                group_dict = {"*": Fixed(DEFAULT)}

                # Emit migration warning once per parse (#1796)
                if not met_suppression_warned:
                    warnings.warn(
                        (
                            "sfh={'all_params': FREE} no longer frees metallicity "
                            "parameters when there is no explicit met block. "
                            "Before this change, met_logzsol (and other met_* params) "
                            "were freed by the sfh wildcard.\n\n"
                            "To free metallicity parameters explicitly, pass either:\n"
                            "  met={'all_params': FREE}\n"
                            "or:\n"
                            "  met={'logzsol': Uniform(-2, 0.2)}\n\n"
                            "Issue #1796"
                        ),
                        WildcardPartialFreeWarning,
                        stacklevel=2,
                    )
                    met_suppression_warned = True

        # A group whose wildcard is scoped to its selected structural variant
        # frees only what that variant reads; a parameter outside the scope
        # resolves to ``wildcard_fixed_inactive`` and stays declared-but-Fixed.
        # ``None`` (the group has no structural axis, or its variant declares
        # nothing introspectable) leaves the wildcard unnarrowed.
        is_agn = group == "agn" or group.startswith("agn.")
        scope = wildcard_scopes.get(group)
        wildcard_active = scope is None or param_name in scope
        # A cross-category companion is governed by the READING block's
        # wildcard (R36), so its scope is the one that decides here: the
        # owner's scope excludes it, and on a build where the owner is 'none'
        # that scope is empty, which is exactly how four names the
        # schartmann2005_skirtor_atten disc reads resolved
        # wildcard_fixed_inactive with nothing able to free them.
        claiming_category = agn_cross_claims.get(param_name)
        if not wildcard_active and claiming_category is not None:
            claim_scope = wildcard_scopes.get(f"agn.{claiming_category}")
            wildcard_active = claim_scope is None or param_name in claim_scope
        try:
            final_dist, tag = _resolve_value(
                param_name,
                group_dict,
                structural_params.get_distribution(param_name),
                wildcard_active=wildcard_active,
            )
        except ParameterError as err:
            if param_name not in _ALPHA_FE_PARAMS:
                raise
            hint = _alpha_fe_grid_hint(ssp_data, param_name.removeprefix("met_"))
            raise ParameterError(f"{err}{hint}") from err

        if (
            tag == "wildcard_free"
            and param_name == "agn_oa_deg"
            and _opening_only_moves_edge(structural_params)
        ):
            from tengri.parameters.opening_angle import opening_default

            final_dist = Fixed(opening_default(_opening_owner_of(structural_params)))

        # Record whether an active wildcard-FREE actually freed this parameter.
        # ``wildcard_fixed_inactive`` is deliberate block scoping, not a failure,
        # so only the active branch is tracked.
        if tag == "wildcard_free":
            freed = not final_dist.is_fixed
            # Booked against the wildcard that actually freed it. For a
            # cross-category companion (R36) that is the READING block's, not
            # the owner's: booking it under the owner made
            # _narrow_outcome_to_selected_component rebuild the owner's group
            # from a declared set the freed name is not in, and report the
            # owner's own untouched parameters as "freed 0 of 3".
            outcome_group = f"agn.{claiming_category}" if claiming_category else group
            wildcard_free_outcome.setdefault(outcome_group, []).append((param_name, freed))
            # Report the *outcome*, not the request. A wildcard-FREE that found
            # no declared prior leaves the parameter Fixed, and tagging it
            # "[all_params FREE]" put a row reading FREE inside the Fixed block
            # of ``spec.summary()``; the one table a user consults to answer
            # "what did I hold constant?" (#1726). WildcardPartialFreeWarning
            # says so at build time, but a notebook can miss or filter it, and
            # the summary is what gets read afterwards. Same principle as the
            # "_grid" tags below: shown, never silent (#1586).
            if not freed:
                tag = "wildcard_free_pinned"

        # Apply the resolved distribution when the user addressed this group
        # (a per-param override or wildcard), or for any AGN param whenever the
        # AGN group is configured. The AGN clause is essential: AGN parameters
        # now carry *free* Uniform/LogUniform registry defaults (so FREE can
        # expand them), which means an untouched AGN param would otherwise keep
        # its free prior; violating the grammar's fixed-by-default contract.
        # ``_resolve_value`` collapses such untouched params to Fixed(default)
        # via its registry-default branch, so applying it here pins them fixed
        # unless explicitly/wildcard-freed. (Non-AGN params keep Fixed scalar
        # registry defaults, so the original ``group_dict`` guard is correct.)
        if param_name == "agn_oa_deg" and not _torus_has_opening_angle(structural_params):
            # Only a torus with an opening angle carries agn_oa_deg; the default and
            # wildcard fill of the others is dropped, an explicit value is refused.
            if tag.startswith("user_"):
                from tengri.parameters.opening_angle import no_opening_angle_message

                raise ParameterError(
                    no_opening_angle_message(_opening_owner_of(structural_params))
                )
        elif group_dict or group == "_toplevel" or is_agn:
            resolved_kwargs[param_name] = final_dist
            provenance[param_name] = tag
            # Fixed(DEFAULT) names no angle: each block keeps its own default, as when omitted.
            not_given = param_name == "agn_oa_deg" and (
                not tag.startswith("user_")
                or _is_default_fixed(group_dict.get(_override_key_for(param_name, group_dict)))
            )
            if not_given and final_dist.is_fixed:
                from tengri.parameters.opening_angle import disc_keeps_own_opening

                resolved_kwargs["agn_disc_oa_at_default"] = disc_keeps_own_opening(
                    _opening_owner_of(structural_params), structural_params.agn_disc_block
                )

    # ── Optional Cue knobs (density / abundances / ionizing spectrum) ──
    # These carry None priors so they never appear on ``structural_params``
    # or in ``param_partition`` above; the resolution loop skips them.
    # Forward any the user set in a ``type='cue'`` neb group straight to the
    # flat constructor, which registers them on demand (#653). Only explicit
    # priors / values are accepted (no '*' wildcard or bare sentinel, since
    # these params have no registry default to expand a FREE / Fixed(DEFAULT) against).
    neb_group = kwargs.get("neb")
    if isinstance(neb_group, dict) and neb_group.get("type") == "cue":
        for pname in _OPTIONAL_NEB_PARAM_NAMES:
            if pname not in neb_group:
                continue
            val = neb_group[pname]
            # Sentinel/token checks MUST come before the isinstance(Distribution)
            # check: Fixed(DEFAULT) (like every Fixed) *is* a Distribution, but
            # these knobs carry no registry default to resolve it against, so
            # it must hit the "needs an explicit prior or value" error below
            # rather than being accepted as a plain user-supplied Fixed.
            _refuse_string_value(pname, pname, val)
            if val is DEFAULT:
                raise _bare_default_error(pname)
            elif val is FREE or _is_default_fixed(val):
                raise ValueError(
                    f"neb[{pname!r}] needs an explicit prior or value "
                    f"(e.g. Uniform(lo, hi) or a number); the 'all_params' wildcard and "
                    f"bare FREE / Fixed(DEFAULT) are unsupported for optional Cue "
                    f"knobs because they carry no registry default."
                )
            elif isinstance(val, Distribution):
                resolved_kwargs[pname] = val
                provenance[pname] = "user_prior"
            else:
                resolved_kwargs[pname] = Fixed(val)
                provenance[pname] = "user_fixed"

    # ── Validate every key the user supplied was recognized ───────────
    # The resolution loop above silently uses the registry default when
    # a parameter override is not found, so typos like
    # ``dust={'tau_qpah': 5}`` (instead of ``dust_qpah``) used to vanish
    # without trace. Walk the user's dicts now and raise a friendly
    # "Did you mean ...?" error on any unrecognized key.
    _validate_user_keys(kwargs, structural_params, param_partition, wildcard_scopes)

    # ── Validate every ``all_params: FREE`` actually freed something ───
    # Runs after key validation so a typo is reported before this, which is
    # the more fundamental error.
    if not allow_empty_wildcard:
        _check_wildcard_freed_something(
            _seed_zero_declaration_wildcards(
                _narrow_outcome_to_selected_component(
                    wildcard_free_outcome, structural_params, wildcard_scopes
                ),
                kwargs,
            ),
            structural_params=structural_params,
        )

    # One Eddington ratio per model (#3750): naming agn_log_ledd where the disc derives it.
    if provenance.get("agn_log_ledd") in ("user_fixed", "user_prior", "user_free"):
        from tengri.parameters.agn_ownership import refuse_eddington_ratio_override

        refuse_eddington_ratio_override(
            structural_kwargs.get("agn_model"), structural_kwargs.get("agn_disc_block")
        )

    # ── Construct final Parameters ────────────────────────────────────

    timing_dropped = _settle_timing_pairs_for_build(resolved_kwargs, provenance)
    timing_dropped = _settle_group_latents(resolved_kwargs, provenance, timing_dropped)
    _validate_sfh_quench_ordering(
        (kwargs.get("sfh") or {}).get("type") if isinstance(kwargs.get("sfh"), dict) else None,
        resolved_kwargs,
        provenance,
    )
    grid_labels = _narrow_free_priors_to_grid(resolved_kwargs, provenance, structural_params)
    _free_disc_reddening_for_library_tori(resolved_kwargs, provenance, structural_params)
    _check_alpha_fe_explicit_prior(resolved_kwargs, provenance, ssp_data)
    _refuse_explicit_grid_overhang(resolved_kwargs, provenance, structural_params)
    _check_dig_logu_reach(resolved_kwargs, provenance, structural_params)
    _approx = kwargs.get("approx")
    _warn_free_redshift_onset_ceiling(resolved_kwargs)
    _warn_redshift_law_support(resolved_kwargs, structural_params)
    _default_nonparametric_bin_edges_from_z(resolved_kwargs)
    _check_met_bins_fit_cosmic_age(resolved_kwargs, kwargs)

    final_params = Parameters(
        **resolved_kwargs,
        _grammar_validated=True,
        _timing_excluded=timing_dropped,
        # Which names only an ``all_params: FREE`` wildcard freed: the spec distinguishes them
        # from a FREE the user wrote by name (the screened-fracAGN settlement reads it).
        _wildcard_freed=frozenset(n for n, t in provenance.items() if t == "wildcard_free"),
    )
    # Fill in provenance for params not touched by user/wildcard
    for name in list(final_params._distributions.keys()):
        provenance.setdefault(name, "registry_default")
    object.__setattr__(final_params, "_group_provenance", provenance)
    object.__setattr__(final_params, "_grid_resolution", grid_labels)
    object.__setattr__(final_params, "_parse_inputs", parse_inputs)

    # Raised HERE, after the groups have been translated and validated, not at
    # the top. A caller with a malformed group AND no redshift should hear about
    # the group: it is the more specific of the two complaints, and the one they
    # can act on. Checking first made `parse_groups(radio=True)` answer with
    # "redshift is required" instead of the bool-gate advice that explains what
    # `radio=True` should have been.
    if not redshift_was_given and not allow_empty_wildcard:
        raise ValueError(
            "redshift is required. Specify one of:\n"
            "  - redshift=Fixed(z)             a known redshift\n"
            "  - redshift=Uniform(lo, hi)      a photo-z fit\n"
            "  - redshift=<any Distribution>   any other prior\n"
            "\n"
            "It used to default to Fixed(0.1), which put every model that "
            "omitted it at z=0.1 without saying so."
        )

    _warn_silently_fixed_parameters(final_params, param_partition, kwargs)
    _warn_firrc_slope_degeneracy(final_params)

    # Validate diffuse_screen (#2533): requires both attenuation and emission.
    # The translated structural keys are `dust_model` (attenuation type, "off"
    # when disabled/omitted -- see the "omitted = off" injection above) and
    # `dust_emission` (the emission engine name, absent when no type was
    # given): NOT `dust_attenuation`, which is only ever a raw *user* kwarg
    # key, never written into `structural_kwargs` by the translators.
    if structural_kwargs.get("dust_ir_diffuse_screen"):
        # Check that dust_attenuation is active
        atten_type = structural_kwargs.get("dust_model")
        if not atten_type or atten_type == "off":
            raise ValueError(
                "dust_emission={'diffuse_screen': True} requires dust_attenuation to be active. "
                "Attenuation off or set to 'none' cannot provide dust_diff_transmission. "
                "Enable dust attenuation with dust_attenuation={'type': 'single_component' "
                "or 'two_component'} or set diffuse_screen=False."
            )
        # Check that dust_emission is active
        emis_type = structural_kwargs.get("dust_emission")
        if not emis_type:
            raise ValueError(
                "dust_emission={'diffuse_screen': True} requires a dust_emission type to be "
                "specified. Set dust_emission={'type': ...} (e.g., 'modified_blackbody', "
                "'dale2014', ...) or set diffuse_screen=False."
            )

    return final_params


#: Marks a provenance tag whose prior was resolved to a component's grid support.
_GRID_NARROWED_SUFFIX = "_grid"

#: Marks a wildcard-FREE that found no declared prior and left the parameter
#: Fixed. Both suffixes annotate the *outcome* of a resolution whose *intent*
#: is carried by the base tag, so :func:`_base_provenance` strips either.
_WILDCARD_PINNED_SUFFIX = "_pinned"
#: Outcome marker of a parameter the selected component frees when the caller left it
#: untouched: ``registry_default_library_free`` is still a default, so it round-trips
#: through :func:`parameters_to_groups` as one (#4129).
_LIBRARY_FREE_SUFFIX = "_library_free"


def _base_provenance(tag: str) -> str:
    """Strip outcome markers, leaving how the value was *chosen*.

    ``wildcard_free_grid`` still means "this came from ``all_params: FREE``";
    the suffix only records that the declared range was then resolved to
    the selected component's grid. Round-tripping through
    :func:`parameters_to_groups` has to see the base tag, or a narrowed
    parameter loses its wildcard intent and gets emitted as an explicit
    override instead of collapsing back into ``all_params``.

    ``wildcard_free_pinned`` is the same shape (#1726): the wildcard did reach
    the parameter, it simply found no declared prior and left it Fixed. The
    suffix exists so ``spec.summary()`` can report the outcome rather than the
    request, and must not make the parameter round-trip as an explicit override
    the user asked for ``all_params: FREE`` and that is what ``to_groups()``
    should hand back.

    Parameters
    ----------
    tag : str
        Raw provenance tag.

    Returns
    -------
    str
        The tag without its outcome marker.
    """
    for suffix in (_GRID_NARROWED_SUFFIX, _WILDCARD_PINNED_SUFFIX, _LIBRARY_FREE_SUFFIX):
        if tag.endswith(suffix):
            return tag[: -len(suffix)]
    return tag


#: Provenance tags whose prior came from the *declaration*, not from the user.
#:
#: ``FREE`` is a request to sample a parameter, not a statement about its range
#: the range comes from the declared ``free_prior``. Those are the only ones
#: safe to narrow. ``user_prior`` means the caller wrote a distribution by hand;
#: overriding that would be silently substituting a different model for the one
#: they asked for, so it is left alone and merely warned about.
_DECLARATION_SOURCED_FREE = frozenset({"user_free", "wildcard_free"})


def _free_disc_reddening_for_library_tori(resolved_kwargs, provenance, structural_params):
    """Free ``agn_ebv_disc`` at its declared prior when an AGNfitter-rX torus leaves it unset.

    The library tori take no gray Type-1/2 mask, so the disc's own reddening is its only
    obscuration, as in AGNfitter-rX, which samples ``EBVbbb`` (#4129).
    Only an untouched parameter (``registry_default``) is freed: a value, a prior or an
    ``all_params`` wildcard the caller wrote is kept as given. Mutates both dicts.
    """
    from tengri.parameters.opening_angle import LIBRARY_GEOMETRY_TORI

    name = "agn_ebv_disc"
    torus = getattr(structural_params, "agn_torus_block", None)
    if torus not in LIBRARY_GEOMETRY_TORI or provenance.get(name) != "registry_default":
        return
    if name not in resolved_kwargs:
        return
    resolved_kwargs[name] = _expand_free(name, structural_params.get_distribution(name))
    provenance[name] = "registry_default" + _LIBRARY_FREE_SUFFIX


def _selected_component(selector: str, structural) -> str | None:
    """Which component is selected for ``selector``, or ``None``.

    Derives the structural attribute from the selector rather than consulting a
    second table: ``"dust.emission"`` -> ``dust_emission``, ``"agn.disc"`` ->
    ``agn_disc_block``. An earlier draft hand-maintained that mapping, which
    made it a second census that had to agree with
    :data:`~tengri.components.grid_support.GRID_SUPPORT`: registering a
    component there would silently not be narrowed, with nothing failing. That
    is the same drift this whole area exists to remove, so it is derived.

    Parameters
    ----------
    selector : str
        Dotted selector, e.g. ``'agn.disc'``.
    structural : Parameters
        Structural-only spec carrying the component selections.

    Returns
    -------
    str or None
        The selected component name, or ``None`` when this spec makes no such
        selection.

    Notes
    -----
    **JIT-compatible**: not applicable; composition-time only.

    Narrowing keys on the *selected* component, which is what makes it safe for
    a shared parameter: ``agn_log_mbh`` is consumed by the analytic discs too,
    and they are untouched because they carry no grid.
    """
    base = selector.replace(".", "_")
    # The WG00 screen is selected by dust_model, not a dust_attenuation attribute
    # (#2862). It is the one selector whose attribute name is not derived.
    if selector == "dust.attenuation":
        base = "dust_model"
    # The shock library is ``shock_model``; ``shock`` itself is the on/off flag. With the
    # component off the spec carries no shock parameters, so there is nothing to narrow.
    if selector == "shock":
        base = "shock_model"
    # A self-contained AGN model is named by ``agn_model``; a composable one reads
    # "composable" there and is covered by its block selectors.
    if selector == "agn":
        base = "agn_model"
    for attr in (base, f"{base}_block"):
        value = getattr(structural, attr, None)
        if isinstance(value, str):
            return value
    return None


#: Provenance tags of an explicit value or prior the user wrote by hand.
_EXPLICIT_TAGS = frozenset({"user_fixed", "user_prior"})


def _selected_grid_supports(structural) -> list[tuple[str, str, dict]]:
    """``(selector, name, support)`` for each selected component with a registered support.

    Parameters
    ----------
    structural : Parameters
        Structural-only spec carrying the component selections.

    Returns
    -------
    list of tuple
        One entry per selected component whose grid support is installed. A
        component whose grid is absent contributes nothing, so the declaration
        stands for it.

    Notes
    -----
    **JIT-compatible**: not applicable; composition-time only.
    """
    from tengri.components.grid_support import GRID_SUPPORT, grid_support

    selected: list[tuple[str, str, dict]] = []
    for selector in sorted({sel for sel, _ in GRID_SUPPORT}):
        name = _selected_component(selector, structural)
        if name is None:
            continue
        support = grid_support(selector, name)
        if support:
            selected.append((selector, name, support))
    return selected


def _physically_admissible(pname: str, lo: float, hi: float) -> bool:
    """Whether every registry bound check for ``pname`` accepts ``(lo, hi)``.

    A widened grid support can cross a physical limit the declaration respects:
    ``dust_lgU``'s support reaches ``lgU = -3`` while the registry holds it to
    ``[0, 7]``. Those checks live on the component declarations, so each
    declaration bucket is consulted for the name.

    Parameters
    ----------
    pname : str
        Canonical parameter name.
    lo, hi : float
        Candidate bounds.

    Returns
    -------
    bool
        ``True`` when no declaration that names ``pname`` rejects the bounds.

    Notes
    -----
    **JIT-compatible**: not applicable; composition-time only.
    """
    from tengri.parameters import _builders

    for bucket in _builders._LAZY_DECL_SOURCES:
        entry = _builders._resolve_lazy_bucket(bucket).get(pname)
        if entry is not None and not entry[1](lo, hi):
            return False
    return True


def _reach_of(resolved: dict) -> dict[str, tuple[float, float]]:
    """``{param: (lo, hi)}`` of every resolved distribution that has bounds."""
    return {k: tuple(v.bounds) for k, v in resolved.items() if hasattr(v, "bounds")}


def _narrow_free_priors_to_grid(
    resolved: dict, provenance: dict[str, str], structural
) -> dict[str, str]:
    """Resolve a declaration-supplied free prior to its component's grid support.

    A template-backed component clips its parameters onto the grid axes it
    interpolates over, where ``jnp.clip`` is flat: the SED is bit-identical and
    the gradient is exactly zero (#1586). A ``FREE`` parameter is a request to
    sample it, so its range is the one the selected backend can actually
    evaluate. Owner ruling 2026-10-14 (#2626, #2244): the free prior resolves to
    the selected backend's **full** support, even where that is wider than the
    registry declaration -- ``neb_logZ_gas`` on Cue spans its trained range, and
    a declaration that overhangs the grid is replaced rather than intersected.
    The declaration stays the prior only for a component with no registered
    support.

    Mutates ``resolved`` in place and retags ``provenance`` with the ``_grid``
    suffix. The returned labels feed ``Parameters.summary()``, which shows
    ``[resolved to <backend> grid: lo..hi]`` so the printed range is never the
    declared one silently.

    Parameters
    ----------
    resolved : dict
        Resolved ``{param_name: Distribution}`` kwargs, mutated in place.
    provenance : dict of str to str
        Resolution tag per parameter, mutated in place.
    structural : Parameters
        Structural-only spec carrying the component selections.

    Returns
    -------
    labels : dict of str to str
        ``{param_name: "<backend> grid: lo..hi"}`` for each resolved parameter.

    Raises
    ------
    ParameterError
        If two selected components resolve the same parameter to disjoint
        supports, so no value is evaluable by both.

    Notes
    -----
    **JIT-compatible**: not applicable; composition-time only.

    - Only :class:`~tengri.parameters.priors.Uniform` and
      :class:`~tengri.parameters.priors.IsotropicInclination` declarations are
      resolved, each keeping its shape on the narrowed range. Any other
      declaration keeps its prior and falls through to the
      warning in ``Parameters._warn_on_grid_overhang``.
    - The **declaration is never edited** in the registry. ``dust_lgU`` is
      shared with ``draine2021_pah_ir``, whose grid need not match
      ``astrodust``'s; that is why the constraint lives per
      ``(component, parameter)``; see :mod:`tengri.components.grid_support`.
    - An explicit user prior is never resolved here; see
      :func:`_refuse_explicit_grid_overhang`.
    """
    from tengri.components.grid_support import (
        SHARED_WITH_DISC,
        WARN_ONLY_SUPPORT,
        grid_refusal_message,
        support_shift,
    )
    from tengri.config.exceptions import ParameterError

    labels: dict[str, str] = {}
    cue_nitrogen = getattr(structural, "cue_nitrogen", "absolute")
    for selector, name, support in _selected_grid_supports(structural):
        for pname, (g_lo, g_hi) in support.items():
            if provenance.get(pname) not in _DECLARATION_SOURCED_FREE:
                continue
            if (selector, name) in WARN_ONLY_SUPPORT and pname in SHARED_WITH_DISC:
                continue
            dist = resolved.get(pname)
            if not isinstance(dist, (Uniform, IsotropicInclination)):
                continue
            # An offset parameter (gas_logno, #2693) is bounded through its shift.
            s_lo, s_hi = support_shift(
                selector, name, pname, _reach_of(resolved), {"cue_nitrogen": cue_nitrogen}
            )
            new_lo, new_hi = g_lo - s_lo, g_hi - s_hi
            if g_lo == g_hi:
                raise ParameterError(
                    grid_refusal_message(selector, name, pname, "is free", (g_lo, g_hi))
                )
            if not _physically_admissible(pname, new_lo, new_hi):
                # The widened support crosses a physical limit the registry
                # enforces (dust_lgU: [0, 7]). Keep as much of the declared
                # range as is both admissible and inside the support.
                dlo, dhi = dist.bounds
                new_lo, new_hi = max(new_lo, dlo), min(new_hi, dhi)
                if new_lo >= new_hi or not _physically_admissible(pname, new_lo, new_hi):
                    continue
            if pname in labels:
                # A second selected component registers the same parameter: the
                # value must be evaluable by both, so intersect the supports.
                cur_lo, cur_hi = resolved[pname].bounds
                new_lo, new_hi = max(new_lo, cur_lo), min(new_hi, cur_hi)
                if new_lo >= new_hi:
                    raise ParameterError(
                        f"{pname!r}: the selected components have disjoint grid supports "
                        f"(the last is {selector}={name!r}, [{g_lo:g}, {g_hi:g}]), so no "
                        f"value of {pname} is evaluable by both. Select components that "
                        f"share a support for {pname}."
                    )
            default = dist.default
            if default is not None:
                default = min(max(default, new_lo), new_hi)
            # The resolved prior keeps the declaration's shape on the narrowed range:
            # an isotropic inclination stays uniform in cos i.
            resolved[pname] = type(dist)(
                new_lo,
                new_hi,
                dist.description,
                units=dist.units,
                default=default,
            )
            provenance[pname] = _base_provenance(provenance[pname]) + _GRID_NARROWED_SUFFIX
            labels[pname] = f"{name} grid: {new_lo:g}..{new_hi:g}"
    return labels


def _refuse_explicit_grid_overhang(resolved: dict, provenance: dict[str, str], structural) -> None:
    """Refuse an explicit value or prior that reaches past a component's grid (#2626).

    A ``Fixed`` value or an explicit user prior outside the selected backend's
    support would be clipped onto an edge node, bit-identical and with a zero
    gradient. The user stated it, so the build refuses it rather than warning.
    Components in :data:`~tengri.components.grid_support.EXTRAPOLATING_SUPPORT`
    (Cue, a neural emulator) are exempt and keep their warning.

    Parameters
    ----------
    resolved : dict
        Resolved ``{param_name: Distribution}`` kwargs.
    provenance : dict of str to str
        Resolution tag per parameter.
    structural : Parameters
        Structural-only spec carrying the component selections.

    Raises
    ------
    ParameterError
        Naming the parameter, the component, the value or range, and the extent.

    Notes
    -----
    **JIT-compatible**: not applicable; composition-time only.
    """
    from tengri.components.grid_support import (
        EXTRAPOLATING_SUPPORT,
        WARN_ONLY_SUPPORT,
        describe_clipping,
        grid_refusal_message,
        support_shift,
    )
    from tengri.config.exceptions import ParameterError

    cue_nitrogen = getattr(structural, "cue_nitrogen", "absolute")
    for selector, name, support in _selected_grid_supports(structural):
        if (selector, name) in EXTRAPOLATING_SUPPORT | WARN_ONLY_SUPPORT:
            continue
        for pname, extent in support.items():
            if _base_provenance(provenance.get(pname, "")) not in _EXPLICIT_TAGS:
                continue
            dist = resolved.get(pname)
            if dist is None or dist.bounds[0] is None or dist.bounds[1] is None:
                continue
            s_lo, s_hi = support_shift(
                selector, name, pname, _reach_of(resolved), {"cue_nitrogen": cue_nitrogen}
            )
            active = (dist.bounds[0] + s_lo, dist.bounds[1] + s_hi)
            detail = describe_clipping(active, extent)
            if detail is not None:
                raise ParameterError(grid_refusal_message(selector, name, pname, detail, extent))


def _check_dig_logu_reach(resolved: dict, provenance: dict[str, str], structural) -> None:
    """Refuse or warn when the DIG ionization parameter can leave the backend's table (#3470).

    The DIG component is evaluated at ``neb_logU + neb_dig_delta_logU``. Each parameter is
    inside its own support, so the one-parameter checks pass while the sum reaches below the
    table's ``neb_logU`` axis, where the lookup clips and the gradient is exactly zero. An
    explicit value or prior on either parameter is refused, because the user stated a
    configuration the table cannot evaluate; the declared free defaults warn with the share of
    the joint prior that falls below the table. Backends in
    :data:`~tengri.components.grid_support.EXTRAPOLATING_SUPPORT` (Cue, which holds and flags
    the query itself) are exempt.

    Parameters
    ----------
    resolved : dict
        Resolved ``{param_name: Distribution}`` kwargs.
    provenance : dict of str to str
        Resolution tag per parameter.
    structural : Parameters
        Structural-only spec carrying the component selections.

    Raises
    ------
    ParameterError
        For an explicit value or prior whose ``logU + delta`` range reaches below the table.

    Notes
    -----
    **JIT-compatible**: not applicable; composition-time only.
    """
    from tengri.components.grid_support import EXTRAPOLATING_SUPPORT, dig_logu_below_fraction
    from tengri.config.exceptions import GridSupportWarning, ParameterError, warn_measured

    frac, delta = resolved.get("neb_dig_frac"), resolved.get("neb_dig_delta_logU")
    logu = resolved.get("neb_logU")
    if frac is None or delta is None or logu is None:
        return
    if frac.is_fixed and float(frac.value) == 0.0:
        return
    bounds = (logu.bounds, delta.bounds)
    if any(b[0] is None or b[1] is None for b in bounds):
        return
    explicit = any(
        _base_provenance(provenance.get(n, "")) in _EXPLICIT_TAGS
        for n in ("neb_logU", "neb_dig_delta_logU")
    )
    for selector, name, support in _selected_grid_supports(structural):
        extent = support.get("neb_logU")
        if selector != "neb" or extent is None or (selector, name) in EXTRAPOLATING_SUPPORT:
            continue
        reach_lo = logu.bounds[0] + delta.bounds[0]
        if reach_lo >= extent[0] - 1e-9:
            continue
        what = (
            f"neb_logU in [{logu.bounds[0]:g}, {logu.bounds[1]:g}] plus neb_dig_delta_logU in "
            f"[{delta.bounds[0]:g}, {delta.bounds[1]:g}] reaches {reach_lo:g}, below the "
            f"neb_logU axis [{extent[0]:g}, {extent[1]:g}] of neb={name!r}"
        )
        if explicit:
            raise ParameterError(
                f"{what}: the DIG query would be clipped onto the edge node (bit-identical, "
                f"zero gradient). Narrow neb_dig_delta_logU or neb_logU so their sum stays "
                f"at or above {extent[0]:g}, or set neb_dig_frac to Fixed(0)."
            )
        share = dig_logu_below_fraction(logu.bounds, delta.bounds, extent[0])
        warn_measured(
            f"{what}; {share:.0%} of the joint prior falls below it, where the DIG component "
            f"does not respond (clipped, zero gradient).",
            GridSupportWarning,
            stacklevel=2,
            share_below_table=share,
            reach_lo=float(reach_lo),
        )


def _settle_timing_pairs_for_build(resolved: dict, provenance: dict[str, str]) -> frozenset[str]:
    """Keep one of each ``*_frac`` / ``*_gyr`` timing pair (#2748).

    See :func:`~tengri.parameters.timing.settle_timing_pairs`.

    Returns the dropped names, which ``Parameters`` must leave out of its spec.
    """
    from tengri.parameters.timing import settle_timing_pairs

    redshift = resolved.get("redshift")
    fixed_z = redshift.value if isinstance(redshift, Fixed) else None
    return settle_timing_pairs(resolved, provenance, redshift_fixed=fixed_z)


_USER_TAGS = frozenset({"user_free", "user_prior", "user_fixed"})


def _settle_group_latents(
    resolved: dict, provenance: dict[str, str], excluded: frozenset[str]
) -> frozenset[str]:
    """Decide, per registered group transform, whether the model samples its latents (#4299).

    The rule is :func:`~tengri.parameters.group_transforms.latent_mode_on`; here the library
    default is read from the provenance tag (``wildcard_free`` or ``user_free``), never from
    the prior's value: an explicit ``Uniform(0.1, 10)`` is ``user_prior`` and stays OFF. ON
    replaces the physical distributions by the latents, Uniform(0, 1); the physical names stay
    valid keys (derived outputs, authoritative when a params dict carries them) but have no
    distribution. OFF makes the latent names invalid.

    Parameters
    ----------
    resolved : dict
        Resolved ``{name: Distribution}`` kwargs, edited in place.
    provenance : dict
        Provenance tags, edited in place.
    excluded : frozenset of str
        Names already dropped from the spec.

    Returns
    -------
    frozenset of str
        ``excluded`` plus the names the decision drops.
    """
    from tengri.parameters.group_transforms import _REGISTRY, latent_mode_on

    sfh_type = resolved.get("mean_sfh_type")
    free_tags = {"wildcard_free", "user_free"}
    dropped = set(excluded)
    for transform in _REGISTRY.values():
        is_on = latent_mode_on(
            transform,
            sfh_type,
            library_free=lambda n: (
                n in resolved and not resolved[n].is_fixed and provenance.get(n) in free_tags
            ),
            user_named=lambda n: provenance.get(n) in _USER_TAGS,
        )
        if not is_on:
            for name in transform.latent_names:
                resolved.pop(name, None)
                provenance.pop(name, None)
            dropped |= set(transform.latent_names)
            continue
        for name in transform.physical_names:
            resolved.pop(name)
            provenance.pop(name, None)
        for name in transform.latent_names:
            # A default fill (registry_default, wildcard_fixed) is replaced: the latent is the
            # prior. Only an explicit user prior on a latent is kept.
            if provenance.get(name) not in _USER_TAGS:
                resolved[name] = Uniform(0.0, 1.0, default=0.5)
                provenance[name] = "latent_free"
        dropped |= set(transform.physical_names)
    return frozenset(dropped)


def _warn_redshift_law_support(resolved: dict, structural) -> None:
    """Warn when the redshift prior reaches beyond the table of a redshift-reading law (#3470).

    A law that reads the model redshift from a table (``narayanan_z``, nodes z = 0 to 6) holds
    the end node outside it, so the curve is constant and its gradient in z exactly zero there.
    Nothing else says so at build.

    Parameters
    ----------
    resolved : dict
        Resolved ``{param_name: Distribution}`` kwargs.
    structural : Parameters
        Structural-only spec carrying the dust-law selections.

    Notes
    -----
    **JIT-compatible**: not applicable; composition-time only. Warns once per law with a
    :class:`~tengri.config.exceptions.GridSupportWarning` carrying ``redshift_lo``,
    ``redshift_hi``, ``support_lo`` and ``support_hi``.
    """
    from tengri.components.dust.laws._registry import law_kwarg_names, law_redshift_breakpoints
    from tengri.config.exceptions import GridSupportWarning, warn_measured

    dist = resolved.get("redshift")
    if dist is None:
        return
    z_lo, z_hi = (float(b) for b in dist.bounds)
    laws = {
        law
        for law in (getattr(structural, a, None) for a in ("dust_law_bc", "dust_law_diff"))
        if isinstance(law, str)
    }
    for law in sorted(laws):
        if "redshift" not in law_kwarg_names(law):
            continue
        nodes = law_redshift_breakpoints(law)
        if not nodes:
            continue
        s_lo, s_hi = min(nodes), max(nodes)
        if z_lo >= s_lo - 1e-9 and z_hi <= s_hi + 1e-9:
            continue
        warn_measured(
            f"dust law {law!r} reads the redshift from a table that spans z = {s_lo:g} to "
            f"{s_hi:g}; the redshift prior [{z_lo:g}, {z_hi:g}] reaches beyond it, where the "
            f"end node is held, so the curve is constant and has no redshift gradient there.",
            GridSupportWarning,
            stacklevel=2,
            redshift_lo=z_lo,
            redshift_hi=z_hi,
            support_lo=float(s_lo),
            support_hi=float(s_hi),
        )


def _warn_free_redshift_onset_ceiling(resolved: dict) -> None:
    """Warn once when a free redshift can place a Fixed Gyr onset before the Big Bang.

    An absolute Gyr onset given as ``Fixed(x)`` is the shim of its fraction of
    age(z) (#2748). It does not scale with the galaxy's age, so when redshift is
    free a draw near the redshift range's upper (younger-universe) end can place
    it above the age of the universe there. The forward model truncates such a
    draw and conserves the formed mass (#2521), so this only warns.

    Parameters
    ----------
    resolved : dict
        Final resolved ``{param_name: Distribution}`` kwargs.

    Notes
    -----
    **JIT-compatible**: not applicable; composition-time only.

    A ``Fixed`` redshift returns at once. A fraction carries no such risk: it
    is bounded by age(z) at every draw, so only a Fixed Gyr value is checked.
    """
    from tengri.parameters.timing import timing_frac_params
    from tengri.utils.cosmology import age_at_z

    redshift_dist = resolved.get("redshift")
    if redshift_dist is None or redshift_dist.is_fixed:
        return
    try:
        z_floor, z_ceil = redshift_dist.bounds
    except (AttributeError, NotImplementedError, ValueError):
        return
    if z_floor is None or z_ceil is None or z_ceil <= z_floor:
        return
    age_at_z_ceil = float(age_at_z(float(z_ceil)))

    offenders: list[tuple[str, float]] = []
    for gyr_name in sorted(set(timing_frac_params().values())):
        dist = resolved.get(gyr_name)
        if dist is None or not dist.is_fixed:
            continue
        value = float(dist.value)
        if value > age_at_z_ceil:
            offenders.append((gyr_name, value))
    if not offenders:
        return

    age_at_z_floor = float(age_at_z(float(z_floor)))
    named = ", ".join(f"{n} = {v:.4g} Gyr" for n, v in offenders)
    warn_measured(
        f"redshift is free over [{z_floor:g}, {z_ceil:g}], spanning cosmic ages "
        f"{age_at_z_floor:.4g} down to {age_at_z_ceil:.4g} Gyr. The following Fixed "
        f"absolute Gyr onset(s) exceed {age_at_z_ceil:.4g} Gyr, the age of the "
        f"universe at the redshift range's upper end: {named}. A draw near redshift "
        f"{z_ceil:g} places star formation before the Big Bang; the forward model "
        f"truncates it and still conserves the requested formed mass (#2521), so the "
        f"fit runs and reports no error there. Narrow the redshift prior, or give the "
        f"onset as a fraction of age(z) (the *_frac name), which cannot exceed age(z).",
        FreeRedshiftOnsetCeilingWarning,
        stacklevel=3,
        z_floor=z_floor,
        z_ceil=z_ceil,
        age_at_z_floor=age_at_z_floor,
        age_at_z_ceil=age_at_z_ceil,
        n_offending_params=len(offenders),
        tightest_offender_ceiling_gyr=min(v for _, v in offenders),
    )


#: SFH families whose default (unset) bin ladder is scaled to the source
#: redshift rather than fixed at 0-13.7 Gyr. Distinct from
#: this is a structural setting (``bin_edges_gyr``), not a free-parameter
#: prior, and applies only to the
#: families that share the plain ``DEFAULT_BIN_EDGES_GYR`` ladder --
#: ``continuity_flex``, ``psb_suess2022`` and ``psb_flex`` derive their own
#: edges from other declared parameters (``tflex_gyr`` and friends) and are
#: out of scope here.
_Z_SCALED_DEFAULT_BIN_LADDER_FAMILIES = frozenset(
    {
        "continuity",
        "continuity_young_fraction",
        "dirichlet",
        "bursty_continuity",
        "prospector_beta",
    }
)


def _default_nonparametric_bin_edges_from_z(resolved: dict) -> None:
    """Scale the default nonparametric age-bin ladder to the source redshift.

    ``continuity``, ``dirichlet``, ``bursty_continuity`` and
    ``prospector_beta`` share a bin ladder (``DEFAULT_BIN_EDGES_GYR``: edges
    0, 0.03, 0.1, 0.3, 1, 3, 6 and 13.7 Gyr, i.e. 0 to 13.7 Gyr) fixed
    when no explicit ``bin_edges_gyr`` is given, regardless of
    redshift: at z=6 (age 0.93 Gyr) 3 of 7 default bins lie entirely beyond
    the age of the universe, taking no likelihood while
    ``_mass_conserving_total`` (#2521) still redistributes their nominal
    mass share across the bins that remain reachable, biasing the recovered
    shape toward ages the ladder happens to offer a bin for. This builds the
    default ladder from the source redshift instead, via
    :func:`~tengri.components.stellar.sfh.nonparametric.make_agebins_from_zred`
    (the Prospector-beta scheme, Wang et al. 2023): for a source redshift
    ``<= 3`` the two youngest edges stay fixed (30 Myr, 100 Myr) and the
    remaining interior edges are log-spaced up to 90% of the universe age;
    for ``> 3`` the universe is too young to hold a 100 Myr bin and still
    resolve the rest of cosmic time, so none of the youngest edges are
    fixed: the edges are log-spaced against a grid anchored at 13.47 Myr
    (Prospector-beta's own ``amin = 7.1295`` in log10 yr), which the youngest
    edge itself skips past, matching that scheme's own construction exactly.
    Either way the oldest edge is set to ``age_at_z`` of the source
    redshift -- so no default bin can lie beyond cosmic time.

    An explicit user-supplied ``bin_edges_gyr`` is never touched here, the
    same convention the z-capped onset/age/peak-time *parameters* follow
    (a user's own explicit value is never rewritten): a caller who names their own
    edges has already made the reachability decision, and nothing here
    second-guesses it or warns about it.

    Parameters
    ----------
    resolved : dict
        Resolved ``{param_name: Distribution}`` kwargs, mutated in place by
        setting ``resolved["bin_edges_gyr"]`` when applicable. Also reads the
        structural ``resolved["mean_sfh_type"]`` (str or list) and
        ``resolved["redshift"]``.

    Notes
    -----
    **JIT-compatible**: not applicable; composition-time only --
    ``make_agebins_from_zred`` is itself a NumPy, Python-control-flow
    function and cannot be traced (see
    :class:`~tengri.config.exceptions.NonparametricBinEdgesAtRedshiftCeilingWarning`
    for what that costs when ``redshift`` is free).

    For a ``Fixed`` redshift the ladder is built once, at that value: exact
    for every draw, since there is only one. For a free ``redshift`` the
    edges cannot be re-built per draw (they are not traced quantities), so
    this builds them once, at ``age_at_z`` of the redshift prior's UPPER
    bound -- the youngest universe the prior admits, and so the one ladder
    that stays inside cosmic time for every draw. Emits
    ``NonparametricBinEdgesAtRedshiftCeilingWarning`` in that case, since a
    draw at a lower redshift then sees a ladder that stops short of its own
    (older) age of the universe.
    """
    if resolved.get("bin_edges_gyr") is not None:
        return  # explicit user edges: never overridden (see docstring)

    mean_sfh_type = resolved.get("mean_sfh_type")
    if mean_sfh_type is None:
        return
    types = mean_sfh_type if isinstance(mean_sfh_type, list) else [mean_sfh_type]
    if not (_Z_SCALED_DEFAULT_BIN_LADDER_FAMILIES & set(types)):
        return

    redshift_dist = resolved.get("redshift")
    if redshift_dist is None:
        return
    try:
        z_floor, z_ceil = redshift_dist.bounds
    except (AttributeError, NotImplementedError, ValueError):
        return
    if z_floor is None:
        return

    from tengri.components.stellar.sfh.nonparametric import (
        DEFAULT_N_BINS,
        make_agebins_from_zred,
    )

    is_free = z_ceil is not None and z_ceil > z_floor
    z_for_edges = float(z_ceil) if is_free else float(z_floor)
    resolved["bin_edges_gyr"] = make_agebins_from_zred(zred=z_for_edges, n_bins=DEFAULT_N_BINS)

    if not is_free:
        return

    from tengri.config.exceptions import NonparametricBinEdgesAtRedshiftCeilingWarning
    from tengri.utils.cosmology import age_at_z

    age_at_z_ceil = float(age_at_z(z_for_edges))
    age_at_z_floor = float(age_at_z(float(z_floor)))
    warn_measured(
        f"redshift is free over [{z_floor:g}, {z_ceil:g}]: the default nonparametric "
        f"age-bin ladder is built once, at age_at_z({z_ceil:g}) = {age_at_z_ceil:.4g} Gyr "
        f"(the youngest universe the prior admits), so no bin lies beyond cosmic time "
        f"for any draw. A draw near redshift {z_floor:g} (age {age_at_z_floor:.4g} Gyr) "
        f"therefore has cosmic time between {age_at_z_ceil:.4g} and {age_at_z_floor:.4g} "
        f"Gyr that no bin covers, even though it is available to that draw. Pass an "
        f"explicit sfh={{'bin_edges_gyr': ...}} built from a fixed or point-estimate "
        f"redshift to avoid the tradeoff.",
        NonparametricBinEdgesAtRedshiftCeilingWarning,
        stacklevel=3,
        z_floor=z_floor,
        z_ceil=z_ceil,
        age_at_z_floor=age_at_z_floor,
        age_at_z_ceil=age_at_z_ceil,
    )


def _check_met_bins_fit_cosmic_age(resolved: dict, kwargs: dict) -> None:
    """Refuse metallicity bins with edges older than the cosmic age at redshift.

    The ``met={'type': 'bins'}`` mode assigns metallicity in fixed lookback-time
    bins. The default ladder, ``_DEFAULT_MET_BIN_EDGES_LOG_YR``, has edges
    log10(age/yr) = 6.0, 7.5, 8.5, 9.0, 9.5, 9.9 and 10.14, spanning 1 Myr to
    13.8 Gyr. At
    high redshifts where ``age_at_z(z) < max_edge``, bins beyond cosmic time
    become unreachable (they lie before the Big Bang), making those bins'
    parameters identically inert with zero gradient. This check refuses the
    build and names the unreachable edges, noting that the bin ladder is not
    yet configurable through ``SEDModel.build()`` and pointing to issue #2433
    for future support.

    Mutates nothing; raises instead of silently accepting an invalid config.

    Parameters
    ----------
    resolved : dict
        Resolved ``{param_name: Distribution}`` kwargs, containing the
        final redshift (or None if absent).
    kwargs : dict
        Original groups input from ``parse_groups``, containing the ``met``
        block (or omitted for default met='delta').

    Raises
    ------
    ParameterError
        If the metallicity mode is 'bins' or 'bins_continuity', the redshift
        is fixed or free (both checked), and any bin edge exceeds ``age_at_z(z)``.
        The message names the unreachable edges (in Gyr) and cosmic age,
        noting that the bin ladder is not yet configurable (see #2433).

    Notes
    -----
    **JIT-compatible**: not applicable; composition-time only.

    Called after parameter resolution so redshift is known and ``met`` is
    expanded to its full group dict (structural keys + parameter values).

    Only 'bins' and 'bins_continuity' metallicity modes are checked. Other
    modes ('delta', 'table', 'ramp') do not use lookback-time bins.

    This function does NOT widen or modify a prior. It only refuses (raises)
    when the configuration is physically impossible.
    """
    from tengri.components.stellar.component import _DEFAULT_MET_BIN_EDGES_LOG_YR
    from tengri.utils.cosmology import age_at_z

    met_block = kwargs.get("met", {})
    if not isinstance(met_block, dict):
        return  # Met is off or not a dict (e.g. a bare value)

    met_type = met_block.get("type", "delta")
    if met_type not in ("bins", "bins_continuity"):
        return  # No lookback-time bins to check

    # Use configured bin edges if provided, otherwise the default (see #2433).
    bin_edges_log_yr = met_block.get("met_bin_edges_log_yr", tuple(_DEFAULT_MET_BIN_EDGES_LOG_YR))

    # Convert log10(yr) to Gyr: 10^x yr = 10^(x-9) Gyr
    bin_edges_gyr = [10.0 ** (log_yr - 9.0) for log_yr in bin_edges_log_yr]

    # Get redshift distribution and compute floor
    redshift_dist = resolved.get("redshift")
    if redshift_dist is None:
        return  # No redshift yet (introspection caller); skip check

    z_floor = redshift_dist.bounds[0]
    # Every Distribution passed here has .bounds; a missing floor must raise.
    if z_floor is None:
        raise ParameterError(
            "Cannot check metallicity-history bin reachability: redshift "
            "distribution has no lower bound."
        )

    # Compute cosmic age at redshift floor
    cosmic_age_gyr = float(age_at_z(float(z_floor)))

    # Find unreachable bins: those whose lower edge (start in lookback time)
    # is at or beyond cosmic age. A bin is unreachable when no SSP age falls
    # inside it; the bin's lower edge marks this threshold.
    # bin_edges_gyr[:-1] are the starts; bin_edges_gyr[1:] are the ends.
    bin_starts_gyr = bin_edges_gyr[:-1]
    unreachable_bins = [
        (bin_starts_gyr[i], bin_edges_gyr[i + 1])
        for i in range(len(bin_starts_gyr))
        if bin_starts_gyr[i] >= cosmic_age_gyr
    ]

    if not unreachable_bins:
        return  # All bins reachable; no error

    # Format error message, naming unreachable bins by their [start, end] intervals
    bins_str = ", ".join(f"[{start:.2f}, {end:.2f}]" for start, end in unreachable_bins)
    raise ParameterError(
        f"metallicity-history bins mode (met={{'type': '{met_type}'}}) has "
        f"lookback-time bins unreachable at redshift {z_floor:g}: cosmic age is "
        f"{cosmic_age_gyr:.4g} Gyr, but the following bins lie before the Big Bang: "
        f"{bins_str} Gyr. These bins' parameters will be identically inert.\n\n"
        f"To resolve this, either: (1) use a lower redshift where all bins are reachable, "
        f"(2) provide a custom met_bin_edges_log_yr={{'...'}} whose edges fit within "
        f"cosmic age at your redshift, or (3) use a different metallicity mode. "
        f"See issues #2204 and #2433."
    )


#: Sub-block group name -> the ``structural_params`` attribute naming the
#: component selected for it. Only groups listed here are narrowed; add an
#: entry when another sub-block's parameter partition is wider than any one
#: component's declarations. The six ``agn.*`` entries route through
#: :func:`_agn_subblock_declared_params` (signature introspection) rather
#: than :func:`_declared_param_names` (the ``component_factory._REGISTRY``
#: lookup dust_emission and every other entry here use) -- see
#: :func:`_narrow_outcome_to_selected_component`.
_SUBBLOCK_COMPONENT_ATTR: dict[str, str] = {
    "dust_emission": "dust_emission",
    "agn.disc": "agn_disc_block",
    "agn.torus": "agn_torus_block",
    "agn.nlr": "agn_nlr_block",
    "agn.blr": "agn_blr_block",
    "agn.feii": "agn_feii_block",
    "agn.atten": "agn_attenuation_block",
}


def _declared_param_names(component_type: str) -> frozenset[str] | None:
    """Prefixed parameter names a registered component declares.

    Reads the class-level ``_priors`` that ``SEDModelComponent.__init_subclass__``
    populates, so no instance is built.

    Parameters
    ----------
    component_type : str
        Grammar type name as written in the spec, e.g. ``"dale2014"`` or
        ``"dl07"``. Grammar names that are aliases (``dl07`` -> ``draine_li2007``,
        ``mbb`` -> ``modified_blackbody``) are resolved through
        ``_EMISSION_TYPE_ALIASES`` first; looking them up raw misses the class
        and reports the engine as declaration-free, which silently disables both
        the guard and the wildcard scoping for five production engines.

    Returns
    -------
    frozenset of str or None
        Prefixed names (``dust_alpha_dale``, ...), or ``None`` when the type is
        not a registered component or declares nothing; the caller then leaves
        that group unnarrowed rather than guessing.

    Notes
    -----
    An empty ``_priors`` is **three** questions wearing one shape, and inferring
    from it is wrong for two of them. The component is asked instead:

    * ``declares_no_parameters = True``: genuinely parameter-free
      (``pah_drude``, a pure template shape). Narrowing to the empty set is
      correct: it is what every engine that *does* declare priors gets.
    * ``reads_parameters = {...}``: reads real knobs declared elsewhere.
      ``energy_balance_split``'s warm/cold knobs live in
      ``components/dust/_params.py`` because re-declaring them beside the
      attenuator's would raise a duplicate declaration.
    * neither; unknown, so return ``None`` and leave the wildcard alone rather
      than guess.

    Returning an empty frozenset for the second case would pin every one of that
    engine's parameters; returning ``None`` for the first leaves it freeing the
    whole static union, which is #1482. Both markers exist because the two
    failures are opposite and neither is introspectable.
    """
    from tengri.forward.component_factory import _EMISSION_TYPE_ALIASES, _REGISTRY

    cls = _REGISTRY.get(_EMISSION_TYPE_ALIASES.get(component_type, component_type))
    priors = getattr(cls, "_priors", None)
    if not priors:
        # Empty ``_priors`` is ambiguous, so ask rather than infer. A component
        # that declares ``declares_no_parameters`` is stating it reads nothing,
        # and narrowing it to the empty set is then correct -- it is what every
        # engine that *does* declare priors already gets. Without the marker the
        # wildcard is left alone, because the other reading of an empty _priors
        # is ``energy_balance_split``, whose six knobs live in
        # ``components/dust/_params.py`` and would all be pinned.
        if getattr(cls, "declares_no_parameters", False):
            return frozenset()
        # ...and a component that names the parameters it reads elsewhere is
        # answering the same question from the other side. Without this branch
        # ``energy_balance_split`` stays unnarrowed and ``'*': FREE`` hands the
        # sampler 20 parameters for the 6 it reads (measured).
        declared_elsewhere = getattr(cls, "reads_parameters", None)
        if declared_elsewhere:
            return frozenset(declared_elsewhere)
        return None
    prefix = getattr(cls, "parameter_prefix", "")
    return frozenset(prefix + name for name in priors)


def _narrow_outcome_to_selected_component(
    outcome: dict[str, list[tuple[str, bool]]],
    structural_params,
    wildcard_scopes: dict[str, frozenset[str] | None],
) -> dict[str, list[tuple[str, bool]]]:
    """Restrict a sub-block's wildcard outcome to its selected component's params.

    A sub-block's parameter partition spans every backend it can dispatch to:
    ``dust.emission`` covers 22 names across nine engines. Seven of those carry
    distribution registry defaults and so are freed by ``'*': FREE`` whichever
    engine is selected, which makes the group-level ``any(freed)`` test in
    :func:`_check_wildcard_freed_something` unfalsifiable: it cannot fire even
    when the selected engine got none of *its* parameters freed (#1482).

    ``dale2014`` declares ``dust_alpha_dale`` and ``dust_frac_agn``; both default
    to ``Fixed`` scalars, so ``emission={'type':'dale2014','*':FREE}`` freed seven
    parameters belonging to THEMIS, DL07/DL14, MBB and Schreiber, and none the
    engine reads. Narrowing to the declared set restores the guard.

    Parameters
    ----------
    outcome : dict
        Group name -> list of ``(param_name, was_freed)``.
    structural_params : StructuralParams
        Carries the selected component per sub-block.
    wildcard_scopes : dict
        The SAME per-group scopes :func:`_wildcard_scopes` computed earlier
        in this parse (param name -> the group's actual freeable set). For
        an ``agn.<category>`` group this is consulted INSTEAD of
        re-deriving the declared set from
        :func:`_agn_subblock_declared_params` directly: that raw
        introspection cannot see build-specific narrowing (#2189, RULING
        R15: ``agn_torus_frac`` dropped from the ``agn.torus`` scope when
        fracAGN is active), so re-deriving it here silently un-does that
        narrowing and reports the excluded parameter as "stuck; no
        declared prior" -- true for #1482's dale2014 case, false and
        misleading for this one. Required: the one caller always threads it,
        and a fallback that re-derives an un-narrowed scope could only ever
        re-introduce the bug this argument exists to fix.

    Returns
    -------
    dict
        ``outcome`` with narrowed sub-block entries; other groups pass through.
    """
    narrowed = dict(outcome)
    for group, attr in _SUBBLOCK_COMPONENT_ATTR.items():
        if group not in narrowed:
            continue
        component_type = getattr(structural_params, attr, None)
        if component_type is None:
            continue
        if group.startswith("agn."):
            declared = wildcard_scopes.get(group)
        else:
            declared = _declared_param_names(component_type)
        if declared is None:
            continue  # unregistered or declaration-free: keep the old behavior
        freed = {name for name, was_freed in narrowed[group] if was_freed}
        # Rebuild from the declared set, not by filtering: a declared parameter
        # the wildcard never covered must count as not-freed, or dropping it
        # would empty the list and skip the check entirely.
        narrowed[group] = [(name, name in freed) for name in sorted(declared)]
    return narrowed


def _format_stuck(group: str, stuck: list[str]) -> tuple[str, str, str]:
    """Render the pinned-parameter list and a short-form example for a group.

    Parameters
    ----------
    group : str
        Group name, possibly dotted for a sub-block (``'agn.torus'``).
    stuck : list of str
        Fully-prefixed names of the parameters that stayed ``Fixed``.

    Returns
    -------
    shown : str
        Comma-joined names, truncated with a ``(+N more)`` tail.
    top : str
        Top-level group name: what the caller writes as the kwarg.
    example : str
        A ready-to-paste snippet freeing the first stuck parameter, nested at
        the level the grammar accepts.

    Notes
    -----
    The snippet used to be assembled by the callers as
    ``f"{top}={{{short!r}: Uniform(lo, hi)}}"``, which flattens a sub-block
    parameter to its top-level group: for ``dust.emission`` that produced
    ``dust={'alpha_dale': Uniform(lo, hi)}``. The dust level used to accept
    that spelling and silently discard it, so the advice appeared to work and
    changed nothing; it is now refused outright. Either way the recommendation
    has to name the nesting the parameter actually lives at.
    """
    # Show enough that the caller can see what they meant to free without
    # scrolling; groups run to ~22 params at the widest (dust.emission).
    _LIMIT = 12
    shown = ", ".join(stuck[:_LIMIT]) + (
        f", ... (+{len(stuck) - _LIMIT} more)" if len(stuck) > _LIMIT else ""
    )
    top = group.split(".")[0]
    prefix = f"{top}_"
    first = stuck[0]
    short = first[len(prefix) :] if first.startswith(prefix) else first
    sub = group.split(".", 1)[1] if "." in group else None
    inner = f"{{{short!r}: Uniform(lo, hi)}}"
    example = f"{top}={{{sub!r}: {inner}}}" if sub else f"{top}={inner}"
    return shown, top, example


def _seed_zero_declaration_wildcards(
    outcome: dict[str, list[tuple[str, bool]]], kwargs: dict
) -> dict[str, list[tuple[str, bool]]]:
    """Give a FREE-disposed, zero-declaration group an empty entry in ``outcome``.

    The resolve loop in :func:`parse_groups` only ever adds a group to
    ``wildcard_free_outcome`` by *appending* a ``(param_name, freed)`` pair for
    a parameter it actually visited. When the selected structural variant
    declares no parameters for a group at all, the loop never visits a single
    one, so the group never becomes a key in the outcome dict -- not even with
    an empty list. A wildcard written there then resolves cleanly and the fit
    runs with nothing in that group changed, which is indistinguishable at the
    call site from a wildcard that did its job: there was no per-parameter
    outcome for :func:`_check_wildcard_freed_something` to ever be asked
    about.

    This adds an explicit empty entry for exactly that case. Which groups need
    it is *derived* from ``kwargs`` rather than named by a hand-maintained
    census (#2187): a zero-declaration outcome is not confined to the three
    groups (``igm``, ``radio``, ``shock``) an earlier version of this function
    special-cased. ``met={'type': 'table'}`` and a ``dust_emission`` variant
    whose grid-support scope is the empty frozenset (``dh02_ce01``,
    ``pah_drude``) tag every one of their parameters
    ``wildcard_fixed_inactive`` before the resolve loop ever records anything,
    and an AGN sub-block whose params fall outside the shared AGN scope
    (``agn.feii`` under ``qsogen_balmer``) does the same -- none of those were
    in the census, so their wildcards resolved silently. AGN is the sharpest
    case: once each ``agn.<category>`` wildcard is scoped to what the SELECTED
    block type declares and owns (:func:`_agn_subblock_declared_params`, rather
    than the shared all-active-blocks union), EVERY one of the six categories
    can reach an empty scope for some registered type, so naming them by
    measured exception was never going to hold. Walking every dict
    the caller actually passed makes the set exhaustive by construction
    instead of by memory: it will keep working for a future component that
    reaches zero under some structural choice nobody has measured yet.

    Parameters
    ----------
    outcome : dict
        Group name -> list of ``(param_name, was_freed)``, as built by the
        resolve loop (and narrowed by
        :func:`_narrow_outcome_to_selected_component`).
    kwargs : dict
        :func:`parse_groups` kwargs after Pass-0 wildcard-key normalization
        AND after :func:`_validate_user_keys` has run, so every
        ``all_params``/``other_params`` spelling is already the internal
        ``'*'`` (:data:`tengri.parameters.sentinels.WILDCARD_KEY`) and every
        surviving dict-valued kwarg key names a recognized group or sub-block.

    Returns
    -------
    dict
        ``outcome`` with an empty list added for each zero-declaration group
        or sub-block whose wildcard disposition is ``FREE``. A group already
        present in ``outcome``, or whose disposition is not ``FREE`` (unset,
        or ``Fixed(DEFAULT)`` -- imperative and never a candidate for this),
        passes through untouched.
    """
    seeded = dict(outcome)

    def _maybe_seed(name: str, group_dict: object) -> None:
        if name in seeded:
            return
        if isinstance(group_dict, dict) and group_dict.get(WILDCARD_KEY) is FREE:
            seeded[name] = []

    # Top level: every dict-valued kwarg IS a group (post-validation), so the
    # walk over kwargs.items() is the census -- no group name is hardcoded.
    for key, value in kwargs.items():
        _maybe_seed(key, value)

    # Sub-blocks: derive the dotted paths from the grammar's own structural
    # census rather than a second hand list, so a new sub-block is covered the
    # moment it is registered there.
    for path in sorted(k for k in _GROUP_STRUCTURAL_KEYS if "." in k):
        parent, child = path.split(".", 1)
        parent_dict = kwargs.get(parent)
        if not isinstance(parent_dict, dict):
            continue
        _maybe_seed(path, parent_dict.get(child))

    return seeded


def _without_twinned_gyr_aliases(entries: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """Drop the Fixed-only ``*_gyr`` timing aliases whose ``*_frac`` twin is covered (#2748).

    A timing alias is the Fixed shim of its fraction, never a parameter the
    wildcard could free: the twin carries the freedom, so the alias is neither
    counted as covered nor named as stuck.
    """
    from tengri.parameters.timing import timing_frac_params

    covered = {name for name, _ in entries}
    twinned = {gyr for frac, gyr in timing_frac_params(covered).items() if frac in covered}
    return [(name, freed) for name, freed in entries if name not in twinned]


def _empty_scope_reason(group: str, structural_params: Parameters | None) -> str:
    """Why a group's wildcard covers nothing under the selected variant, or ``""``.

    Only the groups whose empty scope has a specific cause say so; the generic
    "declares none" wording stands for the rest.
    """
    if structural_params is None:
        return ""
    agn_present = _agn_in_build(getattr(structural_params, "agn_model", None))
    if group == "radio":
        mode = structural_params.radio_sfr_mode
        reads = _radio_flat_reads(mode, getattr(structural_params, "radio_include_freefree", None))
        if reads:
            # The mode reads these, so the wildcard covered nothing only because each one
            # is already set explicitly.
            return (
                f"The selected star-forming radio mode {mode!r} reads "
                f"{', '.join(sorted(reads))}, and every one of them is already set "
                f"explicitly, so FREE has nothing left to free."
            )
        return (
            f"The selected star-forming radio mode {mode!r} reads none of this group's "
            f"parameters, so there is nothing for FREE to free."
        )
    if group == "radio.agn" and not agn_present:
        return (
            "With no AGN in the model, the AGN radio jet is zero, so the "
            f"{structural_params.radio_agn_model!r} model reads none of these parameters."
        )
    if group == "xray" and not agn_present:
        return (
            f"With no AGN in the model, the X-ray model {structural_params.xray_model!r} "
            "reads none of its parameters, because its only term is the AGN corona."
        )
    if group == "agn.torus":
        torus = getattr(structural_params, "agn_torus_block", None)
        declared = _agn_subblock_declared_params("torus", torus) or frozenset()
        if declared == {"agn_torus_frac"}:
            # The scope was emptied by the #2189 narrowing: the only declared parameter is
            # the torus fraction, which an active fracAGN overrides.
            return (
                f"The {torus!r} torus declares only agn_torus_frac, and the active fracAGN "
                f"(agn_ir_frac > 0) overrides it with the value it derives from the "
                f"dust-absorbed stellar luminosity, so the torus has nothing left to free. "
                f"Free agn_ir_frac at the agn level instead, or fix agn_ir_frac to 0 to fit "
                f"agn_torus_frac."
            )
    return ""


def _check_wildcard_freed_something(
    outcome: dict[str, list[tuple[str, bool]]],
    *,
    structural_params: Parameters | None = None,
) -> None:
    """Adjudicate what an ``all_params: FREE`` wildcard actually freed.

    ``FREE`` resolves each parameter to its declared ``free_prior``. A parameter
    with no ``free_prior`` falls back to its ``prior`` (a ``Fixed`` scalar) and
    stays pinned. A group can therefore hold both kinds, and the wildcard frees
    one subset while leaving the rest frozen. The fit then runs to completion
    with that physics constant, which is indistinguishable from success at the
    call site.

    Four outcomes, four responses:

    * freed everything; silent, the request was honored;
    * covered nothing at all -- the group declares no parameters under this
      configuration, so there was nothing to attempt; :class:`ParameterError`
      (via :func:`_seed_zero_declaration_wildcards`, which is what gives such
      a group an (empty) entry here in the first place -- a group with no
      entry at all is never seen by this function). This used to warn
      (:class:`WildcardNoOpWarning`) rather than raise; #2187 found that a
      warning here is exactly as swallowable as the silence it replaced, and
      an empty wildcard is never useful, so it now raises like the other
      never-intended outcome below;
    * covered something and freed none of it; :class:`ParameterError`, since
      that is never intended;
    * freed some, but not all, of what it covered; :class:`WildcardPartialFreeWarning`
      naming what stayed pinned (issue #1474). A warning rather than a
      refusal because a partial free is sometimes correct: ``dust_Rv`` is
      fixed by definition under a Calzetti law, and six of the ten shipped
      recipes free a strict subset today.

    Parameters
    ----------
    outcome : dict
        Group name -> list of ``(param_name, was_freed)`` for every parameter an
        *active* wildcard-FREE touched. Blocks scoped out by an inactive model
        selection are excluded by the caller and never reach here. A group
        mapped to an empty list means its wildcard covered zero parameters
        (see :func:`_seed_zero_declaration_wildcards`); a group absent
        entirely never had a FREE wildcard worth adjudicating and is not
        reachable here.

    Raises
    ------
    ParameterError
        If any group's wildcard covered zero parameters (nothing to free in
        the first place), or covered one or more parameters and froze every
        one of them.

    Warns
    -----
    WildcardPartialFreeWarning
        If a group's wildcard freed some, but not all, of what it covered.
    """
    for group, entries in sorted(outcome.items()):
        if not entries:
            reason = _empty_scope_reason(group, structural_params)
            raise ParameterError(
                f"'all_params'/'other_params': FREE in group {group!r} "
                f"covers no parameters -- this group declares none to free "
                f"under the selected configuration." + (f" {reason}" if reason else "") + "\n"
                f"FREE resolves each parameter's registry default; with "
                f"nothing declared here there is nothing for it to resolve, "
                f"so the fit would silently not vary anything in this "
                f"group.\n"
                f"Remove the wildcard, or pass explicit priors for the "
                f"parameters you meant to vary (e.g. {group.split('.')[0]}="
                f"{{'param_name': Uniform(lo, hi)}} for whichever parameter "
                f"your chosen configuration actually declares)."
            )
        entries = _without_twinned_gyr_aliases(entries)
        if ("agn_oa_deg", False) in entries and _opening_only_moves_edge(structural_params):
            # Pinned for its zero gradient, not for want of a prior: its own message.
            warnings.warn(
                f"'all_params: FREE' leaves 'agn_oa_deg' fixed: with torus "
                f"{_opening_owner_of(structural_params)!r} the opening angle only moves the hard "
                f"edge between Type 1 and Type 2 sightlines, so its gradient is zero and a "
                f"gradient-based fit cannot move it. Give it an explicit prior to free it "
                f"anyway, or use a torus with an opening-angle axis, such as 'skirtor' or "
                f"'fritz'.",
                WildcardPartialFreeWarning,
                stacklevel=3,
            )
            entries = [entry for entry in entries if entry[0] != "agn_oa_deg"]
        stuck = [name for name, freed in entries if not freed]
        if not stuck:
            # Freed everything it covered; exactly what was asked for.
            continue

        shown, _top, example = _format_stuck(group, stuck)

        if len(stuck) < len(entries):
            warnings.warn(
                f"'all_params: FREE' freed {len(entries) - len(stuck)} of "
                f"{len(entries)} parameters in group {group!r}. These have no "
                f"declared prior, only Fixed defaults, so they stay pinned:\n"
                f"  {shown}\n"
                f"The fit will run with that physics held constant. Pass "
                f"explicit priors for the ones you meant to vary, e.g. "
                f"{example}, or filter "
                f"WildcardPartialFreeWarning if this is deliberate.",
                WildcardPartialFreeWarning,
                stacklevel=3,
            )
            continue

        raise ParameterError(
            f"'all_params: FREE' freed 0 of {len(stuck)} parameters in group "
            f"{group!r}. These have no declared prior, only Fixed defaults:\n"
            f"  {shown}\n"
            f"FREE resolves to each parameter's registry default, and these "
            f"default to Fixed; so the wildcard would leave every one of them "
            f"pinned and the fit would silently not vary this physics.\n"
            f"Pass explicit priors instead, e.g. {example}."
        )


def _warn_silently_fixed_parameters(
    final_params: Parameters, param_partition: dict[str, str], kwargs: dict
) -> None:
    """Warn when a parameter group silently fixes parameters (no disposition).

    Parameters
    ----------
    final_params : Parameters
        The resolved Parameters object with _group_provenance set.
    param_partition : dict[str, str]
        Maps parameter names to their group (group name or "_toplevel", "_structural").
    kwargs : dict
        The parse_groups kwargs after Pass 0 normalization: the user-facing
        ``'all_params'`` / ``'other_params'`` wildcard spellings have already
        been rewritten to the internal ``'*'`` key by
        :func:`_normalize_wildcard_keys` by the time this runs.

    Notes
    -----
    Emits DefaultFixedParametersWarning when a group's parameters are marked as
    "registry_default" provenance AND are Fixed, meaning the user stated no
    'all_params' disposition and those params were pinned at defaults.
    One warning per group, listing the first ~8 parameters and their values.
    """
    provenance = getattr(final_params, "_group_provenance", {})

    # Collect parameters fixed by default (registry_default + Fixed)
    # grouped by their parameter group
    default_fixed_by_group: dict[str, list[tuple[str, float]]] = {}

    # Check whether user provided an explicit met block
    has_met_block = isinstance(kwargs.get("met"), dict)

    for param_name in final_params._distributions:
        # Skip if not in provenance (shouldn't happen) or if not registry_default
        if provenance.get(param_name) != "registry_default":
            continue

        # Skip if not Fixed
        dist = final_params._distributions[param_name]
        if not dist.is_fixed:
            continue

        # Get the group this parameter belongs to
        group = param_partition.get(param_name)
        if group is None or group == "_structural" or group == "_toplevel":
            # Skip structural and toplevel parameters
            continue

        # ``met_*`` sits in the ``sfh`` partition when the user passed no ``met``
        # block, by design (#311/#1720, see ``met_group=`` above). Warning about
        # it under the ``sfh`` label would name a group the user never wrote and
        # hand them a remedy that does not apply: ``sfh={'all_params': Fixed(DEFAULT)}``
        # says nothing about metallicity. Naming the wrong group is worse than
        # staying quiet, so stay quiet.
        if group == "sfh" and param_name.startswith("met_") and not has_met_block:
            continue

        # Per-screen dust shape names (dust_slope_bc, ...) are wildcard-INERT
        # by design (#2428): `per_screen_inert` (`_dust_wildcard_scopes`)
        # excludes every one of them from `all_params: FREE`'s scope
        # unconditionally, so this warning's own remedy ("pass 'all_params':
        # FREE'") is false for them -- naming a false remedy is worse than
        # staying quiet about these 12, the same principle the met_* skip
        # above already applies. A caller who wants one free must name it
        # (``dust_attenuation={'slope_bc': FREE}``), which is not something
        # silently defaulting at the group's wildcard-freeable population
        # was ever going to catch anyway.
        if param_name in _per_screen_full_names():
            continue

        # Collect this parameter as silently-fixed
        value = dist.default
        default_fixed_by_group.setdefault(group, []).append((param_name, value))

    # A group that yielded at least one free parameter cannot have hit the
    # failure this warning exists to catch -- "I configured a group and got
    # nothing free out of it" (#1995). Counting free parameters per group is
    # the test; engagement deliberately is not, because a group can be engaged
    # and still yield nothing free, which is the footgun itself:
    #
    #     sfh={"type": "dpl", "alpha": Fixed(1.5)}   # engaged, n_free == 0
    #
    # Before this, the condition was "did the group state a disposition", a
    # proxy that misfires on the standard ``met={"logzsol": Uniform(...)}``
    # spelling and put 115 warnings into 9 published renders.
    free_by_group: dict[str, int] = {}
    for param_name, dist in final_params._distributions.items():
        if dist.is_fixed:
            continue
        owning_group = param_partition.get(param_name)
        if owning_group is None:
            continue
        free_by_group[owning_group] = free_by_group.get(owning_group, 0) + 1

    # For each group with silently-fixed parameters, check if the user
    # explicitly stated a disposition. Only warn if they didn't.
    for group, params_and_values in default_fixed_by_group.items():
        if free_by_group.get(group, 0):
            continue
        # Determine if the user actually provided this group in kwargs
        if group.startswith("dust."):
            # Sub-group like dust.emission
            parent_group = "dust"
            user_provided = parent_group in kwargs
            group_dict = kwargs.get(parent_group, {})
            if isinstance(group_dict, dict):
                subkey = group.replace("dust.", "")
                group_dict = group_dict.get(subkey, {})
            else:
                group_dict = {}
        elif group == "agn" or group.startswith("agn."):
            user_provided = "agn" in kwargs
            group_dict = kwargs.get("agn", {})
        else:
            user_provided = group in kwargs
            group_dict = kwargs.get(group, {})

        # Only warn if the user explicitly provided this group
        if not user_provided:
            continue

        if not isinstance(group_dict, dict):
            # Group was provided but not as a dict, so skip
            continue

        # Check if user stated a disposition in their provided dict. ``kwargs``
        # (and therefore ``group_dict``) is already Pass-0 normalized, so the
        # wildcard -- however the user spelled it -- is always under the
        # internal ``'*'`` key here; there is no ``'all_params'`` arm to check.
        has_explicit_disposition = "*" in group_dict and _is_wildcard_disposition(group_dict["*"])

        if has_explicit_disposition:
            # User explicitly stated a disposition, so don't warn
            continue

        # Format the parameter list: first ~8 params with values, then ellipsis if more
        formatted_params = []
        for i, (pname, value) in enumerate(params_and_values):
            if i >= 8:
                formatted_params.append(f"... and {len(params_and_values) - 8} more")
                break
            formatted_params.append(f"{pname}={value:.4g}")

        # Say how many actually defaulted, never "all": a group commonly sets
        # some parameters explicitly and leaves the rest to the default.
        n_params = len(params_and_values)
        subject = "parameter" if n_params == 1 else f"{n_params} parameters"
        verb = "was" if n_params == 1 else "were"

        # Repeat the user's own type so the advice can be copied as written: a dict
        # without 'type' is refused for neb, dust_emission, xray and agb_dust.
        type_part = f"'type': {group_dict['type']!r}, " if "type" in group_dict else ""
        message = (
            f"Group {group!r} states no 'all_params' disposition, so its remaining "
            f"{subject} {verb} fixed at declared defaults:\n"
            f"  {', '.join(formatted_params)}\n\n"
            f"To fit them, pass 'all_params': FREE:\n"
            f"  {group}={{{type_part}'all_params': FREE, ...}}\n"
            f"To keep them fixed and silence this warning, say so explicitly:\n"
            f"  {group}={{{type_part}'all_params': Fixed(DEFAULT), ...}}"
        )

        warnings.warn(
            message,
            DefaultFixedParametersWarning,
            stacklevel=4,  # Point to user's parse_groups call
        )


def _warn_firrc_slope_degeneracy(final_params: Parameters) -> None:
    """Warn when a FIRRC *slope* coefficient is freed (per-galaxy degeneracy).

    The mass/redshift FIRRC slopes vary q_IR *across* a sample; at one
    galaxy's fixed (M*, z) they collapse to a single scalar, degenerate with
    the ``radio_*_q0`` normalization. Freeing them only makes sense as
    ``PopulationFitter`` hyperparameters: see ADR-0018 §8a. The
    :class:`RadioFIRRCDegeneracyWarning` category is filterable so a
    deliberate hierarchical fit can silence it.
    """
    from tengri.components.radio._params import (
        FIRRC_SLOPE_PARAMS,
        RadioFIRRCDegeneracyWarning,
    )

    freed = sorted(FIRRC_SLOPE_PARAMS.intersection(final_params.free_params))
    if not freed:
        return
    warnings.warn(
        f"Radio FIRRC slope coefficient(s) {freed} are free, but the FIR-radio "
        f"correlation slopes are degenerate with the normalization at a single "
        f"galaxy's fixed (M*, z); they map to one scalar q_IR, so a per-galaxy "
        f"fit cannot constrain them. Free the normalization instead "
        f"('radio_delv_q0' / 'radio_mcch_q0' / 'radio_q_ir') for the radio-excess "
        f"amplitude, and reserve the slopes for PopulationFitter hyperparameters "
        f"(see ADR-0018 §8a). Filter RadioFIRRCDegeneracyWarning to silence this "
        f"for a deliberate hierarchical fit.",
        RadioFIRRCDegeneracyWarning,
        stacklevel=3,
    )


# ── Internal helpers ───────────────────────────────────────────────────────


def _agn_active_param_set(structural_kwargs: dict) -> frozenset[str]:
    """Params a group-level AGN wildcard should free, scoped to active blocks.

    Thin wrapper over
    ``tengri.components.agn.blocks._consumes.agn_active_param_set``,
    lazy-imported to avoid an import cycle (the agn package imports the priors
    layer that ultimately re-exports this module).
    """
    from tengri.components.agn.blocks._consumes import agn_active_param_set

    return agn_active_param_set(structural_kwargs)


def _law_shape_params(law_name: str) -> frozenset[str]:
    """Declared parameters the named attenuation law reads, from its signature.

    Parameters
    ----------
    law_name : str
        Key in ``DUST_LAWS`` as written in the grammar, e.g. ``"calzetti"``.

    Returns
    -------
    frozenset of str
        Flat parameter names (``dust_Rv``, ``dust_slope``, ...). Empty for a law
        that reads nothing beyond wavelength, and for an unregistered name.

    Notes
    -----
    **JIT-compatible**: no; signature introspection at build time.

    Read off the function signature rather than a maintained table, so a law
    registered later is scoped without editing this module. The signature is the
    only honest source: a law that also declared ``**kwargs`` would *accept*
    ``dust_Rv`` and silently discard it, so "does the call succeed?" cannot
    answer "does this law read this parameter?" - only the named parameters can.
    That catch-all is why the four ``slope``/``delta`` pairs of #2185 shipped;
    it is gone from the laws, and ``tools/check_dust_law_kwargs.py`` refuses a
    new one.

    Two spellings reach the same quantity: the law kwarg (``dust_slope``) and the
    flat parameter (``dust_slope``). ``_TWO_COMPONENT_LAW_PARAMS`` is the
    existing map between them; a signature name already spelled ``dust_*`` is
    its own flat name.

    ``redshift`` is the one name here that is neither (#2199). It is a bare
    model-wide parameter, not a ``dust_*`` key the grammar accepts, so the
    ``dust_``-prefix branch dropped it and ``narayanan_z`` -- the only law whose
    shape depends on it -- was evaluated at z = 0 whatever the model said. A law
    that names it in its signature gets it listed here, which is what puts it in
    ``live_shape_params`` and so both past the single screen's frozen curve cache
    and into the keyword dict that screen splats.
    """
    from tengri.components.dust._apply import _TWO_COMPONENT_LAW_PARAMS
    from tengri.components.dust.laws._registry import DUST_LAWS, law_kwarg_names

    if law_name not in DUST_LAWS:
        return frozenset()

    kwarg_to_flat = {kwarg: flat for kwarg, flat, _ in _TWO_COMPONENT_LAW_PARAMS}
    names = set()
    for kwarg in law_kwarg_names(law_name):
        flat = kwarg_to_flat.get(kwarg)
        if flat is not None:
            names.add(flat)
        elif kwarg.startswith("dust_") or kwarg == "redshift":
            names.add(kwarg)
    return frozenset(names)


@lru_cache(maxsize=1)
def _all_law_shape_params() -> frozenset[str]:
    """Every parameter any registered attenuation law reads.

    Returns
    -------
    frozenset of str
        Union of :func:`_law_shape_params` over ``DUST_LAWS``.

    Notes
    -----
    **JIT-compatible**: no; signature introspection, cached after the first
    call because the law registry is populated at import time and every
    ``parse_groups`` would otherwise re-introspect all 22 laws.

    The ``dust`` wildcard frees the group's parameters *minus* the members of
    this set that the selected laws do not read, so parameters no law takes as
    a shape argument (the Charlot & Fall optical depths) are never narrowed
    away by a law that happens to be shape-free.
    """
    from tengri.components.dust.laws._registry import DUST_LAWS

    return frozenset().union(*(_law_shape_params(name) for name in DUST_LAWS), frozenset())


#: Shape parameters a law reads but that an ``all_params`` wildcard must not free.
#: The power law's UV bump is opt-in: a wildcard keeps the bare Charlot & Fall
#: curve, and the bump is freed only when named explicitly. Laws that read the
#: bump by default (noll09, ...) are not listed here and keep the wildcard freeing it.
_WILDCARD_EXCLUDED_LAW_PARAMS: dict[str, frozenset[str]] = {
    "power_law": frozenset({"dust_bump_strength", "dust_bump_x0", "dust_bump_gamma"}),
}

#: Law slots a two-component/single-component dust model can select. Each is an
#: independent choice, so a shape parameter is live if *any* slot's law reads it.
_DUST_LAW_SLOTS: tuple[str, ...] = ("dust_law_bc", "dust_law_diff", "dust_law_neb")


def _selected_dust_laws(structural_params: Parameters) -> list[str]:
    """Attenuation law names the structural spec selects, one per filled slot.

    Parameters
    ----------
    structural_params : Parameters
        Structural-only spec; the law slots are read off it.

    Returns
    -------
    list of str
        Law names in slot order, with unfilled slots omitted.
    """
    return [
        law
        for law in (getattr(structural_params, slot, None) for slot in _DUST_LAW_SLOTS)
        if law is not None
    ]


def _agn_ir_frac_explicit_and_active(agn_dict: object) -> bool:
    """Whether the raw ``agn={...}`` dict explicitly sets fracAGN active.

    Used to narrow the ``agn.torus`` sub-block's own wildcard scope (#2189,
    RULING R15): whenever fracAGN is explicitly active,
    ``AGNSEDComponent.apply`` (``components/agn/component.py``) OVERRIDES
    whatever ``agn_torus_frac`` the user or wildcard supplied with a value
    derived from the dust-absorbed stellar luminosity (the CIGALE
    skirtor2016 ``agn_power = L_absorbed x fracAGN/(1-fracAGN)`` coupling),
    so freeing ``agn_torus_frac`` under those conditions hands the sampler a
    dimension with zero effect on the SED -- measured (F1): 0.0 relative
    change in photometry across the full ``agn_torus_frac`` range whenever
    fracAGN is explicitly active, versus 8.5x-30.6x otherwise.

    Checked on the RAW dict, before alias/short-key resolution runs (this is
    consulted while computing wildcard scopes, upstream of per-parameter
    resolution) -- every spelling in :data:`_AGN_IR_FRAC_SPELLINGS` is tried,
    since a user may write any of the full/short, canonical/legacy forms.

    Parameters
    ----------
    agn_dict : object
        The raw ``agn`` group value from the caller's kwargs (normally a
        dict; anything else returns ``False``).

    Returns
    -------
    bool
        ``True`` iff fracAGN is explicitly given AND can be nonzero: a free
        prior (``Uniform``, ...; almost surely samples positive), a bare
        positive scalar, or ``Fixed`` at a positive value.
        ``Fixed(DEFAULT)`` (fracAGN's own registry default is 0.0) and an
        explicit ``Fixed(0.0)`` both return ``False`` -- explicit-but-inert,
        not the conflict this guards.
    """
    if not isinstance(agn_dict, dict):
        return False

    written: list[object] = []
    # The canonical spelling, resolved through the builder's OWN view, so
    # every placement the builder honors is seen -- including a shared
    # parameter written inside a sub-block, which the grammar advertises and
    # which used to slip past this guard entirely (R34(b)).
    view = _build_agn_search_view("agn_ir_frac", agn_dict, _agn_param_group("agn_ir_frac"))
    short_name = _extract_short_name("agn_ir_frac", {})
    if short_name in view:
        written.append(view[short_name])
    # The legacy spellings the view does not resolve, at the top level ONLY.
    # fracAGN is a top-level key (R38): every sub-block placement of any of its
    # four spellings is refused by _translate_agn, so scanning sub-dicts here
    # could only ever disagree with what the builder honors -- which is exactly
    # what it did, silently narrowing agn_torus_frac out of the torus wildcard
    # on the strength of a sub-block key the builder dropped.
    for key in _AGN_IR_FRAC_LEGACY_SPELLINGS:
        if key in agn_dict:
            written.append(agn_dict[key])
    # Any active write makes it active: an answer that depended on which
    # spelling was reached first would depend on set iteration order.
    return any(_fracagn_value_is_active(value) for value in written)


def _dust_wildcard_scopes(
    structural_params: Parameters,
    param_partition: dict[str, str],
) -> dict[str, frozenset[str] | None]:
    """Variant scope for ``dust_emission`` and ``dust_attenuation``.

    Parameters
    ----------
    structural_params : Parameters
        Structural-only spec carrying the selected IR engine and law slots.
    param_partition : dict
        Full parameter name -> owning group, from :func:`_partition_by_group`.

    Returns
    -------
    dict
        Group name -> the parameters that variant reads, or ``None`` to leave
        the group unscoped. Same contract as :func:`_wildcard_scopes`.

    Notes
    -----
    **JIT-compatible**: no; build-time introspection.

    Split out of :func:`_wildcard_scopes` because these two entries are the only
    ones derivable from a finished :class:`Parameters` alone -- every other group
    reads its structural choice out of the translated kwargs. That is what lets
    :func:`parameters_to_groups`, which has a spec and no kwargs, ask the same
    question on the way *out* that :func:`_validate_user_keys` asks on the way
    in. Without it the emitter writes back per-parameter entries the selected
    variant never reads, and the round-trip no longer re-parses.
    """
    scopes: dict[str, frozenset[str] | None] = {}

    # ── dust_emission: the selected IR engine's own declarations ──
    # ``dust_eta_balance`` is partitioned into this group (registered whenever
    # dust_emission is set, ``components/dust/_params.py``), but it is READ by
    # the attenuator (``DustAttenuationSEDComponent``/``DustSEDComponent``
    # apply ``L_ir = eta * L_absorbed``), not by any emission engine's own
    # ``predict``. Narrowing this scope to the SELECTED engine's own
    # declared set -- correct for every parameter an engine actually reads --
    # silently orphans ``dust_eta_balance`` for every engine except
    # ``energy_balance_split`` (which states it via its own
    # ``reads_parameters`` marker, see that class): ``dust_emission={'type':
    # 'schreiber2018', 'all_params': FREE}`` would free ``dust_T``/``dust_f_pah``
    # but leave ``dust_eta_balance`` pinned at ``Fixed(1.0)``, reachable by no
    # wildcard at all (``dust_attenuation={'all_params': FREE}`` does not reach
    # it either -- the grammar partitions it into ``dust_emission``, not
    # ``dust_attenuation``). It is live once wired on the attenuator (moves
    # L_ir regardless of which IR engine is selected), so it belongs in every
    # engine's freeable set unconditionally, the same fix
    # ``energy_balance_split``'s marker already applies for itself, generalized
    # here instead of via nine more per-engine markers. Stated here rather than
    # in :func:`_wildcard_scopes` so the round-trip emitter, which reaches this
    # scope through :func:`parameters_to_groups`, gives the same answer.
    _dust_emission_declared = (
        _declared_param_names(structural_params.dust_emission)
        if structural_params.dust_emission is not None
        else None
    )
    scopes["dust_emission"] = (
        None if _dust_emission_declared is None else _dust_emission_declared | {"dust_eta_balance"}
    )

    # ── dust: the attenuation laws the selected slots name ──
    # The group owns both the optical depths (which every law consumes through
    # the Charlot & Fall geometry, not as a curve-shape argument) and the four
    # curve-shape modifiers, which only some laws read. Narrow by removing the
    # shape parameters no selected law names, leaving everything else free.
    dust_group_params = {
        name for name, grp in param_partition.items() if grp == "dust_attenuation"
    }
    if dust_group_params:
        # Read the slots off ``structural_params``, not ``structural_kwargs``:
        # a slot the user did not name is absent from the kwargs but still
        # resolves to a real law (both default to ``power_law``, which reads
        # ``dust_slope``). Consulting the raw kwargs would narrow away a
        # parameter the law in force does read; the failure this prevents,
        # inverted.
        active_shape = frozenset().union(
            *(
                _law_shape_params(law) - _WILDCARD_EXCLUDED_LAW_PARAMS.get(law, frozenset())
                for law in _selected_dust_laws(structural_params)
            ),
            frozenset(),
        )
        # Per-screen shape names (dust_slope_bc, dust_delta_diff, etc.) are
        # EXPLICIT-ONLY: they never participate in wildcard freeing. This
        # ensures that a blanket `all_params: FREE` cannot accidentally
        # double-parametrize a screen. The shared spellings (dust_slope,
        # dust_delta, etc.) are already law-scoped by the logic above; the
        # per-screen variants add per-screen specificity and must be requested
        # by name. Names enumerated via `_per_screen_full_names()` (the
        # canonical OVERRIDE_STEMS x SCREENS product), not a second,
        # hand-typed copy that can drift out of order or out of sync with it.
        per_screen_inert = _per_screen_full_names() & dust_group_params

        scopes["dust_attenuation"] = frozenset(
            dust_group_params - (_all_law_shape_params() - active_shape) - per_screen_inert
        )

    return scopes


def _agn_in_build(agn_model: object) -> bool:
    """Whether the build carries an AGN, from its ``agn_model`` selection.

    ``None`` (no ``agn`` group, or ``agn={'type': 'none'}``) is "no AGN"; anything
    else names a model. This is not :func:`agn_active_param_set`'s test: that function
    returns the empty set only for a falsy model, so it does not treat ``"none"`` as no
    AGN. A composable AGN with every block ``none`` still counts as present, and the
    X-ray corona does read its parameters there (measured: ``xray simple`` with a bare
    composable AGN, ``gamma_agn`` moves the SED by 50.5).
    """
    return bool(agn_model) and agn_model != "none"


def _radio_agn_reads(model: str | None, *, agn_present: bool) -> frozenset[str] | None:
    """The ``radio.agn`` parameters ``model`` reads, or ``None`` for an unknown model.

    With no AGN in the build the jet term is zero, so nothing is read.
    """
    read = _RADIO_AGN_READS_BY_MODEL.get(model)
    if read is None:
        return None
    return read if agn_present else frozenset()


def _radio_xray_wildcard_scopes(
    param_partition: dict[str, str],
    *,
    sfr_mode: str | None,
    include_freefree: bool | None,
    xray_model: str | None,
    xray_alpha_ox_mode: str,
    agn_present: bool,
) -> dict[str, frozenset[str]]:
    """Scope for the flat ``radio`` group and the ``xray`` group, from the variant alone.

    Parameters
    ----------
    param_partition : dict
        Parameter name -> owning group, from :func:`_partition_by_group`.
    sfr_mode : str or None
        The selected star-forming radio mode (``radio_sfr_mode``).
    xray_model : str or None
        The selected X-ray corona model.
    xray_alpha_ox_mode : str
        ``"delta"`` or ``"absolute"`` (#2661).
    agn_present : bool
        Whether the build contains an AGN (:func:`_agn_in_build`).

    Returns
    -------
    dict
        Group name -> the parameters its wildcard may free: only the ones the selected
        variant reads. Only groups that have parameters in the partition appear.

    Notes
    -----
    Takes only what a finished :class:`Parameters` carries, so the round-trip emitter
    (:func:`_spec_variant_scopes`) and the resolver ask the same question. The X-ray
    scope keeps the names the model reads with the AGN selection in force; the binary
    side is what remains with no AGN.
    """
    scopes: dict[str, frozenset[str]] = {}
    radio_flat = {name for name, grp in param_partition.items() if grp == "radio"}
    if radio_flat:
        scopes["radio"] = frozenset(radio_flat & _radio_flat_reads(sfr_mode, include_freefree))
    xray_group_params = {name for name, grp in param_partition.items() if grp == "xray"}
    if xray_group_params:
        reads = _xray_reads(xray_model, agn_present=agn_present, alpha_ox_mode=xray_alpha_ox_mode)
        scopes["xray"] = frozenset(
            xray_group_params - (_XRAY_VARIANT_PARAMS - reads) - _XRAY_UNREACHABLE_PARAMS
        )
    return scopes


def _spec_variant_scopes(
    spec: Parameters, param_partition: dict[str, str]
) -> dict[str, frozenset[str] | None]:
    """Every variant-derived scope, computed from a finished spec alone.

    The round-trip emitter's view of :func:`_wildcard_scopes`: the two dust groups
    (:func:`_dust_wildcard_scopes`) and the flat radio and X-ray groups, so a key the
    parser would refuse is never written back.
    """
    scopes: dict[str, frozenset[str] | None] = dict(_dust_wildcard_scopes(spec, param_partition))
    scopes.update(
        _radio_xray_wildcard_scopes(
            param_partition,
            sfr_mode=getattr(spec, "radio_sfr_mode", None),
            include_freefree=getattr(spec, "radio_include_freefree", None),
            xray_model=getattr(spec, "xray_model", None),
            xray_alpha_ox_mode=getattr(spec, "xray_alpha_ox_mode", None) or "delta",
            agn_present=_agn_in_build(getattr(spec, "agn_model", None)),
        )
    )
    return scopes


def _wildcard_scopes(
    structural_kwargs: dict,
    structural_params: Parameters,
    param_partition: dict[str, str],
    *,
    agn_ir_frac_active: bool = False,
) -> dict[str, frozenset[str] | None]:
    """Per-group scope for ``all_params: FREE``, keyed by group name.

    Parameters
    ----------
    structural_kwargs : dict
        Translated structural choices (``dust_law_bc``, ``shock_norm``, ...).
    structural_params : Parameters
        Structural-only spec, used for the selected ``dust_emission`` engine.
    param_partition : dict
        Parameter name -> owning group, from :func:`_partition_by_group`.
    agn_ir_frac_active : bool, keyword-only
        Whether the raw ``agn={...}`` dict explicitly sets fracAGN active
        (:func:`_agn_ir_frac_explicit_and_active`). When true, ``agn_torus_frac``
        is removed from the ``agn.torus`` sub-block's own wildcard scope
        (#2189, RULING R15): it is overridden and inert whenever fracAGN is
        active, so freeing it would hand the sampler a dead dimension.

    Returns
    -------
    dict
        Group name -> the parameters its wildcard may free, or ``None`` to leave
        the wildcard unnarrowed. Groups absent from the mapping are unnarrowed.

    Notes
    -----
    **JIT-compatible**: no; build-time introspection.

    A group's declared parameters span every structural variant it can dispatch
    to, but a build selects one. Freeing the whole superset hands the sampler
    dimensions the selected variant never reads: flat directions explored at
    full cost whose posterior comes back equal to the prior, with nothing in the
    fit saying why. That is #1482, measured there as six inert free dimensions
    under ``schreiber2016`` while the engine's own ``dust_T``; worth 94% of the
    dust IR SED; stayed pinned.

    The failure recurred because each group was scoped where it was noticed:
    AGN, then ``radio.sf``/``radio.agn``, then ``dust.emission``, three
    mechanisms behind three branches in the resolver. A fourth group needing it
    was a fourth branch, and until someone wrote that branch the group failed
    silently. Collecting the scopes here makes the resolver's use of them
    single and uniform, so adding a group is an entry rather than a branch.

    ``None`` and ``frozenset()`` are different answers and the distinction is
    load-bearing: ``None`` means "not scoped, free whatever the group declares",
    while an empty set would pin every parameter in the group. A variant that
    declares nothing introspectable must map to ``None``; narrowing it to the
    empty set would cause the very failure this exists to prevent (see
    ``_declared_param_names`` on ``energy_balance_split``).
    """
    scopes: dict[str, frozenset[str] | None] = {}

    # ── AGN ──
    # Top level: the union across every ACTIVE block (unchanged mechanism,
    # AGN_BLOCK_CONSUMES-sourced; pinned by test_agn_block_consumes.py).
    # Each agn.<category> sub-block: its OWN, narrower scope -- exactly what
    # the SELECTED type's own block function declares (signature
    # introspection, see _agn_subblock_declared_params). These are
    # deliberately DIFFERENT computations: the old code gave every sub-block
    # the same all-active-blocks union the top level uses, so a torus-only
    # wildcard could free (or fail to free) parameters no torus type reads
    # (D2 silva04 froze 0 of its own 2 params; cat3d_wind, absent from the
    # CONSUMES table, fell back to the full ~50-param superset and froze 20
    # dead names) -- task-12 audit.
    agn_active = _agn_active_param_set(structural_kwargs)
    # The whole per-category block selection, so a sub-block scope can be
    # conditioned on what the rest of the build actually selects (R33's feii
    # companion, R36's cross-category one).
    agn_selection = {
        cat: structural_kwargs.get(kwarg)
        for cat, kwarg in _AGN_BLOCK_TO_KWARG.items()
        if structural_kwargs.get(kwarg)
    }
    for group in set(param_partition.values()):
        if group == "agn":
            scopes[group] = agn_active
        elif group.startswith("agn."):
            category = group[len("agn.") :]
            block_type = structural_kwargs.get(_AGN_BLOCK_TO_KWARG.get(category, ""))
            declared = _agn_subblock_declared_params(category, block_type, selection=agn_selection)
            # #2189 (RULING R15): agn_torus_frac is overridden and inert
            # whenever fracAGN is explicitly active (see
            # _agn_ir_frac_explicit_and_active); the torus sub-block's own
            # wildcard must never free a dimension the CIGALE coupling
            # discards regardless of its value.
            if category == "torus" and agn_ir_frac_active and declared:
                declared = declared - {"agn_torus_frac"}
            scopes[group] = declared

    # ── radio: the selected sf mode / agn model ──
    # The AGN radio jet is zero with no AGN in the build (its loudness is anchored to
    # the AGN luminosity), so its sub-block scope is empty then.
    agn_present = _agn_in_build(structural_kwargs.get("agn_model"))
    scopes["radio.sf"] = _RADIO_SF_PARAMS_BY_MODE.get(
        structural_kwargs.get("radio_sfr_mode"), frozenset()
    )
    scopes["radio.agn"] = (
        _RADIO_AGN_PARAMS_BY_MODEL.get(structural_kwargs.get("radio_agn_model"), frozenset())
        if agn_present
        else frozenset()
    )

    # ── the two dust groups ──
    # Kept in :func:`_dust_wildcard_scopes` because they are the only entries
    # derivable from a finished spec alone, which is what the round-trip
    # emitter needs.
    scopes.update(_dust_wildcard_scopes(structural_params, param_partition))

    # ── the flat radio group and xray: the selected variant, and the AGN ──
    # The model is read off ``structural_params`` for the same reason the dust slots
    # are: an ``xray`` group that names no model still resolves to one.
    scopes.update(
        _radio_xray_wildcard_scopes(
            param_partition,
            sfr_mode=structural_kwargs.get("radio_sfr_mode"),
            include_freefree=structural_kwargs.get("radio_include_freefree"),
            xray_model=getattr(structural_params, "xray_model", None)
            or structural_kwargs.get("xray_model"),
            xray_alpha_ox_mode=getattr(structural_params, "xray_alpha_ox_mode", None)
            or structural_kwargs.get("xray_alpha_ox_mode", "delta"),
            agn_present=agn_present,
        )
    )

    # ── shock: the selected normalization ──
    # ``norm='frac'`` sets the shock's share of the total Hbeta (``shock_frac``); ``'lhalpha'``
    # sets an absolute ``shock_log_lhalpha``. Each reads one and ignores the
    # other, so an unscoped wildcard always frees one inert luminosity scale.
    shock_group_params = {name for name, grp in param_partition.items() if grp == "shock"}
    if shock_group_params:
        unused = {
            "shock_log_lhalpha"
            if structural_kwargs.get("shock_norm", "frac") != "lhalpha"
            else "shock_frac"
        }
        # ``shock_logZ_gas`` is the metallicity axis of the Flury grid only.
        if structural_kwargs.get("shock_model", "mappings") != "flury2025":
            unused.add("shock_logZ_gas")
        scopes["shock"] = frozenset(shock_group_params - unused)

    # ── molecular: the selected H2 type ──
    # Only 'powerlaw' is implemented; 'none' disables.
    molecular_h2_params = {name for name, grp in param_partition.items() if grp == "molecular.h2"}
    mol_h2_active = structural_kwargs.get("molecular_h2", False)
    if molecular_h2_params and mol_h2_active:
        scopes["molecular.h2"] = frozenset(molecular_h2_params)
    elif molecular_h2_params:
        # H2 disabled: empty scope
        scopes["molecular.h2"] = frozenset()

    # Note: sfh scoping is handled differently in parse_groups();
    # met_* parameters in sfh (when no met block) skip the group dict to avoid
    # forcing them through wildcard scoping (see line ~850 for the check).

    return scopes


def _translate_structural(groups: dict) -> dict:
    """Resolve each group's `type` choice into the matching Parameters kwargs."""
    # Derived, not restated. This was a second hand-maintained copy of the group
    # list, and the two had to be edited together with nothing checking that they
    # were: a group added to ``_GROUP_STRUCTURAL_KEYS`` alone would be rejected
    # here as unknown, and one added only here would accept any key at all.
    # Dotted entries are sub-blocks (``dust.emission``, ``igm.dla``), reached
    # through their parent rather than named at top level.
    valid_groups = {k for k in _GROUP_STRUCTURAL_KEYS if "." not in k}
    # Add "dust" to valid_groups so old dust= syntax can be caught and given a helpful error
    valid_groups.add("dust")
    result = {}

    # Check for ambiguity: both old dust= and new dust_attenuation=/dust_emission=
    has_dust_old = "dust" in groups and isinstance(groups.get("dust"), dict)
    has_dust_atten = "dust_attenuation" in groups and isinstance(
        groups.get("dust_attenuation"), dict
    )
    has_dust_emis = "dust_emission" in groups and isinstance(groups.get("dust_emission"), dict)
    if has_dust_old and (has_dust_atten or has_dust_emis):
        raise ValueError(
            "Ambiguous dust specification: both old `dust=` and new `dust_attenuation=` / "
            "`dust_emission=` groups are present. Choose one style:\n"
            "Old (retired): dust={...} with optional dust={'emission': {...}} nested\n"
            "New: dust_attenuation={...}, dust_emission={...} as separate top-level entries.\n"
            "Remove the old `dust=` form."
        )

    # Suggested model when someone tries the (unsupported) bool form for an
    # additive gate group; used only to make the error message actionable.
    # radio: Condon (1992) radio-IR correlation; xray: 'simple' (X-ray binaries
    # + AGN corona; 'simple' ≡ 'yang20' physics); shock: MAPPINGS V.
    _GATE_SUGGESTED_TYPE = {"radio": "condon92", "xray": "simple", "shock": "mappings"}

    for group_name, group_dict in groups.items():
        if _is_top_level_setting(group_name):
            continue
        if group_name in _SEDMODEL_PASSTHROUGH:
            # SEDModel-only kwarg (e.g. ``approx=WavePrecomp()``) splatted
            # in from a recipe; ignore at the parameters layer.
            continue

        if group_name == "stellar":
            raise ValueError(
                "the 'stellar' group is gone (#1720); its one setting was the "
                "metallicity mode, and that now lives in 'met', which selects "
                "with 'type' like every other group. "
                "A 'met_mode' key becomes met={'type': ...}; so the tabulated "
                "mode is met={'type': 'table'}; and a 'met_logzsol' key becomes "
                "met={'logzsol': ...}. "
                "Two spellings of one setting was the maintenance cost this "
                "removes; tengri.list_metallicity_modes() shows the current form."
            )

        if group_name == "apply_igm":
            raise ValueError(
                "apply_igm is retired. IGM activation is now derived from the igm dict: "
                "pass igm={'type': 'inoue'} (or 'madau', 'meiksin06') to enable IGM, or "
                "omit the igm dict (or pass igm={'type': 'none'}) to disable it."
            )

        # The age of the universe behind the dense_basis tx quantiles follows
        # from the redshift and the cosmology (#2592): the per-family settings
        # keys are refused as a flat kwarg and inside a ``settings`` dict, with
        # the one message the registry also raises.
        _refuse_age_universe_settings(group_name, group_dict)

        if group_name not in valid_groups:
            # keyword=None: a group key is the kwarg name itself, not a value
            # assigned via ``keyword=`` (#2429 opus review M3).
            hint = _hint_for_unknown_name("group key", group_name, valid_groups, keyword=None)
            raise ValueError(
                f"Unknown group key '{group_name}'.{hint} "
                f"Valid groups: {', '.join(sorted(valid_groups))}."
            )

        # Every component is declared the same way; a dict selecting the
        # model, e.g. ``neb={'type': 'cue'}``. The bool form (``xray=True``)
        # is NOT supported: it used to fall through the ``isinstance(dict)``
        # skip below and leave the component silently absent, so the
        # panchromatic recipes shipped with no radio / X-ray at all. Reject it
        # loudly and point at the consistent dict grammar rather than guessing.
        if group_name in _GATE_SUGGESTED_TYPE and isinstance(group_dict, bool):
            suggested = _GATE_SUGGESTED_TYPE[group_name]
            if group_name == "radio":
                # Radio uses the composable form, not the legacy type form
                sf_spec = "{'type': 'bell2003'}"
                agn_spec = "{'type': 'powerlaw'}"
                raise ValueError(
                    f"{group_name}={group_dict!r} is not a valid declaration; declare "
                    f"radio with the composable surface using 'sf' and 'agn' keys: "
                    f"radio={{'sf': {sf_spec}, 'agn': {agn_spec}}} "
                    f"to enable (add per-param priors), or omit to disable."
                )
            raise ValueError(
                f"{group_name}={group_dict!r} is not a valid declaration; declare "
                f"{group_name} like every other component, with a dict selecting the "
                f"model: {group_name}={{'type': '{suggested}'}} to enable (add per-param "
                f"priors as needed), or {group_name}={{'type': 'none'}} / omit to disable."
            )

        # A bare sentinel/token given directly as a group's value (e.g.
        # ``sfh=FREE``) is a common slip carried over from the flat-kwargs
        # ``Parameters(...)`` constructor, where a bare value like that is
        # legal. In the nested-dict grammar the wildcard directive lives
        # *inside* the group dict; silently ``continue``-ing past it below
        # (like any other non-dict) built a spec with that group entirely
        # unconfigured and gave no sign anything was wrong. Checks
        # identity/type specifically -- not every non-dict, which would also
        # swallow the legal bool gates above.
        if group_dict is FREE or _is_default_fixed(group_dict):
            raise ParameterError(
                f"{group_name}={group_dict!r} is not a valid declaration; the "
                f"wildcard goes inside the group dict: "
                f"{group_name}={{'all_params': {group_dict!r}}}."
            )
        if group_dict is DEFAULT:
            raise ParameterError(
                f"{group_name}=DEFAULT is not a valid declaration; DEFAULT is only "
                f"legal as the argument of Fixed(...). Did you mean "
                f"{group_name}={{'all_params': Fixed(DEFAULT)}}?"
            )

        if group_dict is None:
            # None is the meaningful "absent" spelling for a group; keep it.
            continue
        if not isinstance(group_dict, dict):
            if group_name == "sfh" and isinstance(group_dict, (list, tuple)):
                # A list of SFH members is one composition: one dict with a type list,
                # or the stochastic field as a sub-block of the mean SFH.
                hint = (
                    "one dict: sfh={'type': ['const', 'field'], ...} for a composition, "
                    "or sfh={'type': 'const', ..., 'field': {'psd_sigma': ..., ...}} "
                    "for a mean SFH with the stochastic field"
                )
            elif isinstance(group_dict, str):
                hint = f"{group_name}={{'type': {group_dict!r}}}"
            else:
                hint = f"{group_name}={{'type': ...}} (tengri.list_components() lists the menus)"
            raise ParameterError(f"{group_name}={group_dict!r} is not a group dict; write {hint}")

        if group_name == "sfh":
            _translate_sfh(group_dict, result)
        elif group_name == "met":
            _translate_met(group_dict, result)
        elif group_name == "dust":
            # Old dust= form is retired; handle with loud error
            _translate_dust_retired(group_dict, result)
        elif group_name == "dust_attenuation":
            _translate_dust_attenuation(group_dict, result)
        elif group_name == "dust_emission":
            _translate_dust_emission(group_dict, result)
        elif group_name == "neb":
            _translate_neb(group_dict, result)
        elif group_name == "shock":
            _translate_shock(group_dict, result)
        elif group_name == "agb_dust":
            _translate_agb_dust(group_dict, result)
        elif group_name == "igm":
            _translate_igm(group_dict, result)
        elif group_name == "radio":
            _translate_radio(group_dict, result)
        elif group_name == "xray":
            _translate_xray(group_dict, result)
        elif group_name == "foreground":
            _translate_foreground(group_dict, result)
        elif group_name == "agn":
            _translate_agn(group_dict, result)
        elif group_name == "molecular":
            _translate_molecular(group_dict, result)

    # Top-level settings win over group-derived ones; sentinels (FREE,
    # Fixed(DEFAULT), and bare DEFAULT) are resolved (or, for bare DEFAULT,
    # rejected) later in the "_toplevel" branch of the resolve loop, not
    # here. Passing one of them through to this structural pre-pass's
    # ``Parameters(**structural_kwargs)`` call would crash there instead:
    # ``Fixed(DEFAULT)`` because its readers raise until resolved, bare
    # ``DEFAULT`` because it is not a Distribution/scalar/tuple at all.
    for key in list(groups.keys()):
        if _is_top_level_setting(key):
            val = groups[key]
            is_sentinel_or_token = val is FREE or val is DEFAULT or _is_default_fixed(val)
            if not is_sentinel_or_token:
                result[key] = val

    # Both the selected AGN disc block and the selected xray variant are now
    # known: refuse a disc that already carries a hot corona (M-D) composed
    # with an xray group that would add a second one (#1586-adjacent, but for
    # X-ray rather than a grid clip). One call, single source of truth in
    # ``components/xray/_models.py``.
    from tengri.components.xray._models import check_disc_xray_double_count

    check_disc_xray_double_count(result.get("agn_disc_block"), result.get("xray_model"))

    return result


#: Field (stochastic IFT modulator) PSD parameter short names. The field is a
#: DRW-governed correlated field; these are the priors a ``field`` sub-block
#: scopes its ``'*'`` wildcard over. Keep in sync with the field SFH registry.
_FIELD_PARAM_SHORT = ("psd_sigma", "psd_tau_myr")


def _normalize_sfh_field(kwargs: dict) -> dict:
    """Accept ``sfh={'type': <smooth>, 'field': {...}}`` for the stochastic field.

    The IFT correlated-field burstiness is a *modulator* composed with a smooth
    SFH, so internally it lives in ``mean_sfh_type`` as the list
    ``[<smooth>, 'field']``. That list form has always worked
    (``sfh={'type': ['dpl', 'field']}``) but is not the natural nested-dict
    idiom; a user mirroring ``dust={'emission': {...}}`` reaches for
    ``sfh={'type': 'dpl', 'field': {...}}`` and hit a bare "Unknown key 'field'".

    Rewrite that sub-block form into the list-``type`` composition *before* the
    validator and translator run, so the whole existing grammar (validation,
    partition, wildcard/param resolution) handles it unchanged. The ``field``
    sub-dict carries the PSD priors (``psd_sigma``, ``psd_tau_myr``) and an
    optional ``'*'`` wildcard scoped to just those field params (the group-level
    ``'*'`` still governs the smooth SFH).
    """
    sfh = kwargs.get("sfh")
    if not isinstance(sfh, dict) or "field" not in sfh:
        return kwargs

    sfh = dict(sfh)  # copy (never mutate the caller's dict
    field_block = sfh.pop("field")

    base = sfh.get("type", "dpl")
    types = list(base) if isinstance(base, (list, tuple)) else [base]
    if "field" not in types:
        types.append("field")
    sfh["type"] = types

    if field_block in (True, None):
        pass  # enable with default field priors
    elif isinstance(field_block, dict):
        star = field_block.get("*")
        if star is not None:
            # Scope the field wildcard to the field params only (so the smooth
            # SFH keeps its own '*' / defaults).
            for short in _FIELD_PARAM_SHORT:
                sfh.setdefault(short, star)
        for key, value in field_block.items():
            if key == "*":
                continue
            sfh[key] = value  # explicit per-param prior overrides the wildcard
    else:
        raise ValueError(
            "sfh 'field' must be a dict of field/PSD priors (e.g. "
            "sfh={'type': 'dpl', 'field': {'all_params': FREE}}), or True to enable it "
            "with defaults."
        )

    return {**kwargs, "sfh": sfh}


def _validate_sfh_bin_edges(sfh_type, edges) -> None:
    """Validate ``sfh['bin_edges_gyr']` at build time.

    Delegates to the registry so the grammar and the stellar component apply one
    rule; a second copy is what let #1975 ship with a green suite.
    """
    from tengri.components.stellar.sfh.registry import validate_bin_edges_gyr

    validate_bin_edges_gyr(sfh_type, edges)


def _validate_met_bin_edges(met_type, edges) -> None:
    """Validate ``met['met_bin_edges_log_yr']` at build time.

    Checks that edges form a valid ladder for metallicity-history binning:
    at least two edges, all finite, and strictly increasing. Also checks that
    the met_type accepts a custom bin ladder and that the bin count does not
    exceed the declared maximum (_N_MET_BINS_DEFAULT).
    """
    import numpy as np

    from tengri.components.stellar.sfh.met_registry import _N_MET_BINS_DEFAULT

    # Check that the met type accepts a custom bin ladder
    if met_type not in _MET_LADDER_TYPES:
        raise ValueError(
            f"met_bin_edges_log_yr is not applicable to met_type='{met_type}'. "
            f"Valid types: {', '.join(_MET_LADDER_TYPES)}"
        )

    edges_arr = np.asarray(edges)

    if len(edges_arr) < 2:
        raise ValueError(f"met_bin_edges_log_yr must have at least 2 edges; got {len(edges_arr)}")

    if not np.all(np.isfinite(edges_arr)):
        raise ValueError(f"met_bin_edges_log_yr must contain only finite values; got {edges}")

    if not np.all(np.diff(edges_arr) > 0):
        raise ValueError(f"met_bin_edges_log_yr must be strictly increasing; got {edges}")

    # Check that the bin count does not exceed the declared maximum
    n_bins = len(edges_arr) - 1
    if n_bins > _N_MET_BINS_DEFAULT:
        raise ValueError(
            f"met_bin_edges_log_yr has {n_bins} bins, which exceeds the declared "
            f"maximum of {_N_MET_BINS_DEFAULT}. The registry declares met_bin_<i> "
            f"and met_d_log_z_<i> parameters only up to index {_N_MET_BINS_DEFAULT - 1}."
        )


def _validate_met_ladder_keys(met_type, met_dict, n_bins: int) -> None:
    """Refuse user-written ``bin_<i>`` / ``d_log_z_<i>`` keys beyond the ladder (#2600).

    ``bins`` reads ``bin_0..bin_{n-1}``; ``bins_continuity`` reads
    ``d_log_z_0..d_log_z_{n-2}``.  Only keys the user wrote are checked: the
    registry defaults filled by ``all_params`` are never in ``met_dict``.
    """
    import re

    prefix = {"bins": "bin", "bins_continuity": "d_log_z"}.get(met_type)
    if prefix is None:
        return
    max_index = n_bins - 1 if met_type == "bins" else n_bins - 2
    pattern = re.compile(rf"^(?:met_)?{prefix}_(\d+)$")
    for key in met_dict:
        match = pattern.match(key) if isinstance(key, str) else None
        if match and int(match.group(1)) > max_index:
            raise ValueError(
                f"met key {key!r} is outside the {n_bins}-bin ladder given by "
                f"met_bin_edges_log_yr; the highest valid index for mode "
                f"{met_type!r} is {prefix}_{max_index}."
            )


def _validate_sfh_quench_ordering(sfh_type, resolved: dict, provenance: dict[str, str]) -> None:
    """Refuse a post-starburst build whose quenching epochs are out of order (#2184).

    Runs on the RESOLVED priors, after the wildcard has expanded and each
    ``*_gyr`` / ``*_frac`` pair has been settled to one member, so a timing the
    user never wrote but ``all_params: FREE`` freed (or pinned) is ordered like
    one they did. Reading the user's dict alone missed exactly that case: a
    ``tflex_gyr`` pin beside the wildcard-freed ``tlast_frac`` crossed
    undetected. The rule itself lives in the registry, beside
    :func:`validate_bin_edges_gyr`; the grammar only supplies what it resolved,
    which keys were user-written, and the resolved redshift.

    Parameters
    ----------
    sfh_type : str or list of str or None
        The ``sfh`` group's ``type``; each member of a composition is checked.
    resolved : dict
        Resolved ``public_name -> Distribution`` after the timing pairs are settled.
    provenance : dict
        ``public_name -> provenance tag``, as for ``resolved``.
    """
    from tengri.components.stellar.sfh.registry import validate_psb_quench_ordering
    from tengri.parameters.timing import user_named_timing_keys

    types = sfh_type if isinstance(sfh_type, list) else [sfh_type]
    user_named = user_named_timing_keys(provenance)
    for type_name in types:
        validate_psb_quench_ordering(
            type_name, resolved, user_named=user_named, redshift=resolved.get("redshift")
        )


#: Registry name of the continuity SFH in young-fraction coordinates (#3139).
_CONTINUITY_YOUNG_FRACTION = "continuity_young_fraction"


def _continuity_coordinates_type(sfh_type, coordinates):
    """Map ``sfh={'type': 'continuity', 'coordinates': ...}`` to its registry name.

    Parameters
    ----------
    sfh_type : str or list
        The ``sfh`` group's ``type``.
    coordinates : str
        ``"ratios"`` (the default Student-t ratio coordinates) or ``"young_fraction"``
        (stick-breaking fractions from the youngest bin).

    Returns
    -------
    str
        ``"continuity"`` or ``"continuity_young_fraction"``.

    Raises
    ------
    ValueError
        If ``coordinates`` is unknown, or applied to a type other than ``continuity``.
    """
    if coordinates not in ("ratios", "young_fraction"):
        raise ValueError(
            f"sfh coordinates must be 'ratios' or 'young_fraction', got {coordinates!r}."
        )
    if sfh_type != "continuity":
        raise ValueError(
            f"sfh coordinates={coordinates!r} applies only to sfh type 'continuity', "
            f"got {sfh_type!r}."
        )
    return _CONTINUITY_YOUNG_FRACTION if coordinates == "young_fraction" else "continuity"


def _translate_sfh(sfh_dict: dict, result: dict) -> None:
    """Resolve `sfh.type` (or a list composition) into `mean_sfh_type`.

    Also forwards the (non-parametric only) ``bin_edges_gyr`` structural
    kwarg through to :func:`resolve_sfh` so users can override the
    bin layout for ``prospector_beta`` / ``continuity`` / etc. from the
    nested-dict grammar (#337).
    """
    sfh_type = sfh_dict.get("type")
    if "coordinates" in sfh_dict:
        sfh_type = _continuity_coordinates_type(sfh_type, sfh_dict["coordinates"])

    # ``bin_edges_gyr`` is a structural setting (array of bin edges in
    # Gyr) that only applies to non-parametric SFHs. Surface it as a
    # top-level kwarg so ``Parameters.__init__`` can pop it and forward
    # to ``resolve_sfh(mean_sfh_type, bin_edges_gyr=...)`` via
    # ``_build_legacy``. The wildcard ``'*': FREE`` / ``Fixed(DEFAULT)`` does NOT
    # apply to this; it's a config, not a free parameter.
    if "bin_edges_gyr" in sfh_dict:
        _validate_sfh_bin_edges(sfh_type, sfh_dict["bin_edges_gyr"])
        result["bin_edges_gyr"] = sfh_dict["bin_edges_gyr"]

    # ``age_kernel`` is likewise a structural setting, not a free parameter:
    # which kernel integrates the SFH onto the SSP age grid ("cic" / "dsps").
    # Validated here so a typo fails at build time with the valid set, rather
    # than silently falling back to the default at the first prediction (#964).
    if "age_kernel" in sfh_dict:
        from tengri.components.stellar.component import VALID_AGE_KERNELS

        age_kernel = sfh_dict["age_kernel"]
        if age_kernel is not None and age_kernel not in VALID_AGE_KERNELS:
            raise ValueError(
                f"Unknown sfh age_kernel {age_kernel!r}. "
                f"Valid: {', '.join(repr(k) for k in VALID_AGE_KERNELS)} "
                f"(or None to auto-select). 'cic' is the first-order default; "
                f"'dsps' names the same dense integration (#964, #2683)."
            )
        result["age_kernel"] = age_kernel

    # ``field_centering`` is a structural setting too: WHICH COORDINATES the GP
    # field latent is sampled in, not a physical parameter. ``a = 1`` is the
    # shipped non-centered map ``s = L(sigma, tau) xi``; ``a < 1`` moves
    # amplitude dependence out of that map (#1355). Validated here, beside
    # ``age_kernel``, so an out-of-range value or a request on a field-less SFH
    # fails at ``SEDModel.build`` rather than at the first prediction.
    if "field_centering" in sfh_dict:
        centering = sfh_dict["field_centering"]
        try:
            centering = float(centering)
        except (TypeError, ValueError):
            raise ValueError(
                f"sfh field_centering must be a number between 0 and 1, got "
                f"{centering!r}. 1.0 (default) is the non-centered "
                f"parameterization; 0.0 is fully centered (#1355)."
            ) from None
        if not 0.0 <= centering <= 1.0:
            raise ValueError(
                f"sfh field_centering must be between 0 and 1, got {centering!r}. "
                f"It interpolates the parameterization: 1.0 (default) samples the "
                f"standardized latent, 0.0 samples the field itself (#1355)."
            )
        _types = sfh_dict.get("type") or []
        _types = _types if isinstance(_types, (list, tuple)) else [_types]
        if "field" not in _types:
            # An explicit request the model cannot serve must raise, not no-op:
            # there is no GP field here to reparameterize, and silently keeping
            # the value would be #1488's "selectable but inert" exactly.
            raise ValueError(
                f"sfh field_centering={centering!r} needs a GP-field SFH; it "
                f"reparameterizes the field latent, and this SFH has no field "
                f"component. Add it with sfh={{'type': ['dpl', 'field'], ...}}, "
                f"or drop field_centering (#1355)."
            )
        result["field_centering"] = centering

    if sfh_type is None:
        result["mean_sfh_type"] = ["dpl", "field"]
        return

    valid = _valid_sfh_types()
    if not isinstance(sfh_type, (str, list)):
        raise TypeError(
            f"sfh 'type' must be a string (or a list of strings for a "
            f"composition), got {type(sfh_type).__name__}: {sfh_type!r}. "
            f"Example: sfh={{'type': 'delayed', 'all_params': Fixed(DEFAULT)}}."
        )
    if isinstance(sfh_type, list):
        for type_name in sfh_type:
            if type_name not in valid:
                # keyword=None (#2429 opus review round 2 item 4): this name
                # is one element of the sfh 'type' list, not a value assigned
                # via a scalar 'type='; a "Use type='delayed'." remedy reads
                # as an instruction to replace the WHOLE list with a scalar,
                # which is wrong. Say where to fix it instead.
                raise _unknown_name_error(
                    "SFH type",
                    type_name,
                    valid,
                    keyword=None,
                    n_suggestions=3,
                    extra=(
                        " This name is in composition. Replace it inside the "
                        "sfh 'type' list, not with a scalar 'type='."
                    ),
                )
        result["mean_sfh_type"] = sfh_type
        return

    from tengri.components.stellar.sfh.registry import UNVALIDATED_SFH_TYPES

    if sfh_type in UNVALIDATED_SFH_TYPES:
        raise ValueError(
            f"SFH type '{sfh_type}' is registered but not yet validated against "
            f"the DSPS forward path, so it is not available via the builder. Use a "
            f"validated SFH (see tengri.builders.sfh / list of accepted types)."
        )

    if sfh_type not in valid:
        raise _unknown_name_error("SFH type", sfh_type, valid, keyword="type", n_suggestions=3)

    result["mean_sfh_type"] = sfh_type


def _translate_met(met_dict: dict, result: dict) -> None:
    """Resolve ``met.type`` into ``met_mode``; the parallel of ``sfh.type`` (#1720).

    ``sfh`` and ``met`` describe the same thing from two angles: how much mass
    formed when, and at what metallicity. They should read the same at the call
    site, and until #1720 they did not; the metallicity mode lived under
    ``stellar`` and used ``met_mode`` where every other group uses ``type``.

    That asymmetry is what produced #1677: ``Catalog.from_histories`` advised
    ``met={'type': 'table'}``, the form both conventions imply, and the grammar
    rejected it. The advice was right and the grammar was the outlier, so the
    grammar moved.

    ``stellar={'met_mode': ...}`` (the #311 spelling) is **gone**, not
    deprecated: two spellings of one setting is a maintenance cost with no
    upside, and every call site in the repo moved with this change. Passing
    ``stellar=`` now raises with the one-line translation.

    Parameters
    ----------
    met_dict : dict
        The ``met=`` group. ``'type'`` selects a mode from ``MET_REGISTRY``.
    result : dict
        Parameters kwargs being assembled; ``met_mode`` is written into it.

    Raises
    ------
    ValueError
        If ``type`` is not a registered metallicity mode.

    Notes
    -----
    **JIT-compatible**: no; construction-time grammar translation.
    """
    if "met_mode" in met_dict:
        raise ValueError(
            "the met group selects its mode with 'type', like every other group "
            " (not with 'met_mode'. Write met={'type': 'table'}. ('met_mode' is "
            "the key of the older met={'type': ...} spelling, which also "
            "still works; this mixes the two.)"
        )
    _set_met_mode(met_dict.get("type"), result)
    _translate_alpha_fe_evolving(met_dict, result)

    # ``met_bin_edges_log_yr`` is a structural setting (array of bin edges in
    # log Gyr) that only applies to metallicity-history modes (bins, bins_continuity).
    # Surface it as a top-level kwarg so ``Parameters.__init__`` can pop it and forward
    # through the sed_model -> component_factory chain to ``StellarSEDComponentConfig``.
    # The wildcard ``'*': FREE`` / ``Fixed(DEFAULT)`` does NOT apply to this; it's a
    # config, not a free parameter.
    if "met_bin_edges_log_yr" in met_dict:
        met_type = met_dict.get("type")
        _validate_met_bin_edges(met_type, met_dict["met_bin_edges_log_yr"])
        _validate_met_ladder_keys(met_type, met_dict, len(met_dict["met_bin_edges_log_yr"]) - 1)
        result["met_bin_edges_log_yr"] = met_dict["met_bin_edges_log_yr"]


def _translate_alpha_fe_evolving(met_dict: dict, result: dict) -> None:
    """Route ``met={'alpha_fe_evolving': True, 'alpha_fe_old': ..., 'alpha_fe_young': ...}``.

    The flag swaps the scalar ``met_alpha_fe`` for the pair ``met_alpha_fe_old`` (oldest
    stars) and ``met_alpha_fe_young`` (present day), #2250. The two spellings are exclusive
    and are refused by name when mixed; the pair is refused without the flag.

    Raises
    ------
    ValueError
        If the flag is not a bool, if ``alpha_fe`` and ``alpha_fe_evolving`` are both given,
        or if ``alpha_fe_old`` / ``alpha_fe_young`` appear without the flag set to True.
    """
    evolving = met_dict.get("alpha_fe_evolving", False)
    if not isinstance(evolving, bool):
        raise ValueError(f"met['alpha_fe_evolving'] must be True or False, not {evolving!r}.")
    pair = [k for k in ("alpha_fe_old", "alpha_fe_young") if k in met_dict]
    if evolving:
        if "alpha_fe" in met_dict:
            raise ValueError(
                "met group: 'alpha_fe' (a scalar [alpha/Fe]) and 'alpha_fe_evolving': True "
                "are exclusive. Give alpha_fe_old and alpha_fe_young for a per-age ramp, or "
                "alpha_fe for one [alpha/Fe] at every age."
            )
        result["alpha_fe_evolving"] = True
    elif pair:
        raise ValueError(
            f"met group: {pair} need 'alpha_fe_evolving': True; without it the model has a "
            "single scalar met_alpha_fe, so give alpha_fe instead."
        )


def _set_met_mode(met_mode, result: dict) -> None:
    """Validate a metallicity mode and record it.

    Parameters
    ----------
    met_mode : str or None
        The ``met={'type': ...}`` value. ``None`` defers to auto-inference
        from per-param keys.
    result : dict
        Parameters kwargs being assembled; ``met_mode`` is written into it.

    Raises
    ------
    ValueError
        If ``met_mode`` is not a registered metallicity mode.

    Notes
    -----
    Only :func:`_translate_met` calls this, always with the literal
    ``met={'type': ...}`` spelling (#2429 opus review round 2 item 5): a
    ``key`` parameter existed for a caller that never had another spelling
    to pass, so it is inlined below rather than threaded through.
    """
    from tengri.components.stellar.sfh.met_registry import MET_REGISTRY

    if met_mode is None:
        # No explicit mode; let auto-inference (from per-param keys) decide.
        return

    valid_modes = sorted(MET_REGISTRY.keys())
    if met_mode not in MET_REGISTRY:
        raise _unknown_name_error(
            "metallicity mode",
            met_mode,
            valid_modes,
            keyword="type",
            extra=(
                f" This was given in met={{'type': ...}}. Valid modes: {', '.join(valid_modes)}."
            ),
        )

    result["met_mode"] = met_mode


def _partner_screen_reads(
    stem: str,
    dust_law: str | None,
    dust_law_bc: str | None,
    dust_law_diff: str | None,
    has_bc: bool,
) -> bool:
    """Whether the screen NOT named by the user reads the paired per-screen key.

    Parameters
    ----------
    stem : str
        Per-screen key stem, e.g. ``"slope"``. ``"tau"`` is an optical depth
        every law consumes through the Charlot & Fall geometry, never a curve
        argument, so it is always paired.
    dust_law : str or None
        The shared ``law`` key, when the user gave one.
    dust_law_bc, dust_law_diff : str or None
        The per-screen ``law_bc`` / ``law_diff`` keys.
    has_bc : bool
        True when the user named the ``_bc`` half, so the partner is ``_diff``.

    Returns
    -------
    bool
        True when the partner must be named too. True whenever the partner's law
        cannot be resolved here, which keeps the pre-#2185 requirement as the
        conservative default.

    Notes
    -----
    **JIT-compatible**: no; construction-time grammar validation.
    """
    from tengri.components.dust.attenuation import TWO_COMPONENT_OVERRIDE_KEYS
    from tengri.components.dust.laws._registry import DUST_LAWS, law_kwarg_names

    law_kw = TWO_COMPONENT_OVERRIDE_KEYS.get(stem)
    if law_kw is None:  # 'tau': not a curve argument, always paired
        return True
    partner_law = dust_law or (dust_law_diff if has_bc else dust_law_bc)
    if partner_law is None or partner_law not in DUST_LAWS:
        return True
    return law_kw in law_kwarg_names(partner_law)


def _reject_per_screen_keys_no_law_reads(
    dust_atten_dict: dict, result: dict, dust_type: str
) -> None:
    """Raise on a ``slope_bc``-style key the screen's own law never reads.

    Parameters
    ----------
    dust_atten_dict : dict
        The user's ``dust_attenuation`` group dict.
    result : dict
        Translated structural choices; carries the resolved ``dust_law_bc`` /
        ``dust_law_diff`` / ``dust_law_neb`` by the time this runs.
    dust_type : str
        The selected ``dust_attenuation`` type.

    Raises
    ------
    ParameterError
        Naming the offending per-screen key, the law that screen selected, and
        the per-screen keys that law does read.

    Notes
    -----
    **JIT-compatible**: no; construction-time grammar validation.

    The shared spellings (``slope``, ``Rv``, ...) are scoped to the selected
    laws by :func:`_dust_wildcard_scopes`; the per-screen spellings were not,
    and they route past the parameter partition entirely (they are structural
    keys carrying a static float, not declared parameters). So
    ``{'law': 'noll09', 'slope_bc': -1.0, 'slope_diff': -1.0}`` reached
    ``noll09``, which reads ``dust_delta`` and not ``dust_slope``, and the value
    was discarded at the law's signature: 72 (law, key) pairs across the 22
    registered laws, measured bit-identical to omitting the key (#2185).

    ``bc`` reads ``dust_law_bc``, ``diff`` reads ``dust_law_diff``, and ``neb``
    reads ``dust_law_neb`` falling back to ``dust_law_bc`` -- the same
    inheritance ``DustSEDComponent`` applies, so the check and the forward model
    cannot disagree about which law a key is being tested against.
    """

    # Gather present per-screen keys
    present = [
        (short_to_full(stem), comp)
        for stem in OVERRIDE_STEMS
        for comp in SCREENS
        if f"{stem}_{comp}" in dust_atten_dict
    ]
    if not present:
        return

    if dust_type != "two_component":
        named = ", ".join(repr(f"{full_to_short(kw)}_{comp}") for kw, comp in present)
        raise ParameterError(
            f"{named} {'are' if len(present) > 1 else 'is'} a per-screen "
            f"dust_attenuation override, and type={dust_type!r} has only one screen, "
            f"so writing {'them' if len(present) > 1 else 'it'} here would be silently "
            f"ignored: only 'two_component' routes per-screen overrides. Use the shared "
            f"spelling instead, e.g. {{'slope': ...}}, or select "
            f"type='two_component'."
        )

    validate_shape_requests(
        present,
        {
            "bc": result.get("dust_law_bc"),
            "diff": result.get("dust_law_diff"),
            "neb": result.get("dust_law_neb"),
        },
        surface="grammar",
    )


#: Spellings a user may write to switch a group off. ``'none'`` is the
#: canonical form every group's own type menu declares; ``'off'`` is the one
#: accepted synonym.
_OFF_SWITCH_SPELLINGS = frozenset({"none", "off"})


def _normalize_off_switch(type_value: str | None) -> str | None:
    """Canonicalize an off-switch spelling onto the group's own ``'none'``.

    This is the one place the off-switch vocabulary is defined. Every group
    that carries an off switch -- ``dust_attenuation``, ``dust_emission``,
    ``agn``, ``neb``, ``shock``, ``radio``'s ``sf``/``agn`` sub-blocks,
    ``xray`` and ``igm`` -- calls this immediately after reading its raw
    ``type`` value, before any type-menu validation or off-switch branching.
    The three per-source dust-screen selectors (``nebular_screen`` /
    ``shock_screen`` / ``agn_screen``, #2234) are values rather than group
    types but carry the same off switch, and both surfaces pass each raw
    selector through here before ``_dust_keys.resolve_screen_choices``
    validates it. A new off spelling (or a new group joining the family) is
    one edit here, not one per translator.

    Parameters
    ----------
    type_value : str or None
        The raw ``type`` value read from a group dict (or sub-block dict).
        ``None`` passes through unchanged: a group that defaults its type to
        ``None`` (``dust_emission``) still spells "off" as the absence of a
        type, which this helper does not touch.

    Returns
    -------
    str or None
        ``'none'`` if ``type_value`` is any accepted off spelling; otherwise
        ``type_value`` unchanged.
    """
    if type_value in _OFF_SWITCH_SPELLINGS:
        return "none"
    return type_value


def _translate_age_binned(dust_atten_dict: dict, result: dict) -> None:
    """Translate ``dust_attenuation={'type': 'age_binned', ...}`` (#2528).

    Validates ``screens`` (:func:`tengri.components.dust.age_binned.validate_screens`),
    writes the structural ``dust_screens`` tuple, and resolves each screen's
    ``tau_i`` / per-screen law-shape parameters into full flat
    ``dust_<name>_<i>`` entries in ``result`` -- the dedicated counterpart of the
    generic per-parameter resolution loop used by ``two_component``/
    ``single_component``, which only knows the STATIC parameter tables in
    ``components/dust/_params.py`` and cannot represent a per-build variable
    screen count.

    Resolution order per key (mirrors ``_resolve_value``'s contract): (1) an
    explicit per-screen override in ``dust_atten_dict`` (either spelling,
    ``tau_0`` or ``dust_tau_0``); (2) the ``all_params``/``other_params``/``*``
    wildcard (exact synonyms); (3) the registry default from
    :meth:`~tengri.components.dust.age_binned.AgeBinnedDustComponent.declared_parameters`,
    which needs no entry here.

    Parameters
    ----------
    dust_atten_dict : dict
        The user's ``dust_attenuation`` group dict, already key-normalized
        (Pass 0d) and off-switch-checked by the caller.
    result : dict
        Shared structural-kwargs accumulator; mutated in place.

    Raises
    ------
    ValueError
        Naming the screen index: see :func:`~tengri.components.dust.age_binned.validate_screens`
        for the ``screens`` list checks; plus a two-spellings collision for
        any per-screen key, an unresolvable ``FREE`` (no declared
        ``free_prior``), or more than one wildcard spelling given at once.
    """
    from tengri.components.dust.age_binned import (
        AgeBinnedDustComponent,
        AgeBinnedDustComponentConfig,
        age_binned_nebular_mode,
        validate_screens,
    )
    from tengri.components.dust.laws._registry import law_kwarg_names

    screens = validate_screens(dust_atten_dict.get("screens"))
    result["dust_screens"] = screens

    own = result.get("dust_nebular_screen") == "own"
    law_neb = dust_atten_dict.get("law_neb") if own else None
    if law_neb is not None:
        valid_laws = _valid_dust_laws()
        if law_neb not in valid_laws:
            raise _unknown_name_error(
                "dust law", law_neb, _slot_laws(valid_laws, diffuse=False), keyword="law_neb"
            )
        result["dust_law_neb"] = law_neb
    declared = AgeBinnedDustComponent(
        config=AgeBinnedDustComponentConfig(
            screens=screens,
            nebular_screen=age_binned_nebular_mode("own" if own else ""),
            law_neb=law_neb,
        )
    ).declared_parameters()
    declared_by_name = {d.name: d for d in declared}

    wildcard_keys_given = [k for k in ("all_params", "other_params", "*") if k in dust_atten_dict]
    if len(wildcard_keys_given) > 1:
        raise ValueError(
            "dust_attenuation: give only one of 'all_params'/'other_params'/'*' "
            "(they are exact synonyms)."
        )
    wildcard = dust_atten_dict[wildcard_keys_given[0]] if wildcard_keys_given else None

    # (law, suffix) per parameter family: every screen, then the own nebular screen.
    families = [(law, str(i)) for i, (law, _lo, _hi) in enumerate(screens)]
    if own:
        families.append((None, "neb"))
    for law, suffix in families:
        if law is None:
            pairs = [("tau_neb", "dust_tau_neb")]
            law = law_neb  # None -> no <shape>_neb names (the first screen's are read)
        else:
            pairs = [(f"tau_{suffix}", f"dust_tau_{suffix}")]
        for law_kw in sorted(law_kwarg_names(law)) if law is not None else ():
            if law_kw == "redshift":
                continue
            pairs.append((f"{full_to_short(law_kw)}_{suffix}", f"{law_kw}_{suffix}"))

        for short_key, full_name in pairs:
            decl = declared_by_name[full_name]
            has_short = short_key in dust_atten_dict
            has_full = full_name in dust_atten_dict
            if has_short and has_full:
                raise ValueError(
                    f"dust_attenuation names both {short_key!r} and {full_name!r}, "
                    f"two spellings of one key; keep one."
                )
            if has_short or has_full:
                value = dust_atten_dict[short_key] if has_short else dust_atten_dict[full_name]
                if value is DEFAULT:
                    raise _bare_default_error(full_name)
                if value is FREE:
                    if decl.free_prior is None:
                        raise ValueError(
                            f"{full_name}=FREE has no declared free_prior (no "
                            f"defensible admissible range); pass an explicit "
                            f"Distribution instead."
                        )
                    result[full_name] = decl.free_prior
                elif _is_default_fixed(value):
                    result[full_name] = Fixed(_default_fixed_value(full_name, decl.prior))
                elif isinstance(value, Distribution):
                    result[full_name] = value
                else:
                    result[full_name] = Fixed(value)
            elif wildcard is not None:
                if wildcard is FREE:
                    if decl.free_prior is not None:
                        result[full_name] = decl.free_prior
                    # else: explicit-only (no defensible range) -- leaves the
                    # registry default (Fixed) in force, same as a FREE
                    # wildcard over a Fixed-only two_component stem.
                elif _is_default_fixed(wildcard):
                    result[full_name] = Fixed(_default_fixed_value(full_name, decl.prior))
                else:
                    raise ValueError(
                        f"dust_attenuation 'all_params'/'other_params'/'*' must be "
                        f"FREE or Fixed(DEFAULT), got {wildcard!r}."
                    )
            # else: nothing given at all -> the registry default (decl.prior)
            # stands; declared_parameters() already supplies it, no entry
            # needed here.


#: Allowed values of the ``lyc_reprocessed_by`` structural key (owner ruling
#: #2529, "one lyc_ key family"): which stellar population's Lyman-continuum
#: photons the HII-region dust credit and screen absorption are computed
#: over. Replaces the boolean ``lyc_absorb_all`` (False -> 'young', True ->
#: 'all').
_LYC_REPROCESSED_BY_CHOICES: tuple[str, ...] = ("young", "all")


def _validate_lyc_reprocessed_by(value: object) -> str:
    """Validate a ``dust_attenuation['lyc_reprocessed_by']`` value.

    Parameters
    ----------
    value : object
        The raw value the caller wrote.

    Returns
    -------
    str
        ``value``, unchanged, when it is one of :data:`_LYC_REPROCESSED_BY_CHOICES`.

    Raises
    ------
    ValueError
        If ``value`` is not one of the allowed strings.
    """
    if value not in _LYC_REPROCESSED_BY_CHOICES:
        raise ValueError(
            f"dust_attenuation['lyc_reprocessed_by'] must be one of "
            f"{_LYC_REPROCESSED_BY_CHOICES}; got {value!r}."
        )
    return value


def _validate_lyc_in_energy_balance(value: object) -> bool:
    """Validate a ``dust_attenuation['lyc_in_energy_balance']`` value.

    Parameters
    ----------
    value : object
        The raw value the caller wrote.

    Returns
    -------
    bool
        ``value``, unchanged, when it is a ``bool``.

    Raises
    ------
    ValueError
        If ``value`` is not a ``bool`` (an ``int`` 0/1 or other truthy value
        is rejected rather than silently coerced).
    """
    if not isinstance(value, bool):
        raise ValueError(
            f"dust_attenuation['lyc_in_energy_balance'] must be a bool; got {value!r}."
        )
    return value


_DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN: frozenset[str] = DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN


def _validate_t_birth_yr(value: object) -> float:
    """Validate a ``dust_attenuation['t_birth_yr']`` value [yr].

    Parameters
    ----------
    value : object
        The raw value the caller wrote.

    Returns
    -------
    float
        The birth-cloud dispersal age [yr].

    Raises
    ------
    ValueError
        If ``value`` is not a finite positive number.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"dust_attenuation['t_birth_yr'] must be a number [yr]; got {value!r}.")
    out = float(value)
    if not (0.0 < out < float("inf")):
        raise ValueError(
            f"dust_attenuation['t_birth_yr'] must be finite and > 0 yr; got {value!r}. "
            f"(pcigale's separation_age is in Myr: 10 Myr is t_birth_yr=1e7.)"
        )
    return out


def _validate_transition_width_dex(value: object) -> float:
    """Validate a ``dust_attenuation['transition_width_dex']`` value [dex].

    Parameters
    ----------
    value : object
        The raw value the caller wrote.

    Returns
    -------
    float
        The dispersal width [dex]; ``0`` is the hard step.

    Raises
    ------
    ValueError
        If ``value`` is not a finite number >= 0.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"dust_attenuation['transition_width_dex'] must be a number [dex]; got {value!r}."
        )
    out = float(value)
    if not (0.0 <= out < float("inf")):
        raise ValueError(
            f"dust_attenuation['transition_width_dex'] must be finite and >= 0 "
            f"(0 is the hard step); got {value!r}."
        )
    return out


#: Allowed values of the ``lyc_escape_geometry`` structural key (owner ruling
#: #2529): whether the escaping fraction (``neb_fesc``, read via
#: ``tengri.components.lyc.lyc_shares``) bypasses the birth-cloud dust screen
#: through a geometric hole. ``'screened'`` (default) is the pre-#2529
#: behavior, bit-identical -- ``neb_fesc`` never touches the dust screen.
_LYC_ESCAPE_GEOMETRIES: tuple[str, ...] = ("screened", "birth_cloud_holes", "clear")


def _validate_lyc_escape_geometry(value: object) -> str:
    """Validate a ``dust_attenuation['lyc_escape_geometry']`` value.

    Parameters
    ----------
    value : object
        The raw value the caller wrote.

    Returns
    -------
    str
        ``value``, unchanged, when it is one of :data:`_LYC_ESCAPE_GEOMETRIES`.

    Raises
    ------
    ValueError
        If ``value`` is not one of the allowed strings.
    """
    if value not in _LYC_ESCAPE_GEOMETRIES:
        raise ValueError(
            f"dust_attenuation['lyc_escape_geometry'] must be one of "
            f"{_LYC_ESCAPE_GEOMETRIES}; got {value!r}."
        )
    return value


def _own_screen_keys_given(dust_atten_dict: dict, dust_type: str) -> list[str]:
    """The keys of ``dust_atten_dict`` that only ``nebular_screen='own'`` reads.

    ``tau_neb`` on every dust type; on ``age_binned`` also ``law_neb`` and the
    ``<shape>_neb`` overrides (on ``two_component`` those keep their meaning of
    retargeting the birth-cloud part of the nebular screen).
    """
    names = {"tau_neb", "dust_tau_neb"}
    if dust_type == "age_binned":
        names.add("law_neb")
        for stem in OVERRIDE_STEMS:
            names.update((f"{stem}_neb", short_to_full(f"{stem}_neb")))
    return [k for k in dust_atten_dict if k in names]


_NATIVE_DEPTH_KEYS = ("tau_bc", "tau_diff", "dust_tau_bc", "dust_tau_diff")
_TAUV_MU_KEYS = ("tau_v", "mu", "dust_tau_v", "dust_mu")


def _translate_parameterization(dust_atten_dict: dict, result: dict, dust_type: str) -> str:
    """Resolve the screen-depth parameterization of a dust_attenuation block (#3176).

    ``'tau_bc_diff'`` (default) declares the native birth-cloud / diffuse pair;
    ``'tauv_mu'`` declares ``tau_v`` and ``mu`` instead. Only ``two_component``
    reads it. Refuses a native depth key under ``tauv_mu`` and a tauv_mu key
    under the native choice, so a block never names both descriptions.

    Returns the resolved parameterization and writes it to ``result`` when it is
    set on a two_component block.
    """
    from tengri.components.dust._params import DUST_PARAMETERIZATIONS

    tauv_mu_given = [k for k in _TAUV_MU_KEYS if k in dust_atten_dict]
    if "parameterization" not in dust_atten_dict:
        if dust_type == "two_component" and tauv_mu_given:
            raise ValueError(
                f"dust_attenuation {tauv_mu_given} needs parameterization='tauv_mu' (got the "
                f"native tau_bc/tau_diff pair). Set parameterization='tauv_mu', or give "
                f"tau_bc and tau_diff instead."
            )
        return "tau_bc_diff"
    value = dust_atten_dict["parameterization"]
    if dust_type != "two_component":
        raise ValueError(
            f"dust_attenuation 'parameterization' is a two_component setting (got "
            f"type={dust_type!r}); drop 'parameterization'."
        )
    if value not in DUST_PARAMETERIZATIONS:
        raise ValueError(
            f"dust_attenuation['parameterization'] must be one of {DUST_PARAMETERIZATIONS}; "
            f"got {value!r}."
        )
    native_given = [k for k in _NATIVE_DEPTH_KEYS if k in dust_atten_dict]
    if value == "tauv_mu" and native_given:
        raise ValueError(
            f"dust_attenuation parameterization='tauv_mu' declares the total V-band depth "
            f"and the diffuse fraction, not {native_given}. Give tau_v and mu instead, "
            f"where tau_v = tau_bc + tau_diff and mu = tau_diff / (tau_bc + tau_diff); "
            f"or drop parameterization='tauv_mu' to keep tau_bc and tau_diff."
        )
    if value == "tau_bc_diff" and tauv_mu_given:
        raise ValueError(
            f"dust_attenuation {tauv_mu_given} needs parameterization='tauv_mu' (got the "
            f"native tau_bc/tau_diff pair). Set parameterization='tauv_mu', or give "
            f"tau_bc and tau_diff instead."
        )
    result["dust_parameterization"] = value
    return value


def _translate_dust_attenuation(dust_atten_dict: dict, result: dict) -> None:
    """Translate dust_attenuation group to dust_model and law settings.

    Resolves dust type against the set of supported dust models
    (two_component, single_component, wg00) and extracts structural
    configuration and law selections. Preserves the law validation rules
    from PR #1984: law XOR (law_bc AND law_diff); single_component takes
    only law; wg00 takes none.

    Also resolves and validates ``nebular_screen`` / ``shock_screen`` /
    ``agn_screen`` (#2234 replacement) via
    ``tengri.parameters._dust_keys.resolve_screen_choices``, the same
    validator :meth:`Parameters._init_dust_config` calls for the flat
    surface.
    """
    dust_type = _normalize_off_switch(dust_atten_dict.get("type", "two_component"))

    # Per-source dust-screen choice (#2234 replacement): resolved and
    # validated BEFORE any early return below, so every dust type (including
    # 'none'/'wg00', which return early just below/further down) applies the
    # same refusal rules as 'two_component'. One validator for both surfaces
    # (mirrors _init_dust_config's flat-kwarg call to the same function):
    # only 'two_component' ever reads the resolved values (component_factory
    # passes them into DustSEDComponentConfig), but the validation itself is
    # not conditioned on reaching that point. Each raw value passes through
    # _normalize_off_switch first -- the one place the 'none'/'off' vocabulary
    # lives -- so the validator only ever sees the canonical spelling.
    _screen_given = {
        source: _normalize_off_switch(dust_atten_dict.get(f"{source}_screen"))
        for source in SCREEN_SOURCES
    }
    _screen_choices = resolve_screen_choices(
        _screen_given,
        dust_model=("off" if dust_type == "none" else dust_type),
        surface="grammar",
    )
    for _source, _choice in _screen_choices.items():
        result[f"dust_{_source}_screen"] = _choice

    # tau_neb (and, on age_binned, law_neb and the <shape>_neb keys) are read
    # only by nebular_screen='own'; refuse them with any other choice.
    reject_own_screen_keys(
        _screen_choices.get("nebular", _SCREEN_DEFAULTS["nebular"]),
        _own_screen_keys_given(dust_atten_dict, dust_type),
        dust_model=("off" if dust_type == "none" else dust_type),
        surface="grammar",
    )

    # 'none' (its 'off' synonym normalized above by _normalize_off_switch)
    # disables the dust block entirely; parity with neb/agn/radio/xray/igm/
    # shock, all of which accept the same off switch. The forward model reads
    # dust_model=='off' as use_dust=False, so skip law parsing (there is
    # nothing to attenuate).
    if dust_type == "none":
        result["dust_model"] = "off"
        return

    # #2529: a hole-geometry escape fraction needs a birth-cloud screen
    # distinct from the diffuse-ISM screen for the hole to be IN -- a
    # single-screen attenuator (single_component, wg00) has nothing a hole
    # bypasses. Checked by CAPABILITY (_DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN),
    # not by hardcoding 'two_component' at every call site, so a future
    # birth-cloud-screen type (#2650's age-binned N-screen attenuation) only
    # has to join that one set, not teach this validator its name.
    _geom = dust_atten_dict.get("lyc_escape_geometry", "screened")
    if _geom != "screened" and dust_type not in _DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN:
        raise ValueError(
            f"dust_attenuation {{'lyc_escape_geometry': {_geom!r}}} needs a "
            f"birth-cloud screen distinct from the diffuse-ISM screen (got "
            f"type={dust_type!r}, which has none to put a hole in). Supported "
            f"types: {sorted(_DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN)!r}. Drop "
            f"'lyc_escape_geometry' (default 'screened') or switch "
            f"dust_attenuation type."
        )

    # The young/old split keys: ``t_birth_yr`` is the two-component birth-cloud
    # lifetime; ``transition_width_dex`` is the dispersal width of every age
    # edge (age_binned windows included). Refuse them on a type that has no
    # age split rather than drop them silently.
    # The age-mixture evaluation order is a two_component setting (the one
    # attenuator whose screen is a two-interval mixture evaluated per node).
    if "age_mixture" in dust_atten_dict:
        from tengri.components.dust.two_component import AGE_MIXTURES

        if dust_type != "two_component":
            raise ValueError(
                f"dust_attenuation 'age_mixture' is a two_component setting (got "
                f"type={dust_type!r}); drop 'age_mixture'."
            )
        if dust_atten_dict["age_mixture"] not in AGE_MIXTURES:
            raise ValueError(
                f"dust_attenuation['age_mixture'] must be one of {AGE_MIXTURES}; "
                f"got {dust_atten_dict['age_mixture']!r}."
            )
        result["dust_age_mixture"] = dust_atten_dict["age_mixture"]

    if "t_birth_yr" in dust_atten_dict and dust_type != "two_component":
        raise ValueError(
            f"dust_attenuation 't_birth_yr' is the two_component birth-cloud lifetime "
            f"(got type={dust_type!r}). age_binned takes its edges from each screen's "
            f"'window_log_yr'; drop 't_birth_yr'."
        )
    if "transition_width_dex" in dust_atten_dict and dust_type not in DUST_TYPES_WITH_AGE_SPLIT:
        raise ValueError(
            f"dust_attenuation 'transition_width_dex' needs an age split (got "
            f"type={dust_type!r}). Supported types: {sorted(DUST_TYPES_WITH_AGE_SPLIT)!r}."
        )

    # Lyman-limit clip is wired only through the two-component screen. Flag any
    # other type rather than silently dropping the request (single-component,
    # WG00, and SEDModelComponents do not route through it yet).
    if dust_atten_dict.get("lyman_cutoff") and dust_type != "two_component":
        raise ValueError(
            f"dust_attenuation 'lyman_cutoff' is only supported for type='two_component' "
            f"(got type={dust_type!r}). Use a two-component dust_attenuation block, or drop "
            f"'lyman_cutoff'."
        )

    # Validate type against hard-coded dust model types
    if dust_type not in _VALID_DUST_TYPES:
        # A common mistake (#664): passing an attenuation *law* name as the dust
        # ``type``. Laws (calzetti, smc, salim_sbl18, …) are not standalone dust
        # models: they are selected with the ``law`` key inside a
        # ``single_component`` or ``two_component`` block. Point there instead of
        # emitting a bare "unknown type" so the request is not lost.
        if dust_type in _valid_dust_laws():
            raise ValueError(
                f"'{dust_type}' is a dust attenuation *law*, not a dust model type. "
                f"Select it with the 'law' key on a dust_attenuation model, e.g. a single "
                f"screen dust_attenuation={{'type': 'single_component', 'law': '{dust_type}', "
                f"'tau_v': ...}}, or birth-cloud + ISM "
                f"dust_attenuation={{'type': 'two_component', 'law': '{dust_type}', "
                f"'tau_bc': ..., 'tau_diff': ...}} -- use 'law_bc' and 'law_diff' instead only "
                f"to give the two screens different laws. Valid dust types are: "
                f"{', '.join(sorted(_VALID_DUST_TYPES))}."
            )
        raise _unknown_name_error(
            "dust_attenuation type", dust_type, _VALID_DUST_TYPES, keyword="type"
        )

    result["dust_model"] = dust_type
    parameterization = _translate_parameterization(dust_atten_dict, result, dust_type)

    # age_binned (#2528): N independent screens, each its own law and age
    # window. Its parameter set is a per-build variable (one dust_tau_i per
    # screen), so it has its own dedicated translation rather than the
    # law-XOR-law_bc/law_diff machinery below, which is two_component/
    # single_component-specific.
    if dust_type == "age_binned":
        refuse_diffuse_only_law(
            dust_atten_dict.get("law_neb"), key="law_neb", dust_model=dust_type
        )
        for _screen in dust_atten_dict.get("screens") or ():
            if isinstance(_screen, dict):
                refuse_diffuse_only_law(
                    _screen.get("law"), key="screens[...]['law']", dust_model=dust_type
                )
        _translate_age_binned(dust_atten_dict, result)
        _translate_age_split_and_lyc_keys(dust_atten_dict, result)
        return

    # Reject nested dust_attenuation={'emission': ...}: emission is now a top-level group
    if "emission" in dust_atten_dict:
        # Build a helpful translation showing the concrete split
        atten_part = {k: v for k, v in dust_atten_dict.items() if k != "emission"}
        emission_part = dust_atten_dict["emission"]

        # Merge legacy law forms (same rule as dust= retirement)
        dust_type = atten_part.get("type", "two_component")
        atten_part_translated = {
            k: v for k, v in atten_part.items() if k not in ("law", "law_bc", "law_diff")
        }

        law_note = ""

        if dust_type == "two_component":
            has_law = "law" in atten_part
            has_law_bc = "law_bc" in atten_part
            has_law_diff = "law_diff" in atten_part

            if has_law:
                atten_part_translated["law"] = atten_part["law"]
            elif has_law_bc and has_law_diff:
                atten_part_translated["law_bc"] = atten_part["law_bc"]
                atten_part_translated["law_diff"] = atten_part["law_diff"]
            elif has_law_bc:
                atten_part_translated["law"] = atten_part["law_bc"]
                law_note = (
                    "\n\nNote: The old form had 'law_bc' alone, which pre-#1989 applied "
                    "to both screens. We merged it to 'law' to preserve that behavior."
                )
            elif has_law_diff:
                atten_part_translated["law_diff"] = atten_part["law_diff"]
                atten_part_translated["law_bc"] = "power_law"
                law_note = (
                    "\n\nNote: The old form had only 'law_diff'; the 'law_bc' screen "
                    "defaulted to power_law. Verify whether power_law was intended for "
                    "the birth cloud."
                )
            else:
                atten_part_translated["law"] = "power_law"
                law_note = (
                    "\n\nNote: The dust_attenuation suggestion includes 'law': "
                    "'power_law'. Before PR #1989, a missing law defaulted to power_law. "
                    "This reproduces the old result exactly, but you should verify that "
                    "power_law was your intended choice and not just an "
                    "accidentally-omitted setting."
                )

        elif dust_type == "single_component":
            has_law = "law" in atten_part
            has_law_bc = "law_bc" in atten_part

            if has_law:
                atten_part_translated["law"] = atten_part["law"]
            elif has_law_bc:
                atten_part_translated["law"] = atten_part["law_bc"]
                law_note = (
                    "\n\nNote: The old form allowed 'law_bc' on single_component; "
                    "we merged it to 'law'."
                )
            else:
                atten_part_translated["law"] = "power_law"
                law_note = (
                    "\n\nNote: The dust_attenuation suggestion includes 'law': "
                    "'power_law'. Before PR #1989, a missing law defaulted to power_law. "
                    "This reproduces the old result exactly, but you should verify that "
                    "power_law was your intended choice and not just an "
                    "accidentally-omitted setting."
                )

        atten_str = (
            "dust_attenuation={"
            + ", ".join(
                f"'{k}': {v!r}"
                for k, v in sorted(_wildcard_keys_for_display(atten_part_translated).items())
            )
            + "}"
        )
        emission_str = (
            "dust_emission={"
            + ", ".join(
                f"'{k}': {v!r}"
                for k, v in sorted(_wildcard_keys_for_display(emission_part).items())
            )
            + "}"
        )

        message = (
            "dust_attenuation={'emission': ...} is retired; "
            "IR emission is now a separate top-level group. "
            "Replace\n"
            f"    dust_attenuation={{..., 'emission': {{...}}}}\n"
            "with\n"
            f"    {atten_str},\n"
            f"    {emission_str}"
        )
        if law_note:
            message += law_note

        raise ValueError(message)

    # Witt & Gordon (2000) screen (FSPS dust_type=3): capture and validate the
    # three structural selectors. They are static structural choices (not free
    # params); the fitted depth is ``tau_v`` (→ dust_tau_v), shared with the
    # single-component screen.
    if dust_type == "wg00":
        _wg00_axes = {
            "dust_curve": ("dust_wg00_curve", _WG00_DUST_CURVES),
            "geometry": ("dust_wg00_geometry", _WG00_GEOMETRIES),
            "structure": ("dust_wg00_structure", _WG00_STRUCTURES),
        }
        for key, (result_key, allowed) in _wg00_axes.items():
            if key in dust_atten_dict:
                val = dust_atten_dict[key]
                if val not in allowed:
                    raise ValueError(f"Invalid WG00 {key} {val!r}; choose one of {allowed}.")
                result[result_key] = val
        # Include the LyC in the dust energy-balance integral (FSPS/Prospector
        # parity) vs the canonical LyC-masked L_absorbed (default; #922/#961).
        # wg00's absorbed-luminosity integral calls the SAME
        # bolometric_absorbed_log10 with the SAME 912 Å switch point as
        # single_component/two_component (#2539 item 1), so this key threads
        # here too instead of being refused the way 'lyman_cutoff' is above.
        # This early ``return`` meant this key, though never explicitly
        # rejected, was silently never read for dust_type='wg00' before this
        # line existed -- the actual defect: not (only) component_factory.py
        # forgetting to forward it, but this function never producing
        # 'dust_lyc_in_energy_balance' for wg00 in the first place.
        # wg00 has no young/old split, so 'lyc_reprocessed_by' does not change
        # its SED; it is parsed here only so an explicit value is stored and
        # round-trips like the other dust types. The age-split and geometry keys
        # stay refused earlier in this function.
        if "lyc_reprocessed_by" in dust_atten_dict:
            result["dust_lyc_reprocessed_by"] = _validate_lyc_reprocessed_by(
                dust_atten_dict["lyc_reprocessed_by"]
            )
        if "lyc_in_energy_balance" in dust_atten_dict:
            result["dust_lyc_in_energy_balance"] = _validate_lyc_in_energy_balance(
                dust_atten_dict["lyc_in_energy_balance"]
            )
        return

    # Extract and validate dust laws. Attenuation laws are now EXPLICIT and required.
    # For single_component: 'law' is required (singular, one screen).
    # For two_component: either 'law' (shared by both screens) XOR both 'law_bc' AND 'law_diff'.
    valid_laws = _valid_dust_laws()

    dust_law = dust_atten_dict.get("law")
    dust_law_bc = dust_atten_dict.get("law_bc")
    dust_law_diff = dust_atten_dict.get("law_diff")
    dust_law_neb = dust_atten_dict.get("law_neb")

    # Paired per-screen keys follow the same rule as the laws: on a two-screen
    # model, naming one screen and leaving the other implicit is an incomplete
    # specification. A lone `tau_bc` used to leave `tau_diff` pinned at its
    # declared 0.3 while the birth cloud was fitted -- and the diffuse screen
    # usually dominates the total attenuation, so that is rarely what anyone
    # means. A wildcard is still an accepted way to say "free the partner too".
    #
    # The partner is only required when the partner screen's law *reads* it: on
    # ``law_bc='power_law', law_diff='noll09'`` there is no ``slope_diff`` to
    # give, because noll09 has no slope to set. Demanding one there and then
    # refusing it as unread (#2185) would leave no spelling that parses.
    if dust_type == "two_component" and not ({"all_params", "*"} & set(dust_atten_dict)):
        # Under tauv_mu the depth is tau_v + mu, not a tau_bc/tau_diff pair (#3176).
        _pair_stems = OVERRIDE_STEMS if parameterization == "tauv_mu" else ("tau", *OVERRIDE_STEMS)
        for stem in _pair_stems:
            bc, diff = f"{stem}_bc", f"{stem}_diff"
            has_bc = dust_atten_dict.get(bc) is not None
            has_diff = dust_atten_dict.get(diff) is not None
            if has_bc == has_diff:
                continue
            if not _partner_screen_reads(stem, dust_law, dust_law_bc, dust_law_diff, has_bc):
                continue
            named, missing = (bc, diff) if has_bc else (diff, bc)
            raise ValueError(
                f"dust_attenuation type='two_component' names {named!r} but not "
                f"{missing!r}. A two-screen model needs both, or a wildcard to free "
                f"them together -- otherwise {missing!r} silently keeps its declared "
                f"default while {named!r} is fitted. Give {missing!r} explicitly, or "
                f"pass 'all_params': FREE. Accepted: "
                f"{{'{bc}': ..., '{diff}': ...}}, or "
                f"{{'{named}': ..., 'all_params': FREE}}, or neither."
            )

    # For single_component: require 'law', reject law_bc/law_diff
    if dust_type == "single_component":
        if dust_law_bc is not None or dust_law_diff is not None:
            raise ValueError(
                "dust_attenuation type='single_component' has a single attenuation screen. "
                "Use 'law' to set the attenuation law, not 'law_bc' or 'law_diff'. "
                "Example: dust_attenuation={'type': 'single_component', 'law': 'calzetti', ...}"
            )
        if dust_law is None:
            laws_list = ", ".join(sorted(valid_laws))
            raise ValueError(
                f"dust_attenuation type='single_component' requires 'law' to be specified. "
                f"Valid laws: {laws_list}. "
                f"Example: dust_attenuation={{'type': 'single_component', "
                f"'law': 'calzetti', 'tau_v': ...}}"
            )
        if dust_law not in valid_laws:
            raise _unknown_name_error(
                "dust law", dust_law, _slot_laws(valid_laws, diffuse=False), keyword="law"
            )
        # Store law on both _bc and _diff for consistency (single screen)
        result["dust_law_bc"] = dust_law
        result["dust_law_diff"] = dust_law

    # For two_component: either 'law' XOR (law_bc AND law_diff)
    elif dust_type == "two_component":
        has_law = dust_law is not None
        has_law_bc = dust_law_bc is not None
        has_law_diff = dust_law_diff is not None

        # Check for invalid combinations
        if has_law and (has_law_bc or has_law_diff):
            raise ValueError(
                "dust_attenuation type='two_component' grammar is ambiguous: "
                "cannot specify both 'law' and 'law_bc'/'law_diff'. "
                "Use EITHER 'law' (shared by both screens) "
                "OR both 'law_bc' and 'law_diff' (per-screen). "
                "Example 1: dust_attenuation={'type': 'two_component', 'law': 'calzetti', ...} "
                "Example 2: dust_attenuation={'type': 'two_component', 'law_bc': 'calzetti', "
                "'law_diff': 'power_law', ...}"
            )

        if not has_law and not (has_law_bc and has_law_diff):
            if has_law_bc or has_law_diff:
                given = [k for k in ("law_bc", "law_diff") if dust_atten_dict.get(k) is not None]
                raise ValueError(
                    f"dust_attenuation type='two_component' requires BOTH 'law_bc' and 'law_diff' "
                    f"for per-screen specification, or use 'law' for a shared law. "
                    f"You gave: {given}. "
                    f"Example 1: dust_attenuation={{'type': 'two_component', "
                    f"'law': 'calzetti', ...}} "
                    f"Example 2: dust_attenuation={{'type': 'two_component', "
                    f"'law_bc': 'calzetti', "
                    f"'law_diff': 'power_law', ...}}"
                )
            # Neither form given
            laws_list = ", ".join(sorted(valid_laws))
            raise ValueError(
                f"dust_attenuation type='two_component' requires either 'law' "
                f"(applied to both screens) "
                f"or both 'law_bc' and 'law_diff' (per-screen). "
                f"Valid laws: {laws_list}. "
                f"Example 1: dust_attenuation={{'type': 'two_component', 'law': 'calzetti', "
                f"'tau_bc': ..., 'tau_diff': ...}} "
                f"Example 2: dust_attenuation={{'type': 'two_component', 'law_bc': 'calzetti', "
                f"'law_diff': 'power_law', 'tau_bc': ..., 'tau_diff': ...}}"
            )

        # Resolve to the two-screen form
        if has_law:
            if dust_law not in valid_laws:
                raise _unknown_name_error(
                    "dust law", dust_law, _slot_laws(valid_laws, diffuse=False), keyword="law"
                )
            result["dust_law_bc"] = dust_law
            result["dust_law_diff"] = dust_law
        else:
            # Both law_bc and law_diff are given (already checked above)
            if dust_law_bc not in valid_laws:
                raise _unknown_name_error(
                    "dust law",
                    dust_law_bc,
                    _slot_laws(valid_laws, diffuse=False),
                    keyword="law_bc",
                )
            if dust_law_diff not in valid_laws:
                raise _unknown_name_error(
                    "dust law",
                    dust_law_diff,
                    _slot_laws(valid_laws, diffuse=True),
                    keyword="law_diff",
                )
            result["dust_law_bc"] = dust_law_bc
            result["dust_law_diff"] = dust_law_diff

    # Diffuse-only laws (#3178): chevallard13 is legal only as law_diff.
    refuse_diffuse_only_law(dust_law, key="law", dust_model=dust_type)
    refuse_diffuse_only_law(dust_law_bc, key="law_bc", dust_model=dust_type)
    refuse_diffuse_only_law(dust_law_neb, key="law_neb", dust_model=dust_type)

    # law_neb: optional per-screen override for nebular birth cloud. None -> inherit dust_law_bc
    if dust_law_neb is not None:
        if dust_law_neb not in valid_laws:
            raise _unknown_name_error("dust law", dust_law_neb, valid_laws, keyword="law_neb")
        result["dust_law_neb"] = dust_law_neb

    # Per-component law-parameter overrides: slope_bc / slope_diff / slope_neb /
    # bump_strength_bc / delta_diff / delta_neb / Rv_bc / … route onto a nested
    # dict {'bc': {law_kwarg: value}, 'diff': {...}, 'neb': {...}} consumed by
    # DustSEDComponent. The 'neb' channel reddens only the nebular birth cloud
    # (shares the diffuse ISM screen with the stars).

    _reject_per_screen_keys_no_law_reads(dust_atten_dict, result, dust_type)

    overrides: dict[str, dict[str, float]] = {}
    for stem in OVERRIDE_STEMS:
        for comp in SCREENS:
            key = f"{stem}_{comp}"
            if key in dust_atten_dict:
                value = dust_atten_dict[key]
                full_name = short_to_full(key)
                if value is DEFAULT:
                    raise _bare_default_error(full_name)
                if value is FREE or _is_default_fixed(value):
                    # A live, declared dust_<stem>_<screen> parameter
                    # (#2428), left for the per-parameter resolution loop in
                    # ``parse_groups`` to expand/resolve: it reads the value
                    # straight off the ORIGINAL group dict, not ``result``/
                    # ``structural_kwargs``, which only take values
                    # ``resolve_shorthand`` can turn into a bounded
                    # ``Distribution`` directly. Neither a bare ``FREE``
                    # sentinel nor an unresolved ``Fixed(DEFAULT)`` token is
                    # one of those -- storing either here reaches
                    # ``priors.py``'s "Fixed(DEFAULT) is a build-grammar
                    # token" guard with a message that names the wrong
                    # context (this per-screen key, not the flat surface it
                    # was written for). Nothing to stash here;
                    # ``dust_<stem>_<screen>`` is already declared (with its
                    # Fixed registry default) by ``_builders.py``'s
                    # unconditional walk over ``ATTENUATION_PARAMS``.
                    pass
                elif isinstance(value, Distribution):
                    # An explicit, already-resolved prior/Fixed (e.g.
                    # ``Uniform(-1.5, -0.3)``, ``Fixed(-1.0)``): likewise a
                    # live, declared parameter, and (unlike FREE/
                    # Fixed(DEFAULT)) itself a ``Distribution``
                    # ``resolve_shorthand`` can store directly -- pre-seed it
                    # so the enumeration pass already carries the caller's
                    # actual choice.
                    result[full_name] = value
                elif isinstance(value, int | float) and not isinstance(value, bool):
                    # Plain number: static config override, baked into the
                    # compiled model at build time (unchanged since before
                    # #2428) -- AND the declared dust_<stem>_<screen>
                    # parameter's in-force value (#2428): without this,
                    # `get_fixed_values()`/`summary()` showed the untouched
                    # registry default for the declared parameter while the
                    # screen actually used this value, even though the
                    # PREDICTION was already correct (it reads from
                    # `dust_law_overrides`, not the declared parameter's
                    # resolved value). Seeding `result[full_name]` here is
                    # exactly what the `Distribution` branch above already
                    # does for `Fixed(v)`, so the two spellings become
                    # identical from here on: same value, same "user_fixed"
                    # provenance.
                    result[full_name] = Fixed(float(value))
                    overrides.setdefault(comp, {})[short_to_full(stem)] = float(value)
                else:
                    raise ParameterError(
                        f"dust_attenuation {key!r} must be a number, Fixed(...), a "
                        f"prior (e.g. Uniform(...)), or FREE ({value!r} given). The "
                        f"per-screen declared parameter spelling is {full_name}=..., "
                        f"which accepts any of these. See #2428."
                    )
    if overrides:
        result["dust_law_overrides"] = overrides

    # Lyman-limit clip (912 Å). Boolean in the grammar; stored as the cutoff
    # wavelength so the forward model and compile_signature carry a single float.
    if dust_atten_dict.get("lyman_cutoff"):
        result["dust_lyman_cutoff_aa"] = 912.0

    _translate_age_split_and_lyc_keys(dust_atten_dict, result)


def _translate_age_split_and_lyc_keys(dust_atten_dict: dict, result: dict) -> None:
    """Translate the young/old split keys and the ``lyc_`` family (one parse, every type).

    ``t_birth_yr`` / ``transition_width_dex`` (the age split) and
    ``lyc_reprocessed_by`` / ``lyc_in_energy_balance`` / ``lyc_escape_geometry``
    are static structural settings read by every attenuator that has a
    birth-cloud screen; this is their one parser.

    Parameters
    ----------
    dust_atten_dict : dict
        The user's ``dust_attenuation`` group dict.
    result : dict
        Shared structural-kwargs accumulator; mutated in place.
    """
    if "t_birth_yr" in dust_atten_dict:
        result["dust_t_birth_yr"] = _validate_t_birth_yr(dust_atten_dict["t_birth_yr"])
    if "transition_width_dex" in dust_atten_dict:
        result["dust_transition_width_dex"] = _validate_transition_width_dex(
            dust_atten_dict["transition_width_dex"]
        )

    # Whether ALL stellar LyC is absorbed by neb_fesc (FSPS/CIGALE) or only the
    # young/birth-cloud population (default; bagpipes). See DustSEDComponent.
    if "lyc_reprocessed_by" in dust_atten_dict:
        result["dust_lyc_reprocessed_by"] = _validate_lyc_reprocessed_by(
            dust_atten_dict["lyc_reprocessed_by"]
        )

    # Include the LyC in the dust energy-balance integral (FSPS/Prospector
    # parity) vs the canonical LyC-masked L_absorbed (default; #922/#961).
    if "lyc_in_energy_balance" in dust_atten_dict:
        result["dust_lyc_in_energy_balance"] = _validate_lyc_in_energy_balance(
            dust_atten_dict["lyc_in_energy_balance"]
        )

    # #2529: an age-selective hole-geometry escape fraction only changes the
    # YOUNG/birth-cloud population's screen (old stars have no birth cloud
    # to have a hole in). 'lyc_reprocessed_by=\'all\'' additionally routes
    # the OLD population's Lyman continuum through the same neb_fesc-driven
    # nebular-reprocessing reduction (DustSEDComponent.apply §2a), applied
    # UNIFORMLY across every age with no young/old split at all -- there is
    # no "old-star hole" for the geometry correction to replace there, so
    # composing the two would double-count exactly the same escaping
    # fraction's photons (once via the hole bypass, once via the uniform
    # reduction) for the young population, with nothing analogous defined
    # for the old one. Refuse the combination rather than silently
    # double-count; 'young' (the default) is the only reprocessed_by value
    # lyc_escape_geometry composes with.
    if "lyc_escape_geometry" in dust_atten_dict:
        _geometry = _validate_lyc_escape_geometry(dust_atten_dict["lyc_escape_geometry"])
        if _geometry != "screened":
            _reprocessed_by = dust_atten_dict.get("lyc_reprocessed_by", "young")
            if _reprocessed_by == "all":
                raise ValueError(
                    f"dust_attenuation={{'lyc_escape_geometry': {_geometry!r}, "
                    f"'lyc_reprocessed_by': 'all', ...}} is refused: the hole "
                    f"bypass and the whole-population 'all' reprocessing "
                    f"reduction both drive their reduction from the SAME "
                    f"neb_fesc for the young population, and composing them "
                    f"double-counts its escaping photons. 'lyc_escape_geometry' "
                    f"only composes with 'lyc_reprocessed_by'='young' (the "
                    f"default) -- drop one of the two keys."
                )
            result["dust_lyc_escape_geometry"] = _geometry


def _translate_dust_retired(dust_dict: dict, result: dict) -> None:
    """Handle retired dust= syntax with loud error and translation.

    The dust group has been split into dust_attenuation and dust_emission
    as separate top-level groups. This function rejects the old form and
    provides a helpful error message showing the translation.

    Before PR #1989, a missing attenuation law defaulted to 'power_law'.
    When translating old dust= blocks, we add that default to the
    dust_attenuation suggestion so it parses and reproduces the old behavior.
    """
    # Passing both the old and the new form is caught in _translate_structural,
    # which sees every group; this function only ever runs for `dust=` and its
    # job is to translate the caller's own dict into the two replacements.
    has_emission = "emission" in dust_dict

    # Extract the attenuation half (everything except 'emission')
    atten_dict = {k: v for k, v in dust_dict.items() if k != "emission"}

    # Build the translated attenuation dict by merging legacy law forms into modern form.
    # Before PR #1989, dust allowed partial law specs; we must translate them cleanly.
    dust_type = atten_dict.get("type", "two_component")
    atten_dict_translated = {
        k: v for k, v in atten_dict.items() if k not in ("law", "law_bc", "law_diff")
    }

    law_note = ""  # Explanation if we modified the law spec

    if dust_type == "two_component":
        has_law = "law" in atten_dict
        has_law_bc = "law_bc" in atten_dict
        has_law_diff = "law_diff" in atten_dict

        if has_law:
            # Already modern form; keep it
            atten_dict_translated["law"] = atten_dict["law"]
        elif has_law_bc and has_law_diff:
            # Already modern form; keep both
            atten_dict_translated["law_bc"] = atten_dict["law_bc"]
            atten_dict_translated["law_diff"] = atten_dict["law_diff"]
        elif has_law_bc:
            # Lone law_bc: pre-#1989 it applied to both screens; merge to 'law'
            atten_dict_translated["law"] = atten_dict["law_bc"]
            law_note = (
                "\n\nNote: The old form had 'law_bc' alone, which pre-#1989 applied to "
                "both screens. We merged it to 'law' to preserve that behavior."
            )
        elif has_law_diff:
            # Lone law_diff: the other screen used power_law by default
            atten_dict_translated["law_diff"] = atten_dict["law_diff"]
            atten_dict_translated["law_bc"] = "power_law"
            law_note = (
                "\n\nNote: The old form had only 'law_diff'; the 'law_bc' screen defaulted "
                "to power_law. Verify whether power_law was intended for the birth cloud."
            )
        else:
            # No law info: add default
            atten_dict_translated["law"] = "power_law"
            law_note = (
                "\n\nNote: The suggestion includes 'law': 'power_law'. Before PR #1989, "
                "a missing law defaulted to power_law. This reproduces the old result "
                "exactly, but you should verify that power_law was your intended choice "
                "and not just an accidentally-omitted setting."
            )

    elif dust_type == "single_component":
        has_law = "law" in atten_dict
        has_law_bc = "law_bc" in atten_dict

        if has_law:
            # Already modern form
            atten_dict_translated["law"] = atten_dict["law"]
        elif has_law_bc:
            # Pre-#1989 allowed law_bc on single_component; use it as 'law'
            atten_dict_translated["law"] = atten_dict["law_bc"]
            law_note = (
                "\n\nNote: The old form allowed 'law_bc' on single_component; "
                "we merged it to 'law'."
            )
        else:
            # No law: add default
            atten_dict_translated["law"] = "power_law"
            law_note = (
                "\n\nNote: The suggestion includes 'law': 'power_law'. Before PR #1989, "
                "a missing law defaulted to power_law. This reproduces the old result "
                "exactly, but you should verify that power_law was your intended choice "
                "and not just an accidentally-omitted setting."
            )

    atten_str = (
        "dust_attenuation={"
        + ", ".join(
            f"'{k}': {v!r}"
            for k, v in sorted(_wildcard_keys_for_display(atten_dict_translated).items())
        )
        + "}"
    )

    emission_str = ""
    if has_emission:
        emission_dict = dust_dict["emission"]
        if isinstance(emission_dict, dict):
            emis_str_parts = []
            for k, v in sorted(_wildcard_keys_for_display(emission_dict).items()):
                if isinstance(v, str):
                    emis_str_parts.append(f"'{k}': {v!r}")
                else:
                    emis_str_parts.append(f"'{k}': {v!r}")
            emission_str = "dust_emission={" + ", ".join(emis_str_parts) + "}"

    dust_str_parts = []
    for k, v in sorted(_wildcard_keys_for_display(dust_dict).items()):
        if isinstance(v, str):
            dust_str_parts.append(f"'{k}': {v!r}")
        else:
            dust_str_parts.append(f"'{k}': {v!r}")
    dust_str = "dust={" + ", ".join(dust_str_parts) + "}"

    message = (
        "`dust=` is retired; attenuation and IR emission are now separate groups. "
        "Replace\n"
        f"    {dust_str}\n"
        "with\n"
        f"    {atten_str}"
    )
    if emission_str:
        message += f",\n    {emission_str}"
    else:
        message += "."

    if law_note:
        message += law_note

    raise ValueError(message)


def _translate_dust_emission(dust_emis_dict: dict, result: dict) -> None:
    """Translate dust_emission group to dust_emission type and settings.

    Handles IR re-emission model selection and associated structural
    configuration (e.g., astrodust spinning dust and f_cnm, and the opt-in
    diffuse-screen attenuation flag).
    """
    emission_type = _normalize_off_switch(dust_emis_dict.get("type"))
    if emission_type == "none":
        # Explicitly disable IR re-emission, for parity with the group-level
        # off switch. Leave result['dust_emission'] unset (its off default).
        emission_type = None
    if emission_type is not None:
        # Dust IR emission types are engine names (modified_blackbody, dale2014,
        # dl07, dl14, astrodust, etc.) resolved by the DUST_EMISSION_MODELS loader cache.
        valid_emission_types = _valid_dust_emission_types()
        if emission_type not in valid_emission_types:
            raise _unknown_name_error(
                "dust_emission type",
                emission_type,
                valid_emission_types,
                keyword="type",
                n_suggestions=3,
            )
        result["dust_emission"] = emission_type

        # Astrodust+PAH (HD23) optional configuration: spinning dust (AME)
        # and cold-neutral-medium filling fraction. These are structural
        # configuration (not free parameters), stored with astrodust_ prefix
        # to distinguish from parameter registry.
        if emission_type == "astrodust":
            if "spinning_dust" in dust_emis_dict:
                result["astrodust_spinning_dust"] = bool(dust_emis_dict["spinning_dust"])
            if "f_cnm" in dust_emis_dict:
                result["astrodust_f_cnm"] = float(dust_emis_dict["f_cnm"])

    # Opt-in single-pass diffuse-screen attenuation of re-emitted IR
    # dust emission (#2533): re-emitted photons pass through the diffuse
    # dust screen. Off by default (bit-identical to today).
    if "diffuse_screen" in dust_emis_dict:
        result["dust_ir_diffuse_screen"] = bool(dust_emis_dict["diffuse_screen"])

    # Opt-in CMB heating / contrast (da Cunha et al. 2013, #2766) of the
    # tabulated emission models. Off by default (bit-identical to today). The
    # analytic models (modified_blackbody, graybody, casey2012) always apply it,
    # so asking for it again is refused rather than silently ignored.
    if "cmb" in dust_emis_dict:
        cmb = dust_emis_dict["cmb"]
        if not isinstance(cmb, bool):
            raise ValueError(
                f"dust_emission cmb must be True or False, got {cmb!r} ({type(cmb).__name__})."
            )
        if cmb:
            if emission_type is None:
                raise ValueError(
                    "dust_emission={'cmb': True} requires a dust_emission type to be "
                    "specified. Set dust_emission={'type': ...} (a tabulated model such as "
                    "'schreiber2016', 'draine_li2007', 'dale2014') or set cmb=False."
                )
            if not getattr(_dust_emission_component_class(emission_type), "cmb_supported", False):
                raise ValueError(
                    f"dust_emission={{'type': {emission_type!r}, 'cmb': True}} is refused: "
                    f"{emission_type!r} has no CMB option. The analytic models "
                    "(modified_blackbody, graybody, casey2012) apply the da Cunha et al. "
                    "(2013) heating and contrast unconditionally; the tabulated models "
                    "take cmb=True. Drop the key or pick a tabulated type."
                )
        result["dust_ir_cmb"] = cmb

    # THEMIS dust-to-H mass ratio (owner, 2026-12-19): changes only log_dust_mass.
    if "md_over_mh" in dust_emis_dict:
        from tengri.components.dust.emission.templates.themis import MD_OVER_MH_CHOICES

        md_val = dust_emis_dict["md_over_mh"]
        if emission_type != "themis":
            raise ValueError(
                f"dust_emission md_over_mh only valid for THEMIS, got {emission_type!r}."
            )
        if md_val not in MD_OVER_MH_CHOICES:
            raise ValueError(
                f"dust_emission md_over_mh must be one of {MD_OVER_MH_CHOICES}, got {md_val!r}."
            )
        result["dust_ir_md_over_mh"] = md_val

    # Last, so the cmb refusal above keeps its specific message; diffuse_screen=True
    # without a type is refused after translation, with its own message.
    if dust_emis_dict.get("diffuse_screen") is not True:
        _require_type("dust_emission", dust_emis_dict, _valid_dust_emission_types())


# Backend *implementations* are named after their physics (BakedInBackend,
# CloudyGridBackend) and the internal NebularConfig.backend enum spells two of
# them "baked_in" / "cloudy". The builder grammar instead names each backend for
# where its emission comes from ("ssp", "cloudy"). Users reasonably guess the
# class/config spelling, and difflib cannot bridge "baked_in" -> "ssp" (no shared
# substring), so map the guessable spellings explicitly to keep the error useful.
_NEBULAR_TYPE_HINTS = {
    "baked_in": "ssp",
    "bakedin": "ssp",
    "cloudy_grid": "cloudy",
    "cloudygrid": "cloudy",
}


def _require_type(group: str, group_dict: dict, valid: Iterable[str]) -> None:
    """Raise when a group dict that would otherwise build switched off has no ``'type'``.

    ``neb``, ``agb_dust``, ``xray`` and ``dust_emission`` have no physics-on default: a
    type-less dict used to resolve to ``'none'``, so a block the user wrote built with
    that physics silently off (#3919). Name the type, or ``'none'`` to turn it off.
    """
    if "type" in group_dict:
        return
    options = ", ".join(repr(v) for v in sorted(set(valid) - {"none"}))
    raise ParameterError(
        f"{group} dict provided but 'type' is missing, so the {group} block would build "
        f"with that physics off. Set {group}={{'type': ...}} to one of {options}, or "
        f"{group}={{'type': 'none'}} to turn it off explicitly."
    )


def _translate_neb(neb_dict: dict, result: dict) -> None:
    """Translate neb group to nebular settings."""
    from tengri.components.nebular._models import refuse_withheld_nebular

    refuse_withheld_nebular(neb_dict.get("type"))
    _require_type("neb", neb_dict, _valid_nebular_types())
    neb_type = _normalize_off_switch(neb_dict.get("type", "none"))

    # Validate type
    valid_neb = _valid_nebular_types()
    if neb_type not in valid_neb:
        alias = _NEBULAR_TYPE_HINTS.get(str(neb_type).lower())
        raise _unknown_name_error(
            "nebular type",
            neb_type,
            valid_neb,
            keyword="type",
            alias_hint=alias,
            extra=f" Available: {', '.join(sorted(valid_neb))}.",
        )

    # Map type to nebular settings
    if neb_type == "none":
        result["nebular"] = False
        result["nebular_ssp"] = False
        result["nebular_cue"] = False
    elif neb_type == "ssp":
        result["nebular_ssp"] = True
    elif neb_type == "cue":
        result["nebular_cue"] = True
        # cue's default catalog is the full ~138-line set (#2239); pass only
        # an explicit override, mirroring the mappings model/density below:
        # constructor defaults (``Parameters.__init__``) are the single
        # source of truth. ``full_catalog: False`` narrows to the legacy
        # 128-line CLOUDY/FSPS-matched subset (the default before #2239,
        # added by #303) for cross-code comparisons.
        if "full_catalog" in neb_dict:
            result["cue_full_catalog"] = bool(neb_dict["full_catalog"])
        # #2693: 'absolute' (default) = gas_logno is Cue's [N/O] input; a
        # relation name (e.g. 'nicholls17') = gas_logno is the offset from it.
        if "nitrogen" in neb_dict:
            from tengri.components.nebular._default_nitrogen import NITROGEN_MODES

            if neb_dict["nitrogen"] not in NITROGEN_MODES:
                raise ConfigError(
                    f"neb nitrogen={neb_dict['nitrogen']!r}: expected one of {NITROGEN_MODES}."
                )
            result["cue_nitrogen"] = neb_dict["nitrogen"]
        # 'all' (default) counts ionizing photons from every stellar age; a number of
        # years is the oldest age counted (1e8 restores the former 100 Myr cut).
        if "lyc_max_age_yr" in neb_dict:
            from tengri.components.nebular.ionizing_spectrum import validate_lyc_max_age_yr

            result["cue_lyc_max_age_yr"] = validate_lyc_max_age_yr(neb_dict["lyc_max_age_yr"])
        if "ionizing_combine" in neb_dict:
            from tengri.components.nebular.ionizing_spectrum import validate_ionizing_combine

            result["cue_ionizing_combine"] = validate_ionizing_combine(
                neb_dict["ionizing_combine"]
            )
        # Highest Balmer level appended above Cue's last native line (H10): None or 10-50.
        if "balmer_series_n_max" in neb_dict:
            from tengri.components.nebular._balmer_series import validate_balmer_series_n_max

            result["cue_balmer_series_n_max"] = validate_balmer_series_n_max(
                neb_dict["balmer_series_n_max"]
            )
        # Opt-in: publish the line share of the Cue SED, so a spectrum can be
        # predicted without the nebular lines (Spectroscopy(nebular_lines=False)).
        if "publish_line_fraction" in neb_dict:
            result["cue_publish_line_fraction"] = bool(neb_dict["publish_line_fraction"])
    elif neb_type == "cloudy":
        result["nebular"] = True
        # Optional explicit grid; without it Parameters auto-resolves
        # data/cloudy_grid_mist.h5 (matching the default MIST/FSPS SSP
        # family) and raises with the available-grid listing otherwise.
        if "grid" in neb_dict:
            result["cloudy_grid_path"] = str(neb_dict["grid"])
    elif neb_type == "cb19":
        result["nebular"] = "cb19"
        # Optional explicit grid; without it CB19Backend resolves the packaged
        # data/cb19_templates.h5 (or $TENGRI_DATA_DIR) at construction time.
        # #2220: this branch used to drop ``grid`` silently -- the key was
        # already a legal structural key for every neb variant, but only
        # cloudy/mappings/mappings_agn read it.
        if "grid" in neb_dict:
            result["nebular_cb19_grid_path"] = str(neb_dict["grid"])
    elif neb_type == "gutkin16":
        result["nebular"] = "gutkin16"
        # Pass only what the user wrote; Parameters holds the defaults (mup=100,
        # continuum="analytic", the packaged data/gutkin16_grid.h5).
        if "grid" in neb_dict:
            result["nebular_gutkin16_grid_path"] = str(neb_dict["grid"])
        if "mup" in neb_dict:
            result["nebular_gutkin16_mup"] = neb_dict["mup"]
        if "continuum" in neb_dict:
            result["nebular_gutkin16_continuum"] = neb_dict["continuum"]
    elif neb_type == "mappings":
        result["nebular"] = "mappings"
        # Pass only what the user explicitly wrote; constructor defaults are the
        # single source of truth.
        if "model" in neb_dict:
            result["nebular_mappings_model"] = neb_dict["model"]
        if "density" in neb_dict:
            result["nebular_mappings_density"] = neb_dict["density"]
        if "ionizing_source_warning" in neb_dict:
            warn_key = "nebular_mappings_ionizing_source_warning"
            result[warn_key] = neb_dict["ionizing_source_warning"]
        if "grid" in neb_dict:
            result["nebular_mappings_grid_path"] = str(neb_dict["grid"])
    elif neb_type == "mappings_agn":
        result["nebular"] = "mappings_agn"
        # Pass only what the user explicitly wrote; constructor defaults are the
        # single source of truth.
        if "density" in neb_dict:
            result["nebular_mappings_agn_density"] = neb_dict["density"]
        if "ionizing_source_warning" in neb_dict:
            warn_key = "nebular_mappings_agn_ionizing_source_warning"
            result[warn_key] = neb_dict["ionizing_source_warning"]
        if "grid" in neb_dict:
            result["nebular_mappings_agn_grid_path"] = str(neb_dict["grid"])


def _is_inert_logz_default(value) -> bool:
    """Whether ``value`` is the declared ``shock_logZ_gas`` default (or the DEFAULT token)."""
    from tengri.components.nebular._params import DEFAULT_SHOCK_LOGZ_GAS

    if value is DEFAULT or _is_default_fixed(value):
        return True
    return isinstance(value, Fixed) and float(value.value) == DEFAULT_SHOCK_LOGZ_GAS


def _translate_shock(shock_dict: dict, result: dict) -> None:
    """Translate the top-level ``shock`` group to shock settings (#851).

    Activates the composable MAPPINGS V shock component, which is *additive*:
    it composes with whatever photoionized backend the ``neb`` group selects
    (a model may run both). ``type='none'`` disables it.

    Recognized structural keys:

    - ``norm``: ``"frac"`` (relative to the galaxy Halpha, default) or
      ``"lhalpha"`` (absolute ``shock_log_lhalpha``).
    - ``abundance``: MAPPINGS abundance set (``"solar"``, ``"2xsolar"``, …), or
      ``"allen2008"`` for the hardcoded Allen+2008 Table 5 (no grid file needed).
      Refused for ``type='flury2025'``, whose grid has a metallicity axis
      (``shock_logZ_gas``) in place of abundance sets.
    - ``component``: ``"shock"`` | ``"precursor"`` | ``"combined"``.

    Per-parameter overrides (``frac``, ``log_lhalpha``, ``velocity``,
    ``log_density``, ``b_over_sqrt_n``, ``logZ_gas``) resolve to the ``shock_*`` bucket
    params in :func:`parse_groups`.
    """
    shock_type = _normalize_off_switch(shock_dict.get("type", "mappings"))
    valid_shock = _VALID_SHOCK_TYPES
    if shock_type not in valid_shock:
        raise _unknown_name_error("shock type", shock_type, valid_shock, keyword="type")

    if shock_type == "none":
        result["shock"] = False
        return

    result["shock"] = True

    norm = shock_dict.get("norm", "frac")
    if norm not in ("frac", "lhalpha"):
        raise ValueError(
            f"shock norm must be 'frac' or 'lhalpha', got {norm!r}. "
            "'frac' scales the galaxy Halpha; 'lhalpha' sets an absolute "
            "log10(L_Halpha/[erg/s]) via shock_log_lhalpha."
        )
    result["shock_norm"] = norm
    if shock_type == "flury2025" and "abundance" in shock_dict:
        raise ValueError(
            "shock type 'flury2025' has a metallicity axis, not abundance sets: "
            f"drop abundance={shock_dict['abundance']!r} and set the gas metallicity "
            "with shock_logZ_gas (log10(Z/Zsun))."
        )
    # ``to_groups`` writes every shock parameter, so the declared default round-trips;
    # any other value would be inert without the Flury metallicity axis.
    logz = shock_dict.get("logZ_gas")
    if shock_type != "flury2025" and logz is not None and not _is_inert_logz_default(logz):
        raise ValueError(
            f"shock type {shock_type!r} has no metallicity axis, so logZ_gas would be "
            "inert: select shock={'type': 'flury2025', ...} to set the gas metallicity, "
            "or use 'abundance' for the MAPPINGS abundance sets."
        )
    result["shock_model"] = shock_type
    result["shock_abundance"] = shock_dict.get("abundance", "solar")
    result["shock_component"] = shock_dict.get("component", "combined")


def _translate_molecular(molecular_dict: dict, result: dict) -> None:
    """Translate the top-level ``molecular`` group with composable sub-blocks.

    Each tracer is a sub-block with its own ``type``:

    .. code-block:: python

        molecular = {"h2": {"type": "powerlaw", "all_params": FREE}}

    H2 parameters use the prefix ``mol_h2_``. Structural keys in the ``h2``
    sub-block:

    - ``t_low``, ``t_eq``, ``t_high``: temperature limits [K]
    - ``geometry``: ``'screen'`` or ``'mixed'`` (silicate screen geometry)
    - ``rates``: ``'wan2018'`` or ``'flower_roueff1998'`` (H2-H2 collision rates)

    ``molecular={'h2': {'type': 'none'}}`` or omitting the group disables it.
    A flat ``molecular={'type': ...}`` raises with the sub-block form.
    """
    # Check for flat form (retired/unsupported)
    if "type" in molecular_dict:
        raise ValueError(
            "molecular: the flat 'type' form is not supported. Use the sub-block form: "
            "molecular={'h2': {'type': 'powerlaw', ...}} "
            "or molecular={'h2': {'type': 'none'}} to disable."
        )

    h2_dict = molecular_dict.get("h2")
    if h2_dict is None:
        if molecular_dict:
            raise ValueError(
                f"molecular: no tracer sub-block (got keys {sorted(molecular_dict)}). "
                "Use molecular={'h2': {'type': 'powerlaw', ...}}, or leave the group out."
            )
        result["molecular_h2"] = False
        return

    if not isinstance(h2_dict, dict):
        raise TypeError(f"molecular['h2'] must be a dict, got {type(h2_dict).__name__}.")

    h2_type = _normalize_off_switch(h2_dict.get("type", "powerlaw"))

    # Validate H2 type
    valid_h2_types = _H2_TYPES
    if h2_type not in valid_h2_types:
        raise _unknown_name_error(
            "H2 type",
            h2_type,
            valid_h2_types,
            keyword="type",
            extra=f" Available: {', '.join(valid_h2_types)}.",
        )

    if h2_type == "none":
        result["molecular_h2"] = False
        return

    result["molecular_h2"] = True

    # Structural keys from the h2 sub-block
    from tengri.components.molecular.h2_levels import H2_RATE_SETS
    from tengri.components.molecular.silicate import GEOMETRIES

    geometry = h2_dict.get("geometry", "screen")
    if geometry not in GEOMETRIES:
        raise _unknown_name_error(
            "H2 silicate geometry",
            geometry,
            GEOMETRIES,
            keyword="geometry",
            extra=f" Available: {', '.join(GEOMETRIES)}.",
        )
    rates = h2_dict.get("rates", H2_RATE_SETS[0])
    if rates not in H2_RATE_SETS:
        raise _unknown_name_error(
            "H2-H2 rate set",
            rates,
            H2_RATE_SETS,
            keyword="rates",
            extra=f" Available: {', '.join(H2_RATE_SETS)}.",
        )
    result["h2_t_low"] = h2_dict.get("t_low", 100.0)
    result["h2_t_eq"] = h2_dict.get("t_eq", 1000.0)
    result["h2_t_high"] = h2_dict.get("t_high", 2000.0)
    result["h2_geometry"] = geometry
    result["h2_rates"] = rates


#: Selectable H2 model types: the one model, and the off switch.
_H2_TYPES = ("powerlaw", "none")


def _translate_igm(igm_dict: dict, result: dict) -> None:
    """Translate igm group to igm_model and related settings.

    IGM activation is derived from the igm group presence: if igm={'type': ...}
    is provided, IGM is activated. If igm={'type': 'none'} is provided, IGM is
    deactivated. The apply_igm secondary switch is retired.

    The typeless default is ``inoue14``, changed here from ``madau``. Those are
    different transmission curves, not two names for one -- but the two entry
    points disagreed about which the grammar meant. ``Parameters.__init__``
    defaults ``igm_model="inoue"`` (an alias of ``inoue14``), so the same model
    written flat and written as a group got different IGM physics, and
    ``components/igm/igm.py`` documents the intent as "the dict-grammar API
    consistently used ``inoue14``" -- which this function contradicted. The
    comment described the design; the code had drifted from it.

    Measured: no call site in the tree omits ``type``, so this moves nothing
    today. That is also why it survived -- a latent default is invisible until
    someone relies on it.
    """
    igm_type = _normalize_off_switch(igm_dict.get("type", "inoue14"))

    # Validate type
    valid_igm = _valid_igm_types()
    if igm_type not in valid_igm:
        raise _unknown_name_error("IGM type", igm_type, valid_igm, keyword="type")

    # IGM is activated by the presence of the igm dict.
    # If type='none', it is explicitly deactivated.
    if igm_type == "none":
        result["apply_igm"] = False
    else:
        # madau, inoue14, meiksin06 -> apply_igm=True
        result["apply_igm"] = True
        # Propagate the model choice. _init_igm speaks 'inoue'/'madau'/
        # 'meiksin06'; 'inoue14' is the grammar-level name; normalize to
        # the canonical form here so the user's selection isn't silently
        # dropped (#344, #440).
        result["igm_model"] = _IGM_TYPE_ALIASES[igm_type]

    # Handle optional IGM subkeys
    if igm_dict.get("patchy", False):
        result["igm_patchy"] = True

    if igm_type == "asada25":
        # The three keys replace the published N_HI(z) relation by a logistic one. A
        # subset would leave the others at defaults that are not the published curve.
        cgm_keys = ("log_nhi", "z_mid", "dz")
        missing = [k for k in cgm_keys if not {k, f"igm_{k}"} & set(igm_dict)]
        if len(missing) < len(cgm_keys):
            if missing:
                raise ParameterError(
                    f"igm={{'type': 'asada25'}} is missing {', '.join(missing)}. 'log_nhi', "
                    "'z_mid' and 'dz' together replace the published N_HI(z) relation by a "
                    "logistic one: give all three, or none for the published relation."
                )
            result["igm_cgm_logistic"] = True

    # ``dla`` accepts either the legacy boolean form (``dla=True``) or the
    # nested-dict form ``dla={'log_n_hi': Uniform(...), '*': FREE, ...}``;
    # both activate the DLA absorber (closes #507). The per-parameter
    # overrides inside the dict are resolved by the ``igm.dla`` sub-group
    # path in :func:`parse_groups`.
    dla_spec = igm_dict.get("dla", False)
    if dla_spec:
        result["dla"] = True


def _legacy_radio_type_to_blocks(radio_type: str) -> tuple[str, str]:
    """Resolve a legacy ``radio={'type': X}`` name onto ``(sf_mode, agn_model)``.

    Parameters
    ----------
    radio_type : str
        A member of :func:`_valid_radio_types` other than ``"none"``.

    Returns
    -------
    tuple of (str, str)
        ``(radio_sfr_mode, radio_agn_model)``; the two attributes that
        decide which radio physics runs.

    Notes
    -----
    ``condon92`` predates the SF/AGN split and names the *composite*
    (``radio_total``), not a third AGN model, so it resolves to both
    defaults. The SEDModelComponent variants that
    :func:`_valid_radio_types` folds in: ``radio_dpl``,
    ``radio_powerlaw``: each name exactly one axis, so strip the
    ``radio_`` prefix and route the remainder to whichever axis
    registers it.

    Deriving the mapping from ``AGN_RADIO_MODELS`` / ``SF_RADIO_MODELS``
    rather than spelling it out keeps this in step with the registry the
    validator already reads: a hand-written third list is how the radio
    error message and the dust menu each drifted out of agreement with
    the builder. A ``radio_*`` component whose stripped name matches
    neither axis raises here rather than silently taking the defaults;
    that silent path is #1461, where ``radio_dpl`` was accepted and the
    single power-law ran in place of the Martinez-Ramirez+2024 double
    power-law.
    """
    from tengri.components.radio.component import AGN_RADIO_MODELS, SF_RADIO_MODELS

    sf_default, agn_default = "bell2003", "powerlaw"
    if radio_type == "condon92":
        return sf_default, agn_default

    # ``"none"`` is the only name in both tuples and never reaches here,
    # so the AGN-first order below cannot be ambiguous.
    block = radio_type.removeprefix("radio_")
    if block in AGN_RADIO_MODELS:
        return sf_default, block
    if block in SF_RADIO_MODELS:
        return block, agn_default

    raise ValueError(
        f"radio type '{radio_type}' is accepted by the grammar but names "
        f"neither a star-forming model {SF_RADIO_MODELS} nor an AGN model "
        f"{AGN_RADIO_MODELS}. It was registered as a radio component "
        "without a matching sf/agn block, so there is nothing for the "
        "forward model to run. Select it explicitly instead, e.g. "
        "radio={'agn': {'type': 'dpl'}}."
    )


def _parse_radio_nu_ref(value: object) -> float:
    """Resolve ``radio['sf']['nu_ref']`` to a frequency [Hz] (#2762).

    ``"21cm"`` is CIGALE's anchor (lambda = 21 cm, 1.42758 GHz); ``"1.4GHz"`` is
    Bell (2003)'s; a positive finite number is a frequency in Hz.
    """
    import math

    from tengri.components.radio.radio import _NU_REF_BELL2003_HZ, NU_REF_21CM_HZ

    named = {"21cm": NU_REF_21CM_HZ, "1.4ghz": _NU_REF_BELL2003_HZ}
    if isinstance(value, str):
        key = value.replace(" ", "").lower()
        if key not in named:
            raise ValueError(
                f"radio['sf']['nu_ref'] must be '21cm', '1.4GHz' or a frequency in Hz, "
                f"got {value!r}"
            )
        return named[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"radio['sf']['nu_ref'] must be a string or a number [Hz], got {type(value).__name__}"
        )
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"radio['sf']['nu_ref'] must be finite and positive [Hz], got {value!r}")
    return float(value)


def _parse_radio_agn_loudness_ref(value: object) -> str:
    """Resolve ``radio['agn']['loudness_ref']`` against the menu (#2663).

    ``"4400"`` (default) anchors the AGN radio loudness on the 4400 A disc luminosity;
    ``"2500_30deg"`` anchors it on the 2500 A disc luminosity at 30 deg, CIGALE's
    ``R_agn`` anchor. An unknown value raises with the menu.
    """
    from tengri.components.radio.component import AGN_LOUDNESS_REFS

    if not isinstance(value, str):
        raise TypeError(
            f"radio['agn']['loudness_ref'] must be a string, got {type(value).__name__}"
        )
    if value not in AGN_LOUDNESS_REFS:
        raise ValueError(
            f"radio['agn']['loudness_ref'] must be one of {AGN_LOUDNESS_REFS}, got {value!r}"
        )
    return value


def _translate_radio(radio_dict: dict, result: dict) -> None:
    """Translate radio group with composable SF + AGN sub-blocks.

    Supports two grammar styles:

    **New composable form (preferred)**:

    .. code-block:: python

        radio = {
            "sf": {"type": "delvecchio2021"},  # SF variant
            "agn": {"type": "dpl"},  # AGN variant
        }

    **Legacy form (RETIRED, #1980)**: ``radio={'type': 'condon92'}`` now
    raises with the composable equivalent in the message.
    :func:`_legacy_radio_type_to_blocks` survives only to compute that
    equivalent for the error text (naming the mapping rather than a
    generic default pair; accepting a name and then ignoring it is #1461).

    Raises if both 'type' and 'sf'/'agn' sub-blocks are present.
    """
    has_legacy_type = "type" in radio_dict
    has_sf_block = "sf" in radio_dict
    has_agn_block = "agn" in radio_dict

    if has_legacy_type and (has_sf_block or has_agn_block):
        # #1980: the legacy 'type' key is retired, so the recovery advice must
        # not offer it as one of two valid spellings; drop it and keep the
        # composable form only.
        raise ValueError(
            "radio: the legacy 'type' key is retired and cannot be mixed with "
            "'sf'/'agn' sub-blocks. Remove 'type' and use the composable form: "
            "radio={'sf': {'type': 'bell2003'}, 'agn': {'type': 'powerlaw'}}."
        )

    # Legacy form retired: radio={'type': 'X'} is no longer accepted.
    # Users must use the composable surface: radio={'sf': {...}, 'agn': {...}}
    if has_legacy_type:
        radio_type = radio_dict["type"]
        # Provide helpful guidance: show what the legacy type maps to
        sf_variant, agn_variant = "bell2003", "powerlaw"  # defaults
        if radio_type == "condon92":
            # condon92 used both defaults
            raise ValueError(
                f"radio legacy type form is retired. "
                f"radio={{'type': '{radio_type}'}} → use the composable form: "
                f"radio={{'sf': {{'type': '{sf_variant}'}}, 'agn': {{'type': '{agn_variant}'}}}}"
            )
        elif radio_type != "none":
            # Try to find what this maps to for a better error message
            try:
                sf_variant, agn_variant = _legacy_radio_type_to_blocks(radio_type)
            except ValueError:
                sf_variant, agn_variant = "bell2003", "powerlaw"
            raise ValueError(
                f"radio legacy type form is retired. "
                f"radio={{'type': '{radio_type}'}} → use the composable form: "
                f"radio={{'sf': {{'type': '{sf_variant}'}}, 'agn': {{'type': '{agn_variant}'}}}}"
            )
        else:  # radio_type == 'none'
            raise ValueError(
                "radio legacy type form is retired. "
                "radio={'type': 'none'} → use the composable form with both 'none': "
                "radio={'sf': {'type': 'none'}, 'agn': {'type': 'none'}}"
            )

    # New composable form: extract SF and AGN sub-blocks
    sf_variant = "bell2003"  # default
    agn_variant = "powerlaw"  # default
    radio_enabled = False

    if has_sf_block:
        sf_dict = radio_dict["sf"]
        if isinstance(sf_dict, dict):
            sf_variant = _normalize_off_switch(sf_dict.get("type", "bell2003"))
            from tengri.components.radio.component import SF_RADIO_MODELS

            valid_sf = frozenset(SF_RADIO_MODELS)
            if sf_variant not in valid_sf:
                raise _unknown_name_error("radio sf type", sf_variant, valid_sf, keyword="type")
            # Handle optional 'freefree' boolean key in the sf sub-dict
            if "freefree" in sf_dict:
                freefree_val = sf_dict["freefree"]
                if not isinstance(freefree_val, bool):
                    raise TypeError(
                        f"radio['sf']['freefree'] must be bool, got {type(freefree_val).__name__}"
                    )
                result["radio_include_freefree"] = freefree_val
            # Optional 'ir_window' string key (#2763): the IR band L_IR is integrated over.
            if "ir_window" in sf_dict:
                from tengri.components.radio.component import IR_WINDOWS

                ir_window_val = sf_dict["ir_window"]
                if ir_window_val not in IR_WINDOWS:
                    raise _unknown_name_error(
                        "radio sf ir_window",
                        ir_window_val,
                        frozenset(IR_WINDOWS),
                        keyword="ir_window",
                    )
                result["radio_ir_window"] = ir_window_val
            if "nu_ref" in sf_dict:
                result["radio_sf_nu_ref"] = _parse_radio_nu_ref(sf_dict["nu_ref"])
        else:
            raise TypeError(f"radio['sf'] must be a dict, got {type(sf_dict).__name__}.")

    if has_agn_block:
        agn_dict = radio_dict["agn"]
        if isinstance(agn_dict, dict):
            agn_variant = _normalize_off_switch(agn_dict.get("type", "powerlaw"))
            from tengri.components.radio.component import AGN_RADIO_MODELS

            valid_agn = frozenset(AGN_RADIO_MODELS)
            if agn_variant not in valid_agn:
                raise _unknown_name_error("radio agn type", agn_variant, valid_agn, keyword="type")
            if "loudness_ref" in agn_dict:
                result["radio_agn_loudness_ref"] = _parse_radio_agn_loudness_ref(
                    agn_dict["loudness_ref"]
                )
        else:
            raise TypeError(f"radio['agn'] must be a dict, got {type(agn_dict).__name__}.")

    # Determine if radio is overall enabled: True if either SF or AGN is not 'none'
    radio_enabled = sf_variant != "none" or agn_variant != "none"

    result["radio"] = radio_enabled
    if radio_enabled:
        result["radio_sfr_mode"] = sf_variant
        result["radio_agn_model"] = agn_variant


#: Model-specific radio sub-block params, routed to the ``radio.sf`` /
#: ``radio.agn`` sub-groups so they resolve when nested in
#: ``radio={'sf': {...}, 'agn': {...}}`` (mirrors the ``dust.emission``
#: sub-group). Keyed by the active mode: a sub-block ``'*'`` wildcard frees
#: only the active model's params (block-scoped, like the AGN grammar), so
#: selecting ``delvecchio2021`` never frees the McCheyne coefficients and a
#: ``powerlaw`` AGN radio never frees the DPL turnover knobs.
_RADIO_SF_PARAMS_BY_MODE: dict[str, frozenset[str]] = {
    "delvecchio2021": frozenset({"radio_delv_q0", "radio_delv_mass_slope", "radio_delv_z_slope"}),
    "mccheyne2022": frozenset({"radio_mcch_q0", "radio_mcch_mass_slope", "radio_mcch_z_slope"}),
}
_RADIO_AGN_PARAMS_BY_MODEL: dict[str, frozenset[str]] = {
    "powerlaw": frozenset({"radio_loudness", "radio_alpha_agn"}),
    "dpl": frozenset(
        {
            "radio_loudness",
            "radio_alpha_thin",
            "radio_alpha_thick",
            "radio_log_nu_t",
            "radio_log_nu_cut",
        }
    ),
}
#: What each AGN radio model READS, as opposed to what its ``*`` wildcard frees
#: (:data:`_RADIO_AGN_PARAMS_BY_MODEL`). The cutoff ``radio_log_nu_cut`` is read
#: by both models but the power-law wildcard leaves it alone: it is freed only
#: when named. This set decides which keys a model accepts and which the
#: round-trip emits.
_RADIO_AGN_READS_BY_MODEL: dict[str, frozenset[str]] = {
    model: names | {"radio_log_nu_cut"} for model, names in _RADIO_AGN_PARAMS_BY_MODEL.items()
}
#: The FLAT ``radio`` group's parameters each star-forming mode reads through its own
#: FIRRC term (``radio_q_ir``, ``radio_alpha_sf``), measured with explicit priors on
#: HEAD (2026-12-11, $JOB/tmp/fix3750/measure.py). Beside :data:`_RADIO_SF_PARAMS_BY_MODE`,
#: which holds the *nested* ``radio.sf`` names (FIRRC coefficients) and is a different fact.
#: ``bell2003_split`` reads ``q_ir`` alone: its thermal law is the split's own.
#: The free-free pair ``radio_T_e`` / ``radio_alpha_ff`` is not per mode; it is read
#: whenever the free-free term is on (:func:`_radio_flat_reads`).
_RADIO_FLAT_SF_PARAMS_BY_MODE: dict[str, frozenset[str]] = {
    "bell2003": frozenset({"radio_q_ir", "radio_alpha_sf"}),
    "bell2003_split": frozenset({"radio_q_ir"}),
    "delvecchio2021": frozenset(),
    "mccheyne2022": frozenset(),
    "none": frozenset(),
}
#: The free-free pair, read when the free-free term is on (the ``radio_freefree`` term and
#: the thermal reference of the q-calibrated modes both take them).
_RADIO_FLAT_FREEFREE_PARAMS: frozenset[str] = frozenset({"radio_T_e", "radio_alpha_ff"})


def _radio_flat_reads(
    sfr_mode: str | None, include_freefree: bool | None = None
) -> frozenset[str]:
    """The flat ``radio`` parameters a star-forming mode reads, with the free-free switch set.

    Parameters
    ----------
    sfr_mode : str or None
        The selected star-forming mode (``radio_sfr_mode``); ``None`` reads nothing.
    include_freefree : bool or None
        The user's ``sf.freefree`` setting, resolved as the component resolves it:
        :class:`~tengri.components.radio.component.RadioSEDComponentConfig` maps ``None``
        to on, except ``bell2003_split``, which forces it off.

    Returns
    -------
    frozenset of str
        Full ``radio_*`` names the mode reads.

    Notes
    -----
    Through the grammar ``q_is_total`` equals the resolved ``include_freefree``
    (``forward/component_factory.py``, the ``q_is_total=`` argument), so the thermal
    reference and the free-free term switch together. The grammar has no key that sets
    ``q_is_total`` on its own, so no other cell is reachable from the grammar.
    """
    if sfr_mode is None:
        return frozenset()
    from tengri.components.radio.component import RadioSEDComponentConfig

    resolved = RadioSEDComponentConfig(
        sfr_mode=sfr_mode, include_freefree=include_freefree
    ).include_freefree
    reads = _RADIO_FLAT_SF_PARAMS_BY_MODE.get(sfr_mode, frozenset())
    return reads | _RADIO_FLAT_FREEFREE_PARAMS if resolved else reads


#: X-ray corona params that only *some* models read. ``XRaySEDComponent`` picks
#: one of two argument lists on ``config.model``: the ``lopez24`` corona passes
#: ``alpha_irx`` (the 12um -> L_X ratio) and no ``delta_alpha_ox``; every other
#: model passes ``delta_alpha_ox`` (the Just+2007 alpha_ox offset) and never
#: passes ``alpha_irx``.
#:
#: Params every model reads -- ``gamma_agn``, ``E_cut``, ``log_nh``, the two XRB
#: photon indices -- are deliberately absent: only variant-specific names belong
#: here, so a shared param added later cannot be pinned by omission.
#:
#: The ``xray_alpha_irx`` declaration has stated this since it was written
#: ("read only by the lopez24 corona -- yang20 ignores it -- so freeing it under
#: a wildcard is only meaningful with that corona selected"). Nothing consulted
#: it: measured on a UV-to-X-ray fixture with a luminous AGN, ``alpha_irx``
#: moves the SED by 62% under ``lopez24`` and by *exactly* zero under every
#: other model, while the wildcard freed it for all of them.
#: **The "shared params are deliberately absent" rule above ended with #1684.**
#: It held while every X-ray type resolved to one component, so ``gamma_agn`` /
#: ``E_cut`` / ``log_nh`` / the XRB offsets were read by all of them and could
#: not be pinned by omission. ``xray_aird`` now builds ``XRayAirdSEDComponent``,
#: which reads the XRB offsets and, with an AGN present, ``gamma_agn`` / ``log_nh``
#: (#3789: its corona anchor was unwired, so before that fix none of the corona
#: parameters could move the SED). Measured before #3789:
#: under ``xray_aird`` the wildcard freed ``xray_E_cut``, ``xray_gamma_agn`` and
#: ``xray_log_nh`` while none of the three could move the SED, beside
#: ``xray_det_hmxb`` / ``xray_det_lmxb`` which could.
#:
#: So every entry now lists what its model reads in full, rather than only the
#: names unique to it. Omission no longer means "shared", it means "not read",
#: which is what the narrowing needs to be able to say.
#: The X-ray parameters each model reads WITH NO AGN in the build, the binary side:
#: the HMXB and LMXB photon indices and the Fragos+2013 XRB offsets. Measured with
#: explicit priors under ``simple``, ``yang20``, ``lopez24`` and ``xray_aird`` (the
#: indices are Fixed by default, so only an explicit prior or the wildcard reaches
#: them). ``agn_xray_corona`` builds its own component with no XRB channel, so it has
#: no binary side at all (measured: every parameter unread with no AGN).
_XRAY_BINARY_PARAMS_BY_MODEL: dict[str, frozenset[str]] = {
    "agn_xray_corona": frozenset(),
}
_XRAY_DEFAULT_BINARY_PARAMS: frozenset[str] = frozenset(
    {"xray_gamma_hmxb", "xray_gamma_lmxb", "xray_det_hmxb", "xray_det_lmxb"}
)
#: The X-ray parameters each model reads only WHEN an AGN is in the build, the
#: corona (AGN) side. ``lopez24`` reads ``alpha_irx`` (the 12 um ratio) instead of
#: ``alpha_ox``. ``xray_aird`` reads the corona's photon index and column density, with
#: the anchor taken from the AGN's intrinsic disc (#3789). ``xray_a1`` / ``xray_a2`` are the
#: yang20 anisotropy coefficients (#2661).
_XRAY_AGN_PARAMS_BY_MODEL: dict[str, frozenset[str]] = {
    "lopez24": frozenset({"xray_alpha_irx", "xray_E_cut", "xray_gamma_agn", "xray_log_nh"}),
    "xray_aird": frozenset({"xray_gamma_agn", "xray_log_nh"}),
    "agn_xray_corona": frozenset({"xray_gamma_agn", "xray_E_cut", "xray_delta_alpha_ox"}),
}
_XRAY_DEFAULT_AGN_PARAMS: frozenset[str] = frozenset(
    {
        "xray_delta_alpha_ox",
        "xray_E_cut",
        "xray_gamma_agn",
        "xray_log_nh",
        "xray_a1",
        "xray_a2",
    }
)
#: Every X-ray parameter each model reads, with an AGN in the build (the union of the two
#: sides above). Derived, so a name is written once per side.
_XRAY_PARAMS_BY_MODEL: dict[str, frozenset[str]] = {
    model: _XRAY_BINARY_PARAMS_BY_MODEL.get(model, _XRAY_DEFAULT_BINARY_PARAMS)
    | _XRAY_AGN_PARAMS_BY_MODEL.get(model, _XRAY_DEFAULT_AGN_PARAMS)
    for model in _XRAY_BINARY_PARAMS_BY_MODEL.keys() | _XRAY_AGN_PARAMS_BY_MODEL.keys()
}
#: The default-model reads (the shared ``XRaySEDComponent`` corona: ``yang20`` /
#: ``simple``): ``xray_alpha_irx`` is absent because only the lopez24 branch reads it.
_XRAY_DEFAULT_MODEL_PARAMS: frozenset[str] = _XRAY_DEFAULT_BINARY_PARAMS | _XRAY_DEFAULT_AGN_PARAMS


def _xray_reads(
    model: str | None, *, agn_present: bool, alpha_ox_mode: str = "delta"
) -> frozenset[str]:
    """The X-ray parameters ``model`` reads, with or without an AGN in the build.

    Parameters
    ----------
    model : str or None
        The selected X-ray corona model.
    agn_present : bool
        Whether the build contains an AGN. With none, the corona term is zero and
        only the binary side is read.
    alpha_ox_mode : str, optional
        ``"delta"`` (Just+2007 offset) or ``"absolute"``; selects which alpha_ox
        declaration the Just+2007 corona reads (#2661). Only matters with an AGN.

    Returns
    -------
    frozenset of str
        Full ``xray_*`` names the model reads.
    """
    binary = _XRAY_BINARY_PARAMS_BY_MODEL.get(model, _XRAY_DEFAULT_BINARY_PARAMS)
    if not agn_present:
        return binary
    reads = binary | _XRAY_AGN_PARAMS_BY_MODEL.get(model, _XRAY_DEFAULT_AGN_PARAMS)
    if model in _XRAY_ALPHA_OX_MODELS:
        alpha_ox_read = "xray_alpha_ox" if alpha_ox_mode == "absolute" else "xray_delta_alpha_ox"
        reads = (reads - _XRAY_ALPHA_OX_PARAMS) | {alpha_ox_read}
    return reads


#: The two ways to declare the yang20 corona's alpha_ox (#2661): the offset from the
#: Just+2007 relation, or the absolute value. Exactly one is read, chosen by the
#: group's keys (``xray_alpha_ox_mode``), never both.
_XRAY_ALPHA_OX_PARAMS: frozenset[str] = frozenset({"xray_delta_alpha_ox", "xray_alpha_ox"})
#: Models whose corona reads the alpha_ox declaration (the Just+2007 corona).
_XRAY_ALPHA_OX_MODELS: frozenset[str] = frozenset({"yang20", "simple"})
#: Union of the above: the names the scope may narrow away.
_XRAY_VARIANT_PARAMS: frozenset[str] = (
    _XRAY_DEFAULT_MODEL_PARAMS
    | frozenset().union(*_XRAY_PARAMS_BY_MODEL.values())
    | _XRAY_ALPHA_OX_PARAMS
)
#: Declared and freeable, but read by no model the grammar can currently build.
#:
#: **Empty since #1706.** It held ``xray_det_hmxb`` / ``xray_det_lmxb``, the
#: Fragos+2013 XRB luminosity offsets, which were inert under every X-ray type
#: because ``XRaySEDComponent._terms()`` never passed them on to
#: ``xray_total_terms`` / ``xray_total_lopez24_terms``. Both call sites now do,
#: so every model reads them and there is no variant to scope them to.
#:
#: One prediction in the old note did not survive measurement, and is recorded
#: here because it is the kind that costs a large refactor: it held that fixing
#: the offsets also required splitting the precompute XRB grid, since
#: ``_build_grid_xrb`` bakes HMXB and LMXB into one summed template. It does
#: not. The band-response precompute derives its amplitudes by calling
#: ``emission_terms`` at reference wavelengths on every predict, and the offsets
#: are pure scalar amplitudes, so both accelerated paths inherit the call-site
#: fix untouched -- verified under ``WavePrecomp()`` and ``precompute=True`` on
#: both ``yang20`` and ``lopez24`` in
#: ``tests/regression/bug/test_xray_xrb_offsets_wired.py``.
#:
#: Kept (empty) rather than deleted: the narrowing step in ``parse_groups`` is
#: the right home for a genuinely unreadable parameter, and the next one should
#: land here rather than re-deriving the mechanism.
_XRAY_UNREACHABLE_PARAMS: frozenset[str] = frozenset()

#: Union of every param owned by each radio sub-group, used by the partition
#: to route names away from the flat ``radio`` group.
_RADIO_SF_PARAM_NAMES: frozenset[str] = frozenset().union(*_RADIO_SF_PARAMS_BY_MODE.values())
_RADIO_AGN_PARAM_NAMES: frozenset[str] = frozenset().union(*_RADIO_AGN_READS_BY_MODEL.values())


#: Valid laws for the MW foreground screen (#297), derived from the dispatch
#: table :data:`FOREGROUND_LAWS` that :func:`foreground_transmission` evaluates.
#: Only the closed-form laws that take a single ``R_V`` parameter are in that
#: table: host-dust laws with two free knobs (slope, bump, ...) would collide
#: with the host ``dust`` block's parameter prefix.
_VALID_FOREGROUND_LAWS = frozenset(FOREGROUND_LAWS)

#: Laws the AGN attenuation-stage block actually implements. One entry, and that
#: is the honest count: ``components/agn/reddening.py`` imports ``prevot_smc``
#: and applies it unconditionally, so the block is single-curve by construction
#: -- its own name (``smc_prevot``) and its E(B-V) parameter's description say so.
#:
#: This was validated against ``DUST_LAWS`` (23 entries) with every accepted
#: name mapped to the same block, so ``agn={'atten': {'law': 'calzetti'}}`` was
#: validated, accepted, and silently given the Prevot SMC curve. Measured: five
#: distinct law names produced bit-identical SEDs at E(B-V)=0.4, while the same
#: comparison saw E(B-V) itself change the SED. Validating against a menu the
#: physics does not honor is worse than not offering the choice -- the careful
#: "did you mean" error taught users the choice was real (#2012).
#:
#: ``smc`` is deliberately NOT here: it is a different curve from ``prevot_smc``
#: (20% apart over 1000-20000 A), so accepting it would be the same silent
#: substitution at smaller magnitude. Wiring more laws into the block widens
#: this set; until then it describes what the block does.
_VALID_AGN_ATTEN_LAWS = frozenset({"prevot_smc"})


def _translate_foreground(fg_dict: dict, result: dict) -> None:
    """Translate the ``foreground`` group (MW screen): see #297.

    Flat layout: ``foreground={'ebmv_mw': 0.05, 'law': 'cardelli', 'rv': 3.1}``.
    Surfaces three top-level kwargs on ``Parameters`` so the SEDModel can
    apply the screen in the observed-frame SED path, after IGM and
    redshifting, independently from the host-galaxy ``dust`` block.

    **Intentional design**: ``foreground`` is deliberately settings-only
    (no ``type`` key, no free parameters). Milky Way dust extinction is not a
    fittable model choice (it is observational / astronomical data) so it
    remains a bare configuration dictionary. Unlike other groups (dust, AGN,
    radio, etc.), foreground carries no sub-blocks and no structural type.
    """
    ebmv = fg_dict.get("ebmv_mw", 0.0)
    law = fg_dict.get("law", "cardelli")
    rv = fg_dict.get("rv", 3.1)
    if law not in _VALID_FOREGROUND_LAWS:
        raise _unknown_name_error(
            "foreground law",
            law,
            _VALID_FOREGROUND_LAWS,
            keyword="law",
            extra=f" Valid: {sorted(_VALID_FOREGROUND_LAWS)}.",
        )
    if float(ebmv) < 0:
        raise ValueError(f"foreground.ebmv_mw must be >= 0, got {ebmv}")
    if float(rv) <= 0:
        raise ValueError(f"foreground.rv must be > 0, got {rv}")
    result["foreground_ebmv_mw"] = float(ebmv)
    result["foreground_law"] = law
    result["foreground_rv"] = float(rv)


def _translate_agb_dust(agb_dust_dict: dict, result: dict) -> None:
    """Translate the ``agb_dust`` group to ``agb_dust=True/False``.

    Mirrors :func:`_translate_xray`: a single active type (``'fsps_shell'``)
    plus the universal ``'none'`` off-switch, no structural sub-keys.
    """
    _require_type("agb_dust", agb_dust_dict, ("fsps_shell", "none"))
    agb_dust_type = _normalize_off_switch(agb_dust_dict.get("type", "none"))

    valid_agb_dust = ("fsps_shell", "none")
    if agb_dust_type not in valid_agb_dust:
        raise _unknown_name_error(
            "AGB dust-shell type", agb_dust_type, valid_agb_dust, keyword="type"
        )

    result["agb_dust"] = agb_dust_type != "none"
    if agb_dust_type != "none":
        result["agb_dust_model"] = agb_dust_type


def _xray_alpha_ox_mode(xray_dict: dict) -> str:
    """Which yang20 alpha_ox declaration the xray group names: ``delta`` or ``absolute``.

    The offset ``delta_alpha_ox`` and the absolute ``alpha_ox`` are alternatives; the
    corona forms the offset from the absolute value per draw (#2661). Naming both is
    refused, because one of them would silently do nothing.

    Raises
    ------
    ParameterError
        If the group names both ``delta_alpha_ox`` and ``alpha_ox``.
    """
    absolute = [k for k in ("alpha_ox", "xray_alpha_ox") if k in xray_dict]
    delta = [k for k in ("delta_alpha_ox", "xray_delta_alpha_ox") if k in xray_dict]
    if absolute and delta:
        raise ParameterError(
            f"xray group names both {delta[0]!r} and {absolute[0]!r}. Give exactly one: "
            f"{delta[0]!r} is the offset from the Just+2007 alpha_ox relation, "
            f"{absolute[0]!r} is the absolute alpha_ox."
        )
    return "absolute" if absolute else "delta"


def _translate_xray(xray_dict: dict, result: dict) -> None:
    """Translate xray group to xray=True/False."""
    _require_type("xray", xray_dict, _valid_xray_types())
    xray_type = _normalize_off_switch(xray_dict.get("type", "none"))

    # Validate type
    valid_xray = _valid_xray_types()
    if xray_type not in valid_xray:
        raise _unknown_name_error("X-ray type", xray_type, valid_xray, keyword="type")

    result["xray"] = xray_type != "none"
    # Thread the corona prescription (yang20 / simple / lopez24) to the
    # component so it can dispatch; "simple" is the yang20 alias.
    if xray_type != "none":
        result["xray_model"] = xray_type
        alpha_ox_mode = _xray_alpha_ox_mode(xray_dict)
        if alpha_ox_mode == "absolute" and xray_type not in _XRAY_ALPHA_OX_MODELS:
            raise ParameterError(
                f"xray type {xray_type!r} does not read alpha_ox: only the yang20 corona "
                f"does. Under {xray_type!r} the corona is anchored elsewhere, so the key "
                f"would be silently ignored."
            )
        result["xray_alpha_ox_mode"] = alpha_ox_mode


#: AGN sub-block keys recognized by the nested-dict grammar. Used when
#: walking a user's top-level ``agn`` dict to tell sub-block dicts apart
#: from per-parameter overrides. The new split includes independent ``nlr``
#: and ``blr`` categories; ``lines`` is deprecated (expanded to an (nlr, blr)
#: pair via expand_lines_alias).
_AGN_SUBBLOCK_KEYS = frozenset({"disc", "torus", "nlr", "blr", "feii", "atten", "lines"})

#: Per-group structural keys the grammar accepts on top of declared params.
#: Keys nested in a sub-block (e.g. ``dust.emission``) appear separately.
# Do NOT remove entries from _GROUP_STRUCTURAL_KEYS. The '*' key (WILDCARD_KEY)
# is required for post-normalization acceptance; validation runs after
# _normalize_wildcard_keys converts user-facing 'all_params' / 'other_params' to
# '*', and the acceptance set must contain '*' for the converted dict to pass
# validation. The 'all_params' key is required as user-facing vocabulary for
# typo suggestions and displayed key lists in error messages; 'other_params'
# (added below, not in the literal table) serves the same two purposes for its
# exact synonym. Removing any of the three breaks a different consumer.
#
# Exception: for 'neb', this base set is NOT the full displayed/suggested set
# (#2220 I2). 'grid' is deliberately absent here -- it is legal only for the
# types that read it (cloudy, cb19, mappings, mappings_agn), enforced via
# _NEB_TYPE_SPECIFIC_KEYS (defined below) in _validate_user_keys -- but the
# did-you-mean suggestion and the "Valid structural keys" list in
# _check_dict_keys must still show 'grid' for those four types. The
# suggestion already reads the type-aware union: _check_dict_keys's
# suggestion_pool is built from `allowed`, which the 'neb' call site already
# unions with the resolved type's _NEB_TYPE_SPECIFIC_KEYS entry, independent
# of this table. Only the displayed "Valid structural keys" list needed a
# separate fix -- it read this table
# directly -- so 'neb' passes the same union explicitly as
# _check_dict_keys's displayed_structural_keys for that list; every other
# group still reads this table alone for both.
_GROUP_STRUCTURAL_KEYS: dict[str, frozenset[str]] = {
    "sfh": frozenset(
        {
            "type",
            "*",
            "all_params",
            "bin_edges_gyr",
            "age_kernel",
            "field_centering",
            "coordinates",
        }
    ),
    # ``met`` is the parallel of ``sfh``: both describe the stellar population's
    # history, and both select a model with ``type`` like every other group
    # (#1720). It replaces ``met={'type': ...}`` (#311) outright: two
    # spellings of one setting is the maintenance cost this removes.
    "met": frozenset({"type", "*", "all_params", "met_bin_edges_log_yr", "alpha_fe_evolving"}),
    "dust_attenuation": frozenset(
        {
            "type",
            "*",
            "all_params",
            "law",
            "law_bc",
            "law_diff",
            "law_neb",
            # age_binned (#2528): the N-screen list. Per-screen parameter
            # names (tau_i, <lawparam>_i) are injected dynamically from the
            # validated screen count in _validate_user_keys's per-group loop
            # (see _age_binned_param_names) -- this static set cannot
            # enumerate them, since the count is a per-build choice.
            "screens",
            # WG00 screen structural selectors (FSPS dust_type=3).
            "dust_curve",
            "geometry",
            "structure",
            # Per-component law-parameter overrides (derived from
            # OVERRIDE_STEMS × SCREENS in _dust_keys.py); routed to
            # dust_law_overrides, not declared params. The 'neb' channel
            # reddens only the nebular birth cloud.
            *per_screen_keys(),
            # Lyman-limit clip: zero the attenuation curve below 912 Å (CIGALE
            # parity). Two-component only; routed to dust_lyman_cutoff_aa.
            "lyman_cutoff",
            # Absorb ALL stellar LyC by neb_fesc (FSPS/CIGALE) vs young-only
            # (default; bagpipes). Two-component only.
            "lyc_reprocessed_by",
            # Include LyC in the dust energy-balance integral (FSPS/Prospector
            # parity) vs the canonical LyC-masked L_absorbed (#922/#961).
            "lyc_in_energy_balance",
            # Age-selective LyC escape geometry (#2529): whether neb_fesc
            # bypasses the birth-cloud screen through a hole. Two-component
            # (birth-cloud-screen types) only -- see
            # _DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN.
            "lyc_escape_geometry",
            # Evaluation order of the two-component age mixture ('per_node' |
            # 'grouped'); same model either way. Two-component only.
            "age_mixture",
            # Screen-depth parameterization (#3176): 'tau_bc_diff' (default) or
            # 'tauv_mu' (tau_v and mu in place of tau_bc/tau_diff). Two-component only.
            "parameterization",
            # Young/old split: birth-cloud dispersal age [yr] (two_component) and
            # the dispersal width [dex] of every age edge (0 = hard step). Static.
            "t_birth_yr",
            "transition_width_dex",
            # Per-source dust-screen choice (#2234 replacement):
            # nebular_screen / shock_screen / agn_screen. Derived from
            # screen_keys() in _dust_keys.py -- the single home of this list
            # -- rather than hand-listed here.
            *screen_keys(),
        }
    ),
    "dust_emission": frozenset(
        {
            "type",
            "*",
            "all_params",
            "spinning_dust",
            "f_cnm",
            "eta_balance",
            # Total dust IR budget override (dust_log_L_ir <-> 'log_L_ir'):
            # a group-level knob read by the attenuation component, not by any
            # one emission engine's predict(), so (like 'eta_balance') it must
            # be accepted whichever type is selected rather than scoped to one
            # engine's own wildcard.
            "log_L_ir",
            # Opt-in single-pass diffuse-screen attenuation of re-emitted IR
            # dust emission (#2533). Applied by the emission component's apply()
            # method when diffuse_screen=True.
            "diffuse_screen",
            # Opt-in CMB contrast (and, for the single-temperature Schreiber
            # libraries, CMB heating) of the tabulated dust-emission models
            # (da Cunha et al. 2013, #2766). Applied inside the emission
            # component's predict() when cmb=True.
            "cmb",
            "md_over_mh",
        }
    ),
    # "grid" is NOT here (#2220 follow-up): it is legal only for the neb
    # types that read it ("cloudy", "cb19", "gutkin16", "mappings", "mappings_agn"),
    # added per-type via _NEB_TYPE_SPECIFIC_KEYS (defined below this table) in
    # _validate_user_keys so a type that never reads it (cue, ssp, none)
    # raises instead of silently dropping the path.
    "neb": frozenset({"type", "*", "all_params", "full_catalog"}),
    "shock": frozenset({"type", "*", "all_params", "norm", "abundance", "component"}),
    # AGB circumstellar dust-shell weighting (#2534): a one-parameter group,
    # no structural sub-keys beyond the universal 'type'/'*'/'all_params'.
    "agb_dust": frozenset({"type", "*", "all_params"}),
    # Molecular gas emission (H2, CO, etc.) -- sub-blocks with their own 'type'.
    "molecular": frozenset({"type", "*", "all_params", "h2"}),
    "molecular.h2": frozenset(
        {"type", "*", "all_params", "t_low", "t_eq", "t_high", "geometry", "rates"}
    ),
    "igm": frozenset({"type", "*", "all_params", "patchy", "dla"}),
    "igm.dla": frozenset({"type", "*", "all_params"}),
    "radio": frozenset({"type", "*", "all_params", "sf", "agn"}),
    "radio.sf": frozenset({"type", "*", "all_params", "freefree", "ir_window", "nu_ref"}),
    "radio.agn": frozenset({"type", "*", "all_params", "loudness_ref"}),
    "xray": frozenset({"type", "*", "all_params"}),
    "agn": frozenset(
        {"type", "*", "all_params", "norm", "polar_law", "axis_grids", "ir_frac_window"}
    )
    | _AGN_SUBBLOCK_KEYS,
    "agn.disc": frozenset({"type", "*", "all_params"}),
    "agn.torus": frozenset({"type", "*", "all_params"}),
    "agn.nlr": frozenset({"type", "*", "all_params"}),
    "agn.blr": frozenset({"type", "*", "all_params"}),
    "agn.feii": frozenset({"type", "*", "all_params"}),
    "agn.atten": frozenset({"type", "*", "all_params", "law", "polar_law"}),
    # Deprecated: agn.lines is expanded to (agn.nlr, agn.blr) via expand_lines_alias
    "agn.lines": frozenset({"type", "*", "all_params"}),
    "foreground": frozenset({"ebmv_mw", "law", "rv"}),
}

# other_params (WILDCARD_ALIAS_OTHER) is an exact synonym of all_params
# (WILDCARD_ALIAS) -- see sentinels.py. Every group above that lists
# 'all_params' must also list 'other_params', for the same two reasons the
# comment above gives for 'all_params' itself (typo-suggestion pools and
# displayed-key lists in error messages); validation runs post-normalization,
# so this union does not change what keys are actually *accepted* -- both
# spellings are already rewritten to '*' by then. A one-line union keeps the
# literal table above single-spelling and readable rather than doubling every
# entry.
_GROUP_STRUCTURAL_KEYS = {
    group: (keys | {WILDCARD_ALIAS_OTHER} if WILDCARD_ALIAS in keys else keys)
    for group, keys in _GROUP_STRUCTURAL_KEYS.items()
}

#: Structural keys legal on top of a group's base ``_GROUP_STRUCTURAL_KEYS``
#: set, keyed by that group's resolved ``type`` (#2220 follow-up). Today only
#: ``neb`` has any: ``grid`` used to be legal for every neb type via the base
#: set, so ``neb={'type': 'cue', 'grid': p}`` / ``{'type': 'ssp', ...}``
#: accepted the key and silently dropped it -- only ``cloudy``, ``cb19``,
#: ``mappings`` and ``mappings_agn`` read it in ``_translate_neb``. A type
#: absent from this table (or a group other than ``neb``) contributes no
#: extra keys; ``.get(type, frozenset())`` is the read pattern everywhere
#: this is consulted.
#:
#: The single source of truth for three consumers that must never drift
#: apart again: ``_validate_user_keys`` (acceptance and the explicit refusal
#: for types outside a key's set), ``_check_dict_keys``'s
#: ``displayed_structural_keys`` (the did-you-mean suggestion pool and the
#: "Valid structural keys" list, per resolved type), and
#: ``tools/check_doc_grammar_keys.py`` (the in-code key census the docs are
#: checked against -- the guard's own code union is
#: ``_GROUP_STRUCTURAL_KEYS[group] | union(_NEB_TYPE_SPECIFIC_KEYS.values())``
#: for ``group == "neb"``, since the doc describes ``grid`` once for the
#: whole ``neb`` domain, not per type).
_NEB_TYPE_SPECIFIC_KEYS: dict[str, frozenset[str]] = {
    "cloudy": frozenset({"grid"}),
    "cb19": frozenset({"grid"}),
    # "gutkin16": the grid path, the upper mass cutoff (100 or 300) and the
    # continuum switch. ``mup`` and ``continuum`` are not read by any other type.
    "gutkin16": frozenset({"grid", "mup", "continuum"}),
    "cue": frozenset(
        {
            "nitrogen",
            "lyc_max_age_yr",
            "ionizing_combine",
            "balmer_series_n_max",
            "publish_line_fraction",
        }
    ),
    # "mappings" (stellar): grid plus its own model/density/warning knobs.
    "mappings": frozenset({"model", "density", "ionizing_source_warning", "grid"}),
    # "mappings_agn": grid plus density/warning, but NOT model (5D AGN grid
    # has no model axis).
    "mappings_agn": frozenset({"density", "ionizing_source_warning", "grid"}),
}


class _Structural(NamedTuple):
    """One structural (non-parameter) group setting and how it round-trips.

    ``_GROUP_STRUCTURAL_KEYS`` says which keys :func:`parse_groups` *accepts*;
    this says how :func:`parameters_to_groups` gives each one *back*. Keeping
    both declarative is the point: when the emit side was hand-written
    per-group it silently covered only three of the eight groups, so
    ``sfh['age_kernel']``, ``agn['norm']`` and the WG00 dust selectors were
    accepted, stored, and then dropped on the next ``to_groups()`` (#964).

    Attributes
    ----------
    key : str
        Name the setting carries inside its group dict (grammar side).
    attr : str
        Attribute :class:`~tengri.parameters.parameters.Parameters` stores it
        on (spec side).
    default : object
        Value the spec holds when the user did not set the key. The key is
        emitted only when the spec differs from this, so an untouched group
        stays absent from the round-trip rather than growing noise.
    only_types : tuple of str or None
        Emit only when the group's resolved ``type`` is one of these. Guards
        settings whose mere presence *implies* a backend; a ``neb['grid']``
        emitted onto a non-CLOUDY spec would switch the backend on re-parse.
    resolved_default : callable or None
        ``callable(spec)`` returning the value the spec would hold had the
        user not set the key, for defaults resolved at construction rather
        than fixed literals (CLOUDY's auto-located grid path). Overrides
        ``default`` when given.
    """

    key: str
    attr: str
    default: object
    only_types: tuple[str, ...] | None = None
    resolved_default: Callable[[Parameters], object] | None = None


#: How every plain structural setting round-trips: group -> settings.
#:
#: "Plain" means the grammar value and the stored value are the same object,
#: so a default comparison is enough to decide whether to emit. The dust
#: attenuation laws and their per-component overrides are deliberately absent:
#: they carry inheritance rules and a flattened override dict, and stay
#: hand-written in :func:`_add_structural_settings`.
_STRUCTURAL_ROUNDTRIP: dict[str, tuple[_Structural, ...]] = {
    "sfh": (
        _Structural("bin_edges_gyr", "bin_edges_gyr", None),
        _Structural("age_kernel", "age_kernel", None),
        _Structural("field_centering", "field_centering", 1.0),
    ),
    "met": (
        # Emitted as 'type', the key every other group uses (#1720). Defaulting
        # to 'delta' keeps it off the round-trip for the ordinary model, so a
        # met={} entry is never forced onto call sites that diff against
        # from_groups.
        _Structural("type", "met_mode", "delta"),
        # Per-age [alpha/Fe] ramp (#2250): the boolean that replaces the scalar
        # ``alpha_fe`` with ``alpha_fe_old`` / ``alpha_fe_young`` in this group.
        _Structural("alpha_fe_evolving", "alpha_fe_evolving", False),
        # Bin edges [log Gyr] for metallicity-history modes (bins, bins_continuity).
        # None falls back to _DEFAULT_MET_BIN_EDGES_LOG_YR. Only valid for types that
        # use lookback-time bins for metallicity history.
        _Structural(
            "met_bin_edges_log_yr",
            "met_bin_edges_log_yr",
            None,
            only_types=_MET_LADDER_TYPES,
        ),
    ),
    # No 'stellar' entry: that group is gone (#1720). Its one setting was the
    # metallicity mode, and it is emitted above as met={'type': ...}.
    "dust_attenuation": (
        # The two law attributes are emitted by hand in
        # _emit_declared_structural (one 'law' when both screens agree, the
        # pair when they differ), which then skips these entries. They stay
        # because test_structural_settings_roundtrip asserts every structural
        # attribute is named here -- they are coverage, not logic.
        _Structural(
            "law_bc", "dust_law_bc", None, only_types=("single_component", "two_component")
        ),
        _Structural(
            "law_diff", "dust_law_diff", None, only_types=("single_component", "two_component")
        ),
        _Structural("law_neb", "dust_law_neb", None),
        # Witt & Gordon (2000) screen selectors (FSPS dust_type=3). Only read
        # by the parser when the dust type is wg00, so a non-WG00 spec always
        # holds the defaults and never emits them.
        _Structural("dust_curve", "dust_wg00_curve", "mw", only_types=("wg00",)),
        _Structural("geometry", "dust_wg00_geometry", "shell", only_types=("wg00",)),
        _Structural("structure", "dust_wg00_structure", "homogeneous", only_types=("wg00",)),
        # Per-source dust-screen choice (#2234 replacement). Two-component
        # only: resolve_screen_choices refuses the keys outright on wg00/off,
        # and constrains single_component to a no-op value, so only a
        # two_component spec's non-default value is ever worth emitting.
        _Structural(
            "nebular_screen",
            "dust_nebular_screen",
            "birth_cloud",
            only_types=("two_component", "age_binned"),
        ),
        _Structural(
            "shock_screen",
            "dust_shock_screen",
            "diffuse",
            only_types=("two_component", "age_binned"),
        ),
        _Structural("agn_screen", "dust_agn_screen", "none", only_types=("two_component",)),
        _Structural("age_mixture", "dust_age_mixture", "grouped", only_types=("two_component",)),
        _Structural(
            "parameterization",
            "dust_parameterization",
            "tau_bc_diff",
            only_types=("two_component",),
        ),
        # Per-component law-parameter overrides (slope/bump_strength/delta/Rv x
        # bc/diff/neb), the Lyman flags and the law keys are emitted by
        # _add_structural_settings / _emit_declared_structural, not by this table.
        # They are covered by the `hand_written` allowlist in
        # test_structural_settings_roundtrip, which is where a hand-emitted key
        # belongs: an entry here must name a real attribute on Parameters.
    ),
    "dust_emission": (
        # Astrodust+PAH (HD23): spinning dust (AME) enable + cold-neutral-medium
        # fraction. Structural config, forwarded to component_factory (#1093).
        _Structural("spinning_dust", "astrodust_spinning_dust", False, only_types=("astrodust",)),
        _Structural("f_cnm", "astrodust_f_cnm", 0.28, only_types=("astrodust",)),
        # Opt-in single-pass diffuse-screen attenuation of re-emitted IR (#2533).
        # Plain boolean, valid for every emission type (not restricted via
        # only_types), so a straight default comparison round-trips it.
        _Structural("diffuse_screen", "dust_ir_diffuse_screen", False),
        # Opt-in CMB heating / contrast (da Cunha+2013) of a tabulated emission
        # model (#2766). Plain boolean; the parser refuses it for a type that
        # does not declare ``cmb_supported``, so a default comparison suffices.
        _Structural("cmb", "dust_ir_cmb", False),
        _Structural("md_over_mh", "dust_ir_md_over_mh", "jones2017"),
        # eta_balance is a PARAMETER (dust_eta_balance), not a settings attribute,
        # so it has no attribute for this table to target; it is covered by the
        # test's hand_written allowlist instead. log_L_ir (dust_log_L_ir) is the
        # same case (#2187-series total-IR-budget override).
    ),
    "neb": (
        _Structural(
            "full_catalog", "cue_full_catalog", CUE_FULL_CATALOG_DEFAULT, only_types=("cue",)
        ),
        _Structural("nitrogen", "cue_nitrogen", "absolute", only_types=("cue",)),
        _Structural("lyc_max_age_yr", "cue_lyc_max_age_yr", "all", only_types=("cue",)),
        _Structural(
            "ionizing_combine",
            "cue_ionizing_combine",
            IONIZING_COMBINE_DEFAULT,
            only_types=("cue",),
        ),
        _Structural(
            "balmer_series_n_max",
            "cue_balmer_series_n_max",
            BALMER_SERIES_N_MAX_DEFAULT,
            only_types=("cue",),
        ),
        _Structural(
            "publish_line_fraction", "cue_publish_line_fraction", False, only_types=("cue",)
        ),
        _Structural(
            "grid",
            "cloudy_grid_path",
            None,
            only_types=("cloudy",),
            # Parameters fills an unset path with the grid matching the default
            # SSP family; emitting *that* would bake a machine-specific
            # absolute path into a portable grammar dict, so compare against it.
            resolved_default=lambda spec: spec._default_cloudy_grid(),
        ),
        # #2220 follow-up: unlike cloudy_grid_path, nebular_cb19_grid_path is
        # never backfilled with a resolved default in _init_nebular_config --
        # it stays None until the user sets it -- so a plain default
        # comparison is enough; no resolved_default lambda needed. Without
        # this entry, spec.to_groups() dropped the key the grammar route
        # (#2220) had just wired in: parse_groups(**spec.to_groups()) reverted
        # a cb19 model to the packaged default grid with no error.
        _Structural("grid", "nebular_cb19_grid_path", None, only_types=("cb19",)),
        # Gutkin+2016 structural selectors. Only read when type is 'gutkin16', so a
        # cb19 or cloudy spec never emits them.
        _Structural("grid", "nebular_gutkin16_grid_path", None, only_types=("gutkin16",)),
        _Structural("mup", "nebular_gutkin16_mup", 100.0, only_types=("gutkin16",)),
        _Structural(
            "continuum", "nebular_gutkin16_continuum", "analytic", only_types=("gutkin16",)
        ),
    ),
    "shock": (
        _Structural("norm", "shock_norm", "frac"),
        _Structural("abundance", "shock_abundance", "solar", only_types=("mappings",)),
        _Structural("component", "shock_component", "combined"),
    ),
    "igm": (
        # Without this the patchy-reionization params (bubble_mpc, x_HI) were
        # emitted while the toggle that legalizes them was not, so re-parsing
        # a patchy spec raised "Unknown key 'bubble_mpc' in group 'igm'".
        _Structural("patchy", "igm_patchy", False),
    ),
    "agn": (
        _Structural("norm", "agn_norm", "cigale_joint"),
        _Structural("polar_law", "agn_polar_law", "smc"),
        _Structural("axis_grids", "agn_axis_grids", None),
        _Structural("ir_frac_window", "agn_ir_frac_window", (0.0, 0.0)),
    ),
    "radio.agn": (_Structural("loudness_ref", "radio_agn_loudness_ref", "4400"),),
    "molecular.h2": (
        _Structural("t_low", "h2_t_low", 100.0),
        _Structural("t_eq", "h2_t_eq", 1000.0),
        _Structural("t_high", "h2_t_high", 2000.0),
        _Structural("geometry", "h2_geometry", "screen"),
        _Structural("rates", "h2_rates", "wan2018"),
    ),
    "radio.sf": (
        _Structural("freefree", "radio_include_freefree", None),
        _Structural("ir_window", "radio_ir_window", None),
        _Structural("nu_ref", "radio_sf_nu_ref", None),
    ),
    "foreground": (
        # The MW screen declares no fitted parameters, so its group never
        # entered the per-group emit loop at all: see the no-parameter pass
        # at the end of parameters_to_groups.
        _Structural("ebmv_mw", "foreground_ebmv_mw", 0.0),
        _Structural("law", "foreground_law", "cardelli"),
        _Structural("rv", "foreground_rv", 3.1),
    ),
}


def _differs_from_default(value: object, default: object) -> bool:
    """True when a structural setting has been moved off its default.

    Parameters
    ----------
    value : object
        Value read off the spec.
    default : object
        Value the spec holds when the user did not set the key.

    Returns
    -------
    bool
        Whether the setting must be emitted. Array-valued settings
        (``sfh['bin_edges_gyr']``) compare elementwise, so a plain ``!=``
        would raise in a boolean context.
    """
    if value is None or default is None:
        return value is not default
    if isinstance(value, (list, tuple)) or hasattr(value, "shape"):
        import numpy as np

        return not np.array_equal(np.asarray(value), np.asarray(default))
    return bool(value != default)


def _emit_declared_structural(group_name: str, group_output: dict, spec: Parameters) -> None:
    """Emit every non-default plain structural setting for one group.

    Parameters
    ----------
    group_name : str
        Group name (e.g. ``'sfh'``).
    group_output : dict
        Group dict to fill (modified in place). Its ``'type'`` entry, when
        already present, gates the ``only_types`` settings.
    spec : Parameters
        The Parameters object to read settings from.
    """
    group_type = group_output.get("type")
    entries_to_skip = set()

    # Special handling for dust laws: emit 'law' when both screens share,
    # or 'law_bc'/'law_diff' otherwise
    if group_name == "dust_attenuation" and group_type in ("single_component", "two_component"):
        law_bc = getattr(spec, "dust_law_bc", None)
        law_diff = getattr(spec, "dust_law_diff", None)
        if law_bc is not None or law_diff is not None:
            if group_type == "single_component":
                # single_component: emit as 'law'
                if law_bc is not None:
                    group_output["law"] = law_bc
            elif law_bc == law_diff and law_bc is not None:
                # two_component with shared law: emit as 'law'
                group_output["law"] = law_bc
            else:
                # two_component with different laws: emit as 'law_bc' and 'law_diff'
                if law_bc is not None:
                    group_output["law_bc"] = law_bc
                if law_diff is not None:
                    group_output["law_diff"] = law_diff
            # Skip the normal law_bc/law_diff handling below to avoid duplication
            entries_to_skip.add("law_bc")
            entries_to_skip.add("law_diff")

    for entry in _STRUCTURAL_ROUNDTRIP.get(group_name, ()):
        if entry.key in entries_to_skip:
            continue
        if entry.only_types is not None and group_type not in entry.only_types:
            continue
        default = entry.default if entry.resolved_default is None else entry.resolved_default(spec)
        value = getattr(spec, entry.attr, default)
        if _differs_from_default(value, default):
            group_output[entry.key] = value


def _name_spellings(full_names: Iterable[str]) -> set[str]:
    """Every spelling the grammar accepts for each fully-prefixed parameter name.

    Parameters
    ----------
    full_names : iterable of str
        Fully-prefixed canonical names (``dust_umin``, ``agn_tau_skirtor``).

    Returns
    -------
    set of str
        Both the full and short spelling of each name, plus both spellings of
        every legacy alias it carries.

    Notes
    -----
    Factored out of :func:`_short_names_for_group` so a *narrowed* name set
    (:func:`_variant_scoped_param_names`) admits exactly the same spellings as
    the unnarrowed one. Expanding a narrowed set by hand is how a guard starts
    rejecting the full-name spelling of a key it accepts in short form.
    """
    from tengri.parameters._aliases import legacy_names_for

    out: set[str] = set()
    for full_name in full_names:
        out.add(full_name)
        out.add(_extract_short_name(full_name, {}))
        # Legacy spellings stay accepted so a rename does not turn a working
        # group dict into "Unknown key" (#1296). The override lookup warns
        # when one is actually used; admitting them here only stops the
        # validator rejecting them first.
        for legacy_full in legacy_names_for(full_name):
            out.add(legacy_full)
            out.add(_extract_short_name(legacy_full, {}))
    return out


def _short_names_for_group(group: str, param_partition: dict[str, str]) -> set[str]:
    """Return the set of short and full names every declared param exposes
    under ``group`` (e.g. ``"agn.torus"`` → ``{"tau_skirtor", "agn_tau_skirtor", ...}``).

    Used by :func:`_validate_user_keys` to recognize per-parameter overrides
    when walking a user's group dict.
    """
    return _name_spellings(
        full_name for full_name, owner in param_partition.items() if owner == group
    )


def _short_names_for_registered_type(type_name: str | None) -> set[str]:
    """Short + full param names declared by a user-registered SEDModelComponent
    subclass selected via ``type=<type_name>``.

    The per-group validator only sees params that already live on the
    structural ``Parameters`` instance. User-registered subclasses
    (``class MyDust(SEDModelComponent): T = Uniform(...)``) aren't in
    that pool yet, so a per-parameter override like ``"T": Fixed(35)``
    is rejected before the build can wire the subclass in (#391).

    Returns both the short name (``T``) and the prefixed full name
    (``dust_T``) so either spelling is accepted in the user's group dict.
    """
    if not type_name:
        return set()
    # First-party import: swallowing a failure here would return an empty set and
    # reject the user's custom-component params as "unknown keys" with no hint why.
    from tengri.components.sed_model_component import _REGISTRY

    cls = _REGISTRY.get(type_name)
    if cls is None:
        return set()
    prefix = getattr(cls, "parameter_prefix", "")
    priors = getattr(cls, "_priors", {}) or {}
    out: set[str] = set()
    for short in priors:
        out.add(short)
        out.add(f"{prefix}{short}")
    # A retired viewing-angle spelling is never accepted, even when a registered class
    # declares it (the standalone torus's own cos_inc): it must reach the retired check.
    return out - _RETIRED_VIEWING_ANGLE_SPELLINGS - _RETIRED_OPENING_SPELLINGS


_RETIRED_OPENING_SPELLINGS: frozenset[str] = frozenset(RETIRED_OPENING_ANGLE)
_RETIRED_VIEWING_ANGLE_SPELLINGS: frozenset[str] = frozenset(
    {"cos_inc", "agn_cos_inc", "agn_incl_skirtor", "incl_skirtor", "agn_fritz_psy", "fritz_psy"}
)


#: Threshold for switching from listing parameter short names to pointing at
#: `tengri.describe(type)` in error messages. Unreadable in tracebacks if longer
#: than ~12 names; that surface is the listing mechanism.
_PARAM_NAMES_LIST_THRESHOLD: int = 12

#: Groups whose per-parameter key set is narrowed to the structural variant the
#: group dict selected, instead of the union over every variant the group can
#: dispatch to.
#:
#: The two dust groups partition a superset: ``dust_emission`` owns 22 names
#: across nine IR engines, ``dust_attenuation`` the curve-shape modifiers of 22
#: attenuation laws. Accepting the whole superset let a key the selected variant
#: never reads through the validator, and the resolver then wrote it to a
#: parameter no component consults -- a fit exploring a flat direction, or a
#: value the author believes is pinning something. ``sfh`` and ``igm`` have
#: raised on the same mistake all along (``sfh={'type': 'delayed', 'umin': ...}``
#: is an "Unknown key"); these two did not, because their partition is wide
#: enough to contain the foreign name.
#:
#: The accepted set is derived from the variant scope :func:`_wildcard_scopes` gives
#: these groups (:func:`_dust_wildcard_scopes` for the two dust groups,
#: :func:`_radio_xray_wildcard_scopes` for the flat ``radio`` and ``xray`` groups),
#: so the validator and the ``all_params`` wildcard cannot drift apart: a key this
#: validator accepts is a key that wildcard would free. :func:`parameters_to_groups`
#: narrows what it emits by the same scope (:func:`_spec_variant_scopes`), so a spec
#: round-trips through a dict this validator accepts. ``radio.agn`` is validated
#: separately against :func:`_radio_agn_reads`.
_VARIANT_SCOPED_KEY_GROUPS: frozenset[str] = frozenset(
    {"dust_attenuation", "dust_emission", "radio", "xray"}
)


def _variant_scoped_param_names(
    group: str,
    param_partition: dict[str, str],
    group_allowed: frozenset[str] | set[str],
    wildcard_scopes: dict[str, frozenset[str] | None],
    structural_params: Parameters | None = None,
) -> frozenset[str] | None:
    """Canonical parameter names the variant selected for ``group`` reads.

    Parameters
    ----------
    group : str
        Group name, one of :data:`_VARIANT_SCOPED_KEY_GROUPS`.
    param_partition : dict
        Full parameter name -> owning group, from :func:`_partition_by_group`.
    group_allowed : frozenset of str
        The group's structural keys, from ``_GROUP_STRUCTURAL_KEYS``. A group
        parameter whose short name appears here is a *group-level* knob the
        grammar documents (``dust_eta_balance`` <-> ``'eta_balance'``) and stays
        accepted whichever variant is selected.
    wildcard_scopes : dict
        Group -> the parameters its ``all_params`` wildcard may free, from
        :func:`_wildcard_scopes`.
    structural_params : Parameters, optional
        Structural-only spec, consulted only for ``group="dust_attenuation"``
        to law-scope the per-screen names (below). ``None`` skips that
        narrowing (the per-screen names then stay in ``group_allowed``,
        unscoped by law).

    Returns
    -------
    frozenset of str or None
        Fully-prefixed names, or ``None`` when the group is unscoped (no
        variant selected, or one that declares nothing introspectable). The
        caller then leaves the accepted set unnarrowed rather than guessing.

    Notes
    -----
    **JIT-compatible**: no; build-time introspection.

    ``None`` and ``frozenset()`` mean different things here for the same reason
    they do in :func:`_wildcard_scopes`: ``None`` is "no information, accept
    what the group declares", while an empty scope is a positive statement that
    the selected variant reads nothing of its own (``pah_drude``, a pure
    template shape), and every per-parameter key is then foreign to it.

    The 12 per-screen dust shape names (``dust_slope_bc``, ...) are
    ``group_allowed`` "group-level knobs" (#2428) regardless of which law is
    selected -- they must stay accepted so ``_check_dict_keys`` never raises
    the generic "Unknown parameter" for one on ANY two_component build. But
    left unscoped here, ``shared`` re-admits all 12 unconditionally, so
    :func:`_reject_foreign_variant_keys`'s "this variant accepts:" message
    advertised e.g. ``Rv_bc`` under ``law_bc='power_law'`` as accepted, and
    passing it then still raised -- just later, from
    :func:`_reject_per_screen_keys_no_law_reads`'s law-read check, with a
    different message. Law-scoping per-screen names here (when
    ``structural_params`` is given) makes the two checks agree: a name this
    function advertises as accepted is one :func:`_reject_per_screen_keys_no_
    law_reads` also accepts. Round-tripping never loses a value by this:
    a per-screen name can only carry a non-default value if some earlier
    build already passed that same law-read check, so a law-scoped ``shared``
    here never excludes anything the round-trip actually needs to re-emit.
    """
    scope = wildcard_scopes.get(group)
    if scope is None:
        return None
    owned = {name for name, owner in param_partition.items() if owner == group}
    shared = {name for name in owned if _extract_short_name(name, {}) in group_allowed}

    if group == "dust_attenuation" and structural_params is not None:
        per_screen = _per_screen_full_names()
        law_by_screen = {
            "bc": getattr(structural_params, "dust_law_bc", None),
            "diff": getattr(structural_params, "dust_law_diff", None),
            "neb": getattr(structural_params, "dust_law_neb", None)
            or getattr(structural_params, "dust_law_bc", None),
        }

        def _screen_law_reads(name: str) -> bool:
            stem, screen = split_screen_suffix(full_to_short(name))
            if screen is None:
                return True
            law = law_by_screen.get(screen)
            return law is not None and short_to_full(stem) in _law_shape_params(law)

        shared = {name for name in shared if name not in per_screen or _screen_law_reads(name)}
        # Naming a flat parameter explicitly is accepted whenever a selected law reads it,
        # including the opt-in bump that the wildcard scope leaves out.
        explicit_reads = frozenset().union(
            *(_law_shape_params(law) for law in _selected_dust_laws(structural_params)),
            frozenset(),
        )
        shared = shared | (owned & explicit_reads)

    return frozenset(set(scope) | shared)


def _variant_selection_text(group: str, structural_params: Parameters) -> str:
    """Human-readable description of the structural variant ``group`` selected.

    Parameters
    ----------
    group : str
        One of :data:`_VARIANT_SCOPED_KEY_GROUPS`.
    structural_params : Parameters
        Structural-only spec carrying the resolved type and law slots.

    Returns
    -------
    str
        e.g. ``"type 'casey2012'"`` or
        ``"type 'two_component' with law_bc='calzetti', law_diff='power_law'"``.
    """
    agn_clause = (
        ""
        if _agn_in_build(getattr(structural_params, "agn_model", None))
        else (" with no AGN in the model")
    )
    if group == "radio.agn":
        return f"type {structural_params.radio_agn_model!r}{agn_clause}"
    if group == "radio":
        return f"sf type {structural_params.radio_sfr_mode!r}"
    if group == "xray":
        return f"type {structural_params.xray_model!r}{agn_clause}"
    if group == "dust_emission":
        return f"type {structural_params.dust_emission!r}"
    model = getattr(structural_params, "dust_model", None)
    law_bc = getattr(structural_params, "dust_law_bc", None)
    law_diff = getattr(structural_params, "dust_law_diff", None)
    law_neb = getattr(structural_params, "dust_law_neb", None)
    if law_bc == law_diff and law_neb is None:
        laws = f"law {law_bc!r}"
    else:
        parts = [f"law_bc={law_bc!r}", f"law_diff={law_diff!r}"]
        if law_neb is not None:
            parts.append(f"law_neb={law_neb!r}")
        laws = ", ".join(parts)
    return f"type {model!r} with {laws}"


def _reject_foreign_variant_keys(
    group: str,
    user_dict: dict,
    accepted_spellings: set[str],
    accepted_full: frozenset[str],
    group_spellings: set[str],
    structural_params: Parameters,
) -> None:
    """Raise on a key the group declares but the selected variant never reads.

    Parameters
    ----------
    group : str
        Group name being validated.
    user_dict : dict
        The user's group dict (post wildcard normalization).
    accepted_spellings : set of str
        Every spelling the selected variant accepts, short and full.
    accepted_full : frozenset of str
        Canonical full names behind ``accepted_spellings``; used to render the
        short-name list in the message.
    group_spellings : set of str
        Every spelling the *group* declares across all its variants. A key
        outside this set is an ordinary typo and is left to
        :func:`_check_dict_keys`, whose "Did you mean ...?" message fits it
        better.
    structural_params : Parameters
        Structural-only spec, for naming the selected variant.

    Raises
    ------
    ParameterError
        Naming the group, the selected variant, the offending key, the keys
        that variant does accept, and -- for ``dust_attenuation`` -- the
        registered laws that do read the offending key.
    """
    foreign = sorted(k for k in user_dict if k in group_spellings and k not in accepted_spellings)
    if not foreign:
        return
    selection = _variant_selection_text(group, structural_params)
    shown = sorted({_extract_short_name(name, {}) for name in accepted_full})
    accepts = ", ".join(shown) if shown else "no per-parameter keys at all"
    many = len(foreign) > 1
    noun, verb, pronoun = ("keys", "are", "them") if many else ("key", "is", "it")
    offending = ", ".join(repr(k) for k in foreign)
    if _keys_need_an_agn(group, foreign, structural_params):
        raise ParameterError(
            f"{offending} {verb} read only when an AGN is in the model, and this build has "
            f"none, so writing {pronoun} here would be silently ignored. This {selection} "
            f"accepts: {accepts} (either spelling, short or fully prefixed). Add an AGN "
            f"(agn=...) to the model, or drop the {noun}."
        )
    raise ParameterError(
        f"{offending} {verb} not read by the {group!r} {selection}, so writing {pronoun} "
        f"here would be silently ignored: the {noun} {'belong' if many else 'belongs'} to "
        f"another {group!r} variant. This {selection} accepts: {accepts} "
        f"(either spelling, short or fully prefixed). "
        f"Drop the {noun}, select a variant that reads {pronoun}, or use the "
        f"'all_params' / 'other_params' wildcard to set the policy for every parameter "
        f"this variant does read." + _laws_reading_hint(group, foreign)
    )


#: The composable AGN sub-block categories that carry a block type (``'type'``).
_AGN_SELECTABLE_CATEGORIES: tuple[str, ...] = ("disc", "torus", "nlr", "blr", "feii", "atten")


def _agn_sub_block_type(category: str, sub: Mapping) -> str:
    """The block type a composable AGN sub-block resolves to, law form included.

    The ``atten`` law form (``{'law': 'prevot_smc'}``) carries no ``'type'``; it lowers
    to the ``smc_prevot`` block, the only one the law selects. A sub-block naming no
    type is ``'none'``: the docs say "omitting one deactivates it", and the lowering
    assumes ``'none'`` when neither ``'type'`` nor ``'law'`` is given.

    Parameters
    ----------
    category : str
        Sub-block key, as in :data:`_AGN_SELECTABLE_CATEGORIES`.
    sub : mapping
        The user's sub-block dict.

    Returns
    -------
    str
        The block type: ``'smc_prevot'`` for the law form, the string ``'type'`` when
        one is given, otherwise ``'none'``.
    """
    law = sub.get("law")
    if category == "atten" and isinstance(law, str) and law in _VALID_AGN_ATTEN_LAWS:
        return "smc_prevot"
    block_type = sub.get("type")
    return block_type if isinstance(block_type, str) else "none"


def _agn_block_selection(agn_top: dict) -> dict[str, str]:
    """Category -> block type for each composable AGN sub-block dict that names a type.

    Parameters
    ----------
    agn_top : dict
        The user's ``agn`` group dict.

    Returns
    -------
    dict of str to str
        The selected block type of every sub-block that names one: a string ``'type'``,
        or the ``atten`` law form (:func:`_agn_sub_block_type`).
        A deprecated ``lines`` sub-block contributes its ``nlr`` and ``blr`` types,
        expanded by the grammar's own :func:`expand_lines_alias`. An explicit
        ``nlr`` / ``blr`` takes precedence; the grammar refuses the two together.
    """
    from tengri.components.agn.blocks._aliases import expand_lines_alias

    selection: dict[str, str] = {}
    for cat in _AGN_SELECTABLE_CATEGORIES:
        sub = agn_top.get(cat)
        block_type = _agn_sub_block_type(cat, sub) if isinstance(sub, dict) else "none"
        if block_type != "none":
            selection[cat] = block_type
    lines = agn_top.get("lines")
    if isinstance(lines, dict) and isinstance(lines.get("type"), str):
        try:
            nlr_type, blr_type = expand_lines_alias(lines["type"])
        except ValueError:
            # An unknown alias is refused by the grammar with its own message.
            return selection
        selection.setdefault("nlr", nlr_type)
        selection.setdefault("blr", blr_type)
    return selection


def _agn_names_read_by_other_blocks(selection: Mapping[str, str], *, skip: str) -> frozenset[str]:
    """Full ``agn_*`` names the selected blocks of the other categories declare as reads.

    Reads only the consumes table (:data:`AGN_BLOCK_CONSUMES`), the same oracle
    every other check uses. A signature is not consulted: a signature names
    parameters a type does not use.

    Parameters
    ----------
    selection : mapping of str to str
        Grammar category -> selected block type.
    skip : str
        The category being validated; its own row is not consulted here.

    Returns
    -------
    frozenset of str
        Full parameter names read by the other selected blocks.
    """
    from tengri.components.agn.blocks._consumes import block_consumes

    names: set[str] = set()
    for cat, block_type in selection.items():
        if cat == skip or block_type in (None, "none"):
            continue
        consumes_cat = _AGN_CONSUMES_CATEGORY.get(cat, cat)
        names |= block_consumes(consumes_cat, block_type, selection.get("disc")) or frozenset()
    return frozenset(names)


def _reject_inert_agn_subblock_keys(
    category: str,
    sub: dict,
    selection: Mapping[str, str],
    param_partition: dict[str, str],
) -> None:
    """Raise on an explicit key that the selected AGN block type never reads.

    The key must belong to ``agn.<category>`` and be absent from the selected
    type's declared reads (:func:`_agn_subblock_declared_params`), and no other
    selected block may take it as an argument. Such a key is accepted and then
    dropped without effect, which is a silent failure (design G3).

    Parameters
    ----------
    category : str
        Sub-block key: ``"disc"``, ``"torus"``, ``"nlr"``, ``"blr"``, ``"feii"`` or ``"atten"``.
    sub : dict
        The user's sub-block dict, with a string ``'type'``.
    selection : mapping of str to str
        The whole composable selection, for the selection-conditioned reads.
    param_partition : dict
        Full parameter name -> owning group.

    Raises
    ------
    ParameterError
        Naming the refused keys, the selected type, and the block types that do
        read each key.
    """
    block_type = _agn_sub_block_type(category, sub)
    group = f"agn.{category}"
    # The validator accepts, inside this sub-block, the short names the group
    # owns AND the short names of the selected registered class (its prior
    # names, e.g. SKIRTOR's ``delta``, ``oa_skirtor``). The refusal must see the
    # same set, or a registered-class name owned by another group is accepted
    # and then read by nothing. Shared (``agn``) names are read by the top level
    # for every block, so they are never inert here.
    registered = _short_names_for_registered_type(block_type)
    spelling_to_full: dict[str, str] = {}
    for name, owner in param_partition.items():
        if owner == group:
            for spelling in _name_spellings([name]):
                spelling_to_full.setdefault(spelling, name)
    for name, owner in param_partition.items():
        if owner in (group, "agn"):
            continue
        for spelling in _name_spellings([name]):
            if spelling in registered:
                spelling_to_full.setdefault(spelling, name)
    # A disc that derives the Eddington ratio has no agn_log_ledd to set (#3750): refuse it by
    # name rather than as an inert key, so the message says what to set instead.
    if category == "disc" and any(spelling_to_full.get(key) == "agn_log_ledd" for key in sub):
        from tengri.parameters.agn_ownership import refuse_eddington_ratio_override

        refuse_eddington_ratio_override("composable", block_type)
    declared = _agn_subblock_declared_params(category, block_type, selection=selection)
    if declared is None:
        return
    # A selected block in another category may read this category's parameter
    # (the Synthesizer NLR/BLR read agn_log_mbh / agn_log_ledd, #2634); the
    # disc row alone cannot record that, so the other rows are consulted.
    read_elsewhere = _agn_names_read_by_other_blocks(selection, skip=category)
    foreign = sorted(
        key
        for key in sub
        if key in spelling_to_full
        and spelling_to_full[key] not in declared
        and spelling_to_full[key] not in read_elsewhere
    )
    if not foreign:
        return
    readers: dict[str, list[str]] = {}
    for key in foreign:
        full = spelling_to_full[key]
        readers[key] = sorted(
            other
            for other in _agn_registered_block_types(category)
            if other != block_type
            and full
            in (_agn_subblock_declared_params(category, other, selection=selection) or frozenset())
        )
    clauses = []
    for key in foreign:
        who = ", ".join(repr(t) for t in readers[key]) or "no registered type of this category"
        clauses.append(f"{key!r} is read by {who}")
    many = len(foreign) > 1
    noun, pronoun = ("keys", "them") if many else ("key", "it")
    offending = ", ".join(repr(k) for k in foreign)
    hints = "".join(cigale_spelling_hint(key) for key in foreign)
    raise ParameterError(
        f"agn {category!r} type {block_type!r} does not read the {noun} {offending}, "
        f"so writing {pronoun} here would be silently ignored. {'; '.join(clauses)}. "
        f"Select a block that reads the {noun}, or drop {pronoun}.{hints}"
    )


def _agn_registered_block_types(category: str) -> tuple[str, ...]:
    """Registered block types of one composable AGN category, sorted.

    Parameters
    ----------
    category : str
        Sub-block key, as in :data:`_AGN_SELECTABLE_CATEGORIES`.

    Returns
    -------
    tuple of str
        The registered type names, the way the grammar spells them.
    """
    from tengri.components.agn.blocks._protocol import AGN_BLOCKS

    return tuple(sorted(AGN_BLOCKS.get(_AGN_CONSUMES_CATEGORY.get(category, category), {})))


def _prefixed_names(keys: list[str], prefix: str) -> set[str]:
    """Full names for ``keys`` written in either spelling (``E_cut`` or ``xray_E_cut``)."""
    return {k if k.startswith(prefix) else f"{prefix}{k}" for k in keys}


def _keys_need_an_agn(group: str, foreign: list[str], structural_params: Parameters) -> bool:
    """Whether every rejected key is read only with an AGN, and the build has none.

    Such a key gets the AGN-condition message rather than the "another variant" one,
    which would be false: no variant of this group reads it without an AGN.
    """
    if _agn_in_build(getattr(structural_params, "agn_model", None)):
        return False
    wanted = _prefixed_names(foreign, "radio_" if group == "radio.agn" else "xray_")
    if group == "radio.agn":
        return bool(wanted)
    if group == "xray":
        model = structural_params.xray_model
        with_agn = _xray_reads(model, agn_present=True) | _xray_reads(
            model, agn_present=True, alpha_ox_mode="absolute"
        )
        without = _xray_reads(model, agn_present=False)
        return bool(wanted) and wanted <= (with_agn - without)
    return False


def _laws_reading_hint(group: str, foreign: list[str]) -> str:
    """Name the laws (or radio AGN models) that read a key the selected one does not.

    Parameters
    ----------
    group : str
        Group being validated; ``"dust_attenuation"``, ``"radio.agn"``, the flat
        ``"radio"`` (star-forming modes) and ``"xray"`` (corona models) get a hint.
    foreign : list of str
        Rejected keys, in either spelling.

    Returns
    -------
    str
        A sentence to append to the rejection message, or ``""``.

    Notes
    -----
    "Select a variant that reads it" is true and unhelpful when the user has to
    guess which of 22 registered laws that is. Derived from the registry rather
    than listed here, so a law registered later appears without an edit. ``#2199``
    is the case that made it worth having: ``narayanan_z`` *is* the published
    median curve at z and reads no slope or bump at all, and the answer a user
    wants is the name of the law that does, which is ``kriek_conroy``.
    """
    noun = "keys" if len(foreign) > 1 else "key"
    if group == "radio.agn":
        wanted = _prefixed_names(foreign, "radio_")
        models = sorted(m for m, names in _RADIO_AGN_READS_BY_MODEL.items() if wanted & names)
        return f" Models that do read the {noun}: {', '.join(models)}." if models else ""
    if group == "radio":
        wanted = _prefixed_names(foreign, "radio_")
        modes = sorted(
            m
            for m in _RADIO_FLAT_SF_PARAMS_BY_MODE
            if wanted & _radio_flat_reads(m, include_freefree=None)
        )
        return f" Star-forming modes that do read the {noun}: {', '.join(modes)}." if modes else ""
    if group == "xray":
        wanted = _prefixed_names(foreign, "xray_")
        models = sorted(
            m
            for m in _valid_xray_types()
            if m != "none"
            and wanted
            & (
                _xray_reads(m, agn_present=True)
                | _xray_reads(m, agn_present=True, alpha_ox_mode="absolute")
            )
        )
        return f" Models that do read the {noun}: {', '.join(models)}." if models else ""
    if group != "dust_attenuation":
        return ""
    from tengri.components.dust.laws._registry import DUST_LAWS

    wanted = {k if k.startswith("dust_") else f"dust_{k}" for k in foreign}
    readers = sorted(law for law in DUST_LAWS if wanted & set(_law_shape_params(law)))
    if not readers:
        return ""
    noun = "keys" if len(foreign) > 1 else "key"
    return f" Laws that do read the {noun}: {', '.join(readers)}."


def _validate_user_keys(
    kwargs: dict,
    structural_params: Parameters,
    param_partition: dict[str, str],
    wildcard_scopes: dict[str, frozenset[str] | None] | None = None,
) -> None:
    """Validate that every key the user supplied is recognized.

    Walks each group dict (and any sub-block dicts) and checks each key
    against the union of:

    1. Structural keys for that group (``"type"``, ``"*"``, etc.).
    2. Short and full names of every parameter partitioned to that group.
    3. For AGN: short/full names of *shared* AGN params (cross-level
       acceptance: see :func:`_build_agn_search_view`).

    Unknown keys raise :class:`ValueError` with a "Did you mean ...?"
    hint generated via :mod:`difflib`. Silent typos were the dominant
    "AI slop" failure mode of the nested-dict API before this validator
    was added (issue tracked in the forward-model cleanup arc).

    Parameters
    ----------
    kwargs : dict
        The user's normalized group dicts.
    structural_params : Parameters
        Structural-only spec (types and law slots already resolved).
    param_partition : dict
        Full parameter name -> owning group.
    wildcard_scopes : dict, optional
        Group -> the parameters its ``all_params`` wildcard may free, from
        :func:`_wildcard_scopes`. When given, the groups in
        :data:`_VARIANT_SCOPED_KEY_GROUPS` accept only the per-parameter keys
        the variant they selected actually reads. Omitting it keeps the
        superset behavior, so a caller that validates without having resolved
        the wildcard scopes still works.
    """
    wildcard_scopes = wildcard_scopes or {}
    valid_top_groups = {
        "sfh",
        "met",
        "dust_attenuation",
        "dust_emission",
        "neb",
        "shock",
        "igm",
        "radio",
        "xray",
        "agn",
        "foreground",
        "molecular",
    }

    # Build the AGN cross-level acceptance set (shared params land in any sub-block).
    # Validate against each agn_* name's owning sub-block. A monolithic build
    # partitions every agn_* name flat to "agn" for resolution (#4124); read here,
    # that would make every one "shared" and admit names the model does not declare.
    param_partition = {
        n: _agn_param_group(n) if n.startswith("agn_") else g for n, g in param_partition.items()
    }
    agn_shared_names = _short_names_for_group("agn", param_partition)

    for top_key, top_val in kwargs.items():
        if _is_top_level_setting(top_key):
            continue
        if top_key in _SEDMODEL_PASSTHROUGH:
            continue
        if top_key in structural_params._distributions:
            # A top-level free-form override like ``redshift=Fixed(0.1)``.
            continue
        if top_key not in valid_top_groups:
            # _translate_structural already raised on unknown top-level keys;
            # this branch only fires when a dist/sentinel slipped through.
            continue

        if not isinstance(top_val, dict):
            continue

        # Validate the top-level group dict.
        group_allowed = _GROUP_STRUCTURAL_KEYS.get(top_key, frozenset({"type", "*"}))
        param_names = _short_names_for_group(top_key, param_partition)
        monolithic_agn_model: str | None = None
        if top_key == "agn":
            # For a COMPOSABLE build the AGN top level accepts only the shared
            # param short/full names (agn_log_lbol, agn_lum_ratio); sub-block
            # params written at the top level raise with guidance on correct
            # nesting (e.g., agn={'torus': {'tau_skirtor': ...}}). This matches
            # dust.emission strictness: parameters belong to their owner.
            param_names = param_names | agn_shared_names
            # A MONOLITHIC build has no sub-block to nest under -- and
            # agn={'type': <monolithic>, 'disc': {...}} is refused outright by
            # the monolithic/sub-block check -- so the nesting guard would
            # leave it with no working spelling at all (R27). Its declared
            # parameters ARE the agn top level, enumerated from the registry
            # rather than allow-listed; names it does not declare still raise,
            # with advice that fits a monolithic build.
            monolithic_agn_model = _monolithic_agn_type(top_val)
            if monolithic_agn_model is not None:
                param_names = param_names | _monolithic_agn_top_level_names(monolithic_agn_model)
        # NOTE: the dust top level deliberately does NOT accept dust.emission
        # short names. It used to, "for legacy code that flattens emission
        # params at the dust level ... still resolved via the dust.emission
        # group path", but the resolution half was never wired. Measured:
        # **22 of 22** emission params written at the dust level were accepted
        # and silently discarded, with no error and no warning, so
        # ``dust={'emission': {...}, 'qpah': Uniform(1, 4)}`` ran the fit with
        # qpah pinned at its default and one fewer free dimension than the
        # author wrote. A form that silently does nothing can have no working
        # caller, so refusing it cannot break code that works today.
        # (``agn`` genuinely resolves its cross-level names, 14/14 applied,
        # which is why that union below stays.)
        elif top_key == "igm":
            # The IGM top-level accepts DLA param short names for the
            # builder-factory output form ``igm={'dla': True, 'log_n_hi': ...}``,
            # which flattens DLA params at the igm level. The new nested
            # ``igm={'dla': {...}}`` form is validated separately below.
            param_names = param_names | _short_names_for_group("igm.dla", param_partition)

        # User-registered SEDModelComponent subclasses (#391): if the
        # group dict picks a custom ``type``, add that subclass's
        # declared short/full param names to the accepted set.
        if isinstance(top_val.get("type"), str):
            param_names = param_names | _short_names_for_registered_type(top_val["type"])

        # Optional Cue knobs (#653): a ``type='cue'`` neb group also accepts
        # the density / abundance / ionizing-spectrum params, which are
        # registered on demand and so absent from ``param_partition``.
        if top_key == "neb" and top_val.get("type") == "cue":
            param_names = param_names | _OPTIONAL_NEB_PARAM_NAMES

        # Type-specific structural keys: different neb types accept different
        # structural keys in the neb group, read from the single shared table
        # _NEB_TYPE_SPECIFIC_KEYS (also consulted by _check_dict_keys's
        # displayed_structural_keys and by tools/check_doc_grammar_keys.py).
        # "grid" (#2220 follow-up) used to be legal for every type via the
        # base _GROUP_STRUCTURAL_KEYS["neb"] set, so neb={'type': 'cue',
        # 'grid': p} / {'type': 'ssp', ...} accepted the key and silently
        # dropped it -- only "cloudy", "cb19", "gutkin16", "mappings" and "mappings_agn"
        # read it in _translate_neb. It is legal only for those four types
        # now, and the check just below refuses it by name for every other
        # type.
        neb_type_specific_keys = frozenset()
        if top_key == "neb":
            neb_type = top_val.get("type")
            # isinstance guard, not just a hashability worry: a non-string
            # type (e.g. a dict, if a user mistypes the sfh-style composed
            # form here) must fall through to frozenset() exactly as the old
            # if/elif chain did, not raise TypeError out of a dict .get()
            # before _translate_neb ever gets a chance to name the real
            # problem.
            neb_type_specific_keys = (
                _NEB_TYPE_SPECIFIC_KEYS.get(neb_type, frozenset())
                if isinstance(neb_type, str)
                else frozenset()
            )

            if "nitrogen" in top_val and "nitrogen" not in neb_type_specific_keys:
                raise ConfigError(
                    f"neb 'nitrogen' is only available for type 'cue' (got {neb_type!r}): "
                    "Cue takes [N/O] as an input, while the grid backends have no "
                    "absolute N/O knob (neb_dno is an offset from the grid's own relation)."
                )

            if "lyc_max_age_yr" in top_val and "lyc_max_age_yr" not in neb_type_specific_keys:
                raise ConfigError(
                    f"neb 'lyc_max_age_yr' is only available for type 'cue' (got {neb_type!r}): "
                    "it sets the oldest stellar age whose ionizing photons Cue counts, and "
                    "the other backends read a fixed age range from their own grids."
                )

            if "ionizing_combine" in top_val and "ionizing_combine" not in neb_type_specific_keys:
                raise ConfigError(
                    f"neb 'ionizing_combine' is only available for type 'cue' (got {neb_type!r}): "
                    "it sets how Cue groups the stellar ages into calls."
                )

            if (
                "balmer_series_n_max" in top_val
                and "balmer_series_n_max" not in neb_type_specific_keys
            ):
                raise ConfigError(
                    f"neb 'balmer_series_n_max' is only available for type 'cue' (got "
                    f"{neb_type!r}): it sets the highest Balmer level appended above Cue's "
                    "last native line, H10, and the grid backends carry their own catalogs."
                )

            if (
                "publish_line_fraction" in top_val
                and "publish_line_fraction" not in neb_type_specific_keys
            ):
                raise ConfigError(
                    f"neb 'publish_line_fraction' is only available for type 'cue' "
                    f"(got {neb_type!r}): it publishes the line share of the Cue "
                    "continuum + line split."
                )

            if "grid" in top_val and "grid" not in neb_type_specific_keys:
                raise ValueError(
                    f"Unknown key 'grid' in group 'neb': type {neb_type!r} does not "
                    "read a grid file, so the key would be silently ignored. "
                    "'grid' is only accepted when type is one of 'cloudy', 'cb19', "
                    "'gutkin16', 'mappings', 'mappings_agn'."
                )

        # A group whose parameter partition spans several structural variants
        # accepts only the keys the variant it selected actually reads. Derived
        # from the wildcard scope, never from a per-type list, so the two
        # answers to "which parameters does this variant read?" stay one answer.
        if top_key in _VARIANT_SCOPED_KEY_GROUPS:
            accepted_full = _variant_scoped_param_names(
                top_key, param_partition, group_allowed, wildcard_scopes, structural_params
            )
            if accepted_full is not None:
                # A user-registered subclass declares params the partition has
                # never seen (#391); those stay accepted for the same reason
                # they are accepted above.
                registered = _short_names_for_registered_type(
                    top_val.get("type") if isinstance(top_val.get("type"), str) else None
                )
                if top_key in ("radio", "xray"):
                    # One rule for the radio and X-ray groups (#3750): a registered
                    # component's declared names that the partition already owns are
                    # governed by the variant scope, not re-admitted here. Otherwise
                    # xray_aird's registered log_nh and gamma_agn bypass the scope.
                    registered = registered - _name_spellings(param_partition)
                accepted = _name_spellings(accepted_full) | registered
                _reject_foreign_variant_keys(
                    top_key, top_val, accepted, accepted_full, param_names, structural_params
                )
                param_names = accepted

        # age_binned (#2528): the per-screen parameter set (dust_tau_i,
        # dust_<lawparam>_i) is a per-build variable -- one entry per
        # user-supplied screen -- which the static param_partition/
        # _variant_scoped_param_names machinery above (built from the fixed
        # ATTENUATION_PARAMS/SINGLE_COMPONENT_PARAMS tables) cannot represent.
        # structural_params.dust_screens is already the VALIDATED tuple by
        # this point (_translate_dust_attenuation / _translate_age_binned ran
        # during _translate_structural, before this validation pass), so the
        # accepted-key set below matches exactly what that translation wrote.
        age_binned_param_names: frozenset[str] = frozenset()
        if top_key == "dust_attenuation" and top_val.get("type") == "age_binned":
            age_binned_param_names = _age_binned_param_names(
                getattr(structural_params, "dust_screens", None) or (),
                own=getattr(structural_params, "dust_nebular_screen", None) == "own",
                law_neb=getattr(structural_params, "dust_law_neb", None),
            )

        _check_dict_keys(
            top_key,
            top_val,
            group_allowed | param_names | neb_type_specific_keys | age_binned_param_names,
            param_partition,
            monolithic_agn_model=monolithic_agn_model,
            # neb's displayed list must show the resolved type's actual
            # structural keys (e.g. cb19/cloudy/mappings/mappings_agn include
            # 'grid', cue/ssp/none do not), not just the base set 'grid' was
            # deliberately removed from (#2220 I2). dust_attenuation's base
            # set (`_GROUP_STRUCTURAL_KEYS`) lists the 12 per-screen names
            # unconditionally, but they are declared (`ATTENUATION_TWO_
            # COMPONENT_ONLY`) only under `two_component` (#2428) --
            # `single_component`/`wg00` refuse them (an "Unknown key" this
            # same message reports), so advertising them there would be the
            # same "accepts a name it then refuses" inconsistency
            # `_variant_scoped_param_names`'s law-scoping already fixed for
            # the two_component/per-law case. Every other group's base set
            # is still its full displayed set, so None (the default) keeps
            # their behavior unchanged.
            displayed_structural_keys=(
                group_allowed | neb_type_specific_keys
                if top_key == "neb"
                else group_allowed - per_screen_keys()
                if top_key == "dust_attenuation"
                and getattr(structural_params, "dust_model", None) != "two_component"
                else None
            ),
        )

        # Recurse into sub-block dicts.
        if top_key == "igm" and isinstance(top_val.get("dla"), dict):
            sub_allowed = frozenset({"type", "*"})
            sub_params = _short_names_for_group("igm.dla", param_partition)
            _check_dict_keys("igm.dla", top_val["dla"], sub_allowed | sub_params, param_partition)
        if top_key == "dust_attenuation" and isinstance(top_val.get("emission"), dict):
            # The nested dust_attenuation={'emission': ...} form is retired; dust_emission
            # is now a top-level group. _translate_dust_attenuation already raises
            # but we validate it here for completeness in case validation runs before translation.
            raise ValueError(
                "dust_attenuation={'emission': ...} is retired; "
                "IR emission is now a separate top-level group. "
                "Rewrite dust_attenuation={...}, dust_emission={...} as separate top-level "
                "entries."
            )
        elif top_key == "agn":
            agn_selection = _agn_block_selection(top_val)
            for sub_name in _AGN_SUBBLOCK_KEYS:
                sub = top_val.get(sub_name)
                if not isinstance(sub, dict):
                    continue
                sub_group = f"agn.{sub_name}"
                sub_allowed = _GROUP_STRUCTURAL_KEYS[sub_group]
                sub_params = _short_names_for_group(sub_group, param_partition)
                sub_params = sub_params | _short_names_for_registered_type(sub.get("type"))
                if sub_name in _AGN_SELECTABLE_CATEGORIES:
                    _reject_inert_agn_subblock_keys(sub_name, sub, agn_selection, param_partition)
                # Cross-level: sub-block dict may also legitimately carry
                # shared AGN param names.
                _check_dict_keys(
                    sub_group,
                    sub,
                    sub_allowed | sub_params | agn_shared_names,
                    param_partition,
                )
        elif top_key == "radio":
            # Validate nested radio={'sf': {...}} / {'agn': {...}} sub-blocks
            # so a typo'd FIRRC / DPL key raises instead of silently vanishing.
            for sub_name in ("sf", "agn"):
                sub = top_val.get(sub_name)
                if not isinstance(sub, dict):
                    continue
                sub_group = f"radio.{sub_name}"
                sub_allowed = _GROUP_STRUCTURAL_KEYS[sub_group]
                sub_params = _short_names_for_group(sub_group, param_partition)
                sub_params = sub_params | _short_names_for_registered_type(sub.get("type"))
                if sub_name == "agn":
                    # A key some AGN radio model reads but the selected one does not
                    # (#2689): refused by name instead of silently ignored.
                    read = _radio_agn_reads(
                        getattr(structural_params, "radio_agn_model", None),
                        agn_present=_agn_in_build(getattr(structural_params, "agn_model", None)),
                    )
                    if read is not None:
                        _reject_foreign_variant_keys(
                            sub_group,
                            sub,
                            _name_spellings(read),
                            read,
                            sub_params,
                            structural_params,
                        )
                _check_dict_keys(sub_group, sub, sub_allowed | sub_params, param_partition)
        elif top_key == "molecular":
            sub = top_val.get("h2")
            if isinstance(sub, dict):
                _check_dict_keys(
                    "molecular.h2",
                    sub,
                    _GROUP_STRUCTURAL_KEYS["molecular.h2"]
                    | _short_names_for_group("molecular.h2", param_partition),
                    param_partition,
                )


#: Both spellings of the retired covering-fraction key (R17): the short sub-block
#: form and the fully prefixed one. Neither is a declared parameter any more, so
#: without an interception the generic resolver difflib-suggests ``agn_frac`` /
#: ``agn_ir_frac`` -- two real, unrelated parameters, so following the suggestion
#: silently fits something else.
_AGN_BAND_FRAC_KEYS: frozenset[str] = frozenset({"band_frac", "agn_band_frac"})


def _agn_band_frac_rename_error(top_type: object, *, placement: str) -> ValueError:
    """The one message the retired ``agn_band_frac`` gets, wherever it was written.

    Parameters
    ----------
    top_type : object
        The ``agn['type']`` value, or ``None`` for the implicit composable form.
    placement : {"top", "torus"}
        Where the key was found: the agn top level, or the torus sub-block.

    Returns
    -------
    ValueError
        Naming the replacement and the spelling that works for THIS build.
        A composable build nests the key under ``torus``; a monolithic build
        has no sub-block and writes it flat, so telling it to nest would be a
        second refusal. A monolithic model that does not read the renamed
        parameter at all is told that instead of being sent to a name it
        ignores.
    """
    head = (
        "'agn_band_frac' (short form 'band_frac') was renamed 'agn_torus_frac': "
        "SKIRTORTorus's own, single-consumer name for the AGN torus covering "
        "factor was retired in favor of the name every OTHER composable torus "
        "block already used for the identical quantity."
    )
    model = top_type if isinstance(top_type, str) else "composable"
    if model == "composable":
        where = "found in agn['torus']" if placement == "torus" else "found at the agn top level"
        return ValueError(
            f"{head} A composable build nests it under the owning sub-block "
            f"({where}):\n"
            "  agn={'torus': {'type': 'skirtor', 'agn_torus_frac': Uniform(...)}}"
        )
    if "agn_torus_frac" in _monolithic_agn_top_level_names(model):
        return ValueError(
            f"{head} A monolithic build has no sub-block, so write the new name "
            f"at the same level:\n"
            f"  agn={{'type': {model!r}, 'agn_torus_frac': Uniform(...)}}"
        )
    return ValueError(
        f"{head} The monolithic model {model!r} does not read 'agn_torus_frac' "
        f"either -- it pins the covering fraction internally, so neither name "
        f"has any effect on its SED. Drop the key, or select a model that reads "
        f"it (agn={{'type': 'composable', 'torus': {{'type': 'skirtor', "
        f"'agn_torus_frac': Uniform(...)}}}})."
    )


def _monolithic_agn_type(agn_dict: dict) -> str | None:
    """The non-composable AGN model ``agn_dict`` selects, if it selects one.

    Parameters
    ----------
    agn_dict : dict
        The user's ``agn`` group dict.

    Returns
    -------
    str or None
        The model name, or ``None`` for a composable build (including the
        implicit composable form that states no ``'type'`` at all).
    """
    from tengri.components.agn.unified import monolithic_agn_model_names

    model = agn_dict.get("type")
    if not isinstance(model, str) or model == "composable":
        return None
    return model if model in monolithic_agn_model_names() else None


def _monolithic_agn_top_level_names(model: str) -> set[str]:
    """Short and full spellings a monolithic AGN model accepts at the agn level."""
    from tengri.components.agn.blocks._consumes import monolithic_agn_declared_params

    out: set[str] = set()
    for full_name in monolithic_agn_declared_params(model):
        out.add(full_name)
        out.add(_extract_short_name(full_name, {}))
    return out


#: Both spellings of the retired Feltre dust-to-metal key (R41, #2214): the
#: nebular-prefixed orphan and the short form the sub-block grammar would have
#: resolved it under. Neither is a declared parameter any more -- the axis has
#: one name, ``agn_nlr_xi_d``, owned by the ``nlr`` block that reads it. Without
#: an interception the generic key resolver answers ``neb_xid`` in the ``neb``
#: group with "Did you mean: neb_fdust_frac?", a real parameter of an unrelated
#: quantity, so following the suggestion silently fits something else.
_NEB_XID_KEYS: frozenset[str] = frozenset({"neb_xid", "xid"})


def _neb_xid_retired_error(group: str, key: str) -> ValueError:
    """The one message the retired ``neb_xid`` gets, wherever it was written.

    Parameters
    ----------
    group : str
        The group the key was found in (``'neb'``, ``'agn'``, ``'agn.nlr'``, ...).
    key : str
        The spelling the caller wrote.

    Returns
    -------
    ValueError
        Naming the replacement, why the old name never worked, and the one
        placement that does.
    """
    return ValueError(
        f"{key!r} (found in group {group!r}) was renamed 'agn_nlr_xi_d' (short "
        f"form 'nlr_xi_d'): the Feltre+2016 NLR dust-to-metal grid axis was "
        f"carried under two names, and the nebular-prefixed one was declared "
        f"under every composable AGN build while nothing read it. The axis "
        f"belongs to the 'nlr' sub-block, which is what reads it:\n"
        f"  agn={{'type': 'composable', 'nlr': {{'type': 'feltre', "
        f"'agn_nlr_xi_d': Uniform(0.1, 0.5)}}}}"
    )


#: Both spellings of the retired Feltre ionizing-slope key (R50, #2214): the
#: duplicate declaration and the short form the sub-block grammar would have
#: resolved it under. Neither is a declared parameter any more -- the axis has
#: one name, ``agn_nlr_alpha_pl``, owned by the ``nlr`` block that reads it.
#: The re-review that found this (task-16-followup-review.md #4) measured it
#: reachable and silently inert: ``nlr={'type': 'feltre', 'agn_alpha_ion':
#: FREE}`` (or the short form) parsed, freed the parameter, and moved nothing.
_ALPHA_ION_KEYS: frozenset[str] = frozenset({"agn_alpha_ion", "alpha_ion"})


def _alpha_ion_retired_error(group: str, key: str) -> ValueError:
    """The one message the retired ``agn_alpha_ion`` gets, wherever written.

    Parameters
    ----------
    group : str
        The group the key was found in (``'agn'``, ``'agn.nlr'``, ...).
    key : str
        The spelling the caller wrote.

    Returns
    -------
    ValueError
        Naming the replacement, why the old name never worked, and the one
        placement that does.
    """
    return ValueError(
        f"{key!r} (found in group {group!r}) was renamed 'agn_nlr_alpha_pl' (short "
        f"form 'nlr_alpha_pl'): the Feltre+2016 NLR ionizing power-law slope was "
        f"carried under two names -- identical prior and default -- and "
        f"'agn_alpha_ion' was read by nothing while 'agn_nlr_alpha_pl' is what "
        f"blocks/nlr.py actually reads. The axis belongs to the 'nlr' sub-block, "
        f"which is what reads it:\n"
        f"  agn={{'type': 'composable', 'nlr': {{'type': 'feltre', "
        f"'agn_nlr_alpha_pl': Uniform(-2.0, -1.2)}}}}"
    )


def _refuse_age_universe_settings(group_name: str, group_dict: object) -> None:
    """Raise the age-of-universe message when a retired settings key is written.

    Parameters
    ----------
    group_name : str
        A top-level kwarg of the grammar (a group, or the key itself when it
        was written flat).
    group_dict : object
        The value written under ``group_name``; a ``settings`` dict is searched
        for the retired keys.

    Raises
    ------
    ConfigError
        With the message built once in
        :func:`tengri.components.stellar.sfh.registry.age_universe_setting_error`.
    """
    from tengri.components.stellar.sfh.registry import (
        _AGE_UNIVERSE_SETTING_KEYS,
        age_universe_setting_error,
    )

    if group_name in _AGE_UNIVERSE_SETTING_KEYS:
        raise age_universe_setting_error(group_name)
    if group_name == "settings" and isinstance(group_dict, dict):
        for key in group_dict:
            if key in _AGE_UNIVERSE_SETTING_KEYS:
                raise age_universe_setting_error(key)


#: Retired E(B-V) spellings for AGN attenuation blocks (R52, #2325): the duplicate
#: declaration and the short form the sub-block grammar would have resolved it
#: under. Both ``smc_prevot`` and ``qsogen`` attenuation blocks now read the single
#: surviving name ``agn_ebv``. The retired spelling is intercepted before the
#: generic key resolver reaches it, in every group.
_RETIRED_AGN_ATTEN_EBV: frozenset[str] = frozenset(
    {"agn_attenuation_ebv", "attenuation_ebv"}  # flat + short dict spelling
)


def _agn_atten_ebv_retired_error(group: str, key: str) -> ValueError:
    """The one message the retired ``agn_attenuation_ebv`` gets, wherever written.

    Parameters
    ----------
    group : str
        The group the key was found in (``'agn'``, ``'agn.atten'``, ...).
    key : str
        The spelling the caller wrote.

    Returns
    -------
    ValueError
        Naming the replacement, the consolidation rationale, and the one
        parameter name that survives (both flat and dict-grammar spellings).
    """
    return ValueError(
        f"{key!r} (found in group {group!r}) was renamed 'agn_ebv' (#2325): "
        f"the E(B-V) attenuation-stage reddening was duplicated under two names "
        f"(declared under the old 'agn_attenuation_ebv' spelling and read by "
        f"'smc_prevot' and 'qsogen' blocks), while a third block 'qsogen_smc' "
        f"read 'agn_ebv'. Consolidated to the single surviving name 'agn_ebv' "
        f"(QSOgen SMC reddening):\n"
        f"  agn={{'type': 'composable', 'atten': {{'law': 'prevot_smc', "
        f"'ebv': Uniform(0.0, 1.0)}}}}"
    )


#: The viewing angle is ``agn_inc_deg``: degrees from the pole,
#: 0 = face-on, 90 = edge-on, converted once to the internal ``cos i``. Every earlier
#: spelling of an inclination is retired and raises, naming ``agn_inc_deg`` and the
#: conversion from the old value.
_AGN_COS_INC_KEYS: frozenset[str] = frozenset({"agn_cos_inc", "cos_inc"})
_AGN_FRITZ_PSY_KEYS: frozenset[str] = frozenset({"agn_fritz_psy", "fritz_psy"})
_AGN_INCL_SKIRTOR_KEYS: frozenset[str] = frozenset({"agn_incl_skirtor", "incl_skirtor"})

#: The conversion from each retired spelling to ``agn_inc_deg``, in the words of the error.
_AGN_INC_RETIRED_CONVERSION: dict[str, str] = {
    "agn_cos_inc": "agn_inc_deg = degrees(arccos(agn_cos_inc)), e.g. cos i = 0.866 -> 30",
    "cos_inc": "agn_inc_deg = degrees(arccos(cos_inc)), e.g. cos i = 0.866 -> 30",
    "agn_incl_skirtor": "agn_inc_deg = agn_incl_skirtor (the same degrees, the same sightline)",
    "incl_skirtor": "agn_inc_deg = incl_skirtor (the same degrees, the same sightline)",
    "agn_fritz_psy": "agn_inc_deg = 90 - agn_fritz_psy (psy is the elevation above the plane)",
    "fritz_psy": "agn_inc_deg = 90 - fritz_psy (psy is the elevation above the plane)",
}


def _agn_oa_retired_error(group: str, key: str) -> ParameterError:
    """The one message every retired opening-angle spelling gets, wherever written.

    Parameters
    ----------
    group : str
        The group the key was found in (``'agn'``, ``'agn.torus'``, ...).
    key : str
        The spelling the caller wrote.

    Returns
    -------
    ParameterError
        Naming ``agn_oa_deg``, the short key ``oa_deg`` to write, and the conversion.
    """
    return ParameterError(
        f"{key!r} (found in group {group!r}) is retired: the torus opening angle is "
        f"'agn_oa_deg' (degrees from the equatorial plane, the SKIRTOR/CIGALE oa), one name "
        f"for every torus with its own default. Write it as 'oa_deg' in the agn or torus "
        f"group, with {RETIRED_OPENING_ANGLE[key]}:\n"
        "  agn={'type': 'composable', ..., 'torus': {'type': 'skirtor', 'oa_deg': Fixed(40.0)}}"
    )


def _agn_inc_retired_error(group: str, key: str) -> ParameterError:
    """The one message every retired viewing-angle spelling gets, wherever written.

    Parameters
    ----------
    group : str
        The group the key was found in (``'agn'``, ``'agn.torus'``, ...).
    key : str
        The spelling the caller wrote.

    Returns
    -------
    ParameterError
        Naming ``agn_inc_deg``, the short key ``inc_deg`` to write, and the conversion.
    """
    return ParameterError(
        f"{key!r} (found in group {group!r}) is retired: the viewing angle is 'agn_inc_deg' "
        f"(degrees from the polar axis, 0 = face-on, 90 = edge-on), declared isotropic and "
        f"converted once to the internal cos i. Write it as 'inc_deg' in the agn group, "
        f"with {_AGN_INC_RETIRED_CONVERSION[key]}:\n"
        f"  agn={{'type': 'composable', ..., 'inc_deg': Fixed(30.0)}}"
    )


#: The retired absolute Lyman-continuum dust-absorption fraction (owner
#: ruling #2436): declaring it as its own independent ``Uniform(0, 1)`` let a
#: caller pick ``neb_fesc + neb_fdust > 1``, an impossible >100% of the
#: ionizing-photon budget that only ``lyc_dust_escape_factor``'s internal
#: clamp caught, silently. The axis has one name now, ``neb_fdust_frac`` --
#: the fraction of the NON-escaping budget (``1 - neb_fesc``) HII-region dust
#: absorbs -- read through the single ``lyc_shares`` helper
#: (``components/nebular/_recombination_coeffs.py``) everywhere the absolute
#: share is needed.
_NEB_FDUST_KEYS: frozenset[str] = frozenset({"neb_fdust"})


def _neb_fdust_retired_error(group: str, key: str) -> ValueError:
    """The one message the retired ``neb_fdust`` gets, wherever it was written.

    Parameters
    ----------
    group : str
        The group the key was found in (normally ``'neb'``).
    key : str
        The spelling the caller wrote.

    Returns
    -------
    ValueError
        Naming the replacement, the conversion formula, and why the old name
        never worked.
    """
    return ValueError(
        f"{key!r} (found in group {group!r}) was renamed 'neb_fdust_frac' (#2436): "
        f"the absolute ionizing-photon dust-absorption fraction let "
        f"neb_fesc + neb_fdust exceed 1, an impossible >100% of the budget. "
        f"'neb_fdust_frac' instead sets the fraction of the NON-escaping budget "
        f"(1 - neb_fesc) that HII-region dust absorbs, so the shares always sum "
        f"to 1. Convert an old absolute value with "
        f"neb_fdust_frac = neb_fdust / (1 - neb_fesc):\n"
        f"  neb={{'type': 'cue', 'neb_fesc': Fixed(0.3), "
        f"'neb_fdust_frac': Fixed(0.2857)}}  # was neb_fesc=0.3, neb_fdust=0.2"
    )


#: The retired boolean absorb-all-vs-young-only toggle (owner ruling #2529,
#: "one lyc_ key family"). Replaced by the string ``lyc_reprocessed_by``
#: (``'young'`` default, ``'all'``) so every LyC structural key on
#: ``dust_attenuation`` shares one flat naming convention.
_LYC_ABSORB_ALL_KEYS: frozenset[str] = frozenset({"lyc_absorb_all"})


def _lyc_absorb_all_retired_error(group: str, key: str, value: object) -> ValueError:
    """The one message the retired ``lyc_absorb_all`` gets, wherever written.

    Parameters
    ----------
    group : str
        The group the key was found in (always ``'dust_attenuation'``).
    key : str
        The spelling the caller wrote.
    value : object
        The value the caller gave it, used to show the exact translation.

    Returns
    -------
    ValueError
        Naming the replacement, the True/False -> 'all'/'young' mapping, and
        the one spelling that survives.
    """
    new_value = "all" if bool(value) else "young"
    return ValueError(
        f"{key!r}={value!r} (found in group {group!r}) was renamed "
        f"'lyc_reprocessed_by' (owner ruling #2529, 'one lyc_ key family'): "
        f"the boolean absorb-all-vs-young-only toggle is now the string "
        f"'lyc_reprocessed_by', with False -> 'young' (default) and "
        f"True -> 'all'. Write\n"
        f"  dust_attenuation={{'lyc_reprocessed_by': {new_value!r}, ...}}"
        f"  # was {key}={value!r}"
    )


#: The retired FSPS/Prospector-parity energy-balance toggle spelling (owner
#: ruling #2529, "one lyc_ key family"). Replaced by ``lyc_in_energy_balance``
#: -- same bool, same default ``False`` -- so it joins the flat ``lyc_``
#: family instead of the one-off ``eb_`` prefix.
_EB_INCLUDE_LYC_KEYS: frozenset[str] = frozenset({"eb_include_lyc"})


def _eb_include_lyc_retired_error(group: str, key: str, value: object) -> ValueError:
    """The one message the retired ``eb_include_lyc`` gets, wherever written.

    Parameters
    ----------
    group : str
        The group the key was found in (always ``'dust_attenuation'``).
    key : str
        The spelling the caller wrote.
    value : object
        The value the caller gave it, used to show the exact translation.

    Returns
    -------
    ValueError
        Naming the replacement (same bool, same default) and the one
        spelling that survives.
    """
    return ValueError(
        f"{key!r}={value!r} (found in group {group!r}) was renamed "
        f"'lyc_in_energy_balance' (owner ruling #2529, 'one lyc_ key family'): "
        f"same bool, same default False -- only the prefix joined the flat "
        f"'lyc_' family. Write\n"
        f"  dust_attenuation={{'lyc_in_energy_balance': {bool(value)!r}, ...}}"
        f"  # was {key}={value!r}"
    )


def _check_dict_keys(
    group: str,
    user_dict: dict,
    allowed: set,
    param_partition: dict[str, str],
    *,
    monolithic_agn_model: str | None = None,
    displayed_structural_keys: set[str] | None = None,
) -> None:
    """Raise ``ValueError`` on any unrecognized key in ``user_dict``.

    Parameters
    ----------
    displayed_structural_keys : set of str, optional
        The structural (non-parameter) keys to print in the "Valid structural
        keys for this group are" list, when they differ from
        :data:`_GROUP_STRUCTURAL_KEYS`'s base set for ``group`` -- i.e. when
        the caller has already unioned in keys that are legal only for the
        resolved ``type`` (``neb``'s ``grid``, #2220 follow-up). Governs only
        that displayed list, not the did-you-mean suggestion: ``allowed``
        already carries any such type-specific keys into ``suggestion_pool``
        below, independent of this parameter. ``None`` (every caller but the
        top-level ``neb`` one) keeps the base set, unchanged from before this
        parameter existed.

    monolithic_agn_model : str, optional
        Names the non-composable AGN model this dict selects, when it selects
        one; the sub-block nesting advice is replaced for those, because such a
        build has no sub-block to nest under.
    """
    for key in user_dict:
        if key in allowed:
            continue

        # R41 (#2214): the retired neb_xid is intercepted before the generic
        # resolver reaches it, in every group -- it was a nebular-prefixed key
        # for an AGN block's grid axis, so a pre-rename config could have
        # written it under `neb`, at the `agn` top level, or nested under
        # `agn.nlr`, and the generic suggestion is wrong (and actively harmful)
        # in the first of those.
        if key in _NEB_XID_KEYS:
            raise _neb_xid_retired_error(group, str(key))

        # R50 (#2214): same shape, one ruling later -- the retired
        # agn_alpha_ion (a duplicate of agn_nlr_alpha_pl, not a cross-prefix
        # orphan) is intercepted in every group before it can be freed as a
        # silently inert dimension.
        if key in _ALPHA_ION_KEYS:
            raise _alpha_ion_retired_error(group, str(key))

        # R52 (#2325): the retired agn_attenuation_ebv is intercepted in every
        # group before the generic resolver reaches it. The E(B-V) parameter
        # was consolidated to the single surviving name agn_ebv.
        if key in _RETIRED_AGN_ATTEN_EBV:
            raise _agn_atten_ebv_retired_error(group, str(key))
        # #2605 (owner ruling): the retired Fritz viewing elevation is
        # Every retired viewing-angle spelling raises, naming agn_inc_deg.
        if key in _AGN_COS_INC_KEYS | _AGN_FRITZ_PSY_KEYS | _AGN_INCL_SKIRTOR_KEYS or (
            key == "psy" and str(group).endswith("torus")
        ):
            raise _agn_inc_retired_error(group, str(key))
        if key in _RETIRED_OPENING_SPELLINGS:
            raise _agn_oa_retired_error(group, str(key))
        # #2436 (owner ruling): the retired absolute neb_fdust is intercepted
        # before the generic resolver reaches it -- it was always written
        # under the 'neb' group, so no cross-group form is needed here.
        if key in _NEB_FDUST_KEYS:
            raise _neb_fdust_retired_error(group, str(key))
        # #2529 (owner ruling, "one lyc_ key family"): the retired
        # dust_attenuation booleans are intercepted before the generic
        # resolver reaches them -- both were always written under
        # 'dust_attenuation', so no cross-group form is needed here either.
        if key in _LYC_ABSORB_ALL_KEYS:
            raise _lyc_absorb_all_retired_error(group, str(key), user_dict[key])
        if key in _EB_INCLUDE_LYC_KEYS:
            raise _eb_include_lyc_retired_error(group, str(key), user_dict[key])

        # #2592: the retired age-of-universe settings keys get the one message
        # the registry raises, whichever dict they were written in.
        _refuse_age_universe_settings(str(key), None)

        # Special case: 'foreground' declares no fitted parameters at all
        # (it is a bare MW-screen settings dict, see _translate_foreground),
        # so its wildcard has nothing to govern. Name that explicitly rather
        # than falling through to the generic "unknown key" message below,
        # which would print the internal '*' key the user never wrote.
        if group == "foreground" and key == WILDCARD_KEY:
            raise ParameterError(
                "group 'foreground' declares no parameters; the "
                "'all_params'/'other_params' wildcard has nothing to govern here"
            )

        # Special case: user wrote 'defaults' instead of 'all_params'
        if key == "defaults":
            raise ValueError(
                f"Unknown key 'defaults' in group {group!r}. Did you mean 'all_params' "
                f"(or its exact synonym 'other_params')? "
                f"The nested-dict grammar uses ``'all_params': FREE`` / ``Fixed(DEFAULT)`` (or "
                f"``'other_params'``) to set the wildcard policy (matching the builder "
                f"factories' ``all_params=`` / ``other_params=`` parameter)."
            )

        # Suggestion pool: same group's allowed keys + every short name
        # across all groups (helps the "wrong group, right name" case).
        suggestion_pool = set(allowed)
        for full_name in param_partition:
            suggestion_pool.add(_extract_short_name(full_name, {}))
            suggestion_pool.add(full_name)
        # A parameter written one level too high is the common case, and
        # "Unknown key 'alpha' ... Did you mean: alpha?", the message this
        # produced before: tells the reader to write exactly what they wrote.
        # Name the sub-block instead.
        owner = _subblock_owning(str(key), group, param_partition)
        if owner is not None and monolithic_agn_model is not None:
            # The nesting advice is a dead end here: a monolithic build refuses
            # sub-block keys on the next hop, so the reader would be sent from
            # one refusal to another. Say what this model does declare instead.
            raise ValueError(
                f"{key!r} is not a parameter of the monolithic AGN model "
                f"{monolithic_agn_model!r}, so writing it here would be silently "
                f"ignored. A monolithic model takes its own parameters flat at the "
                f"agn level and refuses sub-block keys, so there is no nesting that "
                f"would work. Either drop {key!r}, or switch to "
                f"agn={{'type': 'composable', ...}}, where {key!r} is owned by the "
                f"{owner.split('.', 1)[1]!r} sub-block."
            )
        if owner is not None:
            sub = owner.split(".", 1)[1]
            raise ValueError(
                f"{key!r} is a {owner!r} parameter, not a {group!r} one, so writing "
                f"it here would be silently ignored. Nest it: "
                f"{group}={{{sub!r}: {{{key!r}: ...}}}}."
                f"{cigale_spelling_hint(str(key))}"
            )
        # A retired parameter, in its short or full spelling, says what replaced it.
        from tengri.parameters.translate import _RETIRED_PARAM_HINTS

        for retired in (str(key), f"{group.split('.')[0].split('_')[0]}_{key}"):
            if retired in _RETIRED_PARAM_HINTS:
                raise ValueError(
                    f"Unknown key {key!r} in group {group!r}: {retired!r} is "
                    f"{_RETIRED_PARAM_HINTS[retired]}"
                )
        # Check if the unknown key is a citation key
        from tengri.citations.resolve import citation_key_hint

        suggestions = difflib.get_close_matches(str(key), list(suggestion_pool), n=2, cutoff=0.6)
        # A suggestion identical to the rejected key is noise, not help.
        suggestions = [s for s in suggestions if s != str(key)]
        # Filter out the internal '*' key from suggestions defensively.
        suggestions = [s for s in suggestions if s != WILDCARD_KEY]
        fallback = f"Did you mean: {', '.join(suggestions)}?" if suggestions else ""

        # keyword=None: this validates a dict *key* name, not a value assigned
        # via ``keyword=``, so citation_key_hint's "Use key='...'" remedy
        # would not parse as an instruction a caller could type (#2429 opus
        # review L6). valid_names=list(allowed), NOT suggestion_pool
        # (#2429 opus review round 2 item 6): suggestion_pool unions in
        # every short parameter name across ALL groups, for the broader
        # "wrong group, right name" did-you-mean case below -- using that
        # bloated pool here would report a citation key "valid here"
        # whenever it happened to resolve to some OTHER group's parameter
        # name. ``allowed`` is this group's own accepted key set, the true
        # site scope.
        hint = citation_key_hint(
            str(key),
            list(allowed),
            kind=f"key for group {group!r}",
            keyword=None,
            fallback=fallback,
            accepted_anywhere=_names_accepted_anywhere(),
        )
        if hint:
            hint = f" {hint}"

        # Display user-facing keys only (exclude internal WILDCARD_KEY '*').
        # Base set by default; a caller with type-specific structural keys
        # (currently only the top-level 'neb' dispatch) passes the resolved
        # type's actual union instead, so this list agrees with both the
        # validation above and the did-you-mean suggestion (#2220 I2).
        structural_source = (
            _GROUP_STRUCTURAL_KEYS.get(group, frozenset({"type"}))
            if displayed_structural_keys is None
            else displayed_structural_keys
        )
        displayed_keys = sorted({k for k in structural_source if k != WILDCARD_KEY})

        # Extract the type from the user dict to show accepted parameter names.
        # When no close match is found, display the type's accepted parameter
        # short names (or point to tengri.describe for large types).
        type_value = user_dict.get("type")
        param_hint = ""
        if not suggestions and type_value:
            # Extract parameter short names by filtering suggestion_pool (already
            # computed above) to exclude structural keys. Avoids re-deriving names.
            structural_keys_set = set(displayed_keys) | {WILDCARD_KEY}
            param_short_names = sorted(
                {s for s in suggestion_pool if s not in structural_keys_set}
            )
            if param_short_names:
                if len(param_short_names) > _PARAM_NAMES_LIST_THRESHOLD:
                    param_hint = (
                        f" Parameter names this type accepts: "
                        f"use tengri.describe('{type_value}') to list them."
                    )
                else:
                    param_hint = (
                        f" Parameter names this type accepts: {', '.join(param_short_names)}."
                    )

        raise ValueError(
            f"Unknown key {key!r} in group {group!r}.{hint} "
            f"Valid structural keys for this group are: "
            f"{displayed_keys}.{param_hint}{cigale_spelling_hint(str(key))}"
        )


def _subblock_owning(key: str, group: str, param_partition: dict[str, str]) -> str | None:
    """The ``group.sub`` block that declares ``key``, if one does.

    Parameters
    ----------
    key : str
        The rejected key, short or fully prefixed.
    group : str
        The group the key was written under.
    param_partition : dict
        Full parameter name -> owning group.

    Returns
    -------
    str or None
        ``"dust.emission"``-style owner, or ``None`` when no sub-block of
        ``group`` declares it.
    """
    for sub in _GROUP_STRUCTURAL_KEYS:
        if not sub.startswith(f"{group}."):
            continue
        if key in _short_names_for_group(sub, param_partition):
            return sub
    return None


def _build_agn_search_view(
    param_name: str, agn_dict: dict, group: str, *, wildcard_from: str | None = None
) -> dict:
    """Build the resolution view for one AGN parameter.

    AGN parameters live in a two-level nest: the top-level ``agn`` dict
    plus up to six sub-block dicts (``disc``/``torus``/``nlr``/``blr``/
    ``feii``/``atten``). To keep the API friendly, a shared parameter can be
    supplied at *either* level; the partition table records the canonical
    location, but a user who writes ``agn={'disc': {'agn_log_lbol': Uniform(...)}}``
    expects the value to take effect even though ``agn_log_lbol`` is nominally
    a shared (top-level) param.

    A SUB-BLOCK parameter, however, must be nested under its OWNING sub-block
    per the partition table. Writing a sub-block-owned parameter under a
    non-owning sub-block (one that consumes but does not own it) raises
    with guidance.

    This helper assembles a single dict the caller can pass to
    :func:`_resolve_value`:

    1. The canonical location for ``param_name`` (top level if
       ``group == "agn"``; the matching sub-block if ``group.startswith("agn.")``).
    2. Every sibling location that also carries an override for the same
       short name (with validation that the parameter is allowed there).

    If a parameter appears in more than one location with conflicting
    values, raise :class:`ValueError` to flag the ambiguity instead of
    silently picking one.

    Parameters
    ----------
    param_name : str
        Full parameter name (e.g. ``"agn_log_lbol"``).
    agn_dict : dict
        User's top-level ``agn`` dict.
    group : str
        Partition group for ``param_name`` (``"agn"`` for shared,
        ``"agn.<subblock>"`` for sub-block).

    Returns
    -------
    dict
        Search dict for :func:`_resolve_value`. The wildcard ``'*'``
        from the canonical location is preserved when present.

    Raises
    ------
    ValueError
        If a parameter is written under a non-owning sub-block.
    """
    if not isinstance(agn_dict, dict):
        return {}

    # The short name the resolver expects. Delegates to `_extract_short_name`
    # (rather than a local `agn_`-prefix strip) so the two always agree on the
    # spelling; pre-computed here so we can search every candidate dict by
    # either the short or the full name.
    short_name = _extract_short_name(param_name, {})

    # Canonical and sibling dicts to scan.
    canonical_subkey = group.replace("agn.", "") if group.startswith("agn.") else None
    canonical_dict = (
        agn_dict.get(canonical_subkey, {}) if canonical_subkey is not None else agn_dict
    )
    if not isinstance(canonical_dict, dict):
        canonical_dict = {}

    siblings = []
    if canonical_subkey is None:
        # Shared param: check every sub-block dict for a stray override.
        for k in _AGN_SUBBLOCK_KEYS:
            sub = agn_dict.get(k)
            if isinstance(sub, dict):
                siblings.append((k, sub))
    else:
        # Sub-block param: also check the top level and OTHER sub-blocks for
        # stray overrides. The top level is allowed (shared params can land there);
        # other sub-blocks are not allowed (a sub-block param belongs only in its owner).
        siblings.append(("<top>", agn_dict))
        # Check other sub-blocks for stray overrides (will be rejected if found)
        for k in _AGN_SUBBLOCK_KEYS:
            if k != canonical_subkey:
                sub = agn_dict.get(k)
                if isinstance(sub, dict):
                    siblings.append((k, sub))

    # Collect (location, value) for every place this param appears.
    hits = []
    for key in (short_name, param_name):
        if key in canonical_dict and key not in ("type", "*"):
            hits.append(("<canonical>", canonical_dict[key]))
            break
    for location, sub in siblings:
        for key in (short_name, param_name):
            if key in sub and key not in ("type", "*"):
                # VALIDATION: Check if this parameter is allowed in this sibling location.
                # RULE: Sub-block-owned parameters must be in their owner sub-block.
                # Shared parameters can go anywhere (top level or any sub-block).
                param_owner = _AGN_PARTITION.get(param_name, "agn")
                if location != "<top>" and location != "none":
                    # location is a sub-block name (e.g., "torus", "disc", "atten")
                    sibling_group = f"agn.{location}"
                    # Only reject if this is a sub-block-owned parameter in the wrong sub-block
                    if param_owner != "agn" and param_owner != sibling_group:
                        # Sub-block parameter in wrong sub-block
                        owner_subblock = param_owner.replace("agn.", "")
                        raise ValueError(
                            f"{key!r} is a {param_owner!r} parameter, not a "
                            f"{sibling_group!r} one. Nest it: "
                            f"agn={{{owner_subblock!r}: {{{key!r}: ...}}}}."
                            f"{cigale_spelling_hint(key)}"
                        )
                    # Otherwise: shared param in sub-block (OK) or right sub-block (OK)
                hits.append((location, sub[key]))
                break

    if len(hits) > 1:
        locs = ", ".join(h[0] for h in hits)
        raise ValueError(
            f"AGN parameter {param_name!r} is set in multiple locations ({locs}). "
            f"Set it in exactly one place: either the top-level ``agn`` dict "
            f"or one sub-block dict; to avoid ambiguity."
        )

    if not hits:
        # Nothing found anywhere; surface the canonical dict so its wildcard
        # ('*') applies. For a sub-block param whose sub-block carries no '*',
        # inherit the top-level agn '*' so a top-level ``agn={'*': FREE}``
        # governs sub-block params too. This is scoped downstream by
        # ``wildcard_active`` (block-scoped wildcard), so it frees only the
        # parameters the active blocks actually consume: e.g. ``agn_polar_ebv``
        # is partitioned to ``agn.atten`` but consumed by the SKIRTOR torus, so
        # a top-level wildcard must be able to reach it.
        if canonical_subkey is not None and "*" not in canonical_dict:
            # A cross-category companion (R36): the block that READS this name
            # governs it with its own wildcard while the owning category's
            # selected block does not read it. Consulted before the top-level
            # fallback, and only when the owner's own dict states no wildcard,
            # so an explicit disposition on the owner still wins.
            if wildcard_from is not None:
                claiming = agn_dict.get(wildcard_from)
                if isinstance(claiming, dict) and "*" in claiming:
                    merged = dict(canonical_dict)
                    merged["*"] = claiming["*"]
                    return merged
            if "*" in agn_dict:
                merged = dict(canonical_dict)
                merged["*"] = agn_dict["*"]
                return merged
        return canonical_dict

    # Single hit: return a synthetic dict carrying that one override
    # plus the wildcard from the canonical location (so '*': FREE inside
    # a sub-block still controls shared params landed via this view).
    # A sub-block wildcard takes precedence over the top-level one.
    _, found_val = hits[0]
    view: dict = {short_name: found_val}
    if "*" in canonical_dict:
        view["*"] = canonical_dict["*"]
    elif canonical_subkey is not None and "*" in agn_dict:
        view["*"] = agn_dict["*"]
    return view


def _validate_agn_top_type(top_type: str) -> None:
    """Refuse an ``agn['type']`` that is not an AGN model (R37).

    Parameters
    ----------
    top_type : str
        The non-composable value written for ``agn['type']``.

    Raises
    ------
    ConfigError
        Naming the composable form when the string is a registered block type
        (``'fritz'`` is a torus block, not a model), and the model menu with
        close matches otherwise.
    """
    from tengri.components.agn.blocks._protocol import AGN_BLOCKS
    from tengri.components.agn.unified import AGN_MODELS, monolithic_agn_model_names

    # 'none' is the grammar's universal off switch, not a model name -- neb,
    # shock, radio, xray, igm and both dust groups all take it, and agn is
    # named among them in _translate_dust's own comment. It is also a
    # registered type in all six composable categories, so without this the
    # block-name branch below claims it and answers "no AGN at all" with
    # agn={'type': 'composable', 'atten': {'type': 'none', ...}} -- a build
    # that HAS an AGN.
    valid = monolithic_agn_model_names() | set(AGN_MODELS) | {"none"}
    if top_type in valid:
        return

    categories = sorted(
        grammar_category
        for grammar_category, consumes_category in _AGN_CONSUMES_CATEGORY.items()
        if top_type in AGN_BLOCKS.get(consumes_category, {})
    )
    if categories:
        where = categories[0]
        plural = "" if len(categories) == 1 else f" (also registered under {categories[1:]})"
        raise ConfigError(
            f"agn['type']={top_type!r} is a composable {where} block, not an AGN "
            f"model{plural}. Select it per sub-block:\n"
            f"  agn={{'type': 'composable', {where!r}: {{'type': {top_type!r}, ...}}}}"
        )

    # keyword="type" (#2429 opus review round 2 item 2): a citation key
    # given here (e.g. 'buchner2024') gets the same recognition as every
    # other routed site -- previously this was the one top-level type
    # selector still difflib-only.
    hint = _hint_for_unknown_name("AGN model", top_type, sorted(valid), keyword="type")
    raise ConfigError(
        f"agn['type']={top_type!r} is not an AGN model.{hint} "
        f"Models: {sorted(valid)}. Composable block types are selected per "
        f"sub-block instead, e.g. agn={{'type': 'composable', "
        f"'torus': {{'type': 'skirtor'}}}}."
    )


def _translate_agn(agn_dict: dict, result: dict) -> None:
    """Translate agn group to AGN composable block selectors.

    Activates agn_model='composable' and sets per-block selectors
    (agn_disc_block, agn_torus_block, agn_nlr_block, agn_blr_block,
    agn_feii_block, agn_attenuation_block). Omitted blocks default to 'none'.

    A top-level ``'type'`` key picks a named non-composable AGN model
    (e.g. ``'richards2006'``, ``'kubota_done'``, ``'multicolor_agn'``),
    validated lazily by ``resolve_agn_model`` at predict time. When
    ``type='composable'`` (or absent), the sub-block selectors are honored.
    Mixing a non-composable ``type`` with sub-blocks is an error.

    The deprecated ``lines`` sub-block (which combined NLR and BLR) is
    expanded to independent ``nlr`` and ``blr`` sub-blocks via
    ``expand_lines_alias``, with a ``DeprecationWarning`` emitted.

    Parameters
    ----------
    agn_dict : dict
        User's agn group specification.
    result : dict
        Structural kwargs dict (modified in-place).

    Raises
    ------
    ValueError
        If unknown block type, unknown model type, or invalid block
        specification. Also raised if both ``lines`` and ``nlr``/``blr``
        are provided.
    """
    # R17 (Task 16): the retired agn_band_frac reaches its replacement from
    # wherever a pre-rename config wrote it, which is overwhelmingly the agn
    # top level (reproduction/prospect_r/01_prospect_r.py wrote it there), not
    # the torus sub-block the first interception covered.
    if _AGN_BAND_FRAC_KEYS & set(agn_dict):
        raise _agn_band_frac_rename_error(agn_dict.get("type"), placement="top")

    # R38: fracAGN is a top-level key. It drives the runner's cross-block
    # normalization stage, not one block's physics, so writing it inside a
    # sub-block reads as that block's parameter and is refused rather than
    # half-honored. Before this the four spellings behaved three ways there:
    # the builder honored 'ir_frac'/'agn_ir_frac' (a shared name resolves from
    # any sub-block) and silently dropped the two legacy ones, while the #2189
    # detector saw all four -- so a dropped key still narrowed agn_torus_frac
    # out of the torus wildcard, and the conflict guard, which reads
    # provenance, did not fire.
    for sub_name in (*_AGN_SUBBLOCK_KEYS, "lines"):
        sub_spec = agn_dict.get(sub_name)
        if not isinstance(sub_spec, dict):
            continue
        misplaced = sorted(_AGN_IR_FRAC_SPELLINGS & set(sub_spec))
        if misplaced:
            raise ValueError(
                f"agn[{sub_name!r}][{misplaced[0]!r}] is not a {sub_name} parameter: "
                f"fracAGN sets the AGN's share of the reprocessed infrared for the "
                f"whole model, at the runner's cross-block normalization stage, so "
                f"it is written once at the agn top level:\n"
                f"  agn={{'agn_ir_frac': ..., {sub_name!r}: {{...}}}}\n"
                f"Note that an active fracAGN overrides agn_torus_frac (#2189), so "
                f"the two cannot both be given explicitly."
            )

    # Top-level 'type' selects a monolithic AGN model when not 'composable'.
    # Previously this key was silently dropped and the model collapsed to
    # composable-with-all-none-blocks, which emits identically zero: a
    # silent-failure footgun (closes #417 second case).
    # R51 (#2214) / R81: normalize the 'off' synonym before anything else
    # reads it, via the one shared helper every off-switch group calls
    # (_normalize_off_switch) -- so both spellings are indistinguishable from
    # this point on, ahead of the R37 validator and the R42 'none' branch
    # below.
    top_type = _normalize_off_switch(agn_dict.get("type"))
    # CIGALE's lambda_fracAGN window for agn_ir_frac (#2662): structural, a build-time
    # tuple. Parsed before the type branches so a monolithic model carries it too and the
    # build refuses it there, instead of accepting and dropping the key.
    if "ir_frac_window" in agn_dict:
        result["agn_ir_frac_window"] = _parse_ir_frac_window(agn_dict["ir_frac_window"])

    if top_type is not None and top_type != "composable":
        # R37: validate the name HERE, before anything else reads it. It used
        # to be forwarded to ``agn_model`` unchecked, "validated lazily by
        # resolve_agn_model at predict time, where the available list is fully
        # populated (some models register late through plugins)" -- a rationale
        # that never held: ``resolve_agn_model`` consults ``AGN_MODELS`` only
        # for ``"composable"``, so a plugin registering any other name is
        # unreachable regardless. What the deferral bought was that
        # ``agn={'type': 'fritz'}`` and ``agn={'type': 'totally_bogus_xyz'}``
        # built identically and both died on the first ``predict_photometry``
        # with ``Unknown AGN model``; and a parameter written beside such a
        # type got the sub-block nesting advice, which is a dead end twice
        # over. Raising here also runs before key validation, so the reader is
        # told the real problem.
        _validate_agn_top_type(top_type)
        # R42: 'none' is the group's off switch, not a model name. R37
        # (e5d2b447c) exempted it from the validator above but still forwarded
        # it to ``agn_model``, where ``resolve_agn_model`` has no such model:
        # every ``agn={'type': 'none'}`` build parsed and then died at the
        # first ``predict_photometry`` with "Unknown AGN model 'none'".
        # Normalize onto the same off sentinel every other group uses -- leave
        # ``agn_model`` unset, which is what an omitted ``agn`` group carries
        # and what the component factory tests (``if agn_model is not None``).
        # The sub-block check is repeated here with its own message: the
        # shared one below calls the type a monolithic AGN model, which
        # 'none' is not, and returning without it would silently drop the
        # sub-blocks the caller wrote.
        if top_type == "none":
            switched_off = sorted(k for k in _AGN_SUBBLOCK_KEYS if k in agn_dict)
            if switched_off:
                raise ValueError(
                    f"agn={{'type': 'none'}} switches the AGN off entirely, but "
                    f"sub-block keys {switched_off} are also present -- switched off, "
                    f"they would be built by nothing and silently ignored. Drop "
                    f"'type': 'none' to build those blocks, or drop the sub-blocks."
                )
            return
        # Reject mixing a monolithic ``type`` with sub-block selectors;
        # the two surfaces are mutually exclusive.
        used_blocks = sorted(k for k in _AGN_SUBBLOCK_KEYS if k in agn_dict)
        if used_blocks:
            raise ValueError(
                f"agn['type']={top_type!r} selects a monolithic AGN model, "
                f"but sub-block keys {used_blocks} are also present. Drop "
                f"the sub-blocks, or remove 'type' and let the composable "
                f"runner use the per-block selectors."
            )
        # Forward the validated ``type`` to ``agn_model`` and skip the
        # block-selector plumbing.
        result["agn_model"] = top_type
        return

    # Activate composable model
    result["agn_model"] = "composable"

    # Handle deprecated `lines` sub-block: expand to independent nlr/blr
    # and emit a DeprecationWarning.
    agn_dict = dict(agn_dict)  # Shallow copy to avoid modifying the original
    if "lines" in agn_dict:
        lines_spec = agn_dict.pop("lines")
        # Check for conflicting specification: both lines and nlr/blr
        if isinstance(lines_spec, dict) and ("nlr" in agn_dict or "blr" in agn_dict):
            raise ValueError(
                "Cannot specify both deprecated 'lines' sub-block and "
                "the new 'nlr' and/or 'blr' sub-blocks. Use only 'nlr' "
                "and 'blr', or update your code to use the new grammar."
            )
        # Expand the deprecated lines type to (nlr_type, blr_type)
        if isinstance(lines_spec, dict):
            lines_type = lines_spec.get("type", "none")
            from tengri.components.agn.blocks._aliases import expand_lines_alias

            try:
                nlr_type, blr_type = expand_lines_alias(lines_type)
            except ValueError as e:
                raise ValueError(f"Invalid 'lines' type in agn dict: {e}") from e

            # Emit the deprecation warning
            warnings.warn(
                f"The AGN 'lines' slot is deprecated; use independent 'nlr' "
                f"and 'blr' slots. 'lines' type '{lines_type}' maps to "
                f"nlr='{nlr_type}', blr='{blr_type}'.",
                DeprecationWarning,
                stacklevel=2,
            )

            # Construct nlr and blr sub-blocks from the expanded types.
            # Carry over any wildcard and per-param overrides from lines.
            nlr_spec = {"type": nlr_type}
            blr_spec = {"type": blr_type}

            # Copy over wildcard and per-param overrides from lines_spec.
            # Heuristic: parameters with "blr" in the name go to blr only;
            # those with "nlr" go to nlr only; wildcard and other params
            # replicate to both.
            for key, val in lines_spec.items():
                if key == "type":
                    continue
                if key == "*":
                    # Wildcard applies to both sub-blocks
                    nlr_spec["*"] = val
                    blr_spec["*"] = val
                elif isinstance(key, str) and "blr" in key:
                    # BLR-specific parameter
                    blr_spec[key] = val
                elif isinstance(key, str) and "nlr" in key:
                    # NLR-specific parameter
                    nlr_spec[key] = val
                else:
                    # Ambiguous or shared: replicate to both
                    nlr_spec[key] = val
                    blr_spec[key] = val

            agn_dict["nlr"] = nlr_spec
            agn_dict["blr"] = blr_spec

    # Define the six canonical sub-blocks and their type validator sets
    block_specs = {
        "disc": _VALID_AGN_DISC_TYPES,
        "torus": _VALID_AGN_TORUS_TYPES,
        "nlr": _VALID_AGN_NLR_TYPES,
        "blr": _VALID_AGN_BLR_TYPES,
        "feii": _VALID_AGN_FEII_TYPES,
        "atten": _VALID_AGN_ATTEN_TYPES,
    }

    # Map sub-block names to their result kwargs (module-level: the round-trip
    # emitter reads the same table, so the two directions cannot drift).
    block_to_kwarg = _AGN_BLOCK_TO_KWARG

    # Process each sub-block
    for block_name, valid_types in block_specs.items():
        if block_name not in agn_dict:
            # Not specified: default to 'none'
            result[block_to_kwarg[block_name]] = "none"
            continue

        block_spec = agn_dict[block_name]
        if not isinstance(block_spec, dict):
            # Malformed: skip or raise
            raise ValueError(
                f"agn['{block_name}'] must be a dict with 'type' and optional parameters, "
                f"got {type(block_spec).__name__}."
            )

        # R17 (Task 16): agn_band_frac is a retired legacy key -- SKIRTORTorus's
        # former, single-consumer name for the SAME covering-fraction quantity
        # every other composable torus block (and, since R17, SKIRTORTorus
        # itself) calls agn_torus_frac. Intercept BOTH spellings a caller might
        # still write (the short key 'band_frac' and the full 'agn_band_frac')
        # before the generic per-parameter key resolver reaches them: since
        # neither is a declared parameter any more, that resolver's difflib
        # suggestion does not reliably land on 'torus_frac' (edit distance
        # between "band_frac" and "torus_frac" is large), so a caller updating
        # old code would see a generic "unknown key" with the wrong suggestion
        # rather than the one-message redirect this raises instead.
        if block_name == "torus" and _AGN_BAND_FRAC_KEYS & set(block_spec):
            raise _agn_band_frac_rename_error("composable", placement="torus")

        # Special handling for atten: 'law' key selects smc_prevot via DUST_LAWS,
        # while 'type' selects genuine attenuation models (polar_dust, grahsp_biatten, etc)
        block_type = None
        if block_name == "atten":
            law_key = block_spec.get("law")
            type_key = block_spec.get("type")

            # Check for conflicting law and type keys
            if law_key is not None and type_key is not None:
                raise ValueError(
                    "agn['atten'] cannot specify both 'law' and 'type' keys. "
                    "Use 'law' for DUST_LAWS curves (e.g. law='prevot_smc') or "
                    "'type' for genuine attenuation models (e.g. type='polar_dust')."
                )

            # Reject old law-as-type spelling: type='smc_prevot'
            if type_key in _AGN_ATTEN_LAW_TYPES:
                # Task 16 (item 9, F8): both spellings a caller might try must
                # reach the working form in ONE message. Before this,
                # type='prevot_smc' (reversed word order) fell through to the
                # generic "Unknown type" check below, which difflib-suggested
                # 'smc_prevot' -- itself ALSO refused by this very check, a
                # second hop to the same destination. Intercepting both here
                # means either spelling reaches the fix directly.
                law_name = _AGN_ATTEN_LAW_TYPES[type_key]
                raise ValueError(
                    f"agn['atten'] type={type_key!r} is no longer supported. "
                    "Use the new form with law key instead:\n"
                    f"  agn={{'atten': {{'law': {law_name!r}, 'ebv': Uniform(...)}}}}\n"
                    f"{law_name!r} is the only law this block implements -- it applies "
                    "that curve unconditionally, so the rename is a spelling change, "
                    "not a new choice. 'ebv' (the short spelling of agn_ebv) is the "
                    "E(B-V) parameter for the attenuation stage."
                )

            if law_key is not None:
                # Validate against the laws the block IMPLEMENTS, not against
                # every name in DUST_LAWS. The old check accepted all 22 and
                # mapped them to the same single-curve block, so a user who
                # selected Calzetti silently got Prevot SMC (#2012). Same policy
                # as `foreground`, which has the same single-curve limitation
                # and has always refused the laws it does not wire.
                if law_key not in _VALID_AGN_ATTEN_LAWS:
                    from tengri.components.dust.laws._registry import DUST_LAWS

                    valid = sorted(_VALID_AGN_ATTEN_LAWS)
                    detail = (
                        f"'{law_key}' is a real attenuation law, but the AGN "
                        f"attenuation stage does not implement it"
                        if law_key in DUST_LAWS
                        else f"Unknown dust law '{law_key}'"
                    )
                    # kind="agn['atten'] law", not "dust law" (#2429 opus
                    # review round 3 item 1): `valid` here is this block's
                    # own restricted set (just prevot_smc), so "not a valid
                    # dust law" was false when the resolved name (e.g.
                    # power_law) IS a real dust law -- just not one this
                    # block implements.
                    hint = _hint_for_unknown_name(
                        "agn['atten'] law", law_key, valid, keyword="law"
                    )
                    raise ValueError(
                        f"{detail}.{hint}\n"
                        f"Valid agn['atten'] laws: {valid}.\n"
                        f"The block applies the Prevot SMC curve unconditionally, so "
                        f"accepting another name would silently substitute this one. "
                        f"For a different AGN attenuation curve, use "
                        f"agn={{'atten': {{'type': 'polar_dust', 'polar_ebv': 0.1}}}} "
                        f"to apply polar dust extinction (using Pei 1992 SMC curve)."
                    )
                block_type = _agn_sub_block_type(block_name, block_spec)
            else:
                block_type = type_key

        else:
            block_type = block_spec.get("type")

        if block_type is None:
            # Assume 'none' if no type/law given
            result[block_to_kwarg[block_name]] = "none"
            continue

        # Validate type
        if block_type not in valid_types:
            # Special case for atten (#2420): if a difflib suggestion is a
            # law-wrapped type (e.g. smc_prevot), rewrite it to the law form
            # the block actually accepts (law='prevot_smc') instead of
            # routing the user through a type that would itself be refused
            # with "no longer supported".
            suggestion_rewrite = (
                {
                    law_type: f"law={law_name!r}"
                    for law_type, law_name in _AGN_ATTEN_LAW_TYPES.items()
                }
                if block_name == "atten"
                else None
            )
            raise _unknown_name_error(
                f"agn_{block_name}_block type",
                block_type,
                valid_types,
                keyword="type",
                suggestion_rewrite=suggestion_rewrite,
            )

        result[block_to_kwarg[block_name]] = block_type
        if block_name == "atten" and "polar_law" in block_spec:
            if block_type != "polar_dust":
                raise ValueError(
                    f"agn['atten']['polar_law'] sets the polar-dust extinction curve, but "
                    f"the attenuation block is {block_type!r}; select "
                    f"type='polar_dust' or drop 'polar_law'."
                )
            result["agn_polar_law"] = _check_polar_law(block_spec["polar_law"], "agn['atten']")

    # Polar-dust extinction law (``agn['polar_law']``, or ``agn['atten']['polar_law']``):
    # a static string, menu single-sourced from POLAR_LAWS.
    if "polar_law" in agn_dict:
        _law = _check_polar_law(agn_dict["polar_law"], "agn")
        if result.get("agn_polar_law", _law) != _law:
            raise ValueError(
                f"agn['polar_law']={_law!r} and agn['atten']['polar_law']="
                f"{result['agn_polar_law']!r} disagree; give the law once."
            )
        result["agn_polar_law"] = _law

    # Cross-block normalization policy (``agn['norm']``): menu single-sourced
    # from AGN_NORM_POLICIES so the grammar can't drift from the runner (#556).
    if "norm" in agn_dict:
        from tengri.components.agn.blocks import AGN_NORM_POLICIES

        _norm = agn_dict["norm"]
        if _norm not in AGN_NORM_POLICIES:
            raise ValueError(f"Unknown agn['norm']={_norm!r}. Valid: {sorted(AGN_NORM_POLICIES)}")
        result["agn_norm"] = _norm

    # Node grids of the composable AGN band table (``agn['axis_grids']``): ``{parameter name:
    # node values}`` for free AGN parameters. Parameters validates the container; the nodes are
    # checked against the priors when WavePrecomp builds the table.
    if "axis_grids" in agn_dict:
        result["agn_axis_grids"] = agn_dict["axis_grids"]


def _parse_ir_frac_window(value: object) -> tuple[float, float]:
    """Resolve ``agn['ir_frac_window']`` to ``(lambda_min_um, lambda_max_um)`` (#2662).

    Accepts a pair ``(lambda_min_um, lambda_max_um)`` or CIGALE's string ``'5/20'``, which
    is the same option. ``(0, 0)`` is the total-dust case; ``lambda_min == lambda_max != 0``
    is monochromatic.

    Parameters
    ----------
    value : object
        The pair of micrometer wavelengths, or the ``'min/max'`` string.

    Returns
    -------
    tuple of float
        ``(lambda_min_um, lambda_max_um)``.

    Raises
    ------
    ParameterError
        If the value is not a pair of numbers, ``lambda_min`` is negative, or
        ``lambda_min`` exceeds ``lambda_max``.
    """
    if isinstance(value, str):
        parts = value.split("/")
        if len(parts) != 2:
            raise ParameterError(
                f"agn['ir_frac_window'] string {value!r} must read 'lambda_min/lambda_max' "
                "in micrometers, e.g. '5/20'."
            )
        try:
            lo, hi = float(parts[0]), float(parts[1])
        except ValueError as exc:
            raise ParameterError(
                f"agn['ir_frac_window'] string {value!r} holds a non-numeric wavelength."
            ) from exc
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        try:
            lo, hi = float(value[0]), float(value[1])
        except (TypeError, ValueError) as exc:
            raise ParameterError(
                "agn['ir_frac_window'] must be a pair of wavelengths in micrometers, "
                f"got {value!r}."
            ) from exc
    else:
        raise ParameterError(
            "agn['ir_frac_window'] must be (lambda_min_um, lambda_max_um) or CIGALE's "
            f"'min/max' string, got {value!r}."
        )
    if lo < 0.0:
        raise ParameterError(
            f"agn['ir_frac_window'] lambda_min = {lo} um is negative; a window starts at 0 "
            "or later."
        )
    if lo > hi:
        raise ParameterError(
            f"agn['ir_frac_window'] lambda_min = {lo} um exceeds lambda_max = {hi} um."
        )
    return (lo, hi)


def _check_polar_law(law: object, where: str) -> str:
    """Validate a polar-dust extinction law name; raise naming the valid laws.

    Parameters
    ----------
    law : object
        The value written for ``polar_law``.
    where : str
        The grammar spelling it was found under, for the message.

    Returns
    -------
    str
        The validated law name.
    """
    from tengri.components.agn.polar_dust import POLAR_LAWS

    if law not in POLAR_LAWS:
        raise ValueError(
            f"Unknown {where}['polar_law']={law!r}. Valid polar-dust extinction laws: "
            f"{list(POLAR_LAWS)} ('smc' = Pei 1992 SMC Bar, the default)."
        )
    return str(law)


def _partition_by_group(
    all_param_names: list[str],
    dust_emission_active: bool,
    *,
    met_group: str = "sfh",
    agn_flat: bool = False,
) -> dict[str, str]:
    """Partition parameter names by their owning group.

    Returns a dict: param_name -> group_name. For sub-groups, group_name
    includes a dot (e.g., "dust.emission").

    Parameters
    ----------
    all_param_names : list[str]
        All declared parameter names from the structural Parameters.
    dust_emission_active : bool
        If True, dust_emission params belong to "dust.emission"; else ignored.
    met_group : str, optional
        Group that ``met_*`` parameters belong to.
    agn_flat : bool, optional
        Route every ``agn_*`` parameter to a flat ``"agn"`` group instead of
        its ``agn.<block>`` sub-block. Set by the round-trip emitter when a
        *monolithic* AGN model is selected: ``_translate_agn`` raises on a
        non-composable ``agn['type']`` that appears alongside sub-block keys,
        so a nested emission would be a dict the grammar refuses to read back.
        Flat per-parameter keys are accepted there, and the short names are
        unaffected (both forms strip only the ``agn_`` prefix).

    Returns
    -------
    dict[str, str]
        Mapping from param name to owning group.
    """
    partition = {}

    for name in all_param_names:
        if _is_top_level_setting(name):
            partition[name] = "_toplevel"
        elif name.startswith("agn_"):
            if agn_flat:
                partition[name] = "agn"
                continue
            partition[name] = _agn_param_group(name)
        elif name.startswith("xray_"):
            partition[name] = "xray"
        elif name in _RADIO_SF_PARAM_NAMES:
            # Model-specific FIRRC evolution coefficients live in the radio.sf
            # sub-block (radio={'sf': {...}}).
            partition[name] = "radio.sf"
        elif name in _RADIO_AGN_PARAM_NAMES:
            # AGN radio loudness / power-law / DPL knobs live in radio.agn.
            partition[name] = "radio.agn"
        elif name.startswith("radio_"):
            partition[name] = "radio"
        elif name.startswith("dla_"):
            partition[name] = "igm.dla"
        elif name.startswith("igm_"):
            partition[name] = "igm"
        elif name.startswith("neb_") or name.startswith("ionspec_") or name.startswith("gas_log"):
            partition[name] = "neb"
        elif name.startswith("shock_"):
            partition[name] = "shock"
        elif name.startswith("agb_dust_"):
            partition[name] = "agb_dust"
        elif name.startswith("mol_h2_"):
            partition[name] = "molecular.h2"
        elif dust_emission_active and name in _DUST_EMISSION_PARAM_NAMES:
            partition[name] = "dust_emission"
        elif name.startswith("dust_"):
            partition[name] = "dust_attenuation"
        elif name.startswith(("met_", "chem_")):
            partition[name] = met_group
        elif name.startswith("sfh_"):
            partition[name] = "sfh"
        else:
            # _structural (settings like mean_sfh_type, dust_model, etc.)
            partition[name] = "_structural"

    return partition


def _override_key_for(param_name: str, group_dict: dict, *, warn: bool = True) -> str | None:
    """The key in ``group_dict`` that overrides ``param_name``, or None.

    Parameters
    ----------
    param_name : str
        Full parameter name (``sfh_dpl_alpha``).
    group_dict : dict
        The user's group dict.
    warn : bool, optional
        Emit the once-per-name deprecation warning when the match is a legacy
        spelling. Default True. Pass False from a *validator* that only reads
        the dict, so a build does not warn twice for one key.

    Returns
    -------
    str or None
        The matching key, in the grammar's own order of precedence: the short
        form (``logU``), then the full-prefixed form (``neb_logU``), then each
        legacy alias in both spellings.

    Notes
    -----
    Both spellings are accepted because :func:`_short_names_for_group` admits
    both, so silently dropping the full-prefixed form here would be a footgun
    (#424). A renamed parameter also invalidates its *short* key: after
    ``agn_frac`` became ``agn_lum_ratio``, ``agn={'frac': 0.5}`` read as
    "Unknown key" (#1296), so legacy spellings resolve too.

    Factored out so that every reader of a group dict resolves the same key.
    A guard that reads only one spelling is a guard with a documented bypass:
    #2184's quench-ordering check shipped reading only the short form and was
    silent on the full-name spelling of the very crossing it exists to refuse.
    """
    short_name = _extract_short_name(param_name, group_dict)
    if short_name in group_dict:
        return short_name
    if param_name != short_name and param_name in group_dict:
        return param_name

    from tengri.parameters._aliases import _warn_once_if_legacy, legacy_names_for

    for legacy_full in legacy_names_for(param_name):
        legacy_short = _extract_short_name(legacy_full, group_dict)
        for candidate in (legacy_short, legacy_full):
            if candidate in group_dict:
                if warn:
                    _warn_once_if_legacy(candidate, short_name)
                return candidate
    return None


def _dust_group_accepted_keys() -> frozenset[str]:
    """Build the set of accepted dust_attenuation group keys for normalization.

    Includes structural keys and the short forms of all declared dust parameters.
    This is used by normalize_dust_group_keys to decide which dust_* keys should
    be stripped to their short forms.

    Returns
    -------
    frozenset of str
        All accepted key names (stems and structural keys).
    """
    from tengri.components.dust import _params

    structural = _GROUP_STRUCTURAL_KEYS["dust_attenuation"]
    # Gather the short forms of all dust attenuation parameters
    param_short_forms = frozenset()
    for param_tuple in [
        _params.ATTENUATION_PARAMS,
        _params.SINGLE_COMPONENT_PARAMS,
        _params.TAUV_MU_PARAMS,
    ]:
        param_short_forms |= frozenset(
            param.name[len("dust_") :] if param.name.startswith("dust_") else param.name
            for param in param_tuple
        )
    return structural | param_short_forms


def _age_binned_param_names(
    screens: tuple, *, own: bool = False, law_neb: str | None = None
) -> frozenset[str]:
    """Short + full per-screen key names for ``dust_attenuation={'type': 'age_binned'}``.

    One ``tau_i``/``dust_tau_i`` pair per screen, plus one
    ``<lawparam>_i``/``dust_<lawparam>_i`` pair for every shape parameter that
    screen's own law declares (narrowed via
    ``tengri.components.dust.laws._registry.law_kwarg_names``, excluding
    ``redshift``, which is threaded automatically rather than being a
    per-screen user key).

    Parameters
    ----------
    screens : tuple of (str, float or None, float or None)
        The validated screen tuple
        (:func:`tengri.components.dust.age_binned.validate_screens`), e.g.
        ``structural_params.dust_screens``.
    own : bool, optional
        ``nebular_screen='own'``: also admit ``tau_neb`` and, with an explicit
        ``law_neb``, that law's ``<shape>_neb`` keys.
    law_neb : str or None, optional
        The own screen's explicit law.

    Returns
    -------
    frozenset of str
        Both spellings (short and ``dust_``-prefixed) of every per-screen key
        this screen count declares. Empty if ``screens`` is empty (nothing to
        validate yet -- :func:`_translate_age_binned` has already raised in
        that case by the time this runs).
    """
    from tengri.components.dust.laws._registry import law_kwarg_names

    names: set[str] = set()
    for i, (law, _lo, _hi) in enumerate(screens):
        names.add(f"tau_{i}")
        names.add(f"dust_tau_{i}")
        for law_kw in law_kwarg_names(law):
            if law_kw == "redshift":
                continue
            short_stem = full_to_short(law_kw)
            names.add(f"{short_stem}_{i}")
            names.add(f"{law_kw}_{i}")
    if own:
        names.update(("tau_neb", "dust_tau_neb"))
        for law_kw in law_kwarg_names(law_neb) if law_neb is not None else ():
            if law_kw != "redshift":
                names.update((f"{full_to_short(law_kw)}_neb", f"{law_kw}_neb"))
    return frozenset(names)


def _refuse_string_value(param_name: str, key: str, val: object) -> None:
    """Raise when a group gives a string to a registry parameter, all of which are numbers."""
    value = val._value if isinstance(val, Fixed) else val
    if not isinstance(value, str):
        return
    raise ParameterError(
        f"{key!r}: {param_name!r} takes a number or a prior, got the string {value!r}. "
        f"A group cannot tie one parameter to another; only the flat form "
        f"Parameters({param_name}='<other parameter>') can."
    )


def _resolve_value(
    param_name: str,
    group_dict: dict,
    registry_default: Distribution,
    *,
    wildcard_active: bool = True,
) -> tuple[Distribution, str]:
    """Resolve the final distribution for a single parameter.

    Checks (in order):
    1. Per-parameter override in group_dict (including bare values)
    2. Wildcard '*' (FREE or Fixed(DEFAULT))
    3. Registry default

    ``wildcard_active`` (keyword-only, default ``True``) gates the
    wildcard-``FREE`` branch only. When ``False`` a ``'*': FREE`` is treated
    as ``'*': Fixed(DEFAULT)`` for *this* parameter: used by the AGN group so a group
    wildcard frees only the parameters the active disc/torus/nlr/blr/feii/atten
    blocks actually consume, not the full declared superset (which would
    otherwise create unconstrained no-op nuisance dimensions). An *explicit*
    per-parameter ``FREE`` is handled earlier and is never gated, so the user
    can always force a specific parameter free.

    Parameters
    ----------
    param_name : str
        Full parameter name (e.g., 'sfh_dpl_alpha').
    group_dict : dict
        The user's group dict (e.g., sfh[...]).
    registry_default : Distribution
        The registry's default prior/value for this param.

    Returns
    -------
    distribution : Distribution
        The resolved distribution (or Fixed wrapper).
    provenance : str
        Tag describing why this resolution was chosen. One of:
        ``"user_prior"``, ``"user_fixed"``, ``"user_free"``,
        ``"wildcard_free"``, ``"wildcard_fixed"``, ``"registry_default"``.

    Raises
    ------
    ValueError
        If a parameter name in group_dict is unknown for this group.
    """
    short_name = _extract_short_name(param_name, group_dict)
    override_key = _override_key_for(param_name, group_dict)

    # Check for per-param override
    if override_key is not None:
        val = group_dict[override_key]

        # Validate that this key is actually a parameter (not 'type', '*', etc.)
        structural_keys = {
            "type",
            "*",
            "law_bc",
            "law_diff",
            "law_neb",
            "emission",
            "patchy",
            "dla",
            *per_screen_keys(),
            "lyman_cutoff",
            "lyc_reprocessed_by",
            "lyc_in_energy_balance",
            "lyc_escape_geometry",
            "age_mixture",
            "t_birth_yr",
            "transition_width_dex",
        }
        # A per-screen shape key (``slope_bc``, ``Rv_neb``, ...) carrying
        # ``FREE``, bare ``DEFAULT``, or a ``Distribution`` (``Fixed(...)``
        # included) is a live, declared ``dust_<stem>_<screen>`` parameter
        # (#2428): fall through to ordinary per-parameter resolution below --
        # the FREE/DEFAULT/Distribution branches there are what actually
        # expand FREE on the declared ``free_prior``, resolve
        # ``Fixed(DEFAULT)`` to the registry default, and raise on a bare
        # ``DEFAULT`` -- instead of collapsing it to the registry default
        # here, before any of that runs. A plain number keeps routing through
        # the static ``dust_law_overrides`` config path built by
        # ``_translate_dust_attenuation`` untouched. Every other structural
        # key (``type``, ``law_bc``, ...) is never FREE/DEFAULT/a
        # ``Distribution``, so this narrowing changes nothing for them.
        if override_key in structural_keys and not (
            override_key in per_screen_keys()
            and (val is FREE or val is DEFAULT or isinstance(val, Distribution))
        ):
            # A plain-number per-screen value (the ONLY way this branch is
            # reached for one -- FREE/DEFAULT/Distribution bypass it above,
            # and a non-numeric junk value already raised in
            # ``_translate_dust_attenuation``, before this ever runs) was
            # ALSO seeded into Pass 1's structural kwargs as ``Fixed(value)``
            # by that same function (#2428): ``registry_default`` here
            # (read off ``structural_params``, not the registry) already IS
            # that user-given value, so tag it "user_fixed" -- the same
            # provenance the ``Fixed(v)``/``Uniform(...)`` spellings of this
            # key get two branches down -- not the misleading
            # "registry_default" an actually-untouched parameter would carry.
            # Before this, ``get_fixed_values()``/``summary()`` showed the
            # right VALUE (Pass 1's seed) tagged with the wrong PROVENANCE.
            if override_key in per_screen_keys():
                return registry_default, "user_fixed"
            return registry_default, "registry_default"

        _refuse_string_value(param_name, override_key, val)
        if val is DEFAULT:
            raise _bare_default_error(param_name)
        if val is FREE:
            # An explicit, per-parameter FREE must be honored or refused --
            # never silently pinned (#2187 follow-up). Some parameters
            # deliberately declare no free prior (e.g. ``met_alpha_fe``: a
            # wildcard cannot know whether the loaded SSP grid even carries
            # an alpha-enhanced axis), so a request that cannot be honored is
            # a configuration error, not a bug in the parameter -- the
            # message reads as "pass an explicit prior", never as "this is
            # broken".
            expanded = _expand_free(param_name, registry_default)
            check_free_gyr_alias(param_name, FREE)
            if expanded.is_fixed:
                raise ParameterError(
                    f"{short_name!r}: FREE cannot be honored -- {param_name!r} "
                    f"has no declared free prior (its registry default is "
                    f"Fixed({expanded.value!r})). Pass an explicit prior "
                    f"instead, e.g. {short_name}: Uniform(lo, hi)."
                )
            return expanded, "user_free"
        elif _is_default_fixed(val):
            # Fixed(DEFAULT) converts the registry default to Fixed at its
            # canonical-table value (#412) -- the same resolver every other
            # path through this function uses, never a second one.
            if registry_default.is_fixed:
                return registry_default, "user_fixed"
            else:
                return (
                    Fixed(_default_fixed_value(param_name, registry_default)),
                    "user_fixed",
                )
        elif isinstance(val, Distribution):
            # Explicit distribution: use as-is
            tag = "user_fixed" if val.is_fixed else "user_prior"
            return val, tag
        else:
            # Bare value: wrap in Fixed
            return Fixed(val), "user_fixed"

    # Check for wildcard
    if "*" in group_dict:
        wildcard = group_dict["*"]
        if wildcard is FREE:
            if wildcard_active:
                return _expand_free(param_name, registry_default), "wildcard_free"
            # Param is not consumed by the active block selection. A wildcard
            # FREE here would create an unconstrained no-op nuisance dimension,
            # so collapse it to its fixed default instead (block-scoped
            # wildcard). The param stays declared (no missing keys): it is
            # simply held fixed.
            if registry_default.is_fixed:
                return registry_default, "wildcard_fixed_inactive"
            return (
                Fixed(_default_fixed_value(param_name, registry_default)),
                "wildcard_fixed_inactive",
            )
        elif _is_default_fixed(wildcard):
            if registry_default.is_fixed:
                return registry_default, "wildcard_fixed"
            else:
                return (
                    Fixed(_default_fixed_value(param_name, registry_default)),
                    "wildcard_fixed",
                )
        elif wildcard is DEFAULT:
            raise _bare_default_error(param_name)
        elif isinstance(wildcard, Fixed):
            # A concrete Fixed(v) (v != DEFAULT) cannot be the wildcard: one
            # literal value cannot apply across different parameters -- give
            # each parameter its own entry instead.
            raise ValueError(
                f"The 'all_params' wildcard (or its synonym 'other_params') must be "
                f"FREE or Fixed(DEFAULT), got {wildcard!r}. A concrete Fixed(v) "
                f"cannot be the wildcard because one literal value cannot apply "
                f"across different parameters; give each parameter its own entry, "
                f"e.g. {{'{short_name}': {wildcard!r}, ...}}."
            )
        else:
            # Bad wildcard value: only FREE or Fixed(DEFAULT) are accepted in
            # the wildcard slot ('all_params', or its synonym 'other_params').
            raise ValueError(
                f"The 'all_params' wildcard must be FREE or Fixed(DEFAULT) "
                f"(the sentinels/distribution exported from tengri), got {wildcard!r}. "
                f"Did you mean ``'all_params': FREE`` or ``'all_params': Fixed(DEFAULT)``? "
                f"Note: string 'free'/'fixed' is not accepted; use the sentinel."
            )

    # No override, no wildcard: fall through to registry default (auto-fixed)
    if registry_default.is_fixed:
        return registry_default, "registry_default"
    else:
        return (
            Fixed(_default_fixed_value(param_name, registry_default)),
            "registry_default",
        )


@lru_cache(maxsize=8)
def _sfh_type_prefixes(_registry_keys: frozenset[str]) -> tuple[str, ...]:
    """Public ``sfh_<type>_`` prefixes declared by the SFH registry, longest first.

    A type's public prefix is not always one token: ``declining_exp``,
    ``snorm_burst``, ``tsnorm_burst``, ``delayed_bq``, ``top_hat`` and
    ``gaussian_burst`` all spell theirs with two or three. A prefix qualifies
    only when *every* parameter the spec declares starts with it, which is what
    keeps ``field`` at ``sfh_field_`` (giving ``psd_sigma``) instead of the
    longest common prefix of its two parameters, ``sfh_field_psd_``.

    Longest-first ordering resolves the nesting pairs: ``sfh_snorm_burst_``
    must win over ``sfh_snorm_``, and ``sfh_delayed_bq_`` over ``sfh_delayed_``.

    Parameters
    ----------
    _registry_keys : frozenset of str
        Snapshot of ``SFH_REGISTRY`` keys. Only a cache key -- passing it makes
        a plugin registering a new SFH type invalidate the memo rather than
        being shadowed by a stale one.

    Returns
    -------
    tuple of str
        Candidate prefixes, longest first.
    """
    from tengri.components.stellar.sfh.registry import SFH_REGISTRY

    prefixes = set()
    for type_name, spec in SFH_REGISTRY.items():
        params = tuple(getattr(spec, "params", ()) or ())
        if not params:
            continue
        candidate = f"sfh_{type_name}_"
        if all(p.startswith(candidate) for p in params):
            prefixes.add(candidate)
    return tuple(sorted(prefixes, key=len, reverse=True))


def _short_name_keeping_repeat_ordinal(prefix: str, tail: str) -> str:
    """Short name for ``prefix + tail``, keeping a repeated member's ordinal.

    A composition may list one type twice (``sfh={'type': ['norm', 'norm']}``);
    ``resolve_sfh`` then numbers the second instance's public parameters,
    ``sfh_norm_log_total_mass`` beside ``sfh_norm_2_log_total_mass``. Stripping
    the whole prefix from both would hand them the same short key, so the
    numbered one keeps its type token and ordinal: ``norm_2_log_total_mass``.
    That is the one place duplicate-type naming reaches the short-name rule.

    Parameters
    ----------
    prefix : str
        The matched ``sfh_<type>_`` prefix, e.g. ``"sfh_norm_"``.
    tail : str
        What follows it, e.g. ``"log_total_mass"`` or ``"2_log_total_mass"``.

    Returns
    -------
    str
        ``tail`` for a first (unnumbered) instance, ``"<type>_" + tail`` when
        ``tail`` opens with an ordinal. No registered parameter's short name
        starts with a digit token, so this never fires on an ordinary name.
    """
    head, sep, _rest = tail.partition("_")
    if sep and head.isdigit():
        return prefix[4:] + tail  # drop 'sfh_', keep '<type>_<k>_<short>'
    return tail


def _strip_sfh_prefix(full_param_name: str) -> str:
    """Drop the whole ``sfh_<type>_`` prefix from an SFH parameter name.

    Splitting at the first underscore after ``sfh_`` -- what this did before --
    is right only for the single-token abbreviations (``sfh_dpl_``,
    ``sfh_dir_``, ``sfh_cont_``, ``sfh_cexp_``, ...). For a multi-token public
    prefix it left a fragment of the type name welded to the short key, so
    ``sfh_declining_exp_tau_gyr`` resolved to ``'exp_tau_gyr'`` and the
    documented ``'tau_gyr'`` was rejected as an unknown key.

    Registry-declared prefixes are tried first (longest match wins); the
    first-underscore split remains the fallback for the abbreviations, whose
    prefix is not derivable from the type name.

    Parameters
    ----------
    full_param_name : str
        Fully-prefixed SFH parameter name, e.g. ``"sfh_snorm_burst_burst_sfr"``.

    Returns
    -------
    str
        The short name, e.g. ``"burst_sfr"``.
    """
    try:
        from tengri.components.stellar.sfh.registry import SFH_REGISTRY

        prefixes = _sfh_type_prefixes(frozenset(SFH_REGISTRY))
    except ImportError:  # pragma: no cover - registry always importable in practice
        prefixes = ()

    for prefix in prefixes:
        if full_param_name.startswith(prefix) and len(full_param_name) > len(prefix):
            return _short_name_keeping_repeat_ordinal(prefix, full_param_name[len(prefix) :])

    rest = full_param_name[4:]  # Remove 'sfh_'
    parts = rest.split("_", 1)
    if len(parts) != 2:
        return rest
    return _short_name_keeping_repeat_ordinal(f"sfh_{parts[0]}_", parts[1])


def _extract_short_name(full_param_name: str, group_dict: dict) -> str:
    """Extract short parameter name by removing group prefix.

    E.g., 'sfh_dpl_alpha' -> 'alpha' (for sfh group). The SFH prefix is the
    type's whole public prefix, however many tokens it spells:
    'sfh_snorm_burst_burst_sfr' -> 'burst_sfr' (see :func:`_strip_sfh_prefix`).
    Handles nested sub-keys: dust.emission params, AGN sub-blocks.
    For SFH composition with ambiguous short names, checks if user
    provided a full-prefix name.

    Parameters
    ----------
    full_param_name : str
        Full parameter name.
    group_dict : dict
        The group dict (to check for full-prefix overrides and short-name ambiguities).

    Returns
    -------
    str
        The short name (or full prefixed name if provided by user).

    Raises
    ------
    ValueError
        If a short name is ambiguous in SFH composition.
    """
    # For SFH composition: check if user provided a full-prefix name
    # If so, prefer that. Otherwise, extract the short name and check for ambiguity.
    if full_param_name.startswith("sfh_"):
        # Strip the whole ``sfh_<type>_`` prefix, not just the first token
        # after ``sfh_`` (see :func:`_strip_sfh_prefix`).
        short = _strip_sfh_prefix(full_param_name)
        # Check if user provided the full param name
        if full_param_name in group_dict:
            return full_param_name
        # Check for short name in composition
        # (If mean_sfh_type is a list, we need to check all types)
        if short in group_dict:
            # User provided the short name; check for ambiguity
            # A short name is ambiguous if it exists in multiple composition types
            sfh_type = group_dict.get("type")
            if isinstance(sfh_type, list):
                # Multiple types in composition; ambiguity possible
                # For now, defer to Parameters validation
                pass
            return short
        # Extract short name as usual
        return short
    elif full_param_name.startswith("met_"):
        return full_param_name[4:]
    elif full_param_name.startswith(("chem_", "dust_")):
        return full_param_name[5:]
    elif full_param_name.startswith("neb_"):
        return full_param_name[4:]
    elif full_param_name.startswith("shock_"):
        return full_param_name[6:]
    elif full_param_name.startswith("mol_h2_"):
        return full_param_name[7:]
    elif full_param_name.startswith("agb_dust_"):
        return full_param_name[9:]
    elif full_param_name in _OPTIONAL_NEB_PARAM_NAMES:
        # The neb group accepts these only by full name (``gas_logn``, ``ionspec_index1``).
        return full_param_name
    elif full_param_name.startswith("radio_"):
        return full_param_name[6:]
    elif full_param_name.startswith("xray_"):
        return full_param_name[5:]
    elif full_param_name.startswith("agn_"):
        # AGN params: check partition table to determine prefix stripping
        # For sub-blocks like agn.torus, strip appropriate prefix
        if full_param_name in _AGN_PARTITION:
            group_path = _AGN_PARTITION[full_param_name]
            # If it's a shared agn param, strip 'agn_'; if sub-block, strip more
            if group_path.startswith("agn."):
                # Sub-block: strip 'agn_' and block name prefix if appropriate
                # e.g., 'agn_tau_skirtor' in agn.torus -> 'tau_skirtor'
                return full_param_name[4:]
        # Catch-all for agn_grahsp_* -> disc
        if "grahsp" in full_param_name:
            return full_param_name[4:]
        # Default: just strip 'agn_'
        return full_param_name[4:]
    elif full_param_name.startswith(("igm_", "dla_")):
        return full_param_name[4:]
    else:
        # Top-level (e.g., redshift)
        return full_param_name


# ── Inverse: Parameters to nested-dict form ────────────────────────────────


def _agn_emittable_names(group_name: str, spec: Parameters) -> frozenset[str] | None:
    """Full names an AGN sub-block of ``spec`` may emit: what its selected type declares.

    Parameters
    ----------
    group_name : str
        ``"agn.<category>"`` for one composable sub-block.
    spec : Parameters
        The Parameters being serialized.

    Returns
    -------
    frozenset of str or None
        The declared set for the selected type (companions included); empty for ``'none'``,
        and ``None`` when the type is not registered.
    """
    category = group_name.split(".", 1)[1]
    # A sub-block with no selected type is 'none', which reads nothing: its emitted
    # keys are the inert ones the refusal would now reject on the way back in.
    block_type = _extract_group_type(group_name, spec) or "none"
    selection = {}
    for sub in _AGN_SELECTABLE_CATEGORIES:
        selected = _extract_group_type(f"agn.{sub}", spec)
        if selected is not None:
            selection[sub] = selected
    declared = _agn_subblock_declared_params(category, block_type, selection=selection)
    # The parser drops agn_torus_frac from the torus scope while fracAGN is active (#2189,
    # R15). Writing it back would name a value the build refuses as a conflict (#3846).
    if (
        category == "torus"
        and declared
        and _fracagn_value_is_active(spec.get_distribution("agn_ir_frac"))
    ):
        declared = declared - {"agn_torus_frac"}
    return declared


def parameters_to_groups(spec: Parameters) -> dict:
    """Convert a Parameters back to nested-dict form.

    Inverts parse_groups() by reconstructing the nested-dict
    structure that would reproduce the same Parameters when passed back to
    parse_groups(). Uses provenance tags (if available) to collapse wildcard-
    expanded parameters and preserve explicit overrides.

    Parameters
    ----------
    spec : Parameters
        The Parameters object to convert.

    Returns
    -------
    dict
        Nested-dict suitable for re-passing to parse_groups(**result).

    Raises
    ------
    ParameterError
        If ``spec`` ties one parameter to another, which a group cannot express.

    Notes
    -----
    **Provenance-aware collapsing**: If spec has _group_provenance metadata,
    parameters sharing the same wildcard tag ('wildcard_free' or 'wildcard_fixed')
    are collapsed into a single wildcard entry (FREE or Fixed(DEFAULT)), with
    explicit overrides listed separately.

    **Wildcard emission convention**: per-parameter entries are emitted
    first, then the wildcard LAST. The wildcard is spelled 'all_params' when
    it is the group's only parameter directive (nothing survived collapsing
    as an explicit override), and 'other_params' when explicit per-param
    entries coexist beside it -- reading as "the others" after the named
    overrides. Both spellings are exact synonyms on input; this only governs
    which spelling and position the emitter produces.

    **Flat-built fallback**: If spec was built via flat-kwarg Parameters(...),
    parameters are listed explicitly (no wildcard).

    **Untouched defaults that act by being declared** (the metallicity scatter,
    ``dust_log_L_ir``, the attenuation-curve shapes, ``agn_log_lbol``) are left out unless
    the spec declares them: writing one out would switch its effect on in the rebuilt model.

    **Roundtrip guarantee**: The output dict, when passed to
    parse_groups(**output), produces a Parameters with identical
    free/fixed partitions and distributions, *and* identical structural
    settings: every non-parameter key ``parse_groups`` accepts
    (``_GROUP_STRUCTURAL_KEYS``) is emitted back whenever it differs from
    its default.

    Structural settings were outside this guarantee until #964, and the
    narrow wording is why that went unnoticed: ``sfh['age_kernel']``,
    ``agn['norm']`` and the WG00 dust selectors were accepted, stored, and
    then silently reverted to their defaults on the next round-trip. The
    rules now live in ``_STRUCTURAL_ROUNDTRIP``, and
    ``tests/contract/test_structural_settings_roundtrip.py`` asserts the two
    tables cannot drift apart again.

    The ``type`` key itself is *not* in that table; it is emitted by
    :func:`_extract_group_type`: and that exemption hid the same class of
    loss for a second round (#1777). Two causes, both now pinned by
    ``tests/contract/test_structural_types_survive_the_roundtrip.py``:

    * the AGN family had one arm returning ``None`` for every ``agn*`` group,
      so the top-level model and all six sub-block selectors were dropped;
      28 of 79 structural selections rebuilt as different physics (up to 98%
      in photometry) and the two AGN recipes lost 14 and 17 free parameters;
    * a group whose non-default type declares no parameters of its own never
      reaches the per-group walk, and the fallback that catches those tested a
      hand-written list naming only ``dust`` and ``igm``; so
      ``neb={'type': 'ssp'}`` rebuilt with nebular emission off. The rule is
      now "differs from :func:`_default_group_type`", read off a bare spec.

    Only *non-default* values are emitted, so an untouched group stays
    absent from the output rather than growing noise.

    Examples
    --------
    A bare ``'all_params': Fixed(DEFAULT)`` genuinely collapses to the
    sole-directive spelling. (``'all_params': FREE`` on a bare ``sfh`` group
    would NOT collapse this cleanly: its met_* parameters -- pinned via a
    special case when no ``met`` block is given -- carry a wildcard tag that
    mismatches the rest of the group's, so ``groups["sfh"]`` would list them
    explicitly instead; see ``_analyze_wildcard_intent``.)

    >>> spec = parse_groups(
    ...     sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
    ...     redshift=Fixed(0.05),
    ... )
    >>> groups = spec.to_groups()
    >>> groups["sfh"] == {"type": "dpl", "all_params": Fixed(DEFAULT)}  # sole directive
    True
    >>> roundtripped = parse_groups(**groups)
    >>> spec.free_params == roundtripped.free_params
    True
    """
    if spec.mirrors:
        ties = ", ".join(f"{target}={source!r}" for target, source in spec.mirrors.items())
        raise ParameterError(
            f"to_groups() cannot express a parameter tied to another: {ties}. "
            f"Keep the flat form Parameters({ties}, ...)."
        )
    result = {}
    # ``met`` is the only group that owns metallicity parameters, including
    # when the mode is the default delta mode.
    # A monolithic AGN model and the six sub-block selectors are mutually
    # exclusive surfaces: ``_translate_agn`` raises when a non-composable
    # ``agn['type']`` appears next to sub-block keys. So the moment the type is
    # emitted (it was not, before #1777), the nested form has to go.
    agn_model = getattr(spec, "agn_model", None)
    agn_flat = agn_model is not None and agn_model != "composable"
    partition = _partition_by_group(
        spec.all_params,
        spec.dust_emission is not None,
        met_group="met",
        agn_flat=agn_flat,
    )
    # A ``parse_groups``-built spec carries ``_group_provenance``; a flat
    # ``Parameters(dust_slope_bc=...)``-built one carries ``_flat_provenance``
    # instead (the declared per-screen name is "fully supported on this flat
    # surface too" -- parameters.py's own per-screen validation docstring).
    # Falling back the same way ``SEDModel._requested_law_shape_params``
    # already does for predict-time resolution: without it, EVERY per-screen
    # name resolved to "registry_default" here regardless of what the flat
    # constructor actually recorded, so both ``PER_SCREEN_REQUESTED_TAGS``
    # filters below dropped it -- a flat-built ``dust_slope_bc: Uniform(...)``
    # predicted correctly but round-tripped as the unrelated shared ``slope``
    # stem at its own untouched default, silently losing the per-screen value.
    provenance = getattr(spec, "_group_provenance", None)
    if provenance is None:
        provenance = getattr(spec, "_flat_provenance", None)
    provenance = provenance or {}

    # Group parameters by their owning group
    groups_dict = {}
    for param_name in spec.all_params:
        group = partition.get(param_name, "_structural")

        if group == "_structural" or group == "_toplevel":
            continue
        # The parser refuses an opening angle on a build that reads none, and reads a written one
        # as given: a disc at its own default needs it left out.
        if param_name == "agn_oa_deg" and (
            spec.agn_disc_oa_at_default or not _torus_has_opening_angle(spec)
        ):
            continue

        if group not in groups_dict:
            groups_dict[group] = []
        groups_dict[group].append(param_name)

    # The variant-scoped groups accept only the per-parameter keys their selected
    # variant reads (:data:`_VARIANT_SCOPED_KEY_GROUPS`), so emitting the whole
    # partition writes a dict the parser refuses on the way back in. Narrow the
    # emitted list by the same scope the validator applies: a shape parameter no
    # selected law names, an engine knob the selected engine does not declare, a
    # radio coefficient the selected mode does not read, or an X-ray corona term with
    # no AGN, carried no effect in the spec being emitted either.
    variant_scopes = _spec_variant_scopes(spec, partition)
    withheld = _undeclared_defaults(spec)

    # Process each group
    for group_name in sorted(groups_dict.keys()):
        param_names = sorted(groups_dict[group_name])

        if group_name in _VARIANT_SCOPED_KEY_GROUPS:
            emittable = _variant_scoped_param_names(
                group_name,
                partition,
                _GROUP_STRUCTURAL_KEYS.get(group_name, frozenset()),
                variant_scopes,
                spec,
            )
            if emittable is not None:
                param_names = [name for name in param_names if name in emittable]
        elif group_name == "radio.agn":
            # Same rule for the radio AGN jet: emit only what its model reads, and
            # nothing with no AGN in the build.
            read = _radio_agn_reads(
                getattr(spec, "radio_agn_model", None),
                agn_present=_agn_in_build(getattr(spec, "agn_model", None)),
            )
            if read is not None:
                param_names = [name for name in param_names if name in read]
        elif group_name.startswith("agn.") and group_name != "agn":
            # An AGN sub-block emits only the names its selected type declares:
            # the same declared set the explicit-key refusal checks, so a dict
            # this emitter writes is one the grammar accepts back.
            declared = _agn_emittable_names(group_name, spec)
            if declared is not None:
                param_names = [name for name in param_names if name in declared]

        # Handle nested groups (dust.emission, agn.*)
        if "." in group_name:
            parent, subkey = group_name.split(".", 1)
            if parent not in result:
                result[parent] = {}
            group_output = result[parent].setdefault(subkey, {})
        else:
            group_output = result.setdefault(group_name, {})

        # Add type from the spec's settings
        type_value = _extract_group_type(group_name, spec)
        if type_value is not None:
            # Special handling for agn.atten: emit 'law' key for smc_prevot
            # (the DUST_LAWS wrapper), 'type' for genuine models
            if group_name == "agn.atten" and type_value == "smc_prevot":
                group_output["law"] = "prevot_smc"
            else:
                group_output["type"] = type_value

        # Add other structural settings
        _add_structural_settings(group_name, group_output, spec)

        # A latent-mode group (#4299) is spelled with its physical names FREE, which is what
        # turns the latents on again; a latent is emitted only when it carries its own prior.
        param_names, latent_entries = _latent_mode_entries(param_names, spec)

        # Determine if we can use a wildcard
        wildcard_intent = _analyze_wildcard_intent(param_names, spec, provenance)

        if wildcard_intent is not None:
            explicit_params = _get_explicit_overrides(
                param_names, spec, provenance, wildcard_intent
            )
        else:
            # No wildcard; list all params explicitly. Per-screen shape names
            # (dust_slope_bc, ...) are explicit-only (#2428): `param_names`
            # here is scope-narrowed by `_variant_scoped_param_names`, whose
            # `group_allowed` union always re-admits every per-screen
            # spelling as a "group-level knob" (`_GROUP_STRUCTURAL_KEYS`'s
            # design note) independent of whether the selected law reads the
            # stem, so re-emit one only when its own provenance says a caller
            # actually asked for it -- the same rule `_get_explicit_overrides`
            # applies on the wildcard branch, and just as necessary here:
            # untouched (registry_default), never a request.
            explicit_params = {
                p: spec.get_distribution(p)
                for p in param_names
                if p not in _per_screen_full_names()
                or _base_provenance(provenance.get(p, "registry_default"))
                in PER_SCREEN_REQUESTED_TAGS
            }

        # Add explicit per-param entries to the group dict FIRST.
        explicit_params = {
            name: dist
            for name, dist in {**explicit_params, **latent_entries}.items()
            if name not in withheld
        }
        for full_name, distribution in explicit_params.items():
            short_name = _extract_short_name(full_name, {})
            group_output[short_name] = distribution

        # Emit the wildcard LAST, after any per-param entries. Spelled
        # ``all_params`` when it is the group's only parameter directive
        # (no explicit overrides survived collapsing), ``other_params`` when
        # explicit per-param entries coexist beside it -- reading as "the
        # others" after the named overrides. The two keys are exact synonyms
        # on input (:data:`WILDCARD_ALIAS` / :data:`WILDCARD_ALIAS_OTHER`);
        # this only decides which spelling and position the emitter uses.
        if wildcard_intent is not None:
            wildcard_key = WILDCARD_ALIAS if not explicit_params else WILDCARD_ALIAS_OTHER
            group_output[wildcard_key] = wildcard_intent

    # Also add groups that have no params but have a configured type (e.g., neb='none')
    for group_name in sorted(_TOP_LEVEL_TYPED_GROUPS):
        if group_name not in result:
            type_value = _extract_group_type(group_name, spec)
            # Normalize a list type to the tuple the cached default holds, so
            # a composed SFH is not reported as differing from itself.
            comparable = tuple(type_value) if isinstance(type_value, list) else type_value
            if type_value is not None and (
                type_value == "none" or comparable != _default_group_type(group_name)
            ):
                result[group_name] = {"type": type_value}

    # Groups carrying structural settings but owning no declared parameters
    # never entered the per-group loop above, so their settings would vanish
    # from the round-trip entirely. The MW foreground screen (#297) is the
    # standing case: it has three settings and no fitted parameters.
    for group_name in sorted(_STRUCTURAL_ROUNDTRIP):
        # A dotted name (``radio.sf``) lives NESTED under its parent: testing the
        # flat key never matched, so a spec whose sub-block had already been
        # emitted grew a stray top-level ``'radio.sf'`` that ``parse_groups``
        # refuses on the way back in.
        parent, _, subkey = group_name.partition(".")
        if (subkey and subkey in result.get(parent, {})) or (not subkey and group_name in result):
            continue
        type_value = _extract_group_type(group_name, spec)
        pending: dict = {} if type_value is None else {"type": type_value}
        n_before = len(pending)
        _emit_declared_structural(group_name, pending, spec)
        # Emit the group only when a setting actually fired: a bare type is
        # the business of the block above, which knows which are non-default.
        if len(pending) > n_before:
            if subkey:
                result.setdefault(parent, {})[subkey] = pending
            else:
                result[group_name] = pending

    # Handle top-level settings. No `apply_igm`: the igm group carries
    # activation on its own (``type: "none"`` when off, omitted when off and
    # nothing else is set, which now means the same thing), and emitting the
    # retired keyword beside it made every round-trip raise on the way back in.
    # A round-trip that emits a key its own parser refuses is the clearest sign
    # the second switch was redundant.
    if "redshift" in spec.all_params:
        result["redshift"] = spec.get_distribution("redshift")

    if "eline_aperture_frac" in spec.all_params:
        aperture = spec.get_distribution("eline_aperture_frac")
        if not (aperture.is_fixed and aperture.value == 1.0):
            result["eline_aperture_frac"] = aperture

    if "sigma_v_kms" in spec.all_params:
        sv = spec.get_distribution("sigma_v_kms")
        if not (sv.is_fixed and sv.value == 0.0):
            result["sigma_v_kms"] = sv

    if "lsf_scale" in spec.all_params:
        lsf = spec.get_distribution("lsf_scale")
        if not (lsf.is_fixed and lsf.value == 1.0):
            result["lsf_scale"] = lsf

    if "line_flux_scaling" in spec.all_params:
        lfs = spec.get_distribution("line_flux_scaling")
        if not (lfs.is_fixed and lfs.value == 1.0):
            result["line_flux_scaling"] = lfs

    # Emission-line widths and offsets, default group and named kinematic groups
    # (#3332). They default to Fixed(0.0); anything else is the user's choice and
    # must survive the round trip, or a rebuilt model pins the lines at zero width.
    for name in sorted(spec.all_params):
        if name.startswith(_ELINE_KINEMATIC_STEMS):
            dist = spec.get_distribution(name)
            if not (dist.is_fixed and dist.value == 0.0):
                result[name] = dist

    if spec.n_grid != 256:
        # Only include if non-default
        result["n_grid"] = spec.n_grid

    # A sub-block whose selected type is 'none' keeps no key and no type: drop the empty
    # dict it leaves behind, as an absent sub-block means the same thing.
    agn_out = result.get("agn")
    if isinstance(agn_out, dict):
        for category in [cat for cat, sub in agn_out.items() if sub == {}]:
            del agn_out[category]

    return result


def _latent_mode_entries(param_names: list[str], spec: Parameters) -> tuple[list[str], dict]:
    """The to-groups spelling of the latents among ``param_names``.

    Parameters
    ----------
    param_names : list of str
        Full parameter names of one group.
    spec : Parameters
        The spec being emitted.

    Returns
    -------
    remaining : list of str
        ``param_names`` without the latent names.
    entries : dict
        ``{physical_name: FREE}`` for each transform in latent mode, plus any latent whose
        prior is not the default ``Uniform(0, 1)``.
    """
    from tengri.parameters.group_transforms import _REGISTRY

    remaining = list(param_names)
    entries: dict = {}
    default_latent = Uniform(0.0, 1.0)
    for transform in _REGISTRY.values():
        if not set(transform.latent_names) <= set(remaining):
            continue
        entries.update(dict.fromkeys(transform.physical_names, FREE))
        for name in transform.latent_names:
            remaining.remove(name)
            dist = spec.get_distribution(name)
            if repr(dist) != repr(default_latent):
                entries[name] = dist
    return remaining, entries


def _undeclared_defaults(spec: Parameters) -> set[str]:
    """Names of untouched defaults whose mere declaration changes the model.

    Some parameters act through being declared, not only through their value, so an
    untouched default written out as an explicit ``Fixed`` is read back as a request:

    * ``met_logzsol_scatter``: an undeclared metallicity scatter is read node-exactly from
      the SSP grid, a declared one through the lognormal kernel (``_met_scatter_declared``).
    * ``dust_log_L_ir``: a declared total infrared luminosity replaces the energy-balance
      budget ``eta * L_absorbed``.
    * the shared attenuation-curve shapes (``dust_slope``, ``dust_delta``, ``dust_Rv``, ...):
      a declared value replaces the law's own published default.
    * ``agn_log_lbol``: a declared bolometric luminosity is refused where ``agn_ir_frac``
      sets the AGN power, because it could not act.

    The emitter leaves these names out unless the spec declares them; the grammar then fills
    in the same registry default the original carried.

    Parameters
    ----------
    spec : Parameters
        The spec being emitted.

    Returns
    -------
    set of str
        Full parameter names to leave out of the emitted groups.
    """
    from tengri.components.dust.attenuation import DUST_LAWS
    from tengri.forward.sed_model import _met_scatter_declared, _param_requested

    shapes = {name for law in DUST_LAWS for name in _law_shape_params(law)} - {"redshift"}
    # A flat spec frees some untouched parameters; those stay, or the rebuild would fix them.
    free = set(spec.free_params)
    names = {
        name
        for name in shapes | {"dust_log_L_ir", "agn_log_lbol"}
        if name not in free and not _param_requested(spec, name)
    }
    return names if _met_scatter_declared(spec) else names | {"met_logzsol_scatter"}


@cache
def _default_group_type(group_name: str) -> str | tuple | None:
    """The type a group falls back to when the round-trip omits it.

    Read off a bare ``Parameters()`` through :func:`_extract_group_type`, so it
    is the *same* code path that reports a spec's type: including that
    function's boundary translations (``nebular_mode='off'`` -> ``"none"``, the
    ``shock`` boolean -> ``"mappings"``). Any hand-written copy of these
    defaults is a second source of truth that drifts.

    That is not hypothetical. The emitter used to decide "is this worth
    emitting?" from a literal table naming only ``dust`` and ``igm``, so a
    group whose non-default type happened to declare **no parameters of its
    own** never reached the round-trip at all: ``neb={'type': 'ssp'}`` rebuilt
    with nebular emission switched **off** (#1777).

    Parameters
    ----------
    group_name : str
        Group name, e.g. ``"neb"`` or ``"agn.torus"``.

    Returns
    -------
    str or tuple or None
        The default type. Lists are returned as tuples so the result stays
        hashable for the cache.
    """
    value = _extract_group_type(group_name, Parameters())
    return tuple(value) if isinstance(value, list) else value


def _extract_group_type(group_name: str, spec: Parameters) -> str | list[str] | None:
    """Extract the type value for a group from spec settings.

    Notes
    -----
    ``None`` means "this group has no type axis, or none is selected", and the
    round-trip omits the key. That makes an *unimplemented* arm indistinguishable
    from a genuinely absent axis, which is how the AGN family went unemitted:
    a single ``elif group_name.startswith("agn"): return None`` covered the
    top-level model and all six sub-blocks, annotated "more complex composition
    handled in tests"; no test held it (#1777). Return ``None`` only when the
    axis really is absent.

    Parameters
    ----------
    group_name : str
        Group name (e.g., 'sfh', 'dust_attenuation', 'neb', 'dust_emission', 'agn.disc').
    spec : Parameters
        The Parameters object.

    Returns
    -------
    str or list[str] or None
        The type value, or None if not applicable.
    """
    if group_name == "sfh":
        sfh_type = spec.mean_sfh_type
        # Normalize: if single-element list, return string
        if isinstance(sfh_type, list):
            sfh_type = sfh_type[0] if len(sfh_type) == 1 else sfh_type
        # The young-fraction registry name is emitted as the continuity type with
        # its coordinates key, so the grammar round-trips (#3139).
        if sfh_type == _CONTINUITY_YOUNG_FRACTION:
            return "continuity"
        return sfh_type
    elif group_name == "dust_attenuation":
        return spec.dust_model
    elif group_name == "dust_emission":
        return spec.dust_emission
    elif group_name == "neb":
        # ``Parameters`` stores ``nebular_mode == "off"`` to mean "no nebular
        # contribution"; the dict grammar's canonical name for that state is
        # ``"none"``. Map at the boundary so to_groups() / parse_groups()
        # round-trip cleanly.
        return "none" if spec.nebular_mode == "off" else spec.nebular_mode
    elif group_name == "shock":
        # ``shock`` is a boolean toggle on Parameters; the grammar type is
        # the stored ``shock_model`` when active and ``"none"`` when off (#851).
        return (
            getattr(spec, "shock_model", "mappings") if getattr(spec, "shock", False) else "none"
        )
    elif group_name == "agb_dust":
        # ``agb_dust`` is a boolean toggle on Parameters, like ``shock``
        # above; the grammar type is the stored ``agb_dust_model`` when
        # active and ``"none"`` when off (#2534).
        return (
            getattr(spec, "agb_dust_model", "fsps_shell")
            if getattr(spec, "agb_dust", False)
            else "none"
        )
    elif group_name == "igm":
        # ``apply_igm`` is the on/off switch; ``igm_model`` stores the
        # internal spelling (e.g. ``"inoue"``), which is also a registered
        # grammar alias, so it round-trips through parse_groups unchanged.
        if not getattr(spec, "apply_igm", True):
            return "none"
        return spec.igm_model if hasattr(spec, "igm_model") else None
    elif group_name == "radio":
        # The composable radio grammar carries its types on the ``sf`` /
        # ``agn`` sub-blocks: parse_groups raises on a top-level ``type``
        # mixed with sub-blocks, so the round-trip must not emit one here.
        return None
    elif group_name == "radio.sf":
        return spec.radio_sfr_mode if getattr(spec, "radio", False) else None
    elif group_name == "radio.agn":
        return spec.radio_agn_model if getattr(spec, "radio", False) else None
    elif group_name == "molecular.h2":
        return "powerlaw" if getattr(spec, "molecular_h2", False) else None
    elif group_name == "met":
        return getattr(spec, "met_mode", "delta")
    elif group_name == "xray":
        return spec.xray_model if hasattr(spec, "xray_model") else None
    elif group_name == "agn":
        # ``None`` means no AGN component at all, and the group is then absent
        # from the round-trip entirely. Otherwise this is either the literal
        # ``"composable"`` or a monolithic model name, and both are grammar
        # types that ``_translate_agn`` accepts back verbatim.
        return getattr(spec, "agn_model", None)
    elif group_name.startswith("agn."):
        block = group_name.split(".", 1)[1]
        attr = _AGN_BLOCK_TO_KWARG.get(block)
        if attr is None:
            return None
        value = getattr(spec, attr, None)
        # ``"none"`` is every sub-block's default, so omitting it keeps an
        # untouched block absent from the output rather than growing noise.
        return None if value in (None, "none") else value
    return None


def _add_structural_settings(group_name: str, group_output: dict, spec: Parameters) -> None:
    """Add non-type structural settings to a group dict.

    Parameters
    ----------
    group_name : str
        Group name.
    group_output : dict
        The group dict to fill (modified in place).
    spec : Parameters
        The Parameters object.

    Notes
    -----
    Plain settings come from the declarative ``_STRUCTURAL_ROUNDTRIP`` table.
    The dust attenuation block stays hand-written below, because three of its
    settings do not survive a straight attribute read: ``law_neb`` falls back to
    the birth-cloud law when unset and so is emitted only when it was given, the
    per-screen law-parameter overrides are stored in one flattened dict, and
    ``lyman_cutoff`` persists as a float wavelength rather than the boolean the
    grammar takes. ``screens`` (age_binned) is stored as ``(law, lo, hi)``
    tuples and re-emitted as the ``{'law', 'window_log_yr'}`` dicts the
    grammar takes.
    """
    _emit_declared_structural(group_name, group_output, spec)

    if group_name == "sfh":
        sfh_type = spec.mean_sfh_type
        if sfh_type == _CONTINUITY_YOUNG_FRACTION or (
            isinstance(sfh_type, list) and _CONTINUITY_YOUNG_FRACTION in sfh_type
        ):
            group_output["coordinates"] = "young_fraction"

    if group_name == "dust_attenuation":
        # Dust laws are now handled in _emit_declared_structural with the new 'law' key.
        # Nebular birth-cloud law (None -> inherits bc; only emit when set).
        if getattr(spec, "dust_law_neb", None) is not None:
            group_output["law_neb"] = spec.dust_law_neb
        # Round-trip per-component law-parameter overrides (slope_bc, delta_diff,
        # slope_neb…) as a bare number -- the ``dust_law_overrides`` static
        # config path only ever holds a plain-number value (#2428:
        # ``_translate_dust_attenuation`` stashes there only from its plain-
        # number branch), and this is the ONLY round-trip route for one built
        # via the flat ``Parameters(dust_law_overrides=...)`` surface, which
        # carries no ``_group_provenance`` to drive the explicit-params loop
        # below. A ``parse_groups``-built spec's plain-number per-screen value
        # ALSO now carries "user_fixed" provenance (same fix), so that loop
        # emits it too, as ``Fixed(value)`` -- skip it here rather than write
        # the same fact twice under two different representations.
        from tengri.components.dust.attenuation import TWO_COMPONENT_OVERRIDE_KEYS

        _law_kw_to_short = {v: k for k, v in TWO_COMPONENT_OVERRIDE_KEYS.items()}
        # Same fallback as `parameters_to_groups` above: a flat-built spec
        # carries `_flat_provenance`, not `_group_provenance` (#2428).
        _provenance = getattr(spec, "_group_provenance", None)
        if _provenance is None:
            _provenance = getattr(spec, "_flat_provenance", None)
        _provenance = _provenance or {}
        for comp in SCREENS:
            for law_kw, value in (getattr(spec, "dust_law_overrides", {}).get(comp) or {}).items():
                short = _law_kw_to_short.get(law_kw)
                if short is None:
                    continue
                full_name = short_to_full(f"{short}_{comp}")
                if _base_provenance(_provenance.get(full_name, "")) == "user_fixed":
                    continue
                group_output[f"{short}_{comp}"] = value
        # age_binned: the spec stores each screen as a (law, lo, hi) tuple; the
        # grammar takes {'law', 'window_log_yr'} dicts, so the emit rebuilds them.
        if getattr(spec, "dust_screens", ()):
            group_output["screens"] = [
                {"law": law, "window_log_yr": (lo, hi)} for law, lo, hi in spec.dust_screens
            ]
        # Round-trip the Lyman-limit clip back to its boolean grammar form.
        if float(getattr(spec, "dust_lyman_cutoff_aa", 0.0) or 0.0) > 0.0:
            group_output["lyman_cutoff"] = True
        # Round-trip the absorb-all LyC toggle (only emit when non-default).
        # The default is 'all' under Cue and 'young' elsewhere: emit when it differs.
        _lyc_default = (
            "all"
            if getattr(spec, "nebular_mode", None) == "cue"
            and getattr(spec, "cue_lyc_max_age_yr", "all") == "all"
            else "young"
        )
        _lyc_value = str(getattr(spec, "dust_lyc_reprocessed_by", _lyc_default))
        if _lyc_value != _lyc_default:
            group_output["lyc_reprocessed_by"] = _lyc_value
        # Round-trip the FSPS-parity energy-balance toggle (non-default only).
        if bool(getattr(spec, "dust_lyc_in_energy_balance", False)):
            group_output["lyc_in_energy_balance"] = True
        # Round-trip the young/old split (non-default only).
        if float(getattr(spec, "dust_t_birth_yr", 1e7)) != 1e7:
            group_output["t_birth_yr"] = float(spec.dust_t_birth_yr)
        if float(getattr(spec, "dust_transition_width_dex", 0.0)) != 0.0:
            group_output["transition_width_dex"] = float(spec.dust_transition_width_dex)
        # Round-trip the #2529 escape geometry (non-default only).
        if str(getattr(spec, "dust_lyc_escape_geometry", "screened")) != "screened":
            group_output["lyc_escape_geometry"] = spec.dust_lyc_escape_geometry


def _analyze_wildcard_intent(
    param_names: list[str], spec: Parameters, provenance: dict
) -> _Sentinel | Fixed | None:
    """Determine if a group can be represented with a wildcard.

    Returns FREE or Fixed(DEFAULT) if all non-explicit params share the same
    wildcard tag, otherwise returns None (use explicit listing).

    Parameters
    ----------
    param_names : list[str]
        Full parameter names in this group.
    spec : Parameters
        The Parameters object.
    provenance : dict
        The _group_provenance dict (or empty dict).

    Returns
    -------
    _Sentinel, Fixed, or None
        FREE, Fixed(DEFAULT), or None.
    """
    if not provenance:
        # No provenance: don't use wildcard
        return None

    # Collect provenance tags
    tags = set()
    for param_name in param_names:
        tag = _base_provenance(provenance.get(param_name, "registry_default"))
        # Only consider wildcard tags
        if tag in ("wildcard_free", "wildcard_fixed"):
            tags.add(tag)

    # If all params share the same wildcard tag, use it
    if len(tags) == 1:
        tag = tags.pop()
        if tag == "wildcard_free":
            return FREE
        elif tag == "wildcard_fixed":
            return Fixed(DEFAULT)

    return None


#: Provenance base tags that mean "a caller explicitly asked for this
#: per-screen dust shape name" (#2428) -- ``user_prior`` (a prior), ``user_
#: fixed`` (``Fixed(v)`` or the bare-scalar spelling), and ``user_free``
#: (``FREE``). Per-screen names are explicit-only (``per_screen_inert`` in
#: :func:`_dust_wildcard_scopes`), so ``wildcard_free``/``wildcard_fixed``
#: never legitimately apply to one -- unlike ``SEDModel._REQUESTED_
#: PROVENANCE``, which also covers the SHARED stems, where a wildcard tag
#: is a real, meaningful request. One module-level set for both round-trip
#: emitters below (:func:`_get_explicit_overrides` and
#: :func:`parameters_to_groups`'s no-wildcard branch) and for
#: ``SEDModel._requested_law_shape_params``'s per-screen filter, so the three
#: cannot drift into three different answers to "was this name requested?"
#: again -- a bare ``("user_prior", "user_fixed")`` tuple in the first two
#: once omitted ``user_free``, so `slope_bc: FREE` built and resolved
#: correctly but vanished on the very next ``to_groups()`` call
#: round-trip: reparsing the emitted dict gave a model with no free dust
#: parameter at all, and `predict_photometry` silently accepted (and
#: ignored) an explicit ``dust_slope_bc`` value for it.
PER_SCREEN_REQUESTED_TAGS: frozenset[str] = frozenset({"user_prior", "user_fixed", "user_free"})


def _per_screen_full_names() -> frozenset[str]:
    """Fully-prefixed per-screen dust shape names (``dust_slope_bc``, ...).

    Returns
    -------
    frozenset of str
        The 12 ``dust_<stem>_<screen>`` names from the ``OVERRIDE_STEMS x
        SCREENS`` cartesian product (:func:`per_screen_keys`), prefixed via
        :func:`short_to_full`.
    """
    return frozenset(short_to_full(key) for key in per_screen_keys())


def _get_explicit_overrides(
    param_names: list[str],
    spec: Parameters,
    provenance: dict,
    wildcard_intent: _Sentinel | Fixed | None,
) -> dict[str, Distribution]:
    """Extract parameters that should be explicit (not collapsed by wildcard).

    Parameters
    ----------
    param_names : list[str]
        Full parameter names in the group.
    spec : Parameters
        The Parameters object.
    provenance : dict
        The _group_provenance dict.
    wildcard_intent : _Sentinel, Fixed, or None
        The wildcard intent (FREE, Fixed(DEFAULT), or None).

    Returns
    -------
    dict[str, Distribution]
        Mapping of full param name to distribution for explicit listing.
    """
    explicit = {}
    per_screen_names = _per_screen_full_names()

    for param_name in param_names:
        raw_tag = provenance.get(param_name, "registry_default")

        # Per-screen shape names (dust_slope_bc, dust_Rv_neb, ...) are
        # explicit-only (#2428): emit one only when a caller actually asked
        # for it (see PER_SCREEN_REQUESTED_TAGS). Every other provenance --
        # untouched (registry_default), wildcard-pinned
        # (wildcard_fixed(_inactive)), or wildcard-freed-but-inactive
        # (wildcard_free_pinned) -- means nobody requested it, and
        # re-emitting it can make the reparse raise when the selected
        # screen's law does not read the stem (#2428).
        if (
            param_name in per_screen_names
            and _base_provenance(raw_tag) not in PER_SCREEN_REQUESTED_TAGS
        ):
            continue

        # Base tag: a grid-narrowed parameter still came from the wildcard, so
        # it must collapse back into it rather than surface as an override.
        tag = _base_provenance(raw_tag)

        # If there's a wildcard intent, exclude params that match it
        if wildcard_intent is not None:
            if wildcard_intent is FREE and tag == "wildcard_free":
                continue
            if _is_default_fixed(wildcard_intent) and tag == "wildcard_fixed":
                continue

        # Include: per-param overrides, mismatched tags, or defaults
        explicit[param_name] = spec.get_distribution(param_name)

    return explicit
