#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""A removed API must not survive where the sweep that removed it did not reach (#1776-#1781).

Removing a public spelling means rewriting every call site. That sweep is done by
hand, and its census is whatever the author happened to grep. When it misses a
tree nothing notices, because the tree is not imported by the test suite: the
stale calls sit there until someone runs the file.

That is not hypothetical. #1720 removed the ``stellar=`` build group, and its
commit message states "Every call site in the repo moved with it -- src, tests,
six notebooks, the gallery example". It touched six files under ``notebooks/``
and none under ``reproduction/``, which has six notebooks of its own. Five of
those six died on the removed spelling and stayed dead, because the only
PR-gated checks over ``reproduction/`` hash the *committed* PNGs -- artifacts of
a run that already happened, which keep matching perfectly while the source that
produced them no longer runs (#1776-#1781).

So the census belongs in a file rather than in one person's grep, and the roots
are the whole repo rather than the part someone remembered. Adding a rule when
you remove a public API is the cost of removing it.

Why the AST and not a regex
---------------------------
Every removed spelling appears legitimately in prose: the changelog names it, the
migration guide tabulates it, and the guard tests pass it on purpose to prove it
raises. A regex cannot tell ``stellar={...}`` in a call from the same characters
in a docstring, and a checker that cries wolf on its own documentation is one
that gets silenced. Matching call *syntax* instead of call *text* removes that
whole class: ``.md`` files are not scanned at all, and a docstring is not a call.
Notebooks are scanned through their code cells, which is where the rot was.
Markdown under ``docs/`` is scanned through its python fences only (#3358): a
published page's copy-paste block is code, and its prose is still exempt.

Usage
-----
    python tools/check_removed_apis.py
    python tools/check_removed_apis.py --root reproduction

Exit code 0 if no removed spellings are found; 1 with each one listed.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ROOTS = (
    "src",
    "tests",
    "examples",
    "notebooks",
    "reproduction",
    "bench",
    "scripts",
    "tools",
    "docs",
)
#: Executable source only. Prose about a migration is not a call site, and the
#: changelog and migration guide must be free to name what they replaced.
SUFFIXES = (".py", ".ipynb")

#: Markdown is scanned only under ``docs/``, and only its fenced python blocks:
#: that is code a reader copies. Prose outside a fence is never a call site.
DOC_SUFFIX = ".md"
DOC_ROOT = "docs"
#: Repo-relative directories under ``docs/`` that are excluded from the fence scan.
#: ``archive``/``internal`` are excluded by EXCLUDE_PARTS; ``history`` is a frozen
#: snapshot of the docs as they were, so its fences name what was true then.
#: ``docs/dev/20260404-refactor.md`` is a dated design note whose sketches predate the removals;
#: rewriting it would falsify what it records.
DOC_EXCLUDE_PREFIXES = ("docs/dev/history/", "docs/dev/20260404-refactor.md")
PY_FENCE = re.compile(r"^```(?:python|py)[ \t]*\n(.*?)^```", re.MULTILINE | re.DOTALL)

# Exact-match on path parts, so a renamed directory stops being excluded
# without any error. The notebook archives now share one ``archive`` parent, and
# ``docs/superpowers/`` became ``docs/internal/``.
EXCLUDE_PARTS = (
    "auto_examples",
    "_build",
    "archive",
    "internal",
)

#: Files that must call the removed spelling: they are the guards asserting it
#: still raises with its translation. Removing them to satisfy this checker
#: would delete the only proof the translation works.
EXCLUDE_FILES = frozenset(
    {
        "tools/check_removed_apis.py",
        "tests/contract/test_met_group_grammar.py",
        "tests/contract/test_build_routes_unknown_kwargs_to_grammar.py",
        "tests/regression/bug/test_catalog_met_table_advice.py",
        "tests/components/sfh/test_dense_basis_ordered_latents.py",
        "tests/contract/test_facade.py",
        # Refusal test: it passes `csp_integration=` on purpose to assert it raises.
        "tests/contract/test_csp_integration_consistency.py",
        "tests/contract/test_fitter_batch_removed.py",
        "tests/contract/test_api_convenience.py",
        "tests/contract/test_catalog_z_range.py",
        "tests/contract/test_redshift_runtime_sweep.py",
        "tests/regression/bug/test_bug_4233_positional_columns.py",
        "tests/regression/bug/test_bug_params_override_redshift_rebuilds_tables.py",
        "tests/regression/test_issue_1316_fit_batch_recompile.py",
    }
)

#: ``list_all()`` is the one lister that still returns a plain ``dict`` (of
#: ``_RegistryTable`` values), so ``.items()`` on it is correct, not the
#: pre-#1574 contract.
_DICT_RETURNING_LISTERS = frozenset({"list_all"})

_DICT_CONTRACT_ATTRS = frozenset({"items", "keys", "values"})


def _lister_name(node: ast.AST) -> str | None:
    """Return the ``list_*`` name if *node* is a call to one, else None."""
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
    if not isinstance(name, str) or not name.startswith("list_"):
        return None
    if name in _DICT_RETURNING_LISTERS:
        return None
    return name


_SHOCK_BACKEND_REASON = (
    "the nebular `ShockBackend` route was removed in #3364 -- "
    "use `shock={...}`, which builds `ShockNebular`"
)
_REMOVED_SHOCK_NAMES = frozenset({"ShockBackend", "SHOCK_INLINE_PARAMS"})


_PRECOMPUTE_FOR_MODEL_REASON = (
    "`precompute_for_model` was removed -- "
    "use the registry module's `precompute` and `build_lookup`"
)


_TRANSLATE_MODULE = "tengri.parameters.translate"
_PARAM_MAP_REASON = (
    "`tengri.parameters.translate.PARAM_MAP` was removed in #3296 -- "
    "call `_build_param_map(...)` for the live table"
)


_DB_TX_FRAC_RE = re.compile(r"^sfh_dbp?_tx_frac_\d+$")
_DB_TX_FRAC_REASON = (
    "the dense_basis timing parameters `sfh_db_tx_frac_i` / `sfh_dbp_tx_frac_i` were "
    "replaced in #3871 by the unit latents `sfh_db_tx_z_i` / `sfh_dbp_tx_z_i` -- convert a "
    "physical value with `dense_basis.latents_from_ordered_tx`"
)


_FIT_BATCH_REASON = "`fit_batch` was removed -- use `Catalog(...).fit(...)`"

# Names removed in #3547, each with the replacement its refusal message names.

_CSP_INTEGRATION_REASON = (
    "`csp_integration=` was removed (#3547) -- write `sfh={'age_kernel': ...}`"
)

_MODEL_CACHE_MODULE = "tengri.inference._model_cache"
_REMOVED_MODEL_CACHE_FUNCTIONS = frozenset(
    {
        "get_model_cache",
        "clear_model_cache",
        "get_structural_kernel_cache",
        "clear_structural_kernel_cache",
    }
)


def _model_cache_reason(name: str) -> str:
    return f"`{name}` was removed (#3547) -- use the methods of `ModelCacheOwner`"


_REMOVED_XRAY_NAMES = {
    "tbabs_transmission": ("`tbabs_transmission` was removed (#3547) -- use `wabs_transmission`"),
    "xray_agn_corona_bolometric": (
        "`xray_agn_corona_bolometric` was removed (#3547) -- use "
        "`xray_agn_corona_from_disc`, which takes the 2500 A luminosity of the disc"
    ),
}

_FILTERS_MODULE = "tengri.observation.filters"
_LIST_FILTERS_REASON = (
    "`tengri.observation.filters.list_filters` was removed (#3547) -- use "
    "`tengri.observation.filters.list_filter_aliases`"
)

#: Parameter spellings removed in #3547, with their replacements. Reported only where a
#: name reaches the parser: as a keyword or a dict-literal key inside a call to
#: `Parameters`, `SEDModel.build` or `parse_groups`. The short `psd_*` keys inside
#: `sfh={'field': ...}` and the `agn_frac` parameter are live elsewhere and stay out.
_REMOVED_GROUP_PARAM_KEYS = {
    "sfh_alpha": "sfh_dpl_alpha",
    "sfh_beta": "sfh_dpl_beta",
    "sfh_tau_peak_gyr": "sfh_dpl_tau_gyr",
    "agn_polar_temperature": "agn_polar_T",
    "agn_fracAGN": "agn_ir_frac",
    "agn_frac_agn": "agn_torus_frac",
    "dust_tdust": "dust_T",
    "dust_fpah": "dust_f_pah",
}
_GROUP_PARAM_CALLS = frozenset({"Parameters", "parse_groups"})


def _removed_param_reason(name: str) -> str:
    return f"`{name}` was removed (#3547) -- use `{_REMOVED_GROUP_PARAM_KEYS[name]}`"


def _is_group_param_call(node: ast.Call) -> bool:
    """``Parameters(...)``, ``parse_groups(...)`` or ``SEDModel.build(...)``."""
    fn = node.func
    name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
    return name in _GROUP_PARAM_CALLS or _is_sed_ctor(node)


def scan_tree(tree: ast.AST):
    """Yield (lineno, reason) for each removed spelling used as real syntax."""
    yield from _scan_removed_names(tree)
    for node in ast.walk(tree):
        # #3871 -- the dense_basis quantile times are ordered unit latents now; the old
        # public spellings raise, so a keyword or a string key using one is dead code.
        if isinstance(node, ast.keyword) and node.arg and _DB_TX_FRAC_RE.match(node.arg):
            yield node.value.lineno, _DB_TX_FRAC_REASON
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _DB_TX_FRAC_RE.match(node.value)
        ):
            yield node.lineno, _DB_TX_FRAC_REASON
        # #1720 -- the metallicity group is `met`; `stellar` is gone.
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "stellar":
                    yield node.lineno, "the `stellar=` group was removed in #1720 -- write `met=`"
                # The old group's structural key; every group selects with `type`.
                if isinstance(kw.value, ast.Dict):
                    for key in kw.value.keys:
                        if isinstance(key, ast.Constant) and key.value == "met_mode":
                            yield (
                                node.lineno,
                                "`met_mode` was removed in #1720 -- write `'type':`",
                            )

        # Dust-emission turnkey loader, deleted with its env knobs -- the registry module's
        # precompute / build_lookup are the live pair.
        if isinstance(node, ast.ImportFrom) and any(
            alias.name == "precompute_for_model" for alias in node.names
        ):
            yield node.lineno, _PRECOMPUTE_FOR_MODEL_REASON
        if isinstance(node, ast.Call):
            fn = node.func
            called = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if called == "precompute_for_model":
                yield node.lineno, _PRECOMPUTE_FOR_MODEL_REASON

        # Check for calls to the seven SEDModel predict_* methods removed in #3547
        if isinstance(node, ast.Call):
            fn = node.func
            called = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if called in _REMOVED_PREDICT_METHODS:
                yield node.lineno, _REMOVED_PREDICT_METHODS[called]

        # #3547 -- `csp_integration=` had no effect; the age kernel lives in the sfh group.
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "csp_integration":
                    yield node.lineno, _CSP_INTEGRATION_REASON

        # #3547 -- removed parameter spellings, only where a name reaches the parser: a
        # keyword, or a dict-literal key, inside Parameters / SEDModel.build / parse_groups.
        if isinstance(node, ast.Call) and _is_group_param_call(node):
            for kw in node.keywords:
                if kw.arg in _REMOVED_GROUP_PARAM_KEYS:
                    yield node.lineno, _removed_param_reason(kw.arg)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict):
                    for key in sub.keys:
                        if (
                            isinstance(key, ast.Constant)
                            and key.value in _REMOVED_GROUP_PARAM_KEYS
                        ):
                            yield node.lineno, _removed_param_reason(key.value)

        # #3547 -- the module-level cache wrappers are gone; ModelCacheOwner owns the caches.
        if isinstance(node, ast.ImportFrom) and (node.module or "") == _MODEL_CACHE_MODULE:
            for alias in node.names:
                if alias.name in _REMOVED_MODEL_CACHE_FUNCTIONS:
                    yield node.lineno, _model_cache_reason(alias.name)
        if isinstance(node, ast.Attribute) and node.attr in _REMOVED_MODEL_CACHE_FUNCTIONS:
            yield node.lineno, _model_cache_reason(node.attr)

        # #3547 -- the xray spellings: wabs replaced tbabs, and the corona replacement
        # takes the disc's 2500 A luminosity, so the arguments differ.
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _REMOVED_XRAY_NAMES:
                    yield node.lineno, _REMOVED_XRAY_NAMES[alias.name]
        if isinstance(node, ast.Attribute) and node.attr in _REMOVED_XRAY_NAMES:
            yield node.lineno, _REMOVED_XRAY_NAMES[node.attr]

        # #3547 -- the filters module's deprecated alias is gone. The top-level
        # `tengri.list_filters` is alive, so only the filters-module path is reported.
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "") == _FILTERS_MODULE
            and any(alias.name == "list_filters" for alias in node.names)
        ):
            yield node.lineno, _LIST_FILTERS_REASON
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "list_filters"
            and ast.unparse(node.value) == _FILTERS_MODULE
        ):
            yield node.lineno, _LIST_FILTERS_REASON

        # #3364 -- the nebular shock backend route is gone; the shock group is `shock={...}`.
        if isinstance(node, ast.ImportFrom) and any(
            alias.name in _REMOVED_SHOCK_NAMES for alias in node.names
        ):
            yield node.lineno, _SHOCK_BACKEND_REASON
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg == "backend"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "shock"
                ):
                    yield node.lineno, _SHOCK_BACKEND_REASON

        # #1574 -- every list_* returns a _RegistryTable, not {label: callable}.
        if isinstance(node, ast.Subscript):
            name = _lister_name(node.value)
            if name and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                yield (
                    node.lineno,
                    f"`{name}()` returns a _RegistryTable since #1574 -- "
                    'string-index `.to_dict("fn")` instead',
                )
        # #3296 -- the module-level PARAM_MAP is gone; _build_param_map() is the table.
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == _TRANSLATE_MODULE
            and any(alias.name == "PARAM_MAP" for alias in node.names)
        ):
            yield node.lineno, _PARAM_MAP_REASON
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "PARAM_MAP"
            and ast.unparse(node.value) == _TRANSLATE_MODULE
        ):
            yield node.lineno, _PARAM_MAP_REASON
        if isinstance(node, ast.Attribute) and node.attr in _DICT_CONTRACT_ATTRS:
            name = _lister_name(node.value)
            if name:
                yield (
                    node.lineno,
                    f"`{name}().{node.attr}()` is the pre-#1574 dict contract -- "
                    'call `.to_dict("fn")` first',
                )


#: Public names removed without a shim (#3358). ``from tengri import X`` for these
#: raises AttributeError. The replacements are the canonical names in
#: docs/dev/NAMING_CONTRACT.md.
_REMOVED_TENGRI_NAMES = {
    "Model": "`tengri.Model` was removed -- build with `SEDModel.build(...)`",
    "build_model_from_config": (
        "`build_model_from_config` was removed (#3547) -- use `SEDModel.build(...)`"
    ),
    "ParamSpec": "`tengri.ParamSpec` was removed -- use `tengri.Parameters`",
    "HierarchicalFitter": (
        "`tengri.HierarchicalFitter` was removed -- use `tengri.PopulationFitter`"
    ),
    "SpectroscopyConfig": "`tengri.SpectroscopyConfig` was removed -- use `tengri.Spectroscopy`",
    "Galaxy": (
        "`tengri.Galaxy` was removed (#3547 D2) -- build `ForwardModel.build(sed=..., "
        "observation=...)` and call `.fit(...)`; `result.summary()` / `result.plot()`"
    ),
    "effective_metallicity": (
        "`tengri.effective_metallicity` was removed in #3411 -- met_logzsol is the total "
        "metallicity on every grid; alpha enhancement needs a 4-D `_afe` grid"
    ),
    # Removed in #3547 (2026-12-24): no deprecated aliases ship in v0.x
    "Provenance": "`tengri.Provenance` was removed -- use `tengri.FitRecord`",
    "DerivedBundle": "`tengri.DerivedBundle` was removed -- use `tengri.protocols.DerivedState`",
    "PipelineContractError": (
        "`tengri.PipelineContractError` was removed -- use `tengri.protocols.ComponentIOError`"
    ),
    "PipelineState": "`tengri.PipelineState` was removed -- use `tengri.protocols.ForwardState`",
    "ModelConfig": (
        "`tengri.ModelConfig` was removed -- use `tengri.config.settings.SEDModelConfig`"
    ),
    "cat3d_wind_analytic": (
        "`tengri.cat3d_wind_analytic` was removed -- use `tengri.components.agn.cat3d_wind_sed`"
    ),
    "fritz_analytic": (
        "`tengri.fritz_analytic` was removed -- use `tengri.components.agn.fritz_sed`"
    ),
    "silva04_analytic": (
        "`tengri.silva04_analytic` was removed -- use `tengri.components.agn.silva04_sed`"
    ),
    "skirtor_analytic": (
        "`tengri.skirtor_analytic` was removed -- use `tengri.components.agn.skirtor_sed`"
    ),
    "fit_batch": _FIT_BATCH_REASON,
    # Removed in #3547 (2026-12-24): no deprecated aliases ship in v0.x
    "Provenance": "`tengri.Provenance` was removed -- use `tengri.FitRecord`",
    "DerivedBundle": "`tengri.DerivedBundle` was removed -- use `tengri.protocols.DerivedState`",
    "PipelineContractError": (
        "`tengri.PipelineContractError` was removed -- use `tengri.protocols.ComponentIOError`"
    ),
    "PipelineState": "`tengri.PipelineState` was removed -- use `tengri.protocols.ForwardState`",
    "ModelConfig": (
        "`tengri.ModelConfig` was removed -- use `tengri.config.settings.SEDModelConfig`"
    ),
    "cat3d_wind_analytic": (
        "`tengri.cat3d_wind_analytic` was removed -- use `tengri.components.agn.cat3d_wind_sed`"
    ),
    "fritz_analytic": (
        "`tengri.fritz_analytic` was removed -- use `tengri.components.agn.fritz_sed`"
    ),
    "silva04_analytic": (
        "`tengri.silva04_analytic` was removed -- use `tengri.components.agn.silva04_sed`"
    ),
    "skirtor_analytic": (
        "`tengri.skirtor_analytic` was removed -- use `tengri.components.agn.skirtor_sed`"
    ),
    "presets": (
        "`tengri.presets` was removed (#3547) -- curated starting points live in "
        "`tengri.recipes`; list them with `tengri.list_recipes()`"
    ),
    "list_presets": "`tengri.list_presets` was removed (#3547) -- use `tengri.list_recipes()`",
    "describe_preset": (
        "`tengri.presets.describe_preset` was removed (#3547) -- use "
        "`tengri.registry.describe_recipe(name)`"
    ),
    "register_preset": (
        "`tengri.presets.register_preset` was removed (#3547) -- write a plain function "
        "that calls `SEDModel.build(...)`"
    ),
    "resolve_preset": (
        "`tengri.presets.resolve_preset` was removed (#3547) -- call the function in "
        "`tengri.recipes`"
    ),
    "synthesizer_default": (
        "`tengri.presets.synthesizer_default` was removed (#3547) -- use `tengri.recipes`"
    ),
}

_BURSTY_LOGP_REASON = (
    "`bursty_continuity_prior_logp` was removed -- build "
    "`sfh={'type': 'bursty_continuity', ...}`; its ratios carry the Student-t prior"
)

_GALAXY_CONSTRUCTORS = frozenset({"from_arrays", "from_observation", "load_result"})

_SED_FIT_REASON = (
    "`SEDModel.fit` was removed (#3547 D2) -- use `ForwardModel.build(sed=model, "
    "observation=obs).fit(data, noise, method=...)`"
)
_SED_FROM_CONFIG_REASON = (
    "`SEDModel.from_config` was removed (#3547) -- build a model with `SEDModel.build(...)`"
)


def _is_sed_ctor(node: ast.AST) -> bool:
    """``SEDModel.build(...)``, ``SEDModel(...)`` or ``tengri.SEDModel...(...)``."""
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr == "build":
        fn = fn.value
    return (isinstance(fn, ast.Name) and fn.id == "SEDModel") or (
        isinstance(fn, ast.Attribute) and fn.attr == "SEDModel"
    )


#: The seven SEDModel predict_* methods removed in #3547, each with its one replacement.
_REMOVED_PREDICT_METHODS = {
    "predict_sfh_quantities": (
        "removed (#3547): use model.predict_properties(params, "
        'names=("stellar_mass", "sfr_100myr"))'
    ),
    "predict_sed_quantities": (
        'removed (#3547): use model.predict_properties(params, names=("l_bol", "m_uv"))'
    ),
    "predict_sfh_quantities_components": (
        "removed (#3547): use model.predict_properties(params, "
        'names=("stellar_mass", "sfr_100myr"))'
    ),
    "predict_sed_quantities_components": (
        'removed (#3547): use model.predict_properties(params, names=("l_bol", "m_uv"))'
    ),
    "predict_radio_quantities": "removed (#3547): use model.predict(params).radio",
    "predict_xray_quantities": "removed (#3547): use model.predict(params).xray",
    "predict_ionizing_quantities": "removed (#3547): use model.predict(params).ionizing",
}


def _is_galaxy_ref(node: ast.AST) -> bool:
    """``Galaxy`` or ``tengri.Galaxy`` as a bare reference."""
    return (isinstance(node, ast.Name) and node.id == "Galaxy") or (
        isinstance(node, ast.Attribute) and node.attr == "Galaxy"
    )


def _sed_model_names(tree: ast.AST) -> frozenset[str]:
    """Names assigned from ``SEDModel.build(...)`` or ``SEDModel(...)`` in this file."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _is_sed_ctor(node.value):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return frozenset(names)


_PRECOMPUTE_METHOD_REASON = (
    "`SEDModel.precompute_spectroscopy` was removed -- the spectrum table is "
    "built at build time: pass `approx=SpectrumPrecomp()` to `SEDModel.build`"
)

#: SEDModel methods removed in #3547, with no alias. Any attribute call to one is dead
#: code; each entry names the replacement. The seven derived-quantity methods are in
#: ``_REMOVED_PREDICT_METHODS``.
_REMOVED_SED_MODEL_METHODS = {
    "predict_rest_sed": (
        "`SEDModel.predict_rest_sed` was removed in #3547 -- "
        "use `model.predict(params).rest_sed()` and `pred.wave_rest`"
    ),
    "predict_obs_sed": (
        "`SEDModel.predict_obs_sed` was removed in #3547 -- "
        "use `model.predict(params).obs_sed()` and `pred.wave_obs`"
    ),
    "predict_magnitudes": (
        "`SEDModel.predict_magnitudes` was removed in #3547 -- "
        "use `model.predict(params).magnitudes()`"
    ),
    "predict_luminosity": (
        "`SEDModel.predict_luminosity` was removed in #3547 -- "
        "use `model.predict(params).rest_sed() / L_SUN` from "
        "`tengri.utils.physics_constants`"
    ),
    "predict_hbeta": (
        "`SEDModel.predict_hbeta` was removed (#3547) -- use `model.predict(params).lines.hbeta`"
    ),
    "predict_derived": (
        "`SEDModel.predict_derived` was removed (#3547) -- use `model.predict(params).properties`"
    ),
    "predict_emission_lines": (
        "`SEDModel.predict_emission_lines` was removed (#3547) -- "
        "use `model.predict(params).lines`"
    ),
    "predict_photometry_components": (
        "`SEDModel.predict_photometry_components` was removed (#3547) -- "
        "use `SEDModel.predict_photometry(params)`"
    ),
    "predict_spectrum_components": (
        "`SEDModel.predict_spectrum_components` was removed (#3547) -- "
        "use `SEDModel.predict_spectrum(params, wave_obs=...)`"
    ),
}

#: Methods that take the call-time ``approx=`` flag, which was spelled ``fast=``.
_APPROX_METHODS = frozenset(
    {
        "photometry",
        "magnitudes",
        "spectrum",
        "observables",
        "spectra",
        "predict_spectral_indices",
        "measure_line_fluxes",
    }
)
_FAST_KEYWORD_REASON = "`fast=` was removed (#3547) -- the keyword is `approx=`"

#: The Gyr timing prior is a Fixed-only alias since #2748; the wording mirrors
#: ``check_free_gyr_alias`` in src/tengri/parameters/timing.py.
#: Spellings of the Gyr timing prior: the flat name, and the ``sfh`` group short name.
_GYR_PRIOR_KEYS = frozenset({"sfh_tsnorm_peak_lbt_gyr", "peak_lbt_gyr"})


def _gyr_prior_reason(name: str) -> str:
    """The #2748 Fixed-only-alias message for a Gyr timing spelling ``name``."""
    frac = name.replace("gyr", "frac")
    return (
        f"`{name}` is now a Fixed-only alias: free the fraction `{frac}` instead "
        "(age = frac * age_of_universe(z)); convert the Gyr bounds by dividing by the "
        "age of the universe at the source redshift (#2748)"
    )


#: The free-prior constructors of tengri.parameters.priors (``Fixed`` is pinned).
_FREE_PRIOR_CALLS = frozenset(
    {"Uniform", "Gaussian", "LogUniform", "LogNormal", "StudentT", "Laplace"}
)


def _is_free_gyr_prior(node: ast.AST) -> bool:
    """True for a free prior: a prior constructor other than ``Fixed``, or ``FREE``.

    A bare number, ``float(...)``, ``jnp.asarray(...)`` or a ``ParamDef(...)`` is not a
    prior and is not flagged.
    """
    if isinstance(node, ast.Call):
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
        return name in _FREE_PRIOR_CALLS
    if isinstance(node, ast.Name):
        return node.id == "FREE"
    if isinstance(node, ast.Attribute):
        return node.attr == "FREE"
    return False


def _sps_precompute_names(tree: ast.AST) -> frozenset[str]:
    """Names bound to the ``sps.precompute`` module, whose function is still valid."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").endswith(".sps"):
            names.update(a.asname or a.name for a in node.names if a.name == "precompute")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.endswith(".sps.precompute"):
                    names.add(alias.asname or alias.name.split(".")[0])
    return frozenset(names)


def _scan_removed_names(tree: ast.AST):
    """Yield (lineno, reason) for the names removed in #3358."""
    module_names = _sps_precompute_names(tree)
    sed_models = _sed_model_names(tree)
    tengri_names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "tengri"
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "tengri" and node.level == 0:
            for alias in node.names:
                if alias.name in _REMOVED_TENGRI_NAMES:
                    yield node.lineno, _REMOVED_TENGRI_NAMES[alias.name]
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in tengri_names
            and node.attr in _REMOVED_TENGRI_NAMES
            and node.attr != "Galaxy"  # its calls have their own rule below
        ):
            yield node.lineno, _REMOVED_TENGRI_NAMES[node.attr]
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            modules += [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if any(f"{m}.".startswith("tengri.presets.") for m in modules):
                yield node.lineno, _REMOVED_TENGRI_NAMES["presets"]
        if isinstance(node, ast.ImportFrom) and any(
            alias.name == "bursty_continuity_prior_logp" for alias in node.names
        ):
            yield node.lineno, _BURSTY_LOGP_REASON
        if isinstance(node, ast.Call):
            fn = node.func
            if _is_galaxy_ref(fn):
                yield node.lineno, _REMOVED_TENGRI_NAMES["Galaxy"]
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr in _GALAXY_CONSTRUCTORS
                and _is_galaxy_ref(fn.value)
            ):
                yield node.lineno, _REMOVED_TENGRI_NAMES["Galaxy"]
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr == "fit"
                and (
                    (isinstance(fn.value, ast.Name) and fn.value.id in sed_models)
                    or _is_sed_ctor(fn.value)
                )
            ):
                yield node.lineno, _SED_FIT_REASON
            if isinstance(fn, ast.Attribute) and fn.attr == "fit_batch":
                yield node.lineno, _FIT_BATCH_REASON
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr == "from_config"
                and (
                    (isinstance(fn.value, ast.Name) and fn.value.id == "SEDModel")
                    or (isinstance(fn.value, ast.Attribute) and fn.value.attr == "SEDModel")
                )
            ):
                yield node.lineno, _SED_FROM_CONFIG_REASON
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr == "precompute_spectroscopy"
                and not (isinstance(fn.value, ast.Name) and fn.value.id in module_names)
            ):
                yield node.lineno, _PRECOMPUTE_METHOD_REASON
            if isinstance(fn, ast.Attribute) and fn.attr in _REMOVED_SED_MODEL_METHODS:
                yield node.lineno, _REMOVED_SED_MODEL_METHODS[fn.attr]
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr in _APPROX_METHODS
                and any(kw.arg == "fast" for kw in node.keywords)
            ):
                yield node.lineno, _FAST_KEYWORD_REASON
            for kw in node.keywords:
                # The Gyr spelling as a keyword of any call (Parameters, build, dict).
                if kw.arg in _GYR_PRIOR_KEYS and _is_free_gyr_prior(kw.value):
                    yield node.lineno, _gyr_prior_reason(kw.arg)
        # A dict literal keyed by the Gyr spelling: the ``sfh={...}`` group form, or any
        # dict handed to SEDModel.build / Parameters. The key is specific enough that
        # every literal carrying it is flagged, whichever call it reaches.
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (
                    isinstance(key, ast.Constant)
                    and key.value in _GYR_PRIOR_KEYS
                    and _is_free_gyr_prior(value)
                ):
                    yield node.lineno, _gyr_prior_reason(key.value)


_MAGIC = re.compile(r"^\s*[%!]")


def _parse(source: str) -> ast.AST | None:
    """Parse Python, tolerating IPython magics. None if it still will not parse."""
    cleaned = "\n".join("" if _MAGIC.match(line) else line for line in source.splitlines())
    try:
        # Docs fences hold prose-escaped strings; a bad escape is not a removed call.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.parse(cleaned)
    except SyntaxError:
        return None


def scan_file(path: Path):
    """Yield (where, reason) for one .py, .ipynb, or docs .md file."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix == DOC_SUFFIX:
        for match in PY_FENCE.finditer(text):
            tree = _parse(match.group(1))
            if tree is None:
                continue
            line = text.count("\n", 0, match.start()) + 1
            for _lineno, reason in scan_tree(tree):
                yield f"fence at line {line}", reason
        return
    if path.suffix == ".py":
        tree = _parse(text)
        if tree is not None:
            yield from scan_tree(tree)
        return

    try:
        nb = json.loads(text)
    except json.JSONDecodeError:
        return
    for n, cell in enumerate(nb.get("cells", []), start=1):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source") or ""
        joined = "".join(src) if isinstance(src, list) else src
        tree = _parse(joined)
        if tree is None:
            continue
        for _lineno, reason in scan_tree(tree):
            # Notebook line numbers are per-cell; the cell is the useful locator.
            yield f"cell {n}", reason


def _is_scanned(path: Path, rel: str) -> bool:
    """Executable source anywhere, or markdown under ``docs/``."""
    if path.suffix in SUFFIXES:
        return True
    return path.suffix == DOC_SUFFIX and rel.startswith(f"{DOC_ROOT}/")


def iter_files(roots):
    for root in roots:
        root_path = REPO_ROOT / root
        if not root_path.exists():
            continue
        candidates = [root_path] if root_path.is_file() else sorted(root_path.rglob("*"))
        for path in candidates:
            if not path.is_file():
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            if not _is_scanned(path, rel):
                continue
            if any(part in EXCLUDE_PARTS for part in path.parts):
                continue
            if rel in EXCLUDE_FILES or rel.startswith(DOC_EXCLUDE_PREFIXES):
                continue
            yield path


# ---------------------------------------------------------------------------
# Advice in prose (#3547 D2). The AST scan cannot see a string, a docstring or a markdown
# paragraph, and those are where users read "call model.fit(...)". This pass reads the text of
# src/, the live docs and the live notebooks and flags SEDModel-fit advice.
# ---------------------------------------------------------------------------

#: A receiver that is an SEDModel by name, or an SEDModel built inline, calling ``.fit(``.
ADVICE = re.compile(
    r"(?<![\w.])(?:model|sed|sed_model)\.fit\("
    r"|SEDModel(?:\.build)?\([^()]*(?:\([^()]*\)[^()]*)*\)\.fit\("
    r"|\bGalaxy\.(?:from_arrays|from_observation|load_result)\b"
    r"|autoclass:: tengri\.Galaxy"
)
#: A line that explains the removal or the history is not advice.
ADVICE_SKIP = re.compile(r"removed|no longer|historical|was sugar|used to|formerly", re.IGNORECASE)
ADVICE_ROOTS = ("src", "docs", "notebooks", "README.md")
ADVICE_EXCLUDE_PARTS = ("archive", "internal", "history", "_build", "auto_examples")
ADVICE_EXCLUDE_FILES = ("docs/dev/20260404-refactor.md",)
ADVICE_SUFFIXES = (".py", ".md", ".rst", ".ipynb")


def advice_lines(text: str):
    """Yield ``(lineno, line)`` for each line of ``text`` that advises a removed spelling.

    A receiver assigned from ``ForwardModel`` or a ``Catalog`` anywhere in the same text is a
    legitimate ``.fit`` receiver (``model = ForwardModel.build(...)`` then ``model.fit(...)``).
    """
    forward_names = set(
        re.findall(r"\b(\w+)\s*=\s*(?:tengri\.)?(?:ForwardModel|Catalog|CatalogFitter)\b", text)
    )
    for lineno, line in enumerate(text.splitlines(), start=1):
        if ADVICE_SKIP.search(line):
            continue
        for match in ADVICE.finditer(line):
            token = match.group(0)
            receiver = re.match(r"(?:model|sed|sed_model)(?=\.fit)", token)
            if receiver and receiver.group(0) in forward_names:
                continue
            yield lineno, line.strip()
            break


def iter_advice_files(root: Path = REPO_ROOT):
    for top in ADVICE_ROOTS:
        base = root / top
        if not base.exists():
            continue
        for path in [base] if base.is_file() else sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in ADVICE_SUFFIXES:
                continue
            rel = path.relative_to(root).as_posix()
            if (
                any(part in ADVICE_EXCLUDE_PARTS for part in path.parts)
                or rel in EXCLUDE_FILES
                or rel in ADVICE_EXCLUDE_FILES
            ):
                continue
            yield path


def scan_advice(root: Path = REPO_ROOT):
    """Yield ``(path, lineno, line)`` for prose that advises SEDModel.fit or the Galaxy facade."""
    for path in iter_advice_files(root):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix == ".ipynb":
            try:
                cells = json.loads(text).get("cells", [])
            except json.JSONDecodeError:
                continue
            text = "\n".join(
                "".join(c["source"]) if isinstance(c.get("source"), list) else c.get("source", "")
                for c in cells
            )
        for lineno, line in advice_lines(text):
            yield path, lineno, line


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        help="Repository-relative path to scan (repeatable). "
        f"Defaults: {', '.join(DEFAULT_ROOTS)}.",
    )
    args = parser.parse_args(argv)

    violations = []
    for path in iter_files(args.roots or list(DEFAULT_ROOTS)):
        for where, reason in scan_file(path):
            violations.append((path.relative_to(REPO_ROOT), where, reason))

    advice = [] if args.roots else list(scan_advice())
    if advice:
        print(f"FAIL: {len(advice)} line(s) advise a removed API (SEDModel.fit or Galaxy)\n")
        for path, lineno, line in advice:
            print(f"  {path.relative_to(REPO_ROOT)}:{lineno}  {line[:100]}")
        print("\nFix: say `ForwardModel.build(sed=model).fit(...)` (or `forward.fit(...)`).")
        if not violations:
            return 1
        print()

    if not violations:
        print("OK: no removed API spellings in executable source or advice text")
        return 0

    print(f"FAIL: {len(violations)} removed API call site(s)\n")
    for path, where, reason in violations:
        print(f"  {path}:{where}  {reason}")
    print(
        "\nFix: rewrite the call site with the replacement named above.\n"
        "A notebook counts -- reproduction/*.ipynb and its docs/ copy are committed\n"
        "source, and nothing else in CI executes them.\n"
        "If the file must call the removed spelling to prove it raises, add it to\n"
        "EXCLUDE_FILES with a justification."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
