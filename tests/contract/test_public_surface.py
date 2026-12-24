# SPDX-License-Identifier: BSD-3-Clause
"""Lock the advertised top-level public surface of `tengri`.

Phase 2 of the API cleanup (2026-05) trimmed `tengri.__all__` and moved
result classes, observation classes, fitters, and config dataclasses
into sub-namespaces (`tengri.results`, `tengri.observation`,
`tengri.inference`, `tengri.config`). This test pins the new layout and
asserts the deprecation shims still resolve old import paths.

Plan: docs/dev/api_migration_v0.x.md, ~/.claude/plans/i-want-you-to-lazy-acorn.md
"""

from __future__ import annotations

import warnings

import pytest

import tengri

pytestmark = pytest.mark.contract
# Canonical locations of names that used to live at the top level. Each
# entry pins that the new path still resolves cleanly (no DeprecationWarning).
_RELOCATED: dict[str, tuple[str, str]] = {
    "LineFluxData": ("tengri.observation", "LineFluxData"),
    # (SpectralIndexDef / SpectralIndexData re-promoted to top-level as of #511.)
}

# Frozen target list. Adding to or removing from this list is a deliberate
# public-API change and should be reviewed.
EXPECTED_ALL = frozenset(
    {
        # Core
        "Exponential",
        "FilterConvention",
        "FilterCurve",
        "FlatSlab",
        "ForwardModel",
        "Parameters",
        "parse_groups",
        "Population",
        "PopulationSEDModel",
        "SEDModel",
        "Sersic",
        "SpatialModel",
        "SpatialSEDModel",
        "WavePrecomp",
        "SpectrumPrecomp",
        "FeaturePrecomp",
        # Component-extension surface — demoted to `tengri.protocols.*`,
        # no longer advertised at top level (importable for back-compat).
        # Physics modules
        "agn",
        "builders",
        "dust",
        "igm",
        "nebular",
        "radio",
        "sfh",
        "sps",
        "stellar",
        "xray",
        # Layer modules
        "citations",
        "config",
        "cosmology",
        "filters",
        "inference",
        "io",
        "measure",
        "observation",
        "pipeline",
        "plot",
        "preprocessing",
        "presets",
        "recipes",
        "results",
        "units",
        "vmap_chunked",
        # Registry verbs
        "describe",
        "describe_agn_block",
        "describe_agn_model",
        "describe_dust_emission_model",
        "describe_dust_law",
        "describe_inference_method",
        "describe_nebular_backend",
        "describe_parameter",
        "describe_property",
        "describe_recipe",
        "describe_sfh_model",
        "examples",
        "explain",
        "help",
        "list_age_kernels",
        "list_agn_blocks",
        "list_agn_models",
        "list_all",
        "list_approx_configs",
        "list_components",
        "list_dust_emission_models",
        "list_dust_laws",
        "list_dust_models",
        "list_filter_conventions",
        "list_filters",
        "list_foreground_laws",
        "list_imfs",
        "list_instruments",
        "list_presets",
        "list_registered_filters",
        "list_remote_ssps",
        "list_spatial_models",
        "list_synthetic_bands",
        "load_alma_band",
        "load_custom_filter",
        "load_filter_from_dsps_file",
        "load_filter_from_dsps_transmission_curve",
        "load_tophat_filter",
        "register_filter",
        "register_filter_from_file",
        "unregister_filter",
        "list_igm_models",
        "list_inference_methods",
        "list_metallicity_modes",
        "list_nebular_backends",
        "list_parameters",
        "list_plots",
        "list_properties",
        "list_radio_blocks",
        "list_radio_models",
        "list_recipes",
        "list_sfh_models",
        "list_shock_models",
        "list_xray_models",
        "ParameterRecord",
        "print_components_bibtex",
        "recipe_parameters",
        "search",
        "suggest_parameters",
        "summary",
        "tutorial",
        # Runtime verbs (cache machinery demoted to tengri.utils.jax_cache /
        # tengri.inference.jit_engine — clear_cache is the only top-level entry)
        "cite_components",
        "clear_cache",
        "doctor",
        "download_ssp",
        "list_available_ssps",
        "list_known_ssps",
        # SSP loaders (closes #496)
        "load_ssp",
        "load_ssp_data",
        "SSPData",
        # Dust-emission template loaders (closes #803)
        "load_astrodust_hd23",
        "load_pahspec_draine2021",
        # Component helpers (closes #497 / #498)
        "igm_transmission",
        "igm_transmission_madau",
        "igm_transmission_meiksin06",
        "velocity_broaden",
        "apply_lsf",
        # GP-noise kernels + spectral-index helpers (closes #511)
        "exp_squared_kernel",
        "matern32_kernel",
        "gp_noise_covariance",
        "SpectralIndexDef",
        "SpectralIndexData",
        "STANDARD_INDICES",
        "measure_index_jax",
        # Composite spectral indices (closes #505)
        "CompositeIndexDef",
        "STANDARD_COMPOSITE_INDICES",
        # Per-age stellar mass-remaining curve (closes #447)
        "compute_mass_remaining_fraction",
        "register_component",
        # Exceptions
        "BackendError",
        "ConfigError",
        "DeadFitError",
        "InferenceError",
        "ParameterError",
        "TengriError",
        "TengriIOError",
        # Priors
        "Fixed",
        "Gaussian",
        "Laplace",
        "LogNormal",
        "LogUniform",
        "StudentT",
        "Uniform",
        # Sentinels (used in every recipe + 100+ tests)
        # The FIXED sentinel was removed; `Fixed(DEFAULT)` replaces it.
        "DEFAULT",
        "FREE",
        # Forward-model outputs and helpers
        "PriorPredictive",
        "SEDResult",
        # Top-level convenience verbs
        "fit_batch",
        # Bayesian model averaging over per-model evidences (nss/laplace/hmc_is)
        "bma_weights",
        "bma_resample",
        # Catalog fitting — the astronomer-facing noun (#1317, spec §6.2)
        "Catalog",
        # Data discovery helpers
        "data_path",
        # Object model — the measurement record (razor: Observation is the
        # instrument schema, Data the per-galaxy record; #1321, spec §3.2).
        "Data",
        # Object model — the instrument-schema family, re-promoted (#1338).
        "Observation",
        "Photometry",
        "Spectroscopy",
        "NoiseModel",
        "LineList",
        # Emission-line treatment on Observation (#3606)
        "LineTreatment",
        "PolynomialCalibration",
        "ZeroPoints",
        "Posterior",
        "load_filter",
    }
)


def test_all_matches_expected() -> None:
    """`tengri.__all__` must equal the frozen target. Drift = deliberate review."""
    actual = set(tengri.__all__)
    extra = actual - EXPECTED_ALL
    missing = EXPECTED_ALL - actual
    assert not extra, f"Unexpected names in tengri.__all__: {sorted(extra)}"
    assert not missing, f"Missing from tengri.__all__: {sorted(missing)}"


def test_all_entries_resolve_without_warning() -> None:
    """Every entry in `__all__` must resolve cleanly (no DeprecationWarning)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for name in tengri.__all__:
            getattr(tengri, name)
        deprecations = [
            w
            for w in caught
            if issubclass(w.category, DeprecationWarning)
            and any(rel in str(w.message) for rel in _RELOCATED)
        ]
    assert not deprecations, (
        f"Top-level __all__ entries triggered relocation warnings: "
        f"{[str(w.message) for w in deprecations]}"
    )


@pytest.mark.parametrize("old_name", sorted(_RELOCATED))
def test_relocated_symbols_no_longer_at_top_level(old_name: str) -> None:
    """Names moved into sub-namespaces must no longer resolve at ``tengri.<name>``."""
    with pytest.raises(AttributeError):
        getattr(tengri, old_name)


@pytest.mark.parametrize(
    ("module_path", "attr"),
    sorted({(mod, attr) for (mod, attr) in _RELOCATED.values()}),
)
def test_canonical_paths_resolve_cleanly(module_path: str, attr: str) -> None:
    """The new canonical path must resolve without any DeprecationWarning."""
    import importlib

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        module = importlib.import_module(module_path)
        value = getattr(module, attr)
    assert value is not None
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not deprecations, (
        f"{module_path}.{attr} emitted DeprecationWarning: "
        f"{[str(w.message) for w in deprecations]}"
    )


def test_unknown_attribute_raises_attribute_error() -> None:
    """The shim must not silently swallow typos."""
    with pytest.raises(AttributeError, match="has no attribute 'NotARealName'"):
        tengri.NotARealName  # noqa: B018


# The curated tab-completion surface (``tengri.__dir__``) is intentionally
# smaller than ``__all__``, but it must still expose the symbols a fresh user
# reaches for in the first ten lines of the quickstart — otherwise
# ``tengri.<TAB>`` and ``dir(tengri)`` hide the SSP loaders, the FREE/DEFAULT
# build sentinels, and the construction helpers. (Fresh-user audit 2026-07.)
_FIRST_SESSION_SYMBOLS = (
    "load_ssp",
    "load_ssp_data",
    "download_ssp",
    "list_known_ssps",
    "SSPData",
    "SEDModel",
    "ForwardModel",
    "builders",
    "recipes",
    "fit_batch",
    "FREE",
    "DEFAULT",
    "Fixed",
    "Uniform",
    "PopulationSEDModel",
    "SpatialSEDModel",
)


@pytest.mark.parametrize("name", _FIRST_SESSION_SYMBOLS)
def test_first_session_symbols_are_tab_completable(name: str) -> None:
    """Every first-session entry point must appear in ``dir(tengri)``."""
    assert name in dir(tengri), f"{name} is public but hidden from tab-completion"


def test_every_curated_dir_name_resolves() -> None:
    """No curated tab-completion name may 404 on attribute access."""
    for name in dir(tengri):
        assert hasattr(tengri, name), f"curated name {name!r} does not resolve"


# Analytic mean-SFH shapes, flat-importable off ``tengri`` even though none
# is in ``__all__`` (matching every other physics function -- SFH shapes are
# reached in practice via the ``sfh={'type': ...}`` build grammar, not a
# top-level import, so they are demoted-by-omission rather than curated).
# Task 11 item 9: ``declining_exponential`` (the FSPS/bagpipes "tau" shape,
# registered SFH type ``"tau"``) was missing from this flat set while its
# siblings were present -- ``tengri.declining_exponential`` raised
# AttributeError though ``tengri.sfh.declining_exponential`` worked.
_SFH_MEAN_SHAPE_NAMES = (
    "exponential",
    "delayed_exponential",
    "declining_exponential",
    "constant",
    "delayed_tau",
    "dpl",
    "double_powerlaw",
)


@pytest.mark.parametrize("name", _SFH_MEAN_SHAPE_NAMES)
def test_sfh_mean_shape_functions_are_flat_importable(name: str) -> None:
    """Every analytic mean-SFH shape resolves directly off ``tengri``."""
    assert hasattr(tengri, name), f"tengri.{name} does not resolve"
    assert getattr(tengri, name) is getattr(tengri.sfh, name), (
        f"tengri.{name} and tengri.sfh.{name} are different objects"
    )
