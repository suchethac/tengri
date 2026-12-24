# Where things live

A one-page guide to the `src/tengri/` layout, written for astronomers opening
the codebase for the first time.

This is **not** an exhaustive package reference — it's a "if I want to edit X,
where do I look?" cheat sheet. Pair it with `style-and-voice.md` (how to write)
and `docstring-standard.md` (how to document).

## The physics is in `components/`

One directory per physics block. Open the one that matches what you want to
edit:

| Want to edit... | Open |
|---|---|
| Star formation history shape, GP-based bursty SFH | `components/stellar/sfh/` |
| Stellar spectra, SSP grids, mass remaining | `components/stellar/sps/` |
| Derived stellar properties (formed and surviving mass, sSFR, luminosity-weighted ages, UV colors, ionizing output) and their property-catalog registration | `components/stellar/properties.py` |
| Dust attenuation laws (Calzetti, Charlot+Fall, …) | `components/dust/attenuation.py` |
| Two-component screen depths and parameterization (`'tau_bc_diff'` or `'tauv_mu'`: total `tau_v` and diffuse fraction `mu`) | `components/dust/_apply.py` (`screen_optical_depths`), declarations in `components/dust/_params.py`; tests `tests/contract/test_dust_tauv_mu_grammar.py`, `tests/contract/test_two_component_native_unchanged.py`, `tests/regression/dust/test_tauv_mu_build_path.py`, `tests/components/dust/test_tauv_mu_parameterization.py` |
| Chevallard+13 optical-depth-dependent diffuse-ISM law (`chevallard13`) | `components/dust/attenuation.py` (`chevallard13`); tests `tests/components/dust/test_chevallard13_law.py`, `tests/components/dust/test_chevallard13_plumbing.py` |
| Dust IR emission (modified BB, Casey, Dale, DL07, PAH) | `components/dust/emission/` (`analytic/` closed-form components, `templates/` library components) |
| Dust energy-balance integral (`L_absorbed`, LyC-masked) | `forward/energy_balance.py` (canonical `bolometric_absorbed`, #922); fast-path LUT in `components/dust/energy_balance_precompute.py` |
| Nebular continuum + line emission | `components/nebular/` |
| Nebular backend selection (`config.backend` name to class), a backend's declared parameters and capabilities | `components/nebular/_models.py` (`nebular_backend_classes`, `resolve_nebular_backend`); each backend class in `components/nebular/` declares its own members; shared defaults in `components/nebular/_shared.py` (`NebularBackendDefaults`); ADR-0024 |
| Nebular backend defaults a backend overrides (`call_kwargs`, `split_nebular`, `extra_derived`, `line_catalog_kwargs`, `precompute_check`) | `components/nebular/_shared.py` (`NebularBackendDefaults`); overrides on the backend class |
| Gutkin+2016 H II line tables (`neb={'type': 'gutkin16'}`) | `components/nebular/gutkin16.py` (`Gutkin16Backend`); grid `data/gutkin16_grid.h5`, built by `scripts/build_gutkin16_grid.py` from `data/neogal/`; tests `tests/components/nebular/test_gutkin16_backend.py`, `tests/components/nebular/test_gutkin16_grid_regen.py`, `tests/contract/test_gutkin16_grammar.py` |
| AGN disc / torus / NLR / BLR | `components/agn/` |
| IGM transmission | `components/igm/` |
| H2 rotational level populations (non-LTE) | `components/molecular/h2_levels.py`; data `src/tengri/data/h2_levels/` (`PROVENANCE.md`), built by `scripts/build_h2_level_data.py`; tests `tests/components/molecular/test_h2_levels.py` |
| Radio synchrotron + free-free + jets | `components/radio/` |
| X-ray (XRBs + AGN corona) | `components/xray/` |

Each component package has:
- `component.py` — the bare `SEDComponent` Protocol adapter (used by stellar, IGM, and other components with rich state)
- `<name>_model.py` — single-file `SEDModelComponent`s (added 2026-05; the default authoring style for new models)
- `_params.py` — the parameters this component owns (priors, descriptions, units)
- `*.py` for the actual physics (e.g. `attenuation.py`, `emission.py`)
- `*_precompute.py` for filter-preintegrated lookup tables (optional)

**North-star file for style:** `components/dust/attenuation.py` reads like
prose from Charlot & Fall (2000) with a Python skeleton attached. Copy its
rhythm.

## Adding a new model

For most new models — closed-form attenuation laws, dust IR libraries, AGN
torus libraries, nebular emulators — write **one file** at
`components/<domain>/<name>_model.py` subclassing `SEDModelComponent`. The
canonical small example is
[`components/dust/wg00_model.py`](../../src/tengri/components/dust/wg00_model.py);
a library example is
[`components/agn/skirtor_model.py`](../../src/tengri/components/agn/skirtor_model.py).

The base class lives at
[`components/sed_model_component.py`](../../src/tengri/components/sed_model_component.py).
For the how-to and the contract, see
[`docs/dev/sed-model-components.md`](sed-model-components.md); for the
build path, the single `_REGISTRY` dispatch, and the per-domain table, see
[`model-construction.md`](model-construction.md) (the canonical narrative —
[`forward-model-architecture.md`](archive/forward-model-architecture.md) is kept as
a historical design doc).

The bare `SEDComponent` Protocol stays as the fallback for models that don't
fit the `predict(p, sed_in, wave, **inputs)` shape — stellar (rich state
machine), IGM (observer-frame transformation). The canonical bare-Protocol
reference is `components/radio/component.py`.

## Defining parameters

Each component owns its own `_params.py` (see the list above and the
`tengri.parameters` package docstring). To add or rename a parameter:

1. Edit the right `_params.py` (the component's, NOT a central registry).
2. The registry in `tengri.parameters.registry` picks it up automatically on
   the next process start.
3. Cross-check with `tools/check_param_prefixes.py` (CI guard).

A reparametrization of a parameter group (sampled latents standing for physical names) is a
`GroupTransform` in `src/tengri/parameters/group_transforms.py`, declared once on the SFH
family's registry entry (see `_DECLINING_EXP_AGE_TAU_TRANSFORM` in
`components/stellar/sfh/registry.py`). Consumers call `physical_params`, `publish_physical` and
`latents_from_physical`; do not write a private map at a call site.

## Observation, fitting, inference

| Layer | Where |
|---|---|
| Photometry + spectroscopy data containers | `observation/` |
| Filter curves and filter management | `observation/filters/` |
| Noise models (Gaussian, Student-t, GP, calibration marginalization) | `observation/noise.py`, `observation/calibration.py` |
| Emission-line marginalization | `observation/eline_marginalization.py` |
| One linear-Gaussian marginal shared by calibration and emission lines | `observation/linear_marginal.py` |
| Instrument LSF (Gaussian) and the DESI/PFS banded resolution matrix | `observation/spectrum.py` (`apply_lsf`), `observation/banded.py` (`banded_matvec`, `resolution_bands_from_desi`, `block_diagonal_bands`) |
| Loading a DESI coadd (per-camera b/r/z grids + their resolution matrices) | `io/instruments.py` (`read_spectrum`, `InstrumentDefinition`; the DESI layout in `io/desi.py`) |
| The `Fitter` class and JIT-cached engines | `inference/fitter.py`, `inference/jit_engine.py` |
| The one data term (positive log-likelihood of one structure, shared by `Fitter` and the hierarchical flat seam) | `inference/data_term.py` (`build_data_term`, `build_data_args`) |
| MCMC / VI / Pathfinder backends | `inference/backends/` |
| The one adapted-chain runner for the MCMC families (`ChainProgram`, `Adaptation`, `adapt_chain` / `sample_chain` / `run_chain`) | `inference/backends/mcmc/chain_program.py` |
| Likelihood implementations | `inference/likelihoods/` |
| Batched spectroscopic likelihood and MAP across a catalog (one compile per bucket) | `inference/batched_spectro.py`, `observation/batched.py`; see [`batched-spectroscopy.md`](batched-spectroscopy.md) |
| Posterior containers + diagnostics | `inference/posterior.py` |

## Forward model assembly

| Want to... | Open |
|---|---|
| Reach the forward model from inference | `forward/forward_model.py` (`ForwardModel` — outer shell + `.build()` + `.predict()`). Single- and multi-population; the latter uses the `"<pop>.<prefix>_<param>"` namespace per ADR-0012. |
| Compose populations | `forward/population.py` (`Population(name, sed, spatial=None)` — one SubModel pair per population; names must be distinct and must not contain `.`) |
| Sum predictions across populations | `observation/joint_observation.py` (`JointObservation.predict_summed` — linear-flux sum across populations per channel) |
| Find the SubModel Protocol | `protocols/submodel.py` — runtime-checkable contract (`run`, `declared_parameters`) |
| Build the SED end to end | `forward/sed_model.py` (the `SEDModel` class — the SED chain; satisfies `SubModel` directly via `.run()` + `.declared_parameters()`) |
| Write / edit a spatial profile (Sérsic, exponential, flat slab) | `components/spatial/<name>.py` — subclass `SpatialModelComponent` (auto-discovered free params, default `apply()` writes `state.derived["spatial_profile_2d"]`) |
| Find the SpatialComponent Protocol | `protocols/spatial.py` — runtime-checkable mirror of `SEDComponent` |
| Compose a list of spatial components into one sub-model | `forward/spatial_model.py` — `SpatialModel(components=[...])` satisfies `SubModel` |
| Join a SED chain with a spatial chain for joint fits | `forward/spatial_model.py` — `SpatialSEDModel(sed=..., spatial=...)` runs SED then Spatial |
| Understand how the forward pass is compiled (exact vs `WavePrecomp`/`SpectrumPrecomp`) | `forward/sed_model.py` (`approx=` handling + `predict_observables_jit`) and `forward/orchestrator.py` (`run_components`) |
| Wire a new physics component into the pipeline | `forward/component_factory.py` (`build_components` + the `_resolve_registry_component` seam) |
| Add filter-preintegration to a new component | `forward/precompute/` (registry) + new `*_precompute.py` next to the component |

## User-facing public API

Top-level imports — `from tengri import …`. The full surface is enumerated in
`src/tengri/__init__.py`. The main entry points are:

- `SEDModel`, `Parameters`, `Fitter` — the three you'll touch most often
- `recipes` — pre-built model recipes (`recipes.star_forming_photometry()` etc.)
- `Photometry`, `Spectroscopy`, `Observation`, `NoiseModel` — observational data
- `Posterior`, `MockData`, `FitResult` — inference outputs

The thin re-export namespaces `tengri.cosmology`, `tengri.units`, `tengri.plot`,
`tengri.filters` exist purely so you can write
`from tengri.cosmology import angular_diameter_distance` instead of
`from tengri.utils.cosmology import …`. They are deliberate.

## Navigating the two big spine files

The two largest modules are deliberately long (splitting them was declined —
see #847); navigate them by section instead of scrolling:

**`forward/sed_model.py`** (~6k lines) reads top-to-bottom as:
`WavePrecomp`/`SpectrumPrecomp` approx configs → `SEDModel.__init__` (the
`_init_<domain>()` chain: observation, ssp, sfh, metallicity, dust, igm,
nebular, agn, multiwavelength, instrument, cosmology) → internal param
accessors (`_get_internal_params`) → prediction
methods (`predict_sfh` / `predict` → `pred.rest_sed()` / `pred.obs_sed()` /
`predict_photometry` / `predict_spectrum`) → the JIT kernel builder
(`predict_observables_jit`, `_template_data_for_jit`) → component-chain
assembly (`_build_component_chain`) → `SEDModel.build()` / `from_config()`
→ thin `fit*`/`mock*` delegates into `forward/convenience.py`.

**`inference/fitter.py`** (~3k lines): `Fitter.__init__` → method resolution
(`resolve_method`) → the compile cache (`CompileCache` interplay, smart-lean
vs persistent) → `Fitter.run()` (dispatches through the backend registry in
`inference/_registration.py`; every backend receives an `InferenceContext`,
ADR-0010) → posterior-sample drawing helpers.

## Where things definitely are NOT

- **Not in `protocols/`** — `protocols/` holds *interface definitions*
  (`SEDComponent`, `DerivedState`, `ForwardState`, etc.), not business logic.
  The real forward-model orchestrator is `forward/sed_model.py`.
  (This directory was called `core/` before May 2026 — the old path still
  works via a one-shot DeprecationWarning shim.)
- **Not in `bench/`, `profiling/`, `preprocessing/`** — these are auxiliary
  packages (benchmarks, profiling helpers, data hygiene). The actual physics
  and inference are in `components/`, `observation/`, `inference/`,
  `forward/`.
- **Not in `presets/`** — that's a small library of canned model + observation
  pairs for tests and demos, not the recipes you'd use day-to-day. For those,
  use `tengri.recipes`.

