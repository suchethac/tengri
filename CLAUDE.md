# Claude Code Instructions for tengri

**Read `AGENTS.md` first.** It holds the route of a change, the fix discipline, the evidence a PR carries and the maintainer's standing rulings. This file holds the code conventions.

## Project overview

Differentiable SED fitting code in JAX. Models galaxy star formation histories as IFT correlated fields with PSD-governed burstiness priors. Builds on DSPS for the cosmology, metallicity weights, surviving-mass fractions and the SSP grid format; the composite-stellar-population integral on the default path is tengri's own CIC kernel (`sfh={'age_kernel': 'cic'}`), with DSPS's histogram kernel available as `'dsps'` for cross-code parity (#1727).

**Name:** `tengri`.
**Paper draft:** *(private paper draft)*
**Paper I:** Methods + mock recovery. **Paper II:** Real data.

## Build/test commands

```bash
# Lint and format (ALWAYS run before committing)
.venv/bin/ruff check src/ tests/
.venv/bin/ruff format --check src/ tests/
.venv/bin/ruff check --fix src/ tests/    # auto-fix
.venv/bin/ruff format src/ tests/          # auto-format

# Tests — the default run is the PR-gating fast tier, in parallel (~7.3k tests)
.venv/bin/pytest tests/ -q

# The heavy trees (tests/inference, tests/integration) are auto-marked `slow`
# in tests/conftest.py and deselected by default: 15% of the tests, but the
# overwhelming majority of the wall clock (test_user_scenarios alone runs about 9 min).
# They run in CI as a schedule/label-gated job.
.venv/bin/pytest tests/ -q -m 'slow and not vi'            # the heavy trees, excluding VI
.venv/bin/pytest tests/ -q -m 'not crossval and not vi'  # everything (fast + slow), excluding VI

# Benchmarks (run after changes to forward model or inference)
JAX_PLATFORMS=cpu .venv/bin/python bench/scripts/benchmark_forward_model.py
JAX_PLATFORMS=cpu .venv/bin/python scripts/test_vi_memory_hybrid.py

# Notebook sync (jupytext percent-format)
cd notebooks && jupytext --sync *.py

# Cross-validation (NOT run by default; VI remains excluded)
.venv/bin/pytest -m 'crossval and not vi' tests/crossval/

# Variational inference (manual only until after publication)
.venv/bin/pytest tests/ -q -m vi
```

The `vi` marker means a test fits or samples with variational inference. It is
excluded from every automated run until after publication (owner, 2026-12-16);
run it by hand with `-m vi`.

## JAX persistent compilation cache

`import tengri` auto-enables a persistent on-disk JAX compile cache at
`~/.cache/tengri_jax_cache` so notebook restarts, slurm tasks, and benchmark
worker subprocesses all skip the expensive first compile (geoVI ~75 s, MGVI
~10 s). Configure via env:

```bash
export TENGRI_JAX_CACHE_DIR=/scratch/$USER/jax_cache  # custom location
export TENGRI_DISABLE_JAX_CACHE=1                     # opt out
export TENGRI_JAX_CACHE_MAX_GB=8                      # size cap; 0 = unbounded
```

**The cache is held to 8 GiB by tengri, not by JAX** (`import tengri` runs
`trim_cache`: least-recently-used entries are deleted down to 80 % of the budget,
non-blocking, skipped if another process is trimming; JAX stays uncapped,
`jax_compilation_cache_max_size=-1`, because its own eviction lock serialized
batch writers, #3623). Before #1507 nothing passed a cap — `import tengri` left it at JAX's
`-1` (unlimited) — and combined with `min_compile_time_secs=0` below, which
persists every compiled kernel, the directory was measured
at **141 GB** on a 48 GB machine. `tengri.clear_cache()` now returns the bytes
it reclaimed.

A sibling cache at `~/.cache/tengri_precomp` persists the WavePrecomp
photometry z-table (the dominant numpy cost of a free-redshift
`SEDModel.build` — the JAX cache cannot help it). Content-hashed on
(SSP grid, filters, z grid, quadrature flags); the first build of a
combination pays the quadrature, later builds load the npz in
milliseconds. `TENGRI_PRECOMP_CACHE_DIR` / `TENGRI_DISABLE_PRECOMP_CACHE`
mirror the JAX-cache knobs. The pytest suite disables it globally in
`tests/conftest.py` (hermeticity); its contract tests opt back in.

`import tengri` requests `min(4, cores)` host CPU devices by default, before its own
`import jax` (it appends `--xla_force_host_platform_device_count=<n>` to `XLA_FLAGS` and sets
`TENGRI_HOST_DEVICES_DEFAULT=<n>` to mark that flag as tengri's own). `TENGRI_HOST_DEVICES=<n>`
asks for a different count and `TENGRI_HOST_DEVICES=1` opts out. A child process that inherits
the defaulted environment and sets `TENGRI_HOST_DEVICES` gets its own count: the marked default
flag is replaced. A user-written `XLA_FLAGS` host count (no marker) still wins. If JAX's backend is already up when tengri is
imported, the default request is dropped with one INFO line (an explicit request raises).
With the devices in place, `run_nuts` / `run_dynamic_hmc` `chain_parallel="auto"` maps one
chain per device (`"pmap"`); with too few devices on CPU it runs the chains one after another
(`"sequential"`, one compiled single-chain program), not `"vmap"`. Measured 2026-12-19, NUTS
default budget, 4 chains, warm, ms per chain-gradient: quickstart pmap 0.084, sequential
0.31, vmap 0.50; uv_to_mir pmap 3.02, sequential 2.91, vmap 4.2 (vmap waits for the deepest
tree in the batch). See `docs/dev/inference_methods.md` ("CPU Chain Parallelism").

**Allocator setting during fits (#4579).** jaxlib's CPU backend allocates scratch arrays on every
evaluation, and glibc does not reuse them inside one compiled block, so a SKIRTOR fit's heap grew
by gigabytes. Each fit surface runs its backend inside `bounded_scratch_memory()`
(`utils/scratch_memory.py`); a new fit surface must do the same
(`tests/contract/test_scratch_memory.py`). Standalone profiling loops need
`MALLOC_MMAP_THRESHOLD_=65536` to show the memory a fit uses.

After upgrading JAX (`pip install -U jax`), wipe stale entries:

```python
import tengri; tengri.clear_cache()
```

Default `min_compile_time_secs=0` persists every compiled kernel, including
the short eager primitives `Fitter` construction dispatches one at a time.
Threshold history: 5.0 (≤ 2026-05-04, skipped the orchestrator chain), 0.5
(≤ 2026-05-22, missed per-filter micro-compiles), 0.05 (≤ 2026-12-11, never
wrote the eager primitives, so every process recompiled them), 0 (current). See
`docs/performance/compilation.md` for full details.

## Naming contract (MANDATORY)

**Read `docs/dev/NAMING_CONTRACT.md` before writing any new code, renames, or refactors.**

Canonical names: `SEDModel`, `Parameters`, `Spectroscopy`, `NoiseModel`, `LineList`, `PopulationFitter`.
Deprecated aliases (never use in new code): `Model`, `ParamSpec`, `SpectroscopyConfig`, `NoiseConfig`, `LineCatalog`, `HierarchicalFitter`.

**Spelling (NAMING_CONTRACT §10):** all identifiers and prose use **American English** (`color`, `normalize`, `catalog`, `center`, `finalize`, `marginalized` — never `colour`, `normalise`, `catalogue`, …). Exception: external data-contract keys keep their upstream spelling (e.g. the Synthesizer HDF5 keys `ionisation_parameter`, `log10_specific_ionising_luminosity`).

## Code style

- **Ruff** linting + formatting, config in `pyproject.toml` — zero violations required
- Pure JAX functions (no side effects, JIT-compatible)
- Numpydoc docstrings, snake_case, line length 99
- Immutable arrays (`.at[].set()`)
- Units: **years** (time), **Angstrom** (wavelength), **Msun/yr** (SFR), **erg/s/Hz** (SED luminosity L_nu)
- 64-bit precision: `jax.config.update("jax_enable_x64", True)` at `import tengri`; **pure float32 is a supported mode** (`JAX_ENABLE_X64=0` before Python starts, #1206), so new code must not form an erg/s-scale linear intermediate (`total_mass * L_sun`, `4 pi d_L^2`, `10**log_nion`, ...): carry it as a log10 offset through `utils/scale.py` (`apply_log10_scale`, `pow10`, `log10_four_pi_dl2`, `representable_floor` / `representable_denominator`), and publish luminosities in `Lsun` or as `log_*` (NAMING_CONTRACT §4c). Tests measure float32 against float64 inside the test (`with jax.enable_x64(False)`); **never set `JAX_ENABLE_X64=0` for pytest** — `tests/conftest.py` forces x64 on and the env var makes the float64 reference arms run in float32
- Greek letters (sigma, xi, theta) allowed in docstrings/comments
- **Voice rules** (defensive code, narration, single-use helpers): see [`docs/dev/style-and-voice.md`](docs/dev/style-and-voice.md)

## Documentation (MANDATORY)

**Read `docs/dev/docstring-standard.md` before writing any new function, class, or method.**

**Tier rules (quick reference):**
- **Tier 1 — Public API** (symbols in `__init__.py`): full numpydoc — Parameters, Returns, Raises, Notes (JIT flag), References, Examples.
- **Tier 2 — Scientific functions** (`components/`, `forward/`, `observation/`): Parameters, Returns, Notes (JIT flag + equations + approximation flags), References.
- **Tier 3 — Utilities** (`utils/`, `config/`, `analysis/`): Parameters, Returns minimum.
- **Tier 4 — Private helpers** (`_` prefix): one-sentence summary; Parameters if non-obvious.

**Non-negotiable rules — every violation is a bug:**
- Units ALWAYS in brackets in parameter descriptions: `[erg/s/Hz]`, `[yr]`, `[Msun/yr]`.
- Array shapes ALWAYS annotated: `array_like, shape (n_wave,)` for inputs, `ndarray, shape (n_wave,)` for outputs.
- `.. math::` directive MANDATORY for any function implementing a physical formula. Define every variable with units after the equation.
- Approximations MUST be flagged: *"Approximation of Eq. X in Author+Year — valid for A < B."* Undocumented approximations are a correctness failure.
- Citations MANDATORY when any formula or algorithm comes from a paper. Use `.. [N]` in References with exact title, journal, arXiv ID, and DOI. Never write citations from memory — verify against authoritative sources.
- Reference codes MUST be credited in Notes: *"Implements the same model as Prospector (Johnson et al. 2021 [N]_); validated against it."* Never describe tengri code as ported/copied/adapted from another codebase: implementations are independent. External template/SSP **data** files are "repackaged", with attribution.
- JIT/grad/vmap compatibility MUST be stated in Notes for all `components/` and `forward/` functions.
- VERIFY equations against the original paper before writing — do not rely on memory or other code.

**Where docs go.** `docs/` serves two audiences and `docs/conf.py` publishes only one of
them: the `exclude_patterns` list there keeps the whole contributor-only side out of the
built site. Check that list before adding a page — being excluded is the default for
anything a user is not meant to read.

- Agent-authored design plans and specs → `docs/internal/plans/` and
  `docs/internal/specs/`. The brainstorming skill defaults to writing under a
  docs/superpowers/ directory instead; this line is the project preference that overrides
  that default, and the old tree was moved so a single `internal` exclude covers every
  contributor-only page.
- Contributor handbook (naming, style, architecture narratives) → `docs/dev/`.
- Anything a user should read → the published tree, plus a toctree entry in
  `docs/index.md`. A page that is neither excluded nor in a toctree builds as an orphan
  and emits a warning.

## Package structure

**For "where do I look to edit X?" — see [`docs/dev/where-things-live.md`](docs/dev/where-things-live.md).**

Layout: `parameters/ -> components/ -> forward/ -> observation/ -> inference/ -> analysis/ -> config/ + utils/`. Public API re-exported at `src/tengri/__init__.py`.

Key directories:
- `protocols/` — Protocols (`SEDComponent`, `ObservationModel`, `Likelihood`, `DerivedState`) + `SEDModelComponent` contract; consumed by the forward pipeline (ADR-0009/0011/0019)
- `parameters/` — Parameters class, priors, param translation
- `components/` — SED physics: sfh/, sps/, dust/, nebular/, agn/, igm/, radio/, xray/
- `forward/` — SEDModel, pipeline, component_factory (the `_REGISTRY` dispatch seam), precompute/ (protocol+registry). Band tables are built by each component's precompute adapter through `forward/precompute/band_table.py`, memoized in `SEDModel._band_tables`, with decline reasons owned by the adapter (ADR-0021).
- `observation/` — photometry, spectroscopy, filters, noise, emission lines, `linear_marginal` (the one linear-Gaussian marginal)
- `inference/` — fitter, posterior, all inference methods (vi, mcmc, nss, map, etc.)
- `analysis/` — diagnostics, plotting, simulate, mock
- `config/` — config dataclasses (internal lowering artifacts — build models via `SEDModel.build` grammar; top-level `tengri.DustConfig` etc. emit DeprecationWarning since 2026-07), exceptions, display, deprecation
- `utils/` — cosmology, conversions, interpolation, physics_constants
- `cosmology/` — re-exports from `utils/cosmology` (canonical user-facing path; added 2026-05)
- `units/` — re-exports F_nu/L_nu/AB-magnitude conversions (canonical user-facing path; added 2026-05)
- `plot/` — re-exports plotting helpers from `analysis/plotting` (canonical user-facing path; added 2026-05)
- `_deprecated.py` — `deprecated_alias()` / `deprecated_attribute()` shims (added 2026-05)

## Model construction API (CURRENT)

**Canonical narrative: [`docs/dev/model-construction.md`](docs/dev/model-construction.md)** — the build path, the single `_REGISTRY` dispatch, and the one add-a-model recipe in one place.

User-facing model construction has two surfaces. The **recommended path** is
the nested-dict builder shipped in 2026-05 (`parameters/groups.py`):

```python
from tengri import SEDModel, FREE, Fixed, DEFAULT, Uniform, recipes

# Preferred: from a recipe
model = SEDModel.build(ssp_data=ssp, observation=obs,
                              **recipes.star_forming_photometry())

# Or hand-rolled with the nested-dict grammar
model = SEDModel.build(
    ssp_data=ssp, observation=obs,
    sfh={'type': 'dpl', 'all_params': FREE, 'beta': Uniform(1, 3)},
    dust_attenuation={'type': 'two_component', 'law': 'calzetti',
                      'tau_bc': 0.5, 'tau_diff': 0.3, 'other_params': Fixed(DEFAULT)},
    dust_emission={'type': 'dale2014', 'all_params': Fixed(DEFAULT)},
    neb={'type': 'cue', 'all_params': Fixed(DEFAULT)},
    redshift=Fixed(0.05),
)
model.spec.summary()    # provenance-tagged: [user] / [all_params FREE] / [all_params Fixed(DEFAULT)] / [default]
groups = model.spec.to_groups()    # round-trip for inspection/editing

# Or with builder factories (autocomplete-friendly; SFH only as of Phase II-3.3)
from tengri import builders
model = SEDModel.build(
    ssp_data=ssp, observation=obs,
    sfh=builders.sfh.dpl(all_params=FREE, beta=Uniform(1, 3)),  # ← IDE sees alpha, beta, tau_gyr, log_total_mass
    dust_attenuation={'type': 'two_component', 'law': 'calzetti', 'all_params': Fixed(DEFAULT)},
    neb={'type': 'cue', 'all_params': Fixed(DEFAULT)},
)
```

- Grammar: each group dict accepts `'type'` (structural choice), `'all_params'`
  wildcard (exact synonym `'other_params'`, written last after explicit
  per-param entries; `FREE`/`Fixed(DEFAULT)`; default `Fixed(DEFAULT)`), and
  per-parameter short-form overrides (e.g. `'beta'` inside the sfh group
  resolves to `sfh_dpl_beta`).
- **`met` is the metallicity group**, parallel to `sfh`: `met={'type': 'table'}`,
  `met={'type': 'ramp', 'logzsol_0': ...}`, `met={'logzsol': Uniform(...)}`.
  The `stellar={'met_mode': ...}` spelling of #311 is **gone** (#1720) — it was
  the one group naming its structural key something other than `'type'`, and the
  only group whose name did not match what it configured, which is how #1677
  shipped advice the grammar refused. Passing `stellar=` raises with the
  translation. `tengri.list_metallicity_modes()` is the live menu.
  **The group census is derived**, not restated: `valid_groups` comes from
  `_GROUP_STRUCTURAL_KEYS`, and `SEDModel.build`'s signature is the one
  remaining hand-maintained copy — add a group to both.
- **Dust is two peer groups, not one**: `dust_attenuation={...}` (type,
  `law` — or `law_bc`+`law_diff` only to give the two screens *different* laws —
  plus the `tau_*`/`Rv_*`/`delta_*`/`slope_*`/`bump_strength_*` params) and
  `dust_emission={...}` (type, `eta_balance`, params). `dust={...}` is retired and
  raises with a translation, as does a nested
  `dust_attenuation={'emission': ...}`. On `two_component`, naming one half of a
  per-screen pair without the other also raises — give both, or an `all_params`
  wildcard to state the partner's disposition. Energy balance lives on the
  emission group: `dust_eta_balance` (default `Fixed(1.0)` = strict balance,
  `L_IR = eta * L_absorbed`).
- Sub-blocks: the six AGN composable selectors —
  `agn.disc`, `agn.torus`, `agn.nlr`, `agn.blr`, `agn.feii`, `agn.atten`
  (the deprecated `agn.lines` alias expands to an nlr/blr pair). Each nests
  as a dict with its own `'type'`, `'all_params'`, and per-param keys.
- Composable shock (#851): the top-level `shock={...}` group adds MAPPINGS V
  shock emission as a **separate additive** component that composes with any
  photoionized `neb` backend (both on at once). `shock={'norm': 'frac' |
  'lhalpha', 'abundance': ..., 'component': ..., 'frac'/'log_lhalpha'/
  'velocity'/...: prior}`. `'frac'` (default) makes `shock_frac` the shock's share of the total Hβ,
  in [0, 1), against the case-B Hβ of the stellar `log_nion` (no escape; #3975; the
  `ShockNebular` frac branch in `components/nebular/shock_model.py` is the one implementation); `'lhalpha'` sets an absolute
  `shock_log_lhalpha` (decoupled from the SFR — for AGN NLR/outflow shocks).
  `shock={'type':'none'}` disables. `'all_params':FREE` frees only the params
  with declared priors and warns about the Fixed-only rest; explicit priors
  (`shock={'frac': Uniform(0, 0.9)}`) are the precise spelling. Canonical component: `ShockNebular` (`_REGISTRY['shock']`).
  `'mappings'` is the shock group's default `type` and selects `ShockNebular`;
  the older standalone `mappings` component is gone, not merely superseded.
- AGN cross-block normalisation policy: `agn={'type': 'composable', ...,
  'norm': 'cigale_joint' | 'independent'}` (#556). `'cigale_joint'` (default)
  ties disc/torus/polar to CIGALE's single `agn_power` reference (energy-
  conserving; active only for `torus='skirtor'` + `agn_fracAGN>0`).
  `'independent'` keeps each component on its own luminosity scale (disc on
  `agn_log_lbol`, torus on `agn_power`, polar via the legacy face-on proxy) —
  the GRAHSP/AGNfitter-style bookkeeping. See `AGNSEDComponentConfig.agn_norm`.
- Sentinels (`FREE`, `DEFAULT`) are singletons exported from `tengri`. `FREE`
  defers a parameter to the registry's default prior; `DEFAULT` is legal only
  as `Fixed(DEFAULT)`, pinning a parameter at the registry default value. The
  old `FIXED` sentinel is removed (pre-1.0 break, no shim); a bare `DEFAULT`
  (not wrapped in `Fixed(...)`) raises.
- Recipes: `tengri.recipes.*` — ten curated starting points. Five general
  (`star_forming_photometry`, `quiescent_z0`, `stochastic_sfh_jwst`,
  `high_z`, `photoz`), three AGN (`agn_panchromatic`, `composable_agn`,
  `unified_agn`), and two for forward-only work (`mock_recovery_minimal`,
  `dust_demo`). Each docstring states its SSP requirement — three values,
  not two: bare-stellar, wNE (with-nebular-emission), or any.
  `tengri.list_recipes()` is the live list — do not re-enumerate them
  from memory.
- The flat-kwarg `Parameters(...)` form is the **expert escape hatch** — still
  works, still used internally, but not the recommended user-facing path.

See `docs/dev/api_migration_v0.x.md` for the full grammar reference and
`notebooks/04_building_models.py` for a worked example covering recipe usage,
variant swapping, and round-trip editing. Design plan:
`~/.claude/plans/i-feel-like-its-serene-emerson.md`.

## Prediction API (MANDATORY — read before writing ANY prediction code)

**Canonical: `docs/dev/NAMING_CONTRACT.md` §4b.** Binding on all code, docs,
notebooks, examples and agents. Violations are bugs, not style.

**Two surfaces, nothing else public:**

```python
pred = model.predict(params)          # rich + cached; ONE forward pass. Exploration.
model.predict_photometry(params)      # lean, JIT/vmap-safe. The inference hot path.
model.predict_properties(params, names=(...))   # the ONE jit/vmap surface for derived quantities
```

**Observables are uniform callables with defaults** (no `_at`/`_for`/`_on` coinages):

```python
pred.rest_sed()          # L_nu [erg/s/Hz], rest axis    | axis: pred.wave_rest
pred.rest_sed(wave)      # resampled onto YOUR rest-frame grid [Angstrom]
pred.obs_sed()           # L_nu [erg/s/Hz] STILL — obs axis + IGM | axis: pred.wave_obs
pred.obs_sed(wave_obs)   # resampled — OBSERVED-frame grid (its own frame!)
pred.photometry(filters=None, fast=False)   # F_nu [erg/s/cm2/Hz]
pred.spectrum(wave_obs=None)                # F_nu [erg/s/cm2/Hz]
pred.properties["stellar_mass"]      # or the sugar: pred.stellar_mass
```

**UNITS (§4b.3b) — `obs_sed` is NOT a flux.** "Observed" names the *frame*, not a
flux conversion. `rest_sed()` and `obs_sed()` are BOTH L_nu [erg/s/Hz]; they
differ only by the wavelength axis and IGM absorption. The cosmological dimming
`(1+z)/(4*pi*d_L^2)` is applied at the **projection** step
(`observation/redshift_kernel.py`), so only `photometry()` / `magnitudes()` /
`spectrum()` return a flux. Integrating `obs_sed()` as a flux is wrong by ~57
orders of magnitude. (The docstring claimed the opposite for a long time — it was
false. Measure, do not trust the prose.)

**Five rules that have each already caused a shipped bug:**

1. **`model.predict()` takes `params` and NOTHING else.** No `wave=`. Resampling
   lives on the accessor (`pred.rest_sed(wave)`). `model.predict(p, wave=...)`
   raises `TypeError` — and `py_compile` will not catch it.
2. **Never `params.get("redshift", 0.0)`.** A `Fixed` redshift is legitimately
   absent from `params`; the `0.0` default puts the galaxy at 10 pc — a silent
   1e17 flux error. Use `model._get_redshift(params)`. (Not `_get_dl_cm`: it
   discards an explicit override.)
3. **`state.derived[...]` is NOT `posterior.derived`.** The former is
   `ForwardState.derived`, the internal pipeline dict — **not deprecated, leave
   it alone**. Only `Posterior.derived` is deprecated (→ `posterior.properties`).
   Never grep-and-migrate a bare `.derived`.
4. **The SED arrays do not carry their axis** — use `pred.wave_rest` /
   `pred.wave_obs`. Never hand-roll `wave * (1 + z)`.
5. **`pred.rest_sed` without `()` raises.** Deliberately: a bound method coerces
   to a `dtype=object` array and would otherwise plot garbage. A public accessor
   that can be misused must fail loudly, never fail open.

Deprecated (warn + delegate; do not use, do not teach):
`predict_rest_sed`, `predict_obs_sed`, `predict_derived`, `predict_magnitudes`,
`predict_sfh_quantities`, `predict_sed_quantities`, `Posterior.derived`.

## Key conventions

- **Physical constants**: Import from `utils/physics_constants.py` — do NOT define local constant literals. Exception: `L_SUN_CUE = 3.839e33` in `cue.py` is intentional (Cue training convention, not IAU 2015).
- **Metallicity**: SSP grid is `log10(Z)` absolute, not `log10(Z/Zsun)`. Offset: `LOG10_ZSUN = -1.848` (Asplund 2009, **Zsun = 0.0142**, matches MIST). User-facing `met_logzsol` and `neb_logZ_gas` are `log10(Z/Zsun)` (param_map adds LOG10_ZSUN). **Default** `met_logzsol = 0.0` (solar — matches FSPS / Bagpipes). Per-SSP-library Zsun differs: BC03/Padova = 0.0190, PARSEC = 0.0152, BASTI = 0.0200 — see `LOG10_ZSUN_BY_LIBRARY` in `parameters/translate.py`. For bit-exact cross-code comparisons (e.g. CIGALE BC03), reason in **absolute** `log_z_abs = met_logzsol + LOG10_ZSUN` and pin that. See #412 for the audit trace. **Simulation Z(t) histories** enter via `Catalog.from_histories(..., met=, met_gas=, met_unit=)` and are validated in `inference/history_ingest.py`: the lookup clips onto `ssp_lgmet` inside JIT where nothing can raise, so ingest is the only gate — it refuses off-grid nodes by default (`on_out_of_grid='raise'`, unlike the build-time scalar check of #442 which only warns) and flags a metal mass fraction read as `logzsol`, which is *in-grid* and so invisible to any range check (#1677). **Stellar and gas-phase Z are separate knobs**: `met=` is a per-age history selecting SSP templates, `met_gas=` a per-galaxy scalar driving nebular emission. They do **not** track each other — the `if neb_logZ_gas is None: neb_logZ_gas = log_z` inheritance in the four photoionized backends is dead code on the build path, because the grammar always supplies `neb_logZ_gas`'s declared `Fixed(-0.3)` (measured: unset is bit-exact with `-0.3`). A tabulated `met=` beside that default warns rather than enriching the stars but not the gas.
- **ParamSpec free params** use full prefixes: `sfh_dpl_alpha`, `sfh_field_psd_sigma` — NOT shorthand. Check with `spec.free_params`.
- **PSD timescale**: high-level API is **Myr** (`psd_tau_myr`); internal is **years** (`psd_tau_yr`).
- **`agn_log_lbol`**: always `log10(L_bol / L_sun)` at API level. AGN functions convert to erg/s internally.
- **All SED components return erg/s/Hz** (standardized 2026-04-08).
- **Emission line wavelengths**: vacuum throughout (e.g. H-alpha = 6564.61 A). Do NOT use air wavelengths.
- **Nebular constants**: `components/nebular/_constants.py` re-exports from `physics_constants` — don't break these re-exports.
- **Nebular backends**: a new backend subclasses `NebularBackendDefaults`, declares `config_name`, `parameters()` and its capabilities on the class, and registers through `nebular_backend_classes` in `components/nebular/_models.py`. The component asks the class and never compares the name (ADR-0024).
- **AGN shared physics**: `_planck_lnu` in `components/agn/_phys.py` — do NOT duplicate the Planck function.
- **Notebooks**: edit `.py` files (jupytext percent format), never `.ipynb`.
- **No developmental language in a published page.** Every notebook under
  `notebooks/`, every `examples/` script and every `reproduction/` page is written
  for an astronomer using the code, not for someone maintaining it. Banned in their
  prose, markdown cells and code comments: issue or PR numbers, "we changed", "used
  to", "now", "previously", "this was fixed", sampler-tuning or benchmark history,
  and — the easiest one to write by accident — explanations of *why an internal
  optimization cannot apply* ("the dust screen reads the nebular continuum the table
  would have replaced"). A limitation is stated as what the reader should do, or it
  is left out; the mechanism behind it belongs in the docstring or `docs/dev/`.
  Recommend one path and show its numbers. #2335 removed this class of text from
  01, 06, jwst, stochastic and custom_filters_7dt; do not reintroduce it anywhere.

## Adding a new physics block

**Default path — `SEDModelComponent` (one file):**

For any model that has free parameters, a wavelength-dependent emission or
transformation function, and (optionally) a pre-computed library or trained
emulator — closed-form attenuation laws, dust IR libraries, AGN torus
libraries, nebular emulators — subclass `SEDModelComponent`:

```python
class MyModel(SEDModelComponent):
    name = "my_model"               # registry key
    parameter_prefix = "my_"

    T    = Uniform(20.0, 80.0, "temperature",    units="K")
    beta = Uniform( 1.0,  3.0, "emissivity index", units="")

    inputs  = {"L_absorbed": "erg/s"}
    outputs = {"L_ir": "erg/s"}

    def load(self, wave):           # optional: load atlas/weights → self.data
        return None

    def predict(self, p, sed_in, wave, *, L_absorbed):
        sed = my_emission_formula(wave, L_absorbed, p["T"], p["beta"])
        return sed_in + sed, {"L_ir": trapz_freq(sed, wave)}
```

`__init_subclass__` auto-discovers class-level `Distribution` priors,
registers `(name, cls)` so `SEDModel.build(dust_emission={'type': 'my_model'})`
finds it, auto-fills `inputs()`/`outputs()` from the dicts, and provides
sensible `apply()`/`precompute()`. Astronomer writes physics only.

The contract:
* `p` — parameter dict, prefix stripped (`p["T"]`, not `p["my_T"]`)
* `sed_in` — rest-frame L_ν from upstream (erg/s/Hz); zeros if first
* `wave` — rest-frame grid in Å (or filter effective wavelengths under WavePrecomp)
* `**inputs` — keyword args auto-supplied from `state.derived`
* Return `(sed_out, published_dict)` — new SED + dict matching `outputs` keys

**Reference:**
- [`docs/dev/model-construction.md`](docs/dev/model-construction.md) — the one narrative (build path + dispatch + this recipe in context)
- [`docs/dev/sed-model-components.md`](docs/dev/sed-model-components.md) — full how-to + three worked examples (closed-form, library, NN emulator)
- [`docs/dev/archive/forward-model-architecture.md`](docs/dev/archive/forward-model-architecture.md) — architectural context
- [`docs/adr/0011-sed-model-component-base.md`](docs/adr/0011-sed-model-component-base.md) — the design decision
- [`src/tengri/components/dust/wg00_model.py`](src/tengri/components/dust/wg00_model.py) — canonical small component (closed-form attenuation)
- [`src/tengri/components/agn/skirtor_model.py`](src/tengri/components/agn/skirtor_model.py) — canonical template-library component

**Advanced fallback — the bare `SEDComponent` Protocol:**

Reserve this for models that don't fit the `predict(p, sed_in, wave, **inputs)` shape — typically Stellar (SFH + SSP + age weights + nine derived publishes) and IGM (observer-frame transformation). The bare-Protocol pattern is at `src/tengri/protocols/component.py`; the canonical reference is `src/tengri/components/radio/component.py`. Cross-component contract (`inputs/outputs/optional_inputs`) is documented in ADR-0009.

## Adding a new inference backend (InferenceContext shape — ADR-0010)

Every inference backend (MAP, MCMC, VI, NSS, …) receives an
`InferenceContext`, not a `Fitter`. Adding a new sampler is two files:

1. **The runner** — copy `src/tengri/inference/backends/map_dispatch.py` as
   the canonical reference. Signature:

   ```python
   def run_my_sampler(context, *, key, init_from=None, ...):
       from tengri.inference.context import InferenceContext
       from tengri.inference.posterior import Posterior

       context = InferenceContext.from_target(context)
       init_params = context.initial_params(key, init_from=init_from)
       nlp_fn = context.neg_log_posterior_fn   # JIT-cached, minimisation objective
       data_args = context.data_args
       ...
       return Posterior(..., _model=context.model)
   ```

2. **The registration** — one entry in `src/tengri/inference/_registration.py`:

   ```python
   register_backend(
       "my_sampler",
       tier="experimental",
       short_doc="One-line description",
       requires=("optional_dep",),  # if any
       legacy_fitter=False,
   )(run_my_sampler)
   ```

The parametrised conformance suite
(`tests/inference/test_backend_conformance.py`) picks up the new entry
automatically — no test-file edits required. But `tests/inference/` is
auto-marked `slow` (`_SLOW_TREES` in `tests/conftest.py`) and so is
**deselected from the default run and from the PR gate**. Adding a
backend and seeing green tells you nothing; run it explicitly:

```bash
.venv/bin/pytest tests/inference/test_backend_conformance.py -q -m slow
```

**JIT rule** (non-negotiable): `InferenceContext` must never be hashed
into a JIT key or passed through `jax.jit` / `jax.vmap` / `jax.lax.scan`
as a traced argument. Pull primitives (`neg_log_posterior_fn`, `data_args`) out of
context *before* entering JAX transforms. The context's
`__jax_array__` guard raises on accidental tracing.

**Source of truth:** `docs/adr/0010-inference-backend-protocol.md`.

## Adding a hierarchical sampler (the flat seam)

**Read `docs/dev/hierarchical-flat-seam.md` before touching `_hierarchical_flat.py`.**
Every hierarchical sampler operates in ONE standardized space — a flat
unconstrained vector with an iid N(0,1) prior; every declared physical prior
is realized exactly via its distribution's `unstandardize` pushforward
(#1651), and an object without that contract is refused by name. Wiring a sampler is one
`Sampler` registration in `src/tengri/inference/sampling/samplers.py` (every engine reaches
the shared driver; `FLAT_SAMPLERS` derives from its registry) plus the set-pin test in the
same commit, **plus one executed fit** — every wiring in the 2026-08 series
found a runtime-only defect (blackjax API drift, NaN tuning → frozen chain,
prior double-counting). A name may map only to a driver that runs the
algorithm the name promises; stand-ins are silent substitution, the seam's
founding bug. Frozen chains, non-finite tuning, unknown kwargs, broken-tier
access, NSS live sets that cannot span D, and NSS evidence integrals cut off
by the iteration cap all raise loudly by design — do not weaken these guards.

## Critical gotchas

- `jax.random.fold_in(key, hash(string))` overflows uint32, and `abs(hash(x)) % (2**31)` is no fix: `str` hashing is salted per process (`PYTHONHASHSEED`), so the same key gives different draws in different runs. Use a fixed integer such as `zlib.crc32(name.encode()) & 0x7FFFFFFF` (see `_stable_param_seed` in `parameters/parameters.py`)
- Never create `Model`/`ParamSpec` inside a JAX gradient tape (traced values fail in `__init__`)
- JAX Metal (Apple GPU) causes test failures. Use `JAX_PLATFORMS=cpu` for reliable results
- Ray Tracing: step_size=0.05 for D~137; sharp viability cliff at ~0.06 (acceptance drops to 0%)
- NIFTy geoVI: use 4-12 samples per KL iteration, not 80
- `VIConfig.n_samples=3` doubles to 6 effective samples via `mirror_samples=True` — when tuning, think in effective samples
- `"vi"` (NIFTy) and the pure-JAX `"native_vi_nonlinear"` / `"native_vi_linear"` target the same objective but are NOT posterior-equivalent. Native is ~19× faster warm on 7-D and ~25× on 137-D stochastic (2.8s vs 71s), but PSD timescale `sfh_field_psd_tau_myr` differs by an order of magnitude between paths (82 vs 6 Myr). Both native backends are `tier=broken` (segfault on DPL/dense_basis photometry mocks) — do NOT reach for them, and never teach them in an example. On the batched catalog path they raise `NotImplementedError` for per-galaxy redshift and for presence masks; use `method="mcmc_nuts"` / `"mcmc_hmc"` (both batched and vmappable) or `method="map"` (sequential) instead. There is no `"vi_native"`; that name raises `ParameterError` (a `ValueError`, **not** a `KeyError`) listing every valid method. Asking for a broken-tier backend by its real name raises `BackendError` instead, which names the tier and the working alternatives — two different failures, so catch `TengriError` if you want both. See `bench/reports/2026-04-17_native_vs_nifty.md`
- Use `.shape[0]` instead of `len()` on JAX arrays to avoid `ConcretizationTypeError` under JIT
- Use tolerance comparison (`abs(x - default) < 1e-6`) not `==` for float equality on traced values
- IGM `igm_transmission(wave_obs, z)` takes **observed-frame** wavelengths (not rest-frame)
- Dust emission templates auto-load from `data/`; analytic fallbacks are NOT suitable for science
- AGN torus in `torus.py` are **toy models** — use SKIRTOR for science
- `agn_torus_frac`: do NOT auto-derive from `cos(theta_torus)` in forward pass (gradient discontinuity)
- Inference internals use `mode="_traceable"` (safe inside JIT). User-facing defaults to `mode="auto"`
- **`sfh={'age_kernel': ...}`: `'cic'` and `'dsps'` name ONE integration** (#2683, 2026-10-09). Menu: `tengri.list_age_kernels()`. The SFH is evaluated on a dense, edge-resolved integrand (16x the SSP nodes; a binned SFH's edges and a field/tabulated history's nodes are exact knots) and each `SFR(t)·dt` parcel is split between its two bracketing SSP nodes linear in log-age (first order). `'dsps'` is accepted for fits that name it and gives the same weights to round-off: DSPS's own histogram assigns each parcel wholly to one node, which puts structure narrower than the local node spacing up to half a spacing from where it formed (30 Myr burst at z=2.5: 14-19% in the FUV; periodic SFH 26%; Gaussian peaks 5.6%) and, fed a table of fixed rows, cannot see an onset or step edge between them (a staircase onset gradient; a zero `psb_flex` `tflex` gradient); no table refinement removes either (#2723 refined it 8-fold and left both), so the zeroth-order definition is not offered. For raw-DSPS parity feed DSPS its own table (`compute_dsps_age_weights`). Both names accept every SFH type; a GP-field draw is the linear interpolation of its own lookback nodes (#2684); the default is `'cic'`. **Compiled kernels are cached per function, not per module constant**: a test that patches `INTEGRAND_FACTOR_PARAMETRIC` to build a reference must call `jax.clear_caches()` around it, or the 'reference' and the model under test silently share one trace. The photometry of a 1e10 Msun galaxy is ~1e-12 in cgs, and a float32 REVERSE-mode gradient of it underflows to exactly 0 for either name (forward mode is fine); scale the loss.
- **Build-time `approx=WavePrecomp(...)` is the speed knob** (2026-05-20). Opting in publishes the SSP × filter LUT and routes `predict_photometry` through `observation.predict_via_precomp`. Default `approx=None` uses the exact wave-grid path — **for forward work only: every fit surface now defaults to the LUT** (2026-08-10). Under `approx="auto"` a Cue photometry fit takes the `(WavePrecomp, FeaturePrecomp)` pair, dusty or not (2026-11-06; see the `FeaturePrecomp` bullet below). `Fitter`, `PopulationFitter`, and `CatalogFitter` all resolve `approx="auto"` at fit time (photometry → `WavePrecomp`; a joint fit's photometry → `WavePrecomp` unless a nebular grid is attached, #3224; a spectrum channel → `SpectrumPrecomp` only where `SEDModel._spectrum_lut_serves_exactly` holds, #2958, otherwise exact, #1688, since `SpectrumPrecomp` biases a high-SNR spectroscopic posterior by ~1σ). Pass `approx=SpectrumPrecomp()` explicitly to opt a spectroscopy fit into the LUT (the `PrecompBiasWarning` advisory names the bias when it is material at the fit's SNR); pass `approx=None` to a fitter to force the exact path. Measured on the 2-galaxy D=516 seam fixture: cold HMC 145 s → 19.4 s, cold ESS 750 s → 7.3 s. A fit that takes minutes instead of well under one is a signal something is off this path. The dict / bool / string forms (e.g. `approx={'wave_precomp': True}`, `approx=True`, `approx='wave_precomp'`) were removed — `TypeError` at construction. Override ztable sampling via `WavePrecomp(n_z=200, z_min=0.0, z_max=3.0)`.
- **`FeaturePrecomp` has two jobs; dust disarms neither of them by itself** (2026-08-13, #1748 + #1770; revised 2026-10-02 by #2570 and 2026-10-07 by #2701). Do not reason about it as a single lever — that conflation is #1770, and it cost a measured 4.77x.
  - **Photometry** is served from a per-Q_H grid, which requires zeroing `sed_nebular`; since #1281 that is permitted only when nothing downstream reads the continuum. Until #2570 `DustSEDComponent` always declared the continuum as an input, so any dusty model disarmed this half: gradient FLOPs off the compiled HLO, dust-free control in the same run, with dust `WavePrecomp` 65,438,628 vs the pair 65,438,628 (**1.00x, bit-identical**); without dust 54,827,036 vs 1,789,868 (**30.6x**). Exact FLOP equality is the signature of a config that never reaches the graph. **Since #2570 a dusty model keeps this half** whenever its dust has a stellar energy-balance LUT (two-component or single-screen dust, `WavePrecomp` on, a shape-fixed attenuation curve, and either IR emission or an `L_ir` consumer, or `FeaturePrecomp` configured on a Q_H-linear backend: since #3267 a dusty model with no IR emission builds that LUT and keeps the grid when `FeaturePrecomp` is configured, and without `FeaturePrecomp` IR is still required): `_chain_with_nebular_grid` flags the dust `nebular_from_grid` before the continuum census, and the dust reads the grid's dust channels (observed- and rest-frame sub-band nebular photometry, flux-weighted sub-band wavelengths, and the signed dust-absorbed nebular luminosity per unit Q_H on the optical-depth grids) instead of `sed_nebular`, so it is not a continuum consumer. Measured on the paper's configurations (galaxy 79, quiet machine): fit-surface gradient 2.69 ms (I) and 2.35 ms (II) against 25-32 ms, 4.0-4.1 M gradient FLOPs against 67-94 M; the 2026-10-12 paper-grid re-fit ran 60 cells in 221 min at `--jobs 2` against 2,500-35,000 s per earlier attempt. Measured domain (#3267): tau_bc and tau_diff in [0, 4], young and old delayed SFH, logU in [-3.5, -1], logZ in [-1, 0.2], z in {0.01, 0.1, 0.5, 1, 2}, bands galex_nuv, des_g, des_r, des_z, wise_w1, wise_w2 and the two HSC narrow bands on Halpha (z 0.24) and [OIII] (z 0.43), IGM off, no band claimed outside it. Grid-only (pair against `WavePrecomp` alone): worst 1.94e-3 (des_g, z 0.5, tau_bc 0, tau_diff 4, old SFH, logU -1, logZ 0.2), mostly under 1e-3; `tests/contract/test_nebular_grid_serves_dust_without_ir.py` bounds it at 2.5e-3. Pair against exact is dominated by `WavePrecomp`'s own dusty photometry error (tracked in #3268, larger: 7.5e-3 in NUV at z 0.01 at the tau edge, 0.185 in NUV at z 2 on a flux 20 mag down). The energy-balance keys `l_dust_absorbed` and `l_tir` are bit-identical to exact on the no-IR pair, because they come from the full-state path, so the pre-#1281 shortcut's 0.41 % bias (a zeroed nebular under dust, which enters the gradient multiplied by SNR, #1671) does not come back. **The Cue photometry default is the pair** (owner decision 2026-11-06). A dusty Cue model with no build-time `approx` has a raw model that the grid does not serve, because its dust LUT exists only once `WavePrecomp` is attached; `_photometry_grid_engages` (`inference/fitter.py`) therefore evaluates the predicate on the `WavePrecomp` clone, and the resolvers attach `FeaturePrecomp` on top of it. Measured on five bands, fixed z: forward 58.6 to 1.6 MFLOP, gradient 72.08 to 3.42 MFLOP. The band error of the pair against the exact path is 1e-4 to 9e-4 on the sampled points (the accepted bound is in the grid-edge guard). A baked free nebular parameter (`gas_logn` on Cue), or any non-Cue backend, keeps `WavePrecomp` alone. A model the spec rules out (WG00, a free attenuation-curve shape; `SEDModel._spec_rules_out_energy_balance_lut`) is refused before the pair clone is built. What still disarms the photometry half: dust without that LUT (a free attenuation-curve shape, WG00, a free redshift with a redshift-reading law) and a free nebular parameter the grid bakes at its build value (`grid_baked_free_params`); those models get the line channel only. **A per-Q_H table serves one star formation history (#4569)** where the backend's lines per ionizing photon depend on stellar age (`line_per_qh_depends_on_age`: composite Cue, CLOUDY, CB19). A tabulated history, a history whose shape can change (a free SFH shape parameter, a stochastic field, a free mass in a mixture), or a free or per-galaxy redshift raises `PrecomputeRefusal` for an explicit pair, and `"auto"` keeps `WavePrecomp` with the exact line path. Gutkin+2016 takes its lines from stars younger than 100 Myr, so it is served at any history and redshift (#2701: the grid's band photometry follows the evaluation redshift) unless older stars in the SSP emit ionizing light, as in BC03 (`NebularShapeDriftError`); Cue's default per-age table carries the history and needs a fixed redshift. Ask `SEDModel.nebular_grid_can_serve_photometry()` rather than inspecting the dust. A joint model with an exact spectrum and an attached nebular grid keeps exact photometry (#3224): the grid zeroes `sed_nebular`, which the exact spectrum reads.
  - **A line channel** is served by supplying the line fluxes from the table, so `loss_functions` need not set `needs_state=True` and rebuild the full-grid SED via `predict_state` per likelihood. **Dust does not touch this.** Measured on the #1477 fixture — dusty model, 5 bands + 3 line fluxes, gradient FLOPs of the *fit objective* — `WavePrecomp` 1,933,823 vs the pair **405,825** (**4.77x**), beside a dust-free control identical to the digit either way (251,783).
  - `fast_nebular_can_engage` answers the **photometry** question only. Consult it for the photometry-only top-up; never to decide whether a line-flux fit gets the LUT. #1760 did, on the strength of a guard that measured `jnp.sum(model.predict_photometry(params))` — an objective that cannot observe the line-channel saving — and every dusty line-flux fit silently returned to the pre-#1477 cost. For a dusty no-IR chain the raw answer is False until `FeaturePrecomp` is configured (the dust's grid flag is set only then), so for photometry-plus-lines fits with per-age Cue the `"auto"` policy asks the clone that carries the table (`_line_fit_grid_engages`, #4396) and attaches the pair, which measures 4.77x in gradient FLOPs of the fit objective. Other Cue modes, spectroscopy and joint fits keep the raw answer: their line errors with dust were not measured. Grid-served line fluxes (the fit's `predict_line_fluxes` path, no-IR dusty Cue, pair against exact in float64 over the #3267 domain): worst 7.7e-3 relative on the masked low-flux points (`[OIII]5007`), 5.7e-4 of the line peak; `measure_line_fluxes(approx=False)` is bit-identical to exact on both arms and is not the grid path.
  - **Measure the objective you are claiming about.** A photometry-surface FLOP count says nothing about the line channel, and vice versa. Guards: `test_bug_1748_feature_precomp_effect.py` (photometry), `test_bug_1770_line_lut_survives_dust.py` (lines), `tests/regression/bug/test_approx_channel_isolation.py` (grid-served rows within 3e-4 of exact, energy-balance keys bit-identical, rows the grid cannot serve bit-identical to `WavePrecomp` alone) and `tests/components/nebular/test_nebular_grid_dust_channels.py` (the dust channels against the exact path) — run the ones that measure the objective you claim about.
- **One linear-Gaussian marginal on both paths.** `src/tengri/observation/linear_marginal.py` holds the only marginalization math; `src/tengri/inference/likelihoods/marginalized.py` and `src/tengri/inference/batched_spectro.py` are adapters over it. A capability added to one path is added to the other in the same PR. The batched refusal table is `check_template_model` in `src/tengri/forward/batched_spectrum.py`, and every entry names the alternative. Batched option names follow the `Fitter`'s (`calibration_marginalize`, `cal_n_poly`, `cal_prior_sigma`). See `docs/dev/batched-spectroscopy.md`. The joint calibration+line marginal is exact on both paths (one primitive call with the calibration and line columns under a block prior); the per-galaxy `CalibrationELineMarginalizedLikelihood` and the batched `eline_mode="marginalized"` agree at rtol 1e-10 for one galaxy. `src/tengri/inference/data_term.py` is the data-term assembly on both paths: `resolve_data_term_options` resolves the emission-line options for the batched and the per-galaxy term alike.
- **One NUTS fit per notebook process.** Each warmup peaks at 1-6 GB on D ≤ 12 photometry fits (measured 1.1-1.9 GB at D=8 with a DPL SFH) but can hit 20+ GB on D ≈ 8 with `mean_sfh_type="dense_basis"` — observed 22.78 GB peak on nb00 with `dense_mass_matrix=True`. The `dense_mass_matrix=None` auto-policy (2026-09-11 revision, #319) already avoids this for `dense_basis` specs at any D; a `dense_basis` notebook that forces `dense_mass_matrix=True` explicitly, or any multi-fit notebook wanting the lowest possible peak regardless of SFH, still needs `dense_mass_matrix=False` or `mcmc_hmc`. See `docs/dev/notebook_orchestration_oom.md`
- **Subagent rejection ≠ child kill.** A rejected subagent's `python notebook.py` keeps running. After rejecting, run `ps -axo pid,rss,comm | grep python` and `kill -9` zombies

## Testing

**Read `tests/TESTING.md` before writing any test.** It defines the physics-first taxonomy (conservation / bounds / limit / regression_paper / regression_bug / gradient / crossval / contract) and the anti-patterns reviewers reject.

CI guard: `python tools/check_test_markers.py` — every test under `tests/physics/`, `tests/regression/`, `tests/components/`, `tests/contract/` must declare a taxonomy marker.

Test organization:
- `tests/unit/` — fast, no SSP data needed (legacy tree; rehoming in progress)
- `tests/integration/` — needs `data/ssp_*.h5`, skips if missing
- `tests/crossval/` — against bagpipes/FSPS, excluded from default runs
- `tests/physics/`, `tests/regression/`, `tests/contract/` — new structured trees, marker-enforced

Bug fix rule: every fix MUST cite the original paper equation and include a regression test.

Use `chex` for array shape/finite/tree-allclose assertions in tests — see `docs/dev/testing-with-chex.md` for the conventions and conversion recipes.

## Issue / PR labels (apply when opening any new issue or PR)

Every new issue and PR MUST be labelled. Pick at minimum **one area:** label; add **type:**, **cross-cutting**, and GH-default (`bug`/`enhancement`/`documentation`) labels as they apply. Multi-area issues get multiple `area:*` labels.

**Physics areas** (pick if the issue touches that physics subsystem):
`area:agn` · `area:sfh` · `area:dust` · `area:nebular` · `area:stellar` · `area:xray` · `area:radio` · `area:igm`

**Code areas** (pick if the issue touches that internal/public seam):
- `area:api` — `SEDModel.build`, builders, registries, public surface (`__init__.py` re-exports)
- `area:forward` — forward model pipeline, `PipelineState`, kernels, `ForwardModel`
- `area:observation` — photometry, spectroscopy, filters, noise, apertures
- `area:inference` — VI/MCMC/NUTS/MAP backends, `InferenceContext`
- `area:population` — `PopulationSEDModel`, hierarchical PSD fits
- `area:spatial` — `SpatialSEDModel`, fiber, aperture, multi-component spatial
- `area:examples` — sphinx-gallery scripts under `examples/` (rendered into `docs/auto_examples/`)
- `area:notebooks` — jupytext fundamentals/quickstart notebooks
- `area:docs` — user/dev docs (not gallery, not ADR)
- `area:adr` — architecture decision records under `docs/adr/`
- `area:ci` — GitHub Actions workflows
- `area:perf` — compile time, runtime, benchmarks
- `area:tests` — test infra, taxonomy markers, flakes, rehoming

**Type extensions** (on top of `bug`/`enhancement`):
- `type:refactor` — internal restructure with no behaviour change
- `type:audit` — parity audit vs CIGALE/Prospector/AGNfitter/Synthesizer (finding discrepancies)
- `type:parity` — wire up a specific known upstream model or library variant

**Cross-cutting failure classes** (apply liberally — these are searchable patterns):
- `silent-failure` — silent NaN/Inf returns, dropped kwargs, ignored config (recurring footgun)
- `jit-safety` — tracer leaks, `ConcretizationTypeError`, safe-gradient patterns
- `oom` — memory blowups (warmup, mass matrix, compile)
- `breaking-change` — public API rename or behavioural break

**Examples** (from existing issues):
- "Cue neb_fesc has no effect on LyC" → `area:nebular`, `bug`
- "X-ray missing N_H photoelectric absorption" → `area:xray`, `type:parity`
- "audit: tengri vs CIGALE — stellar normalization 30% low" → `type:audit`, `area:stellar`, `area:dust`, `bug`
- "Derive _VALID_SFH_TYPES from SFH_REGISTRY" → `area:sfh`, `area:api`, `type:refactor`
- "NUTS warmup peaks at 20+ GB on D≈8" → `area:inference`, `oom`, `bug`
- "Tracer leak in Dale 2014 dust IR under jit" → `area:dust`, `jit-safety`, `bug`

Do **not** add: per-component labels (`area:cue`, `area:skirtor`) — too granular; `priority:*` — decays; `area:registry` — covered by title + `type:refactor`.

## qmd search (only where a qmd index of this repository is set up)

If your environment has a qmd MCP server with a `tengri` collection, search it first using `collections: ["tengri"]` and fall back to Read/Glob/Grep when it returns too little. Without one, use Read/Glob/Grep directly.

## References

- `docs/dev/model-construction.md` — **canonical** model construction narrative (build path + one `_REGISTRY` dispatch + add-a-model recipe)
- `docs/dev/agents.md` — AI agent documentation
- `docs/dev/history/handoff-2026-04.md` — frozen project-status snapshot (pre Phase II-3 closure)
- `docs/dev/design_philosophy.md` — architecture decisions
- `docs/dev/NAMING_CONTRACT.md` — naming conventions (read before any rename/refactor)
- `docs/dev/20260404-refactor.md` — refactor plan
- `docs/dev/api_migration_v0.x.md` — public-API migration table (Phase 1→6 + Part II scaffold)
- `docs/dev/known_bugs.md` — internal bug-audit record (moved out of the public docs; all user-visible entries fixed except PERF-01)
- `docs/dev/notebook_orchestration_oom.md` — operational rules for OOM-safe notebook authoring (multi-fit, subagent zombies, watchdog)
- `tools/check_param_prefixes.py` — CI guard for free-parameter prefix rule (NAMING_CONTRACT §3.2)
- `tools/check_param_defaults.py` — CI guard that no signature default falls outside its parameter's declared prior. Such a default is unreachable by any fit and is usually a unit confusion: nine AGN entry points shipped `agn_log_lbol=45.0` (the `log10(erg/s)` magnitude) against a declaration in `log10(L/L_sun)`, so a bare call was ~1e33 too luminous. Read defaults off the declaration with `declared_default(PARAMS, name)` instead of repeating the number (ADR-0011)
- `tools/check_param_ranges.py` — CI guard that a **call-site prior overlaps** its parameter's declared prior; the same rule as `check_param_defaults.py` one step later (that one checks a signature default is *inside* the support). #369 renamed `sfh_*_log_peak_sfr` → `log_total_mass` — `log10(SFR)` became `log10(M*)` — and carried the ranges over unconverted, leaving 150 sites declaring priors like `Uniform(-1.0, 2.5)` on a stellar mass (0.1–316 Msun). Every affected fit converged and nothing raised, so the tests kept passing while sampling a regime no galaxy occupies. **Overlap, not containment** — narrowing or widening a prior is ordinary; a range sharing no point with the declaration is always a units error. Pinned `Fixed()` scalars are deliberately out of scope: `Fixed(0.0)` on a `log_total_mass` is a unit-mass normalization for crossval, not a bug. Runs in `smoke` (imports the registry)
- `tools/check_british_spelling.py` — CI guard for American-English spelling (NAMING_CONTRACT §10); `--fix` to auto-rewrite
- `tools/check_reimplementation_language.py` — CI guard for the credit rule above: fails on "ported from" / "copied from" / "adapted from" and on "port" beside a reference-code name. Code "implements"; data is "repackaged". Files that must quote the banned wording are allowlisted in `EXCLUDE_FILES`
- `tools/check_doc_examples.py` — CI guard that every symbol named in a `src/` docstring or published doc actually exists (`docs/api/*.rst` are autodoc stubs, so docstrings *are* the API reference, and no doctest runner executes them). Runs in the `smoke` job. `docs/dev/` is out of scope by design: design notes and parity audits legitimately name removed or not-yet-built API
- `tools/check_build_listings.py` — CI guard, in the docs build job (`docs.yml`), that every `SEDModel.build(...)` listing in `docs/` executes and that the model it builds predicts finite, positive photometry at a sampled point. Nothing ran these listings before #2430, and one of them carried eight defects (names that do not exist, an inverted Observation/Data split) that readers copied first. Listings run on the two SSP grids tracked in git; a fence preceded by `<!-- no-exec -->` is a counted fragment, and execution stops before the first `.fit(...)`. `--list` prints the listings; `--no-default --paths FILE` checks one page. Expect tens of seconds per listing on a cold JIT cache. The driver runs each listing in its own interpreter (`--one PATH:LINE`), so models and JIT caches are freed between listings, which the 7 GB runner needed after a single-process run was SIGTERMed (exit 143); `--timeout SECONDS` (default 300) fails a listing that runs past it
- `tools/report_doc_rot.py` — **advisory, never a CI gate** (owner decision; exits 0). Resolves every backticked API name in `docs/dev/` against the live package and labels each unresolved one `DELETED` (removed from `src/`, with the commit) or `NEVER-EXISTED` from git history. `docs/dev/` is out of the published guards, so it kept teaching removed API. Run it once before tagging and fix what it reports
- `tools/check_notebook_cells.py` — CI guard that no committed notebook holds a code cell with its newlines deleted (`'import osimport sysimport time'`). 73 such cells sat in five notebooks for months: the JSON stays valid, so every notebook-aware tool loads them happily, `check_notebook_renders.py` covers `docs/spine/` only, and ruff never reaches `notebooks/archive_2`. **Flags on length, not on failing to parse** — a collapsed cell whose first line ends in a comment swallows the rest of the cell and parses cleanly, which was 34 of the 73 and the dangerous half (the ones that fail to parse at least announce themselves). Threshold 120 chars, measured: the longest healthy single-line cell in the tree is 90, the shortest damaged one 148. Fix by rebuilding from the jupytext `.py` mirror
- `tools/check_file_sizes.py` — CI guard ratcheting repository growth. #1817 declined the history rewrite (public since 2026-03-21 with two third-party forks, so renumbering every commit SHA buys clone size and nothing else), which leaves the accumulation rate as the part that compounds. Outside `data/` the ten largest tracked files are all `.ipynb` between 4 and 9 MiB, almost entirely base64 PNG. Existing offenders are listed in `INVENTORY` and may stay but not grow; `data/` gets its own higher limit for the SSP grids. `--list` prints current sizes
- `tools/check_duplicate_defs.py` — CI guard that no class or module body binds a name twice. Python silently keeps the second `def`, so an edit to the first copy changes nothing. Ruff's F811 misses it when the first binding goes unused in between, as it does for every method; `SEDModel._additive_term_shape_table` sat twice after #2819 and #2824 each added a copy (#1401 was the earlier case). Conditional redefinitions, overloads, property accessors and singledispatch registrations are deliberately not flagged.
- `tools/check_lint_ratchet.py` — CI guard ratcheting the three lint rules ruff does not yet enforce across the whole codebase: BLE001 (blind `except`), ERA001 (commented-out code, which the style guide bans) and T201 (stray `print`). Counts per rule and file live in `tools/lint_ratchet_baseline.txt`; the baseline only shrinks, so a rise fails and a fall fails as stale until the file is rewritten with `--write-baseline`. `--list` prints current counts. A `# noqa` for these codes is a baseline entry by another name and belongs in the baseline instead. The `pyright` subcommand applies the same shrink-only ratchet, per file, to the error-severity diagnostics pyright reports for `src/tengri/observation/` and `src/tengri/inference/` (basic mode, `[tool.pyright]` in `pyproject.toml`), with counts in `tools/pyright_ratchet_baseline.txt`; it runs in the `smoke` job against the pyright pinned in `.github/ci-constraints.txt`. The `quickstart` subcommand holds the README quickstart's cost under the same rule, in `tools/quickstart_cost_baseline.txt`: FLOPs of the fit model's forward and of the fit objective's value and gradient, read off the compiled program, the gradients a default `mcmc_hmc` run takes, and the XLA compiles during `Fitter` construction (counter in `tests/_compile_count.py`). The baseline is the Linux CI count; update it from the numbers a CI run prints, never from a macOS run.
- `tools/check_test_tolerances.py` — CI ratchet on loose test tolerances: a call with `rel=` or `rtol=` at 1e-2 or more, per file in `tests/`, counted in `tools/test_tolerance_baseline.txt`. The baseline only shrinks; a tightened test leaves the count, and the file is rewritten with `--write-baseline`. `--list` prints every site
- `tools/check_untracked_data_gates.py` — CI guard that a test gated on a data file (`find_data`, `find_data_str`, `data_path`, or a `skipif`/`skip` argument naming a `.h5`/`.npz`/… file) does not depend on a file CI lacks: the name must be tracked in git or named in a workflow download step. Otherwise the test skips on every runner silently. Findings are recorded in `tools/untracked_data_gates_baseline.txt`, shrink-only; `--list` prints every gated data file.
- `tools/check_src_silent_fallback.py` — CI ratchet on broad `except` handlers in `src/tengri` (`except:`, `except Exception`, `except BaseException`) that fall through without re-raising or keeping the exception. The predicates are imported from `check_example_silent_failure.py`. Sites are counted per (file, enclosing function) in `tools/src_silent_fallback_baseline.txt`; the baseline only shrinks, so a new swallowing handler fails, and a fixed one fails as stale until `--write-baseline` rewrites the file. A `# noqa: BLE001` on such a handler is a baseline entry by another name.
- `tools/check_dtype_branches.py` — CI ratchet on precision branches in `src/tengri`: any use of `is_float32_arithmetic` (including through an alias), any `==`/`!=`/`in`/`is` comparison of a dtype against float32/float64, and any read of the `jax_enable_x64` flag. AST scan only, so docstrings and comments cannot match; `jax.config.update(...)` is setup, not a read. Sites are counted per (file, enclosing function) in `tools/dtype_branches_baseline.txt`; the baseline only shrinks, so a new float32-vs-float64 branch fails and says to write one path that works in both precisions, and a removed one fails as stale until `--write-baseline` rewrites the file. x64-flag reads that do not select maths (import setup, cache keys, printouts) are listed in the script's `EXCLUDED` dict with a reason and left out of the counts; an exclusion that matches no site fails the guard. `--list` prints every site with its line
- `tools/check_tracked_not_ignored.py` — CI guard that no tracked file is one its own `.gitignore` would exclude. Git applies ignore rules to *untracked* files only, so a file added before a rule keeps working while the repository declares its directory disposable, and every consequence is silent: `git add -A` will not recover it after a delete-and-re-add, ruff skips it inside a git checkout (an unanchored `profiling/` hid `src/tengri/profiling/` from `ruff check`, and two real defects sat there — #1598), and duplicates can accumulate unseen (28 filter curves did; twenty of them made `data/filters/` unreachable for the gallery — #1857). 41 files were in this state. Two honest fixes, and choosing is the point: add a `!` negation if the file is needed, delete it if not. **No allowlist**, deliberately — it would be a third option recording neither. Note a negation cannot re-include a file whose parent *directory* is excluded, so write `dir/**` when you need an exception inside. Requires `git check-ignore --no-index`: without that flag it reports clean for every input it exists to catch
- `tools/check_claude_md_paths.py` — CI guard that every repo path named in **this file** exists. The guard above resolves *symbols*; this one resolves *paths*, and nothing did before `area:examples` spent an unknown stretch pointing at a *docs/examples/* that has never existed. **Code markup on a path in this file is an assertion that the path exists** — that is the rule the guard enforces, so write a path you are describing rather than citing (a removed one, a hypothetical) as plain text. A token resolves against the repo root or against `src/tengri/` (this file writes `parameters/groups.py` and 16 others package-relative). Bare basenames (`cue.py`) are references, not paths, and are deliberately not checked
- `tools/check_test_skip_handlers.py` — CI guard that a test cannot convert an
  arbitrary failure into a skip. `except FileNotFoundError: pytest.skip(...)` is
  honest — that class can only mean the environment lacks a file. `except
  Exception:` also catches `AssertionError`, and the run then reports SKIPPED,
  which reads as "not applicable here" rather than "this is broken". Five
  `CompileCache` tests had never executed under exactly this shape: the fixture
  passed `observation={...}` (a dict, where an `Observation` belongs) and the
  handler relabelled the resulting `TypeError` as "Could not create minimal
  model". Three fixes are accepted and choosing between them is the point —
  narrow the handler, delete it so the failure fails, or **gate** the skip on a
  claim that can fail (`assert` / `raise` / `pytest.fail`) before skipping.
  Deliberately **no per-site allowlist**: it would be a fourth option recording
  none of those choices. Scans every function in a test file, not only `test_*`
  — seven of the sites it found were in *fixtures*, which skip every test they
  feed — and matches helper skips (`_skip_with_tally`), not just `pytest.skip`.
  `tests/crossval/` is out of scope, stated in the docstring: it is deselected
  from the default run and absent from CI, so narrowing cannot be measured
  there. `--list` prints every site with its verdict
