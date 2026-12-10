# Model construction — the one narrative

This is the canonical guide to how a `tengri` SED model is built: the
user-facing construction API, the single dispatch table that turns a grammar
choice into a physics component, and the one recipe for adding a new physics
variant. It supersedes the scattered "how do I build/extend a model" notes that
predate the ADR-0011/0019 migration.

- **Building a model** (user-facing): [The build path](#the-build-path).
- **How a grammar choice becomes physics** (internals): [One registry, one
  dispatch](#one-registry-one-dispatch).
- **Adding a new physics variant** (contributor): [The add-a-model
  recipe](#the-add-a-model-recipe).
- **Where a given knob lives**: [`where-things-live.md`](where-things-live.md).

The design decisions behind this page are recorded in
[ADR-0011](../adr/0011-sed-model-component-base.md) (the `SEDModelComponent`
base) and [ADR-0019](../adr/0019-unified-component-dispatch.md) (one authoring
unit, one dispatch table, no shape taxonomy).

---

## The build path

A model is a `SEDModel`. The **recommended** way to construct one is
`SEDModel.build(...)`, the nested-dict grammar shipped in 2026-05
(`parameters/groups.py`): one dict per physics group, each declaring a
structural `type`, an `'all_params'` free/fixed wildcard, and per-parameter
overrides.

```python
from tengri import SEDModel, FREE, Fixed, DEFAULT, Uniform, recipes

# From a curated recipe (each recipe's docstring states its SSP requirement):
model = SEDModel.build(ssp_data=ssp, observation=obs,
                       **recipes.star_forming_photometry())

# Or hand-rolled with the nested-dict grammar:
model = SEDModel.build(
    ssp_data=ssp, observation=obs,
    sfh={'type': 'dpl', 'all_params': FREE, 'beta': Uniform(1, 3)},
    dust_attenuation={'type': 'two_component', 'law': 'calzetti',
                      'tau_bc': 0.5, 'other_params': Fixed(DEFAULT)},
    dust_emission={'type': 'dale2014', 'all_params': Fixed(DEFAULT)},
    neb={'type': 'cue', 'all_params': Fixed(DEFAULT)},
    shock={'norm': 'frac', 'frac': Uniform(0, 1)},   # composes with neb
    redshift=Fixed(0.05),
)

model.spec.summary()          # provenance-tagged: [user]/[all_params FREE]/[all_params Fixed(DEFAULT)]/[default]
groups = model.spec.to_groups()   # round-trip back to the grammar for editing
```

### Grammar rules

- **Groups** are the physics blocks: `sfh`, `stellar`, `dust`, `neb`, `shock`,
  `agb_dust`, `agn`, `igm`, `radio`, `xray` (plus top-level settings
  `redshift`, `apply_igm`, `n_grid`).
- Each group dict accepts:
  - `'type'` — the structural choice (which variant), validated against the
    domain's registered names.
  - `'all_params'` — the wildcard: `FREE` or `Fixed(DEFAULT)` (default
    `Fixed(DEFAULT)`). Its exact synonym `'other_params'` is preferred once the
    group also has explicit per-parameter entries (`'other_params'` written
    last, meaning "the others"); giving both spellings in one dict raises. The
    wildcard cascades over the group's parameters. A wildcard `FREE` that
    frees only part of a group warns about the remainder; one that frees
    nothing at all (e.g. `igm={'type': 'inoue14'}` declares no parameters)
    warns that it had no effect — use explicit priors
    (`shock={'frac': Uniform(0, 1)}`) when you mean specific parameters.
  - **Per-parameter short-forms** — a bare parameter name inside the group
    resolves to the full prefixed name (`'beta'` in the `sfh` group →
    `sfh_dpl_beta`; `'frac'` in `shock` → `shock_frac`). The full prefixed
    name also works.
  - **Other structural keys** — a few groups accept extra non-parameter
    settings. The `sfh` group takes `'bin_edges_gyr'` (non-parametric bin
    layout) and `'age_kernel'` (below).
- **`sfh={'age_kernel': ...}`** picks how the SFH is integrated onto the SSP
  age grid. The two names select one integration ([#2683]):
  - `'cic'` (the default) evaluates the SFH on a 16x denser integrand (a binned
    SFH's edges and a field's or table's nodes are exact knots) and splits each
    `SFR(t)·dt` parcel between its bracketing SSP nodes with log-age
    cloud-in-cell weights (first order; ≤ 0.01 % in flux of a converged
    quadrature for smooth histories). Time parameters move mass continuously, so
    every onset, edge and burst-age gradient is finite and non-zero.
  - `'dsps'` is accepted for fits that name it and gives the same weights to
    round-off. DSPS's own histogram assigns each parcel wholly to the node whose
    log-midpoint bin holds it: a 30 Myr burst at z = 2.5 is 14-19 % off in the
    FUV, a periodic SFH 26 %, Gaussian-in-lookback peaks 5.6 %, and a table of
    fixed rows cannot see an onset or step edge between them (a staircase onset
    gradient, a zero `psb_flex` `tflex` gradient). Refining the table 8-fold
    ([#2723]) fixed the lost onset node and left the rest; first-order sharing
    of the exact integrand is the exact answer, so the zeroth-order definition
    is not offered. For raw-DSPS parity feed DSPS its own table.
  - Both accept every SFH type. A correlated-field draw defines the SFR at its
    own lookback nodes and the history between nodes is the linear
    interpolation of the draw ([#2684]). The integrand resolves structure down
    to ~30 Myr; a 10 Myr burst is not converged (age-weight TV 0.015).
  - A star formed before the oldest SSP template (PARSEC's 12.589 Gyr is
    younger than the 13.787 Gyr universe at `z = 0`) is assigned to that
    template, because the history is sampled out to `age(z)`; the formed mass is
    conserved and one `SFHBeyondOldestTemplateWarning` is raised per build when
    the redshift range reaches such ages ([#2714]).
  - It is **not** a speed knob: the two names are one code path. (Before
    [#2683], when `'dsps'` was DSPS's histogram, it was the slower of the two:
    it compiled to twice as many `while` loops, which `WavePrecomp` cannot
    shrink.)

[#964]: https://github.com/suchethac/tengri/issues/964
- **Sub-blocks** nest a dict with its own `'type'`/`'all_params'`/per-param keys:
  `dust.emission`, and the six composable AGN selectors `agn.disc`,
  `agn.torus`, `agn.nlr`, `agn.blr`, `agn.feii`, `agn.atten` (the deprecated
  `agn.lines` alias expands to an `nlr`/`blr` pair)
  ([ADR-0018](../adr/0018-composable-agn-grammar.md)).
  - Some `agn.disc` blocks already carry their own hot corona in the template
    itself (`kubota_done`, `kd18_agnfitter`, `kd18_agnfitter_warmindex`).
    Composing one of them with an `xray` group selection that *also* adds an
    AGN corona (`'simple'`/`'yang20'`/`'lopez24'`/`'xray_aird'`/
    `'agn_xray_corona'`) raises: *"disc '\<name\>' already carries a hot
    corona; xray={'type': '\<v\>'} would add a second alpha_ox corona (+51%
    over 0.5-10 keV). Set xray={'type': 'none'} or choose a disc without
    intrinsic X-rays."* Pick one: `xray={'type': 'none'}` with a
    corona-carrying disc, or an X-ray-emission-free disc
    (`'richards2006'`/`'multicolor'`/`'slone_netzer'`/...) with an `xray`
    selection.
- **`dust_attenuation={'type': 'age_binned', 'screens': [...]}`** generalizes
  the two-component birth-cloud/diffuse screen to N independent screens, each
  its own registered law and a `log10(age/yr)` window (`None` = unbounded;
  windows need not partition the age axis). Optical depths add over every
  screen whose window contains a star's age, so NESTED windows cascade the
  way the birth cloud and the diffuse medium do in `two_component`:

  ```python
  dust_attenuation={
      'type': 'age_binned',
      'screens': [
          {'law': 'calzetti', 'window_log_yr': (None, 7.0)},    # birth cloud: < 10 Myr
          {'law': 'power_law', 'window_log_yr': (None, 8.5)},   # second screen: < 300 Myr
          {'law': 'cardelli', 'window_log_yr': (None, None)},   # diffuse: every age
      ],
      'tau_0': Uniform(0, 2), 'tau_1': Uniform(0, 2), 'tau_2': Uniform(0, 2),
      'other_params': Fixed(DEFAULT),
  }
  ```

  A 5 Myr star sees `tau_0 k_0 + tau_1 k_1 + tau_2 k_2`, a 100 Myr star
  `tau_1 k_1 + tau_2 k_2`, an old star `tau_2 k_2`: each `tau_i` is the depth
  screen `i` ADDS. Windows may instead TILE the age axis, e.g.
  `(None, 7.0)`, `(7.0, 8.5)`, `(8.5, None)`; each age then sees one screen
  only, nothing cascades, and each `tau_i` is the total depth of its age bin.

  Per-screen parameters are indexed from the screen count (`dust_tau_0`,
  `dust_tau_1`, ...; `dust_<lawparam>_i` for every shape parameter that
  screen's own law declares, defaulting to that law's own published value).
  The two-screen case with the `two_component` windows reproduces
  `two_component` bit-identically. Not yet supported under
  `approx=WavePrecomp()`/`SpectrumPrecomp()` (both raise, naming the exact
  path); a fit's `approx="auto"` policy resolves to the exact path instead of
  raising (#2528). Nebular continuum and the line catalog are attenuated only
  by screens whose window is unbounded below (the `t -> 0` limit -- the same
  convention `two_component`, Prospector's `dust1`/`dust2`, and BAGPIPES's
  `dust_birth_cloud`/`eta*A_V` apply to lines), so a screen's finite lower
  edge must sit at least five transition widths above the loaded SSP grid's
  youngest node; a closer edge raises `ConfigError` at build time, naming the
  screen, the edge, the grid's youngest node, and the two fixes (make the
  edge unbounded, or raise it).
- **Sentinels** `FREE` / `DEFAULT` are singletons exported from `tengri`.
  `FREE` defers a parameter to the registry's default prior; `DEFAULT` is
  legal only as `Fixed(DEFAULT)`, pinning a parameter at the registry default
  value. The old `FIXED` sentinel is removed (pre-1.0 break, no shim); pin a
  parameter with `Fixed(v)` for your own value or `Fixed(DEFAULT)` for the
  registry default.
- **Recipes** (`tengri.recipes.*`) are five curated starting points —
  `star_forming_photometry`, `quiescent_z0`, `agn_panchromatic`,
  `stochastic_sfh_jwst`, `mock_recovery_minimal`.

### Lyu AGN and infrared templates

The experimental `agn` types `lyu2018`, `lyu2018_wdd`, and `lyu2018_hdd` select
the NORMAL, WDD, and HDD public template families. Each uses
`agn_lyu2018_tau_v` over `[0, 10]`. `agn_log_lbol` scales the finite 0.01–1000
μm integral of the family’s tau=0 reference spectrum; it is not a calibration
of the central engine's physical bolometric luminosity. The family-specific
tau=0 frequency integral stays fixed as tau changes.

The experimental `dust_emission` types `haro11` and `rieke2009` select public
galaxy infrared templates. `haro11` is zero at wavelengths up to 5 μm. Its
valid source rows are normalized over the full model wavelength grid.
`rieke2009` selects the luminosity-dependent normal star-forming-galaxy (SFG)
library. `dust_log_L_ir_template` chooses its shape, while `dust_log_L_ir`
supplies the total IR amplitude. The shape selector is not an amplitude.

An active `dust_attenuation` group can supply the infrared budget to either
emitter. If `dust_log_L_ir` is undeclared, the model uses
`L_ir = dust_eta_balance * L_absorbed` (with `dust_eta_balance=1` by default).
Explicitly declaring
`dust_log_L_ir` sets the emission amplitude instead; it does not disable the
attenuation screen or remove the `L_absorbed` diagnostic. When attenuation is
disabled, an emission component requires an explicit `dust_log_L_ir` because
there is no absorbed-light budget. The `L_ir` normalization covers the full
model wavelength grid; `L_TIR` is a separate integral over 8–1000 μm.

The user-facing guide, with a configuration example, is
[`../model_reference/lyu_templates.md`](../model_reference/lyu_templates.md).

### Where the SSP grid's metallicity limit is chosen: the loader, not the build

`SEDModel.build(ssp_data=...)` takes a grid that is already loaded, so the one choice that
changes the grid's contents is made at load: `tengri.load_ssp(name, top_z="clip" | "mist" | "raw")`
(the same keyword on `load_ssp_data`). It applies only to a grid whose top-metallicity node
has a recorded validity limit (`TOP_Z_REGISTRY` in
`components/stellar/sps/top_z_validity.py`, keyed by the isochrone code of the surviving-mass
registry; today the PARSEC Z = 0.06 node, which has no stars above 12 Msun for log age <= 7.15).
`"clip"` (default) holds the metallicity at the highest complete node there with a linear taper
in log age, `"mist"` inserts a MIST [Z/H] = +0.5 node (FSPS zlegend Z = 0.0449) as that target, `"raw"` keeps
the file. The `"mist"` target has different isochrones from the PARSEC grid, so the young part of
the metallicity axis between Z = 0.040 and 0.0449 switches isochrone physics, not only metallicity
(`docs/known_limitations.md`).
The build reads the record from `SSPData.top_z` and warns when the metallicity weights can reach the
truncated node, i.e. when the prior's upper bound plus 3 sigma of the scatter's upper bound exceeds the lower
edge of the top node's DSPS metallicity bin (`top_bin_lower_edge` in `top_z_validity.py`). Add a limit by adding one registry row; no physics code names a grid.

### The expert escape hatch

The flat-kwarg `Parameters(...)` constructor is still supported and is what the
grammar lowers to internally, but it is **not** the recommended user surface.
Prefer `SEDModel.build`; reach for `Parameters(...)` only when you need a knob
the grammar does not yet expose.

See [`api_migration_v0.x.md`](api_migration_v0.x.md) for the full grammar
reference and `notebooks/04_building_models.py` for a worked example.

---

## One registry, one dispatch

Under the hood, `SEDModel.build` lowers the grammar to a `Parameters` spec, and
the forward model turns that spec into an **ordered list of physics
components** via `forward/component_factory.py:build_components()`. This is the
single seam where a grammar `type` string becomes a concrete component:

```
grammar type  ──►  _resolve_registry_component(domain, type)  ──►  _REGISTRY[type]  ──►  component instance
```

- **`SEDModelComponent` is the single authoring unit.** Its
  `__init_subclass__` auto-discovers class-attribute `Distribution` priors into
  `_priors`, registers `_REGISTRY[name] = cls` (collision-checked), and wires
  the `inputs`/`optional_inputs`/`outputs` dicts into typed `DerivedKey` tuples
  (validated by [ADR-0009](../adr/0009-typed-pipeline-contract.md)).
- **`_REGISTRY` is the single dispatch table.** `_resolve_registry_component`
  looks the `type` up in `_REGISTRY` at **construction time only** — never
  traced through JAX ([ADR-0010](../adr/0010-inference-backend-protocol.md)).
  A miss **raises** with the list of registered names; there is no silent
  fallback.
- **No shape taxonomy.** There is no "emitter vs screen vs composite" base
  hierarchy. Whether a component adds light (`sed_in + emission`) or multiplies
  transmission (`sed_in * T`) is one line in its `predict()`.
- **Pipeline order is derived, not hand-coded.** The orchestrator
  topologically sorts components by their declared `inputs`/`outputs` so, e.g.,
  dust runs after the nebular + shock components it reddens.
- **The nebular backend is a second registry, keyed by config name.**
  `nebular_backend_classes()` (`components/nebular/_models.py`) maps each
  `config.backend` string to the class that declares its `config_name`,
  `parameters()` and capabilities. The component and `SEDModel` ask the class;
  an unknown name is refused at `NebularSEDComponentConfig` construction
  ([ADR-0024](../adr/0024-nebular-backend-capabilities.md)).

### What stays orthogonal (not in `_REGISTRY`)

These are **data/function registries**, not physics-component dispatch, and
remain by design (ADR-0019 §6):

- `DUST_LAWS` — pure `k(λ)` attenuation functions with no free params.
- `SFH_REGISTRY` / `MET_REGISTRY` — builder-driven, live in `parameters/`.
- `RADIO_MODELS` / `XRAY_MODELS` — variant catalogs consulted *by* the
  registered radio/xray components (the component dispatches through
  `_REGISTRY`; the catalog just names its internal variants).

---

## The add-a-model recipe

For any model with free parameters, a wavelength-dependent emission or
transformation, and optionally a pre-computed library or trained emulator —
attenuation laws, dust IR libraries, AGN torus libraries, nebular emulators,
shock templates — write **one file** subclassing `SEDModelComponent`:

```python
class MyModel(SEDModelComponent):
    name = "my_model"               # registry key → grammar type='my_model'
    parameter_prefix = "my_"

    T    = Uniform(20.0, 80.0, "temperature", units="K")
    beta = Uniform(1.0, 3.0, "emissivity index", units="")

    inputs  = {"L_absorbed": "erg/s"}   # cross-component reads (optional)
    outputs = {"L_ir": "erg/s"}         # cross-component publishes (optional)

    def load(self, wave):               # optional: load atlas/weights → self.data
        return None

    def predict(self, p, sed_in, wave, *, L_absorbed):
        sed = my_emission_formula(wave, L_absorbed, p["T"], p["beta"])
        return sed_in + sed, {"L_ir": trapz_freq(sed, wave)}
```

`__init_subclass__` does the rest: it discovers the class-level priors,
registers `(name, cls)` so `SEDModel.build(dust_emission={'type': 'my_model'})` finds
it, fills `inputs()`/`outputs()` from the dicts, and provides sensible default
`apply()`/`precompute()`. The astronomer writes physics only.

**The contract:**

- `p` — parameter dict, **prefix stripped** (`p["T"]`, not `p["my_T"]`).
- `sed_in` — rest-frame Lν from upstream (erg/s/Hz); zeros if this is the first
  emitter.
- `wave` — rest-frame grid in Å (or filter effective wavelengths under
  `WavePrecomp`).
- `**inputs` — keyword args auto-supplied from `state.derived`.
- Return `(sed_out, published)` — the new SED plus a dict matching the
  `outputs` keys. Publish only names that are typed `DerivedState` fields (the
  strict spillover guard rejects undeclared extras).

**Then** import the module in the domain `__init__.py` so the class body runs
and registers at package import (a registered-but-unimported component is a
silent no-op — this is exactly how the shock component went dead before #851).

### Full references

- [`sed-model-components.md`](sed-model-components.md) — full how-to with three
  worked examples (closed-form, library, NN emulator).
- [`forward-model-architecture.md`](archive/forward-model-architecture.md) —
  architectural context for the forward pipeline.
- [ADR-0011](../adr/0011-sed-model-component-base.md) — the base-class design.
- [`src/tengri/components/dust/wg00_model.py`](../../src/tengri/components/dust/wg00_model.py)
  — canonical small closed-form component.
- [`src/tengri/components/agn/skirtor_model.py`](../../src/tengri/components/agn/skirtor_model.py)
  — canonical template-library component.

### The advanced fallback

Reserve the bare `SEDComponent` Protocol (five-method) path for models that do
not fit the `predict(p, sed_in, wave, **inputs)` shape — typically Stellar
(SFH + SSP + age weights + nine derived publishes) and IGM (observer-frame
transformation). The pattern lives at `src/tengri/protocols/component.py`; the
canonical reference is `src/tengri/components/radio/component.py`.
