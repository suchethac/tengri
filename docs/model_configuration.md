# Model configuration reference

<!-- COUPLING NOTE: tools/check_doc_grammar_keys.py parses this file.
     Structure is strict: section headings "### Domain: `key`", marker "**Structural keys:**",
     and bullets "- `'key'` —". Changes to markdown format require updating the guard's parser. -->

This is the reference for the nested-dict grammar used to build a `SEDModel`.

## I. Universal grammar semantics

The nested-dict grammar used by `SEDModel.build` accepts one dict per physics group, each declaring what physics variant to use, which parameters are free, and per-parameter overrides.

### Three kinds of keys

Every group dict contains three kinds of keys:

**1. Structural keys**: select the model variant or configure the group's behavior. The key `'type'` is universal; some groups have additional structural keys (e.g., `'law'` for dust, `'norm'` for AGN). Structural keys are non-parameter settings.

```python
# 'type' selects the SFH model, 'age_kernel' configures integration
sfh={'type': 'dpl', 'age_kernel': 'cic'}
```

**2. The wildcard keys `'all_params'` and `'other_params'`**: exact synonyms that set the free/fixed status for every parameter in the group not explicitly overridden. Each accepts `FREE` (defer to the registry's default prior) or `Fixed(DEFAULT)` (pin at the registry default value). Never a concrete `Fixed(v)`, since one literal value cannot apply across every parameter in the group, and never an arbitrary `Distribution`. Giving both spellings in the same dict raises.

Use `'all_params'` when the wildcard is the group's only directive. Use `'other_params'` written **last**, after explicit per-parameter entries, where it reads as "the others." `to_groups()` and the builder factories emit this form:

```python
# Sole directive: 'all_params' reads best
dust_attenuation={'type': 'two_component', 'law': 'calzetti', 'all_params': Fixed(DEFAULT)}

# Mixed: explicit overrides first, 'other_params' last
dust_attenuation={'type': 'two_component', 'law': 'calzetti', 'tau_bc': 0.5, 'other_params': Fixed(DEFAULT)}
# NOT (legal, but not the taught style): {..., 'all_params': Fixed(DEFAULT), 'tau_bc': 0.5}
```

**3. Parameter keys**: bare parameter names or full prefixed names that override the wildcard or default. Short names are auto-prefixed by the group context.

```python
# All three mean the same: set tau_bc to 0.5
dust_attenuation={'type': 'two_component', 'tau_bc': 0.5}
dust_attenuation={'type': 'two_component', 'dust_tau_bc': 0.5}  # full prefixed name
dust_attenuation={'type': 'two_component', 'tau_bc': 0.5}       # short name (preferred)
```

### Free vs fixed: one-minute table

Every parameter is either **free** (sampled during inference) or **fixed** (pinned at a single value), and either uses the **registry default** or a **value/prior you provide**:

|            | registry default | your choice |
|------------|------------------|-------------|
| **free**   | `FREE` (sampled with the registry's default prior) | any `Distribution`, e.g. `Uniform(1, 3)` |
| **fixed**  | `Fixed(DEFAULT)` (pinned at the registry's default value) | `Fixed(0.3)` (pinned at your value) |

**`FREE`** means "free to vary using the registry's default prior." **`Fixed(DEFAULT)`** means "pinned at the registry's default value." The `'all_params'` wildcard applies one disposition to all parameters in the group. After explicit per-parameter entries, spell the remainder `'other_params'`:

```python
sfh={'type': 'dpl', 'all_params': FREE}                               # everything free
sfh={'type': 'dpl', 'beta': Uniform(1, 3), 'other_params': Fixed(DEFAULT)}  # beta free, rest pinned
dust_attenuation={'type': 'two_component', 'law': 'calzetti', 'tau_bc': 0.4, 'other_params': Fixed(DEFAULT)}  # tau_bc overridden, rest at defaults
```

### Prefixing and name resolution

Inside each group, parameter names are auto-prefixed with the group's canonical prefix:

- `sfh` group: `'alpha'` → `sfh_dpl_alpha` (with the type inserted)
- `dust_attenuation` group: `'tau_bc'` → `dust_tau_bc`
- `neb` group: `'logz'` → `neb_logz_cue` (varies by type)

Use the short form (unprefixed) whenever possible for readability. The full prefixed name also works.

### Nesting and composition

Optional physics blocks (dust_attenuation, neb, agn, etc.) support nesting via sub-dicts. Each sub-block has its own `'type'`, `'all_params'`, and parameters:

```python
agn = {
    'type': 'composable',
    'disc': {'type': 'multicolor'},
    'torus': {'type': 'skirtor', 'all_params': FREE},
    'nlr': {'type': 'cue', 'logz': -0.3},
}
```

Sub-blocks inherit the same grammar rules as top-level groups.

### Activation and optional physics

Optional physics blocks (those NOT in the core set) are **OFF by default**:

- **Core groups with defaults:** `sfh`, `met`, `dust_attenuation`, `dust_emission`, `redshift`
- **Optional groups:** `neb`, `shock`, `agn`, `igm`, `radio`, `xray`, `foreground`

To activate an optional group, provide its dict with a `'type'`:

```python
# IGM is OFF (not provided)
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={...}, redshift=Fixed(0.1))

# IGM is ON (type given)
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={...}, igm={'type': 'inoue'}, redshift=Fixed(0.1))

# Explicit OFF (same as omitting it)
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={...}, igm={'type': 'none'}, redshift=Fixed(0.1))
```

An optional group with no `'type'` but with other keys raises `ParameterError` with the required syntax.

### Wildcard rules and no-op detection

`'all_params': FREE` on a group whose parameters default to `Fixed(DEFAULT)` is valid and cascades. However, when a wildcard cannot actually free anything, `'all_params': FREE` **raises `ParameterError`** instead of silently building a model with that physics pinned. Two shapes both raise:

**The group declares no parameters at all** under the selected configuration (e.g. `radio` with every sub-model disabled):

<!-- raises: ParameterError -->
```python
model = SEDModel.build(
    ssp_data=ssp, observation=obs,
    radio={'sf': {'type': 'none'}, 'agn': {'type': 'none'}, 'all_params': FREE},
    redshift=Fixed(0.1),
)
# Raises ParameterError:
# "'all_params'/'other_params': FREE in group 'radio' covers no parameters."
```

The same refusal applies when the group declares parameters but every one of them is `Fixed`-only, so the wildcard would free none of them. The message names the parameters it would have freed.

```python
# The remedy depends on the parameter -- it is not always "add a prior".
# met_alpha_fe acts only on an SSP grid with an [alpha/Fe] axis (a 4-D `_afe`
# grid). On a 3-D grid it has no effect, and the build refuses it (see below).
# For this parameter, drop the wildcard rather than free it on a grid you have
# not confirmed carries the axis.
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={'type': 'dpl'}, met={'type': 'delta'}, redshift=Fixed(0.1))

# CORRECT (general case): an explicit prior on a parameter you genuinely
# mean to vary -- gas-phase metallicity, live in every photoionized
# nebular backend:
model = SEDModel.build(
    ssp_data=ssp, observation=obs,
    neb={'type': 'cue', 'logZ_gas': Uniform(-1.0, 0.3)},
    redshift=Fixed(0.1),
)
```

A partial free (where some parameters have a declared range and some do not) warns with `WildcardPartialFreeWarning` rather than raising, naming which ones stay pinned.

The same refusal applies to a **per-parameter `FREE`**: naming one parameter as `FREE` either frees it or raises. `met_alpha_fe` has no declared free prior, so on a 3-D grid:

<!-- raises: ParameterError -->
```python
model = SEDModel.build(
    ssp_data=ssp, sfh={'type': 'dpl'},
    met={'type': 'delta', 'alpha_fe': FREE}, redshift=Fixed(0.1),
)
# Raises ParameterError:
# "'alpha_fe': FREE cannot be honored -- 'met_alpha_fe' has no declared
#  free prior (its registry default is Fixed(0.0)). Pass an explicit prior
#  instead, e.g. alpha_fe: Uniform(lo, hi)."
```

An explicit prior does not help on a 3-D grid. A grid with no [alpha/Fe] axis has no alpha-enhanced templates, so `met_alpha_fe` would not change the SED, and the build refuses any non-zero value, free or fixed:

<!-- raises: ParameterError -->
```python
model = SEDModel.build(
    ssp_data=ssp, sfh={'type': 'dpl'},
    met={'type': 'delta', 'alpha_fe': Uniform(-0.2, 0.4)}, redshift=Fixed(0.1),
)
# Raises ParameterError:
# "met_alpha_fe is free, but the SSP grid 'fsps_prsc_miles_chabrier' has no
#  [alpha/Fe] axis (it is a 3-D grid). Its metallicity nodes are total Z and
#  carry no alpha-enhanced templates, so met_alpha_fe would not change the SED.
#  Use an alpha-enhanced 4-D grid (a name containing '_afe'; see
#  tengri.list_remote_ssps()), or remove met_alpha_fe, or hold it at Fixed(0.0)."
```

To vary [alpha/Fe], pass an alpha-enhanced 4-D grid (a name containing `_afe`, listed by `tengri.list_remote_ssps()`) as `ssp_data`, then give `met_alpha_fe` an explicit prior. The prior is checked against the grid's [alpha/Fe] nodes: one with no overlap is refused, and one that extends past them is kept with a `GridSupportWarning`, since the lookup clips at the edge nodes. On such a grid the `FREE` refusal above also names the node range, e.g. `For this grid: alpha_fe: Uniform(-0.2, 0.6)`. `Fixed(0.0)`, the declared default, builds on any grid and is what every build uses unless a prior is given.

`redshift=FREE` frees the redshift over its declared range, `Uniform(0.0, 20.0)`:

```python
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={...}, redshift=FREE)
# Builds. model.spec.get_distribution('redshift') == Uniform(0.0, 20.0)

# Narrow it with an explicit prior for a survey-specific photo-z fit
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={...}, redshift=Uniform(0.01, 6.0))
```

An emission-line fit with a free redshift is a local optimization. Aliased redshifts, where a line is matched to a different transition at another redshift, are real minima, and the optimizer settles in whichever basin it starts from. Do not rely on a free-redshift line fit to find the right solution unaided. Either fix the redshift when it is known, or seed the fit near the true value: pass `init_from=` a `Posterior` whose redshift sits at a photometric or catalog estimate, for example a photometric-only fit, so the emission-line fit starts in the correct basin.

### Error handling and suggestions

Unknown structural keys trigger a `ParameterError` with the list of valid keys and suggestions via `difflib`:

```python
dust_attenuation={'type': 'two_component', 'law': 'calzetti', 'tau_bc_': 0.5}
# Raises: "Unknown key 'tau_bc_' in dust_attenuation. Did you mean: tau_bc?"
```

An AGN sub-block refuses a key that its selected type does not read, so the key is never accepted and then dropped; the message names the types that do read it.

#### CIGALE spellings

The refusal for a key that CIGALE's AGN modules use, but tengri spells differently, names the tengri key to use:

| CIGALE key | tengri key |
|---|---|
| `disk_type` | `agn={'disc': {'type': ...}}`: 0 is `'skirtor'`, 1 is `'schartmann2005'`, 2 is `'adaf_lopez2024'` |
| `delta` | on `agn.disc`, `agn_cigale_disk_delta` for disc types `'skirtor'` and `'schartmann2005'`, and `agn_cigale_adaf_delta` for `'adaf_lopez2024'` (the ADAF blend weight) |
| `lambda_fracAGN` | `agn={'ir_frac_window': (lambda_min_um, lambda_max_um)}` (or the string `'5/20'`) together with `agn_ir_frac`; `(0, 0)` is the total-dust case |
| `fracAGN` | `agn_ir_frac` |

The torus parameter `agn_delta` is a different quantity, and no composable torus block reads it.

---

## II. Per-domain configuration

Each physics block follows the universal grammar. This section lists the structural keys and one minimal working example for each.

```{include} _generated/parameter_tables.rst
```

Generated per-domain parameter references are shown above. For per-type parameter defaults, units, and descriptions, see [Components Reference](components.md).


### Star-formation history: `sfh`

**Structural keys:**
- `'type'`: SFH model (`'dpl'`, `'delayed_tau'`, `'lognorm'`, `'field'`, etc.). Menu: `tengri.list_sfh_models()`.
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).
- `'age_kernel'`: `'cic'` (default, cloud-in-cell) or `'dsps'`, which names the same integration.
- `'bin_edges_gyr'`: Non-parametric bin edges (Gyr). Only for `type='histogram'` or similar.
- `'field_centering'`: Field draw centering ('none' or 'mean'). Only for `type='field'`.
- `'type': ['delayed', 'recent']` and `['delayed', 'recent_ssfr']` build a current star-formation episode of constant rate over the last `timescale_myr` on top of the smooth `delayed` history, with `log_sfr` (or the specific rate `log_ssfr`) as the episode parameter. `recent_ssfr` is refused at build if its priors reach the sSFR pole. See `docs/model_reference/sfh.md`.
- `'coordinates'`: For `type='continuity'`, `'ratios'` (default) samples the Student-t log-SFR ratios, and `'young_fraction'` samples the stick-breaking mass fractions from the youngest bin instead. Use `'young_fraction'` when the photometrically constrained young mass is well determined, since the ratio coordinates then give a curved posterior ridge. Both choices describe the same posterior. The young-fraction form needs all six fractions free and fits on the Fitter paths that evaluate the standardized prior; the evidence and hierarchical paths refuse it with a `ConfigError`.

**Minimal example:**
```python
sfh={'type': 'dpl', 'all_params': FREE, 'beta': Uniform(1, 3), 'age_kernel': 'cic'}
```

**Gotchas:**
- `'age_kernel': 'dsps'` gives the same weights as `'cic'` to round-off. The DSPS histogram assigns each parcel wholly to one SSP node, which places a 30 Myr burst at z = 2.5 wrongly by 14-19 % in the FUV. Use `'cic'`; `'dsps'` is not a speed option.
- A field SFH is the linear interpolation of its lookback nodes, integrated with the nodes as knots. Without an explicit `age_kernel` a field SFH uses `'cic'`.


### Metallicity: `met`

**Structural keys:**
- `'type'`: Metallicity model (`'table'` for per-age SSP indexing, `'ramp'` for a linear Z(t) history, etc.). Menu: `tengri.list_metallicity_modes()`.
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).
- `'met_bin_edges_log_yr'`: Lookback-time bin edges [log₁₀ yr] for metallicity-history modes (`'bins'` or `'bins_continuity'`). Default spans 1 Myr to 13.8 Gyr. Accepts an array of strictly increasing edge values (at least 2 edges). Same role as `bin_edges_gyr` in `sfh`.
- `'alpha_fe_evolving'`: `True` replaces the single `alpha_fe` by a linear ramp in lookback time between `alpha_fe_young` (today) and `alpha_fe_old` (the oldest stars). Needs an SSP grid with an [α/Fe] axis; `alpha_fe` and `alpha_fe_evolving` cannot be given together. Both ends are fixed at 0.0 unless given explicit priors, which follow the same rule as `alpha_fe`. Default `False`.

**Minimal example:**
```python
met={'type': 'table'}  # all_params defaults to Fixed(DEFAULT)
met={'type': 'ramp', 'logzsol_0': Fixed(-0.3), 'logzsol_1': Free}  # two-knot ramp
met={'type': 'bins', 'all_params': Fixed(DEFAULT), 'met_bin_edges_log_yr': [6.0, 8.0, 9.5]}  # custom ladder
met={'alpha_fe_evolving': True, 'alpha_fe_old': Uniform(0.0, 0.6), 'alpha_fe_young': Fixed(0.0)}  # [α/Fe] ramp, 4-D grid
```

**Gotchas:**
- Metallicity is **separate from star formation**. `met=` selects SSP templates; `neb={'logZ_gas': ...}` drives nebular emission independently.
- Default `met_logzsol = 0.0` (solar). Solar abundances follow Asplund (2009).
- A tabulated (per-SSP-age) `met=` beside a non-tabulated `sfh` warns but does not raise.


### AGB circumstellar dust shell: `agb_dust`

**Structural keys:**
- `'type'`: AGB dust-shell model: `'fsps_shell'` (the only supported type). Omitting the group, or `agb_dust={'type': 'none'}`, leaves the SSP grid untouched.
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).

**Minimal example:**
```python
agb_dust={'type': 'fsps_shell'}  # weight fixed at 1.0 (bit-identical to omitting the group)
agb_dust={'type': 'fsps_shell', 'weight': Uniform(0, 3)}  # free
agb_dust={'type': 'fsps_shell', 'weight': Fixed(2.0)}  # fixed at a non-default strength
```

**Gotchas:**
- `'weight'` is the short-form override for `agb_dust_weight`, the dimensionless scale on the Villaume, Conroy & Johnson (2015) circumstellar AGB dust-shell reprocessing. Default `Fixed(1.0)` (the grid as shipped). Free prior `Uniform(0, 3)`.
- MIST-isochrone SSP libraries only (`fsps_mist_*`). Any other grid raises at build time, naming the supported grids.
- The shell ratio was measured with Chabrier IMF and MILES library at solar metallicity. Against Kroupa and Salpeter IMFs it differs by at most 0.004 and 0.019 in the ratio, measured at solar metallicity; its dependence on the spectral library is not known.
- The ratio is interpolated linearly between stored weights, matching direct FSPS to better than 2% over 2-30 um. Below w = 1/1024 the error reaches 4%, so a weight near 0 carries a few-percent error.
- The gradient with respect to the weight is the slope of the bracketing segment, so it has a kink at every stored weight (1/1024, 1/128, 1/8, 7/32, 5/16, 7/16, 9/16, 13/16, 1, 5/4, 13/8, 2, 3). For a 1 Gyr population the 10 µm ratio peaks close to w = 1, so its slope changes sign there.
- The ratio spans 0.055 (far-infrared, w = 0) to 236 (old, metal-poor populations at 1200-1500 Å) and is not clamped. It is exactly 1 outside 284 Å to 3.4e7 Å.
- The nebular Q_H tables built once at model construction read the unweighted cube: the effect is below 1e-4 dex up to 10 Myr and at most 0.107 dex in single 45-100 Myr cells, where Q_H is negligible.
- A **fixed** weight is baked into the SSP tensor at `SEDModel.build`, so the exact path and every precompute table (`WavePrecomp`, `SpectrumPrecomp`, `FeaturePrecomp`) give bit-identical results.
- A **free** weight is applied live in exact photometry, spectra and the ionizing rate. Precompute tables built from the SSP cube (`WavePrecomp`, `SpectrumPrecomp`, the `FeaturePrecomp` window table, and `approx=True` on `predict_spectral_indices` / `measure_line_fluxes`) refuse a free weight, and `approx='auto'` takes the exact path for single, catalog and population fits. The `FeaturePrecomp` Cue grid also accepts it.


### Dust attenuation: `dust_attenuation`

**Structural keys:**
- `'type'`: Architecture: `'single_component'` (one dust screen) or `'two_component'` (birth cloud plus diffuse). Default varies by law.
- `'parameterization'`: Screen-depth parameterization of a `'two_component'` block: `'tau_bc_diff'` (default; declares `'tau_bc'` and `'tau_diff'`) or `'tauv_mu'` (declares `'tau_v'` and `'mu'`). Charlot & Fall (2000) written as a total V-band depth and the diffuse fraction: `tau_BC = (1 - mu) tau_V`, `tau_ISM = mu tau_V`. Both forms describe the same model.
  - `'tau_v'` (under `'tauv_mu'`): total V-band optical depth of the two screens (`dust_tau_v`). Default `Fixed(1.0)`; free prior `Uniform(0, 4)`.
  - `'mu'` (under `'tauv_mu'`): fraction of the V-band depth in the diffuse ISM (`dust_mu`), in [0, 1]. Default `Fixed(0.3)`; free prior `Uniform(0, 1)`.
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).
- `'law'`: Attenuation law: `'calzetti'`, `'ccm89'`, `'mw_rv31'`, `'kext00'`, etc. Menu: `tengri.list_dust_laws()`.
  - On `'single_component'`: one law for the entire dust.
  - On `'two_component'`: `'law'` applies to both screens. Override per screen with `'law_bc'` and `'law_diff'`.
  - On `'wg00'` (Willis & Graves 2000 screen): use `'dust_curve'`, `'geometry'` and `'structure'` instead of a law name.
- `'law_bc'`: Birth-cloud attenuation law (two-component only). Required with `'law_diff'` when not using shared `'law'`.
- `'law_diff'`: Diffuse dust attenuation law (two-component only). Required with `'law_bc'` when not using shared `'law'`.
  - `'chevallard13'` (Chevallard et al. 2013, optical-depth-dependent curve) is accepted as `'law_diff'` only. Its slope flattens as the diffuse depth grows. It is fitted over 0.1 to 2.5 μm, with the index held at its edge values outside that range.
- `'law_neb'`: Dust law for the nebular channel. Under `'nebular_screen': 'own'` it is the law of the dedicated screen.
- `'nebular_screen'`: Which dust screen the nebular continuum, the line catalog and the fast-nebular fallback pass through. On `'two_component'`: `'birth_cloud'` (default: the young-star screen, birth cloud plus diffuse, mixed by where the ionizing photons come from), `'diffuse'` (the old-star screen), `'none'` (`'off'` is a synonym), or `'own'`: one dedicated screen `T_neb(λ) = exp(−tau_neb · k_neb(λ))`, with `k_neb` the `'law_neb'` curve (default `'law_bc'`, normalized to k(5500 Å) = 1) and `tau_neb` the parameter `dust_tau_neb` (Fixed at 1 unless set or freed; `Uniform(0, 4)` when freed). `'own'` is the total nebular attenuation: no cascade through the diffuse screen and no young/old mixture. The absorbed nebular energy joins the dust budget as for the other choices. On `'age_binned'`: `'birth_cloud'` (default, the ionizing-weighted interval mixture) or `'own'` (`law_neb` defaults to the first screen's law, with that screen's shape parameters; an explicit `law_neb` declares its own `<shape>_neb` parameters). `'tau_neb'` (and, on `'age_binned'`, `'law_neb'` and the `<shape>_neb` keys) is refused with any choice but `'own'`, naming `nebular_screen='own'`. `'single_component'` accepts only `'none'`. For CIGALE, `tau_neb = f_att⁻¹ · tau_stars` reproduces its line attenuation.
- `'shock_screen'`: Which screen the shock SED passes through; same values; default `'diffuse'` (AGN-outflow shocks sit outside the birth clouds).
- `'agn_screen'`: Screen choice for AGN continuum attenuation: `'birth_cloud'`, `'diffuse'`, or `'none'` (default). Two-component only. Incompatible with `agn_norm='cigale_joint'` (both read the dust budget); use `agn_norm='independent'` or `'conserving'` instead.
- `'dust_curve'`: WG00 dust curve selector (only for `type='wg00'`).
- `'geometry'`: WG00 geometry (`'slab'`, `'sphere'`, etc.) (only for `type='wg00'`).
- `'structure'`: WG00 structure (`'clumpy'`, `'homogeneous'`, etc.) (only for `type='wg00'`).
- `'slope_bc'`, `'slope_diff'`, `'slope_neb'`: Per-screen slope overrides (two-component only). Accepted only when that screen's law reads a slope.
- `'bump_strength_bc'`, `'bump_strength_diff'`, `'bump_strength_neb'`: Per-screen bump-strength overrides (two-component only). Accepted only when that screen's law reads a bump strength.
- `'Rv_bc'`, `'Rv_diff'`, `'Rv_neb'`: Per-screen R_V overrides (two-component only). Accepted only when that screen's law reads R_V.
- `'delta_bc'`, `'delta_diff'`, `'delta_neb'`: Per-screen delta overrides (two-component only). Accepted only when that screen's law reads a slope modification.
- `'lyman_cutoff'`: Zero attenuation below 912 Å (Lyman limit). Two-component only.
- `'t_birth_yr'`: Birth-cloud lifetime [yr] (`type='two_component'` only; default `1e7`). Stars younger than this sit behind the birth-cloud screen; older stars sit behind the diffuse screen alone. The default is a hard step.
- `'transition_width_dex'`: Dispersal width [dex] of every age edge (`two_component`, `age_binned`). The default `0` is the hard step; a positive value replaces it with a logistic dispersal of that width in `log10(age)`.
- `'lyc_reprocessed_by'`: Which stellar population's ionizing photons are absorbed by `neb_fesc`: `'young'` (birth cloud only; the default for every nebular backend except Cue) or `'all'` (counts every stellar age; the default when `neb` is `'cue'`). Two-component only. Cue counts the ionizing photons of every stellar age (`neb` `'lyc_max_age_yr'`), so the stellar SED must give up the Lyman-continuum of every age too. With a finite `neb` `'lyc_max_age_yr'` the default is `'young'`. `'young'` with Cue counting ages above `t_birth_yr` is an error (`ConfigError`): use `'all'` with every age counted, or set `lyc_max_age_yr` ≤ `t_birth_yr`. `'all'` with a finite `lyc_max_age_yr` is also an error, because it would remove the ionizing light of the ages Cue does not count and re-emit none of it. `model.spec.summary()` shows the resolved value.
- `'lyc_in_energy_balance'`: Include ionizing luminosity in the dust energy-balance integral (as in FSPS and Prospector). Default false.
  (See also `'diffuse_screen'` under `dust_emission` below: an opt-in single-pass toggle, applied to the escaping re-emitted IR through this group's diffuse screen rather than to the absorbed budget.)
- `'screens'`: `type='age_binned'` only. A list of `{'law': <law name>, 'window_log_yr': (lo, hi)}` dicts, one per screen; `lo`/`hi` are `log10(age/yr)` edges, either or both `None` for unbounded. N independent screens generalize the birth-cloud/diffuse pair to any N. Windows need not partition the age axis. Optical depths add over every screen whose window contains a star's age. Nested windows (each `(None, hi_i)` with increasing `hi_i`, the last unbounded) cascade, and `tau_i` is the depth screen `i` adds. Windows that tile the age axis give each age a single screen, and `tau_i` is the total depth of that age bin. Per-screen parameters are indexed from zero: `'tau_0'`, `'tau_1'`, ... (full name `dust_tau_i`), plus one `'<lawparam>_i'` for every shape parameter that screen's law declares (e.g. `'slope_0'`, `'Rv_2'`), defaulting to that law's published value. `screens = [{'law': law_bc, 'window_log_yr': (None, log10(t_birth))}, {'law': law_diff, 'window_log_yr': (None, None)}]` reproduces `'two_component'` exactly. Not supported under `approx=WavePrecomp()` or `SpectrumPrecomp()` (raises at construction; `approx="auto"` in a fit takes the exact path). Nebular continuum and the line catalog are attenuated only by screens whose window is unbounded below. A finite lower edge must sit at least five transition widths above the loaded SSP grid's youngest node, or the build raises `ConfigError`.
- `'age_mixture'`: How the two-component mixture of young and old transmissions is evaluated; the model is the same either way. `'grouped'` (default) forms `T_young·L_young + T_old·L_old`, with `L_young = Σ_a y(a)·L(a)` and `L_old = Σ_a (1 − y(a))·L(a)`. This attenuates two spectra instead of `n_age`, and differs only by floating-point reassociation. `'per_node'` attenuates every SSP age node, `Σ_a L(a)·[y(a)·T_young + (1 − y(a))·T_old]`. Two-component only.
- `'lyc_escape_geometry'`: Whether the escaping fraction (`neb_fesc`) bypasses the birth-cloud screen through a geometric hole, instead of only skipping nebular reprocessing. `'screened'` (default): the escaping fraction never touches the dust screen, only the nebular budget. `'birth_cloud_holes'`: a covering fraction `neb_fesc` of the young population's light bypasses the birth-cloud screen but still crosses the diffuse ISM. `'clear'`: that fraction sees no dust at all. Applies at every wavelength, because a hole in a birth cloud is geometric, not wavelength-selective. Two-component only. Incompatible with `'lyc_reprocessed_by': 'all'`, which would reduce the young population's escaping light from the same `neb_fesc` and double-count it.

**Per-screen parameters.** Each per-screen key above (`'slope_bc'`, `'bump_strength_bc'`, `'Rv_bc'`, `'delta_bc'`, and their `'_diff'` and `'_neb'` siblings) takes either a plain number or `Fixed(...)` or a prior distribution. A plain number is a build-time override. A distribution declares a free-able parameter named `dust_<stem>_<screen>` (e.g. `dust_slope_bc`, `dust_Rv_neb`). It appears in `spec.free_params` when given a prior, and `Fixed(v)` predicts identically to the plain number `v`. These names are explicit-only: an `all_params: FREE` wildcard does not free them, so name one explicitly to fit it. The flat `Parameters(dust_law_overrides={...})` accepts plain numbers only; a prior there raises `ParameterError` and names the `dust_<stem>_<screen>` spelling. Naming only one half of a `_bc`/`_diff` pair (e.g. `slope_bc` without `slope_diff`) raises. Give both explicitly, or use a group-level wildcard (`'all_params': FREE` or `Fixed(DEFAULT)`) to free or pin them together.

**Minimal example:**
```python
# Single component
dust_attenuation={'type': 'single_component', 'law': 'calzetti', 'tau': 0.5, 'other_params': Fixed(DEFAULT)}

# Two component (one law)
dust_attenuation={'type': 'two_component', 'law': 'calzetti', 'tau_bc': 0.4, 'tau_diff': 0.2, 'other_params': Fixed(DEFAULT)}

# Two component (per-screen laws)
dust_attenuation={'type': 'two_component', 'law_bc': 'ccm89', 'law_diff': 'calzetti', 'tau_bc': 0.4, 'tau_diff': 0.2}

# Total V-band depth and diffuse fraction (Charlot & Fall 2000), chevallard13 as the diffuse-ISM law
dust_attenuation={'type': 'two_component', 'parameterization': 'tauv_mu', 'law_bc': 'power_law', 'law_diff': 'chevallard13', 'tau_v': FREE, 'mu': Fixed(0.4), 'other_params': Fixed(DEFAULT)}

# WG00 screen with structural selectors
dust_attenuation={'type': 'wg00', 'dust_curve': 'mw_rv31', 'geometry': 'slab', 'structure': 'clumpy'}

# Age-binned, nested windows: a cascade; young stars see all three screens,
# and each tau_i is the depth that screen adds
dust_attenuation={
    'type': 'age_binned',
    'screens': [
        {'law': 'calzetti', 'window_log_yr': (None, 7.0)},
        {'law': 'power_law', 'window_log_yr': (None, 8.5)},
        {'law': 'cardelli', 'window_log_yr': (None, None)},
    ],
    'tau_0': 0.5, 'tau_1': 0.3, 'tau_2': 0.2, 'other_params': Fixed(DEFAULT),
}

# Age-binned, tiling windows: each age sees one screen; each tau_i is that bin's total depth
dust_attenuation={
    'type': 'age_binned',
    'screens': [
        {'law': 'calzetti', 'window_log_yr': (None, 7.0)},
        {'law': 'power_law', 'window_log_yr': (7.0, 8.5)},
        {'law': 'cardelli', 'window_log_yr': (8.5, None)},
    ],
    'tau_0': 1.0, 'tau_1': 0.5, 'tau_2': 0.2, 'other_params': Fixed(DEFAULT),
}
```

**Gotchas:**
- Dust attenuation and dust emission are **two separate groups**, not nested.
- Each emission source passes through the screen its selector names (`'nebular_screen'`, `'shock_screen'`, `'agn_screen'`). The absorbed nebular and shock power joins the dust energy balance under those screens.
- Two-component law pairing: if you name one of `'law_bc'` or `'law_diff'`, you must name both (or use a shared `'law'`).
- A native depth key (`'tau_bc'`, `'tau_diff'`) under `'parameterization': 'tauv_mu'` raises, and so does `'tau_v'` or `'mu'` without `'tauv_mu'`. Use one parameterization per block.
- `'parameterization'` on a `'single_component'` block raises, because it is a two-component setting.
- `'chevallard13'` given as `'law'`, `'law_bc'` or `'law_neb'` raises, because it is legal only as `'law_diff'`.
- On a single component, shape parameters are set as `'slope'`, `'bump_strength'`, `'Rv'`, `'delta'`. The per-screen spellings (`'slope_bc'`, etc.) raise there, because a single screen has no second screen to name.
- **A shape key must be one the selected law reads.** Each law declares only the parameters it uses. `'slope'` under `'noll09'` raises and names `'delta'`, the parameter that law reads. `'Rv'` under `'calzetti'` raises, because that curve is fitted at R_V = 4.05. `'slope'` under `'vw07_bc'` or `'vw07_diff'` raises, because those are the Charlot & Fall slopes, not free knobs; use `'power_law'` for a free slope. The same rule applies per screen: with `'law_bc': 'power_law', 'law_diff': 'noll09'`, `'slope_bc'` is accepted and `'slope_diff'` is not.
- The `'neb'` channel (`'law_neb'`, `'slope_neb'`, etc.) reddens only the nebular birth-cloud continuum, not the young stars. `'law_neb'` defaults to `'law_bc'`, and a `'*_neb'` override is checked against whichever law is in force.

### Dust emission: `dust_emission`

**Structural keys:**
- `'type'`: Emission model: `'dale2014'`, `'draine2016'`, etc. Menu: `tengri.list_dust_emission_models()`.
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).
- `'spinning_dust'`: Include small spinning dust grains (default: set by the model type).
- `'f_cnm'`: Cold neutral medium fraction (parametrization-dependent).
- `'eta_balance'`: Energy-balance coupling: `Fixed(1.0)` (default, strict balance where `L_IR = eta * L_absorbed`). `FREE` selects the default free prior, `Gaussian(1.0, 0.2)` truncated at 0. Pass an explicit `Uniform(...)` or any other prior to override it. The `all_params` wildcard reaches it on every emission engine.
- `'log_L_ir'`: Total dust IR budget override, `log10(L_IR/L_sun)`. Declaring it (with `Fixed(...)` or any prior) replaces the energy-balance budget. Leaving it undeclared keeps energy balance. Declaring it together with `eta_balance` set free or to a value other than 1 raises at build. Radio's FIRRC amplitudes follow this budget. The `all_params` wildcard never reaches it; an explicit `FREE` is refused, so declare a real prior instead.
- `'diffuse_screen'`: Opt-in single-pass attenuation of the re-emitted IR by the diffuse dust screen's transmission `T(λ)` (the `dust_diff_transmission` derived key, published by every `dust_attenuation` type). The escaping SED is `sed_dust_ir * T`. The IR energy absorbed on the way out is removed; it is not re-emitted or iterated back into the budget. `log_L_ir_emergent` reports the escaping (post-screen) IR luminosity. `L_ir` and `L_absorbed` (and radio's FIRRC amplitudes, which read `L_ir`) keep the pre-screen absorbed budget. For a single-screen attenuator (`dust_attenuation={'type': 'single_component', ...}`) and for `type='wg00'`, "diffuse" means that single screen. Default false. Requires an active `dust_attenuation` (not `'none'`) and a real `dust_emission` type; otherwise it raises `ValueError` at parse time.
- `'cmb'`: Opt-in CMB heating and contrast of a tabulated emission model (da Cunha et al. 2013, Eqs. 12 and 18). `True` applies the contrast factor `1 - B_nu(T_CMB(z))/B_nu(T_d(z))` to every tabulated type (`schreiber2016`, `schreiber2018`, `draine_li2007`, `draine_li2014`, `dale2014`, `themis`, `astrodust`, `dh02_ce01`, `bosa`). For the single-temperature `schreiber2016` and `schreiber2018` libraries it also heats the dust temperature (Eq. 12) and scales the luminosity by the heated-to-intrinsic temperature ratio to the power 4 + beta, beta = 1.8. The radiation-field libraries get the contrast only, at a dust temperature read off the template. Default false. Reads the model's redshift. Raises a `ValueError` for `modified_blackbody`, `graybody` and `casey2012`, which always apply both effects, and without a `dust_emission` type.

**Minimal example:**
```python
dust_emission={'type': 'dale2014', 'eta_balance': Fixed(1.0), 'other_params': Fixed(DEFAULT)}
```

**Gotchas:**
- Energy balance: `eta_balance` defaults to `Fixed(1.0)`, which enforces `L_IR = L_absorbed`. `FREE` resolves to `Gaussian(1.0, 0.2)` truncated at 0. Setting it free or to a constant ≠ 1 decouples IR and absorption.
- Missing `dust_emission` (or `{'type': 'none'}`) is valid and common for UV-only work.
- `'diffuse_screen'` under `dust_attenuation={'type': 'wg00', ...}`: the WG00 attenuation table covers only 0.1–3 μm. Beyond that `T = 1`, so under `wg00` the switch has no effect in the far-IR, where dust re-emission peaks. Use another attenuation type if you need the diffuse screen in the far-IR.


### Nebular emission: `neb`

**Structural keys:**
- `'type'`: Backend: `'cue'` (Cue, default), `'cloudy'` (CLOUDY, slower, higher fidelity), `'cb19'` (Charlot & Bruzual 2019), `'gutkin16'` (Gutkin+2016 NEOGAL H II line tables), `'mappings'` or `'mappings_agn'` (MAPPINGS V stellar and AGN; experimental, refused at build), or `'none'` (off). Menu: `tengri.list_nebular_backends()`.
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).
- `'full_catalog'`: `cue` only: bool, default `True`. Publishes the full Cue-trained catalog of about 138 lines. Set to `False` for the 128-line CLOUDY/FSPS-matched subset. No effect on other backends.
- `'nitrogen'`: `cue` only: `'absolute'` (default) or a relation name (`'nicholls17'`). Selects the meaning of `gas_logno`; see the nebular notes below. Raises on other backends.
- `'ionizing_combine'`: `cue` only: how the stellar ages are grouped into Cue calls: `'per_age'` (default), `'composite'` or `'young_old'`. `'per_age'` runs one Cue call per SSP age bin, each with that age's own ionizing shape and its own share of Q_H, and sums the line luminosities. `'composite'` runs one call on the summed ionizing spectrum, so every counted age shares one shape (faster). `'young_old'` runs two calls, one for ages below 1e7 yr and one for ages at or above it, each with the shape of its group. Raises on other backends.
- `'balmer_series_n_max'`: `cue` only: `50` (default), an integer from 10 to 50, or `None`. Appends the hydrogen Balmer lines H11 to H`n_max` above Cue's last native line (H10) to the full catalog, each at its Case-B emissivity ratio to H-beta (Storey & Hummer 1995) at 10^4 K and 10^2 cm^-3. `None` (or 10) publishes Cue's own lines only. The ratios change by up to 6.7% for H24 and below, and 27% at H50, over 5000–20000 K and 10^2–10^3 cm^-3. The 128-line subset (`full_catalog: False`) is not extended. Raises on other backends.
- `'lyc_max_age_yr'`: `cue` only: `'all'` (default) or the oldest stellar age [yr] whose ionizing photons Cue counts. By default Q_H and the ionizing-spectrum shape come from every age bin of the SSP, so a quiescent galaxy gets the Hα luminosity its old Lyman continuum implies. `1e8` cuts at 100 Myr. With a finite value, `dust_attenuation['lyc_reprocessed_by']` defaults to `'young'`, so the stellar SED below 912 Å keeps the Lyman continuum of the ages Cue does not count. `'all'` together with a finite value raises (see `lyc_reprocessed_by`). With a birth-cloud dust type (`two_component`, `age_binned`) the supported pairings are: `lyc_max_age_yr='all'` with `lyc_reprocessed_by='all'` (the default); `lyc_max_age_yr` ≤ `t_birth_yr` with `'young'`; and `t_birth_yr` < `lyc_max_age_yr` ≤ `1e8` with `'young'` (one warning about the 10–100 Myr gap). Any other finite value raises. `single_component` and `wg00` have no young/old split, so this check does not apply to them. Raises on other backends.
- `'publish_line_fraction'`: `cue` only: bool, default `False`. Publishes `derived['nebular_line_frac']`, the line share of the nebular SED, lines / (continuum + lines), with `sed_nebular` and every observable unchanged. Required by `Spectroscopy(nebular_lines=False)`, which removes Cue's lines from the spectrum only, so the photometry keeps them while the caller fits the spectrum's lines with its own free amplitudes. Raises with DIG active.
- `'grid'`: Path to the backend's own HDF5 grid file. Accepted only for `'cloudy'`, `'cb19'`, `'gutkin16'`, `'mappings'` and `'mappings_agn'`; `None` (the default) uses each backend's packaged grid.
- `'mup'`: `gutkin16` only: upper stellar mass cutoff [M⊙], `100` (default) or `300`. Other values raise.
- `'continuum'`: `gutkin16` only: `'analytic'` (default; free-free plus two-photon continuum) or `'none'`. Other values raise.
- `'model'`: MAPPINGS V stellar model (`'mappings'` type only): `'sb99'` (Starburst99) or `'bpass'` (BPASS v2.2).
- `'density'`: MAPPINGS V density structure (`'mappings'`/`'mappings_agn'`): `'cpr'` (isobaric, recommended) or `'cdn'` (isochoric).
- `'ionizing_source_warning'`: MAPPINGS V ionizing-source warning control (`'mappings'`/`'mappings_agn'`): `'raise'`, `'warn'`, or `'suppress'`.

**Minimal example:**
```python
neb={'type': 'cue', 'logZ_gas': -0.3, 'other_params': Fixed(DEFAULT)}
neb={'type': 'cloudy', 'grid': {'logz': [-2, -1, 0], 'logU': [-3, -2, -1]}}
```

**Gutkin+2016 backend (`'gutkin16'`).** It implements the Cloudy c13.03 H II-region grids of Gutkin, Charlot & Bruzual (2016) from the public NEOGAL tables, over the same line set that BEAGLE interpolates. The packaged grid `data/gutkin16_grid.h5` is used unless `'grid'` is given.

| Key | Default | Free prior (`FREE` resolves to) | Table extent |
|---|---|---|---|
| `'logU'` (`neb_logU`) | `Fixed(-3.0)` | `Uniform(-4.0, -1.0)` | log10 U_S, −4.0 to −1.0 (7 nodes) |
| `'logZ_gas'` (`neb_logZ_gas`) | `Fixed(-0.3)` | `Uniform(-2.15, 0.45)` | log10(Z/Z⊙), −2.15 to +0.45 (14 metallicities) |
| `'log_nH'` (`neb_log_nH`) | `Fixed(2.0)` | `Uniform(2.0, 3.0)` | log10(n_H / cm⁻³), 2 to 3 (100 and 1000 cm⁻³) |
| `'xi_d'` (`neb_xi_d`) | `Fixed(0.3)` | `Uniform(0.1, 0.5)` | dust-to-metal ratio, 0.1, 0.3, 0.5 (3 nodes) |
| `'co_ratio'` (`neb_co_ratio`) | `Fixed(1.0)` | `Uniform(0.1, 1.4)` | (C/O)/(C/O)⊙, 0.1 to 1.4 (9 nodes) |

`FREE` adopts the table extent. An explicit prior or a fixed value outside the table is refused at build, with the range to narrow to. In the grammar `neb_logZ_gas` is log10(Z/Z⊙) with Z⊙ = 0.0142. `neb_co_ratio` is linear (C/O)/(C/O)⊙, not the log10 C/O of `'cb19'`.

```python
model = SEDModel.build(
    ssp_data=ssp, observation=obs, sfh={...}, redshift=Fixed(0.1),
    neb={'type': 'gutkin16', 'mup': 300, 'logU': Uniform(-4.0, -1.0), 'other_params': Fixed(DEFAULT)},
)
```

**Gotchas:**
- Nebular metallicity (`'neb_logZ_gas'`, or `'logZ_gas'` in the `neb` dict) is **independent** of stellar metallicity (`'met='`).
- Default `neb_logZ_gas = -0.3` (solar). It is not inherited from the stellar metallicity, even when that is tabulated.
- Nebular emission is **additive** to the stellar continuum. It composites with dust and shock emission when both are present.
- **Cue's response to `neb_logU`.** `neb_logU` is passed to Cue as its `gas_logu` (the inner-face U at R = 10^19 cm), trained over log U −4 to −1 (Li et al. 2025, arXiv:2405.04598, Table 1); values outside that range are not clipped. Cue is not a fixed-spectrum CLOUDY grid: its ionizing-shape inputs come from the SSP, and the shape sets how far O++ grows with U. For a hard young-starburst shape, [O III]/Hβ rises from 3.4 to 6.1 between log U = −3 and −1.5. For a soft delayed-τ shape it saturates near 0.6–0.7. A flat [O III]/Hβ against `neb_logU` therefore reflects the ionizing shape, not a wiring error. Use `ionspec_*` overrides to probe other shapes.
- **Cue counts ionizing photons from every stellar age.** An old, quiescent population therefore gets nebular emission from its post-AGB Lyman continuum (Binette et al. 1994), with Hα equivalent widths of order 1 Å. The size of this depends on the SSP library: the FSPS/MIST grids carry about 3e40–1e41 photons/s/M⊙ above 1 Gyr, and the FSPS/Padova grid essentially none. For a star-forming history the change from the 100 Myr cut is below 0.5%. With the Cue default `dust_attenuation['lyc_reprocessed_by']='all'` the stellar SED gives up that Lyman continuum, so the energy balances: on a grid with 5e40 photons/s/M⊙ above 1 Gyr, the nebular light recovers 94% (τ = 0.3 Gyr at 10 Gyr) to 97% (τ = 1 Gyr at 10 Gyr) of the removed energy, and the rest is not re-emitted within the SED grid. Cue's forbidden-line ratios for old ionizing shapes are not validated against CLOUDY. Set `neb={'type': 'cue', 'lyc_max_age_yr': 1e8}` to cut at 100 Myr instead. The `cloudy`, `cb19` and `mappings` backends keep the age range their grids cover.
- `'gutkin16'`: an explicit prior on `neb_logU` or `neb_log_nH` wider than the table (−4 to −1, 2 to 3) is refused at build, with the range to narrow to. Use `FREE` to take the table extent, or a prior inside it as in the example above.
- `'gutkin16'`: at Z = 0.040 the `m_up = 300` rows of the table equal the `m_up = 100` rows; the table is used as published.
- `'gutkin16'`: with `approx=FeaturePrecomp()` and a free `neb_logU`, the fast nebular table reproduces the exact line fluxes to 8e-4 per band at the default 16 nodes, and to 5e-5 with `FeaturePrecomp(n_grid={'neb_logU': 32})`.
- Cue's `gas_logno` is the absolute [N/O] by default. `neb={'type': 'cue', 'nitrogen': 'nicholls17'}` makes it the offset from the Nicholls+2017 N/O–O/H relation at `neb_logZ_gas`, the same convention as `neb_dno` in the grid backends. The two agree at the N/[O II] level, with Cue/grid ratios of 0.78–0.99 over `neb_logZ_gas` from −1 to 0. The [N/O] Cue is fed is the `log_no` property in both modes.


### Shock emission: `shock`

**Structural keys:**
- `'type'`: Shock backend: `'mappings'` (MAPPINGS V, default) or `'none'` (off).
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).
- `'norm'`: Normalization: `'frac'` (scales the galaxy Hα), `'lhalpha'` (absolute Hα luminosity, decoupled from SFR), or `'component'` (explicit component label).
- `'abundance'`: Abundance mode: `'solar'`, `'lmc'`, etc.
- `'component'`: Component label for compartmentalization (advanced).

**Minimal example:**
```python
shock={'type': 'mappings', 'norm': 'frac', 'frac': Uniform(0, 1)}
shock={'type': 'mappings', 'norm': 'lhalpha', 'lhalpha': 10**42}  # erg/s
```

**Gotchas:**
- `'all_params': FREE` on `shock` raises if no free-parameter models are configured. Use explicit priors instead.
- Shock and nebular emission compose, and the shock norms apply independently.
- Default `shock_abundance` is `'solar'`.


### IGM absorption: `igm`

**Structural keys:**
- `'type'`: IGM model: `'inoue'` (Inoue+2014, default), `'madau'` (Madau+1995), `'meiksin06'` (Meiksin 2006), `'none'` (off).
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).
- `'patchy'`: Picket-fence vs smooth IGM: bool, model-dependent default.
- `'dla'`: Damped Lyman alpha: omit for no DLA, or provide `{'type': ...}` for DLA models (e.g., `{'type': 'dla_lookback'}` to evolve DLA properties with redshift).

**Minimal example:**
```python
igm={'type': 'inoue'}  # Smooth IGM
igm={'type': 'inoue', 'patchy': True}  # Picket-fence
igm={'type': 'inoue', 'dla': {'type': 'dla_lookback'}}  # With evolving DLA
```

**Gotchas:**
- IGM is applied at observed-frame wavelengths. It affects photometry and spectroscopy, not rest-frame predictions, and it has an effect only when the redshift is known.
- `'patchy'` has little effect on Inoue (mostly Rayleigh scattering) and a larger effect on Madau.


### Radio emission: `radio`

**Structural keys:**
- `'type'`: Radio model: `'sfonly'` (star-formation only, default), `'agn'` (AGN only), `'sf_agn'` (both), `'none'` (off).
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).
- `'sf'`: Star-formation radio sub-block: `{'type': ..., 'nu_ref': ..., 'freefree': bool, 'ir_window': 'total' | 'tir' | 'fir'}` to customize. For `bell2003`, `'nu_ref'` sets where the q calibration anchors the synchrotron: `'1.4GHz'` (default, Bell 2003), `'21cm'` (1.42758 GHz, CIGALE convention) or a frequency in Hz. `'freefree'` (`True`/`False`) overrides whether the block carries the Murphy et al. (2011) free-free term. `'ir_window'` selects the infrared band of the dust-emission SED that `L_IR` is integrated over for the q relations: `'tir'` is 8–1000 μm (Bell 2003; Delvecchio et al. 2021; McCheyne et al. 2022), `'fir'` is 42.5–122.5 μm (Helou et al. 1985, nominal IRAS band), and `'total'` is the dust power as published (CIGALE convention). Unset, each model uses its own paper's window: `'tir'` for `bell2003`, `bell2003_split`, `delvecchio2021` and `mccheyne2022`. See the radio model reference.
- `'agn'`: AGN radio sub-block: `{'type': ...}` to customize.

**Minimal example:**
```python
radio={'type': 'sfonly'}
radio={'type': 'sf_agn', 'sf': {'type': 'condon'}, 'agn': {'type': 'nandra'}}
```

**Gotchas:**
- Radio parameters are **fixed by default**. `'all_params': FREE` raises unless a model with free parameters is configured.
- Use explicit priors on individual parameters, e.g., `radio={'q10': Uniform(-0.5, 0.5)}`.

### X-ray emission: `xray`

**Structural keys:**
- `'type'`: X-ray model: `'simple'` or `'yang20'` (Yang+2020 corona, Fragos+2013 XRBs), `'lopez24'` (Lopez+2024 corona), or `'none'` (off).
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).

**Minimal example:**
```python
xray={'type': 'yang20', 'all_params': Fixed(DEFAULT)}
xray={'type': 'simple', 'log_nh': Fixed(21.0)}  # Hydrogen column density, log10(cm^-2)
```

**Gotchas:**
- `log_nh`, `alpha_ox` and `delta_alpha_ox` are AGN-side keys. A model with no AGN refuses them, so they are valid only when an `agn` block is present.
- X-ray emission scales with the star-formation rate and optionally with the AGN accretion rate. See the [X-ray and radio model reference](model_reference/xray_radio.md) for the normalization conventions.


### AGN: `agn`

**Structural keys:**
- `'type'`: AGN mode: `'composable'` (six independent emitters), `'legacy'` (single monolithic AGN), or `'none'` (off).
- `'all_params'`: Wildcard: sets every parameter in the group to `FREE` or `Fixed(DEFAULT)`. Exact synonym: `'other_params'` (reads best written last, after explicit per-param entries).
- `'norm'`: Across-component normalization: `'cigale_joint'` (default, energy conservation across disc, torus and polar dust, referenced to a single AGN power) or `'independent'` (each component on its own scale).
- `'polar_law'`: Extinction curve of the polar dust: `'smc'` (default, Pei 1992), `'calzetti'`, `'gaskell'` or `'bongiorno'` (the Bongiorno et al. 2012 power law above 100 nm with the Weingartner & Draine 2001 SMC-bar shape below it). Also accepted inside `'atten'`.
- `'axis_grids'`: User-supplied node grids for the composable AGN band table: a dict mapping each free `agn_*` parameter name to a 1-D increasing array, which must span that parameter's prior. A grid that does not cover the prior is refused at build with a `ValueError`. Parameters without a grid use the default nodes. If the table is off by more than 1e-3 at its cell centers, the build falls back to the exact per-call path.
- `'ir_frac_window'`: CIGALE's `lambda_fracAGN` window for `agn_ir_frac`, `(lambda_min_um, lambda_max_um)` or the string `'5/20'`. `(0, 0)` (default) makes `agn_ir_frac` the fraction of the total dust luminosity. A window makes it the fraction of the light in `[lambda_min, lambda_max]`. Equal non-zero edges are monochromatic. Needs the composable AGN and an active `agn_ir_frac`.
- `'disc'`: AGN accretion disk sub-block (with `'type'`, `'all_params'`, parameters).
- `'torus'`: Infrared-obscured torus sub-block (with `'type'`, `'all_params'`, parameters).
- `'nlr'`: Narrow-line region sub-block (with `'type'`, `'all_params'`, parameters).
- `'blr'`: Broad-line region sub-block (with `'type'`, `'all_params'`, parameters).
- `'feii'`: Iron emission sub-block (with `'type'`, `'all_params'`, parameters).
- `'atten'`: AGN-specific attenuation sub-block (with `'type'`, `'all_params'`, parameters, and `'law'` for dust law selection).
- `'lines'`: Alias that expands to `'nlr'` and `'blr'`.

**Minimal example:**
```python
agn={
    'type': 'composable',
    'disc': {'type': 'multicolor', 'all_params': Fixed(DEFAULT)},
    'torus': {'type': 'skirtor', 'all_params': FREE},
    'nlr': {'type': 'cue', 'all_params': Fixed(DEFAULT)},
    'norm': 'cigale_joint',
}

# Or a monolithic model (one self-contained block, no sub-blocks):
agn={'type': 'skirtor_stalevski', 'all_params': Fixed(DEFAULT)}
```

**Gotchas:**
- On `'composable'`, all six sub-blocks are **optional**. Omitting one deactivates it (e.g., no `'disc'` means no direct accretion disk emission).
- Each sub-block follows the same grammar (type, all_params, parameters) as a top-level group.
- `'norm': 'cigale_joint'` ties disc, torus and polar normalization to a single AGN-power reference. `'norm': 'independent'` lets each float freely.
- AGN sub-block names (`'disc'`, `'torus'`, etc.) are **singular**. `'discs'` raises.


### Foreground extinction: `foreground`

**Structural keys:**
- `'ebmv_mw'`: Milky Way E(B-V) reddening (mag). Typically 0.01–0.2.
- `'law'`: `'cardelli'` (Cardelli, Clayton & Mathis 1989, default) or `'fitzpatrick99'` (Fitzpatrick 1999). Before using a Schlegel et al. (1998) map with `'fitzpatrick99'`, multiply its E(B-V) by 0.86 (Schlafly & Finkbeiner 2011). The code applies the E(B-V) it is given.
- `'rv'`: Total-to-selective extinction ratio R_V (default 3.1).

**Minimal example:**
```python
foreground={'ebmv_mw': 0.05, 'law': 'fitzpatrick99'}
```

**Gotchas:**
- Foreground reddening is applied **in addition to** any dust attenuation in the model.
- The spectrum and the photometry are reddened by the same transmission.
- In batched spectroscopy, give each `GalaxySpectrum` its own `ebmv_mw`. A template with a nonzero foreground E(B-V) refuses galaxies without one.
- No free parameters by default. Use `Fixed()` to pin values precisely.

### Redshift: `redshift`

**Structural keys:** None (redshift is a scalar or Distribution, not a dict).

The redshift can be specified as:
- `Fixed(z)`: Known redshift (e.g., `Fixed(0.05)`).
- `Uniform(z_min, z_max)`: Photo-z prior (e.g., `Uniform(0.0, 2.0)`).
- Any `Distribution` (e.g., `Normal(...)`).
- A bare scalar: `redshift=0.05` auto-converts to `Fixed(0.05)`.

**Minimal examples:**
```python
redshift=Fixed(0.05)                  # Known redshift
redshift=Uniform(0.0, 1.0)            # Photo-z fit
redshift=0.05                         # Auto-converts to Fixed(0.05)
```

**Gotchas:**
- **Redshift is required.** Omitting it raises `ParameterError` listing the three allowed forms.
- A free redshift (Uniform or Distribution) is **expensive** with precompute (`approx=WavePrecomp(...)`). See the [performance guide](performance/compilation.md).
- IGM models apply only to observed-frame wavelengths, so the redshift must be known for IGM to have an effect.

---

### Stellar velocity dispersion: `sigma_v_kms`

`sigma_v_kms` is the stellar velocity dispersion $\sigma_v$ [km/s]. It is added in quadrature to the instrument LSF when a spectrum is predicted. `SEDModel.build` takes it as the `sigma_v_kms=` keyword, as a `Fixed` value or a prior. The short spelling `sigma_v` is refused as an unknown group key.

- Declared default: `Fixed(0.0)`. Declared free prior: `Uniform(0.0, 2000.0)` [km/s]. Allowed range: [0, 2000] km/s.

```python
model = SEDModel.build(
    ssp_data=ssp, observation=obs,
    sfh={'type': 'dpl', 'all_params': FREE}, redshift=Fixed(0.05),
    sigma_v_kms=Uniform(0.0, 2000.0),  # free; or sigma_v_kms=Fixed(150.0)
)
```

The lower-level form, which `build` wraps, sets the value on the spec that `parse_groups` returns:

```python
spec = parse_groups(sfh={'type': 'dpl', 'all_params': FREE}, redshift=Fixed(0.05))
spec = spec.merge_observation_params(sigma_v_kms=Uniform(0.0, 2000.0))  # free
# spec = spec.merge_observation_params(sigma_v_kms=Fixed(150.0))        # fixed at 150 km/s
model = SEDModel(spec, ssp, observation=obs)
```

---

### Spectroscopic calibration: `Spectroscopy` options

These options configure the analytic calibration marginal (`calibration_marginalize=True`), not the SED build grammar. They are fields of `Spectroscopy`.

- `calibration_segments`: the pixel count of each camera segment (for example `wave_obs_segment_sizes`), or one integer id per pixel, `0 .. n_seg - 1`. The calibration multiplier then carries one free scale per segment, `M = s_seg + sum_j a_j T_j`. Default `None`: the multiplier is `1 + sum_j a_j T_j`.
- `cal_prior`: `"gaussian"` (default) puts `N(0, sigma^2)` on the tilt and `N(1, sigma^2)` on each segment scale. `"scale_free"` puts a flat prior on the coefficients in data-flux units, so the marginal does not depend on the model's flux scale.
- `cal_scale_prior`: `(log10_center, sigma_dex)`, a log-normal prior on the mean multiplier `q` over a window. It adds one sampled parameter, `cal_log_q = ln q`. The log-normal keeps `q` positive; a Gaussian in `q` itself at 0.3 dex puts 7 % of its mass at `q < 0`.
- `cal_scale_window`: `(lo, hi)` [Å] inside the grid over which `q` is averaged. Default: every fitted pixel of the segment that contains the r-band effective wavelength (6231 Å). Needs `cal_scale_prior`.

On the batched path, `GalaxySpectrum(segment_ids=..., cal_scale_prior=...)` gives each galaxy its own layout and prior.

## III. Round-trip: configuration serialization

A model's resolved configuration can be inspected and edited via serialization.

### Inspect the model config

```python
config = recipes.star_forming_photometry()
model = SEDModel.build(ssp_data=ssp, observation=obs, **config)

# Get the resolved config as a nested dict
config = model.spec.to_groups()
# config is a plain dict ready for re-parse or export

# Print a formatted summary with provenance
model.spec.summary()  # Tags show [user], [default], [all_params FREE], [resolved to cloudy grid: lo..hi], etc.

# Access the raw spec (lower-level; rarely needed)
model.spec  # the Parameters object
```

### Export to YAML

To write the resolved configuration to a file:

```python
import yaml
config = model.spec.to_groups()
with open("config.yaml", "w") as f:
    yaml.dump(config, f)
```

### Round-trip semantics

`to_groups()` never expands a wildcard into individual per-parameter priors. A mixed group (explicit overrides plus a wildcard) round-trips with the overrides first and the wildcard collapsed to `'other_params'` last, the same convention the grammar uses for hand-written dicts:

```python
# Input
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={'type': 'dpl', 'all_params': FREE, 'beta': Uniform(1, 3)}, met={'type': 'delta'}, redshift=Fixed(0.1))

# Output of model.spec.to_groups()
{
    'sfh': {
        'type': 'dpl',
        'beta': Uniform(1.0, 3.0),  # user override, kept explicit
        'other_params': FREE,       # everything else in the group, collapsed
    },
    # ... other groups ...
}
```

A sole-directive wildcard (no explicit per-parameter overrides) round-trips unchanged:

```python
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={'type': 'dpl', 'all_params': FREE}, met={'type': 'delta'}, redshift=Fixed(0.1))
model.spec.to_groups()['sfh']
# {'type': 'dpl', 'all_params': FREE}
```

Unknown keys in a saved config file are detected on re-parse and raise with suggestions.

---

## IV. Common patterns

### Recipe + tweak

Start with a recipe, then modify:

```python
from tengri import recipes, Uniform

config = recipes.star_forming_photometry()
config['dust_attenuation']['tau_bc'] = 0.6  # override default
config['neb']['logZ_gas'] = Uniform(-0.5, 0.0)  # photo-Z on gas metallicity

model = SEDModel.build(ssp_data=ssp, observation=obs, **config)
```

### Variant swap

Exchange one sub-component:

```python
config = recipes.agn_panchromatic()
config['agn']['disc'] = {'type': 'multicolor'}  # swap the disk model
model = SEDModel.build(ssp_data=ssp, observation=obs, **config)
```

### Wildcard + explicit override

Free everything except a few things:

```python
model = SEDModel.build(
    ssp_data=ssp, observation=obs,
    sfh={'type': 'dpl', 'beta': Fixed(2.0), 'other_params': FREE},  # beta pinned, the rest free
    dust_attenuation={'type': 'two_component', 'law': 'calzetti', 'tau_bc': Uniform(0, 1), 'other_params': Fixed(DEFAULT)},  # only tau_bc free
    redshift=Fixed(0.1),
)
```

### Composable AGN with mixed freedom

```python
agn = {
    'type': 'composable',
    'disc': {'type': 'multicolor', 'all_params': Fixed(DEFAULT)},
    'torus': {'type': 'skirtor', 'all_params': FREE},
    'nlr': {'type': 'analytic', 'all_params': Fixed(DEFAULT)},  # fixed at registry defaults
    'blr': {'type': 'analytic'},  # uses defaults
    # feii and atten omitted (OFF)
}
model = SEDModel.build(ssp_data=ssp, observation=obs, agn=agn, redshift=Fixed(0.1))
```

---

## V. Error messages

Each invalid configuration raises with the fix.

### Missing required setting

```text
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={'type': 'dpl'})
# ParameterError: redshift is required. Specify one of:
#   - redshift=Fixed(z) for a known redshift
#   - redshift=Uniform(lo, hi) for a photo-z fit
#   - redshift=<any Distribution> for other priors
```

### Missing structural key (when required)

```text
model = SEDModel.build(ssp_data=ssp, observation=obs, dust_attenuation={'type': 'two_component', 'all_params': Fixed(DEFAULT)}, redshift=Fixed(0.1))
# ParameterError: dust_attenuation type 'two_component' requires 'law' or ('law_bc' and 'law_diff').
# See tengri.list_dust_laws() for options.
```

### Mismatched law pair

```text
dust_attenuation={'type': 'two_component', 'law_bc': 'calzetti'}
# ParameterError: On dust_attenuation type 'two_component', 'law_bc' requires 'law_diff'.
# Specify both, or use 'law' for both screens.
```

### Unknown key with suggestion

```text
sfh={'type': 'dpl', 'beta_': Uniform(1, 3)}
# ParameterError: Unknown key 'beta_' in sfh group.
# Did you mean: beta?
```

### IGM without redshift

The model will build, but IGM has no effect:

```python
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={'type': 'dpl'}, igm={'type': 'inoue'}, redshift=Uniform(0, 1))
# ✓ Builds. IGM model is loaded but applied only when redshift is known (during prediction).
```

---

## See also

- [Per-component parameter reference](components.md): every free and default parameter by component
- [Model grammar design](model_grammar_design.md): the design decisions behind the grammar
