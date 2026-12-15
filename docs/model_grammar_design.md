# Model grammar

An `SEDModel` is built from a nested-dict grammar. Each physics block is one dict, and the same few rules apply to every block. The full syntax is in the [configuration reference](model_configuration.md).

## One dict per physics block

<!-- no-exec -->
```python
model = SEDModel.build(
    ssp_data=ssp, observation=obs,
    sfh={'type': '...', 'all_params': ..., 'param': ...},
    dust_attenuation={'type': '...', 'all_params': ..., 'param': ...},
    neb={'type': '...', 'all_params': ..., 'param': ...},
    redshift=Fixed(0.1),
)
```

Sub-blocks nest the same structure one level deeper:

```python
agn={'type': 'composable', 'torus': {'type': 'skirtor', 'all_params': FREE}}
igm={'type': 'inoue', 'dla': {'type': 'dla_lookback'}}
```

The six AGN sub-blocks are independent. Omitting `'disc'` turns the disc off, and including it with a `'type'` turns it on.

## Optional blocks are off unless given

A block you leave out is off. To turn it on, give its dict with a `'type'`:

```python
# IGM is off
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={'type': 'dpl'}, redshift=Fixed(0.1))

# IGM is on
model = SEDModel.build(ssp_data=ssp, observation=obs, sfh={'type': 'dpl'}, igm={'type': 'inoue'}, redshift=Fixed(0.1))
```

Always name the `'type'` of a block you configure, for example `neb={'type': 'cue', ...}`. Do not rely on a group's default type.

## Wildcards are checked

`'all_params': FREE` on a group with no free parameters raises instead of doing nothing:

```text
radio={'type': 'sfonly', 'all_params': FREE}
# ParameterError: 'all_params': FREE has no effect on radio (no free parameters).
# Use explicit priors instead: radio={'q10': Uniform(...)}
```

`'all_params'` and `'other_params'` are the same wildcard, and you cannot give both in one dict. Write `'other_params'` last, after the explicit entries:

```python
sfh={'type': 'dpl', 'all_params': FREE}                                          # sole directive
sfh={'type': 'dpl', 'alpha': Uniform(0.5, 3.0), 'other_params': Fixed(DEFAULT)}   # mixed, wildcard last
```

The wildcard takes only `FREE` (each parameter gets its registered prior) or `Fixed(DEFAULT)` (each parameter gets its registered default). A concrete value such as `'all_params': Fixed(1.5)` raises, because one number cannot apply to parameters with different meanings and scales. A per-parameter entry always overrides the wildcard.

Wildcards stay inside their group. This is not accepted:

```python
# NOT supported: a wildcard that spans groups
sfh={'type': 'dpl', 'all_params': FREE}, neb={'type': 'cue', 'all_params': Fixed(DEFAULT)}
```

Write each group's wildcard in that group's own dict.

The retired `'*'` key is refused. Use `'all_params'`.

## Dust: two groups

Attenuation and emission are separate groups:

```python
dust_attenuation={'type': 'two_component', 'law': 'calzetti', ...}
dust_emission={'type': 'dale2014', ...}
```

`dust={'attenuation': ..., 'emission': ...}` is refused. You can have attenuation without emission, or the reverse.

Attenuation requires the law to be named. `dust_attenuation={'type': 'two_component', 'all_params': Fixed(DEFAULT)}` raises, because the curve has to be visible in the configuration. See `tengri.list_dust_laws()` for the options. On a two-component attenuation, give either one `law` for both screens, or both `law_bc` and `law_diff`. Giving only one of them raises.

## Redshift is required

Omitting redshift raises:

```text
ParameterError: redshift is required. Specify one of:
  - redshift=Fixed(z) for a known redshift
  - redshift=Uniform(lo, hi) for a photo-z fit
  - redshift=<any Distribution>
```

A silent default would place every galaxy at one distance, so the grammar asks for it.

## Parameter forms

A parameter takes one of four forms:

| | explicit value | registry default |
|---|---|---|
| **fixed** | `Fixed(v)` | `Fixed(DEFAULT)` |
| **free** | any `Distribution` (e.g. `Uniform(1, 3)`) | `FREE` |

Use `Fixed(v)` or a distribution when you want a specific value or prior. Use `Fixed(DEFAULT)` or `FREE` to take the registry's value or prior.

## Recipes

Recipes are curated dicts for common cases. Start from one, then change what you need:

```python
model = SEDModel.build(ssp_data=ssp, observation=obs, **recipes.star_forming_photometry())
```

Passing a nested wildcard across groups is not supported. Write each group in full, or start from a recipe.

For the full syntax, see the [configuration reference](model_configuration.md).
