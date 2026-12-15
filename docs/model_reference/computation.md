(app-computation)=

# Computational Framework

This section describes how the forward model is computed and fit: the JAX transformations it relies on, the compilation cache, and batch fitting of many galaxies.

(app-jax)=

## Differentiable Programming with JAX

The forward model is written in JAX, and three of its transformations matter to the user.

#### Automatic differentiation (`jax.grad`).

Reverse-mode automatic differentiation gives the full gradient of the model at about twice the cost of a forward evaluation, whatever the number of free parameters. Exact gradients make gradient-based samplers available: NUTS, the Ray Tracing Sampler and geoVI.

#### Just-in-time compilation (`jax.jit`).

JAX traces the model and passes it to the XLA compiler (Google 2017). Disabled model components are excluded from the compiled program, so they cost nothing. Compilation takes roughly 10 to 60 s and is cached on disk (see below).

#### Automatic vectorization (`jax.vmap`).

Any compiled single-galaxy function is lifted to process $N$ galaxies in parallel. Once compiled, fitting $10^3$ galaxies costs little more than fitting 20.

(app-caching)=

## Compilation and Caching

A compiled program is reused for every galaxy with the same configuration. Observed data are passed as explicit arguments, so only a change in data type, SFH type, GP grid size, number of data points, free parameter names or noise model requires a new compile.

Compiled programs are also written to a persistent on-disk cache that survives across Python sessions. The default directory is `$HOME/.cache/tengri_jax_cache`. Set `TENGRI_JAX_CACHE_DIR` to choose another location, or `TENGRI_DISABLE_JAX_CACHE=1` to turn the cache off (useful when benchmarking compilation). A cached program loads in under 100 ms. The compilation cost is therefore paid once per machine: the first geoVI call on a new host pays the JIT cost, and later sessions on that host reuse the cached program.

(app-vmap-batch)=

## Vectorized Batch Fitting

Because the data are explicit arguments, `jax.vmap` maps the compiled geoVI optimizer across a batch of galaxies. Galaxies are processed in chunks of 20; each chunk is one vectorized call, and chunks run one after another.

(app-catalog-fitter)=

## Catalog Fitting with CatalogFitter

`CatalogFitter` is the user-facing engine for batch fitting. It accepts a list of `Galaxy` objects with different filter sets and noise models, pads them to a common shape, and gives absent bands zero weight in the loss. Its backends are `native_vi_linear` (linearized MGVI-style updates) and `native_vi_nonlinear` (the second-order Cholesky flow used by geoVI; see Appendix {ref}`app-caching`).

Two chunk-size arguments control memory:

- `forward_chunk_size` sets how many galaxies go into one `jax.vmap` call. Smaller chunks reduce peak memory at a modest throughput cost.
- `wave_chunk_size`, passed to `predict_spectrum`, chunks the wavelength axis. High-resolution spectra (${\gtrsim}10^4$ pixels) can be evaluated without exhausting accelerator memory.

The two axes are independent and can be combined.

The `Galaxy` class is the user-facing entry point to the catalog API. It builds a complete model from arrays and an observation specification, and supports `save()` and `load_result()` for reproducible workflows. Three factory presets, `starforming()`, `quiescent()` and `high_z()`, give physically calibrated starting points for prior-predictive checks.

#### Native variational backend.

`native_vi_nonlinear` is a pure-JAX implementation of the geoVI nonlinear coordinate transformation. The whole optimizer runs inside one compiled graph, with no Python loop between the model and the inference.

(app-fused-kernel)=

## Fixed-Redshift Photometry

For fixed-redshift photometry the model is evaluated at the filter effective wavelengths rather than on the full SED grid, which is much faster. Not every component is supported on this fused path; a model that includes an unsupported one is evaluated on the exact path. Table {ref}`1 <tab-fused-components>` lists which.

(tab-fused-components)=

| Component                                  |   Fused    | Exact |
|:-------------------------------------------|:----------:|:-----:|
| SSP + metallicity + $[\alpha/\mathrm{Fe}]$ |     ✓      |   ✓   |
| All dust attenuation laws                  |     ✓      |   ✓   |
| Dust emission (MBB, Dale+2014)             | ✓$^{\rm a}$ |   ✓   |
| Dust emission (DL07, DL14, Casey+2012)     |    ---     |   ✓   |
| AGN parametric (`agn_log_lbol`)            | ✓$^{\rm b}$ |   ✓   |
| SKIRTOR torus                              |    ---     |   ✓   |
| Nebular (BakedIn)                          | ✓$^{\rm c}$ |   ✓   |
| Nebular (CLOUDY, Cue)                      |    ---     |   ✓   |
| IGM (Inoue+2014)                           |     ✓      |   ✓   |
| Radio / X-ray                              |    ---     |   ✓   |
| Free-$z$ photometry                        | ✓$^{\rm d}$ |   ✓   |
| Free-$z$ spectroscopy                      |    ---     |   ✓   |

: Forward model component support by evaluation mode.

$^{\rm a}$ $L_{\rm absorbed}$ approximated from broadband fluxes.\
$^{\rm b}$ Evaluated at effective wavelengths (${\sim}10$--$20\%$ error in AGN-dominated bands).\
$^{\rm c}$ Nebular emission is already part of the SSP templates.\
$^{\rm d}$ Via a precomputed redshift table with bilinear interpolation.

Two accuracy notes apply:

- AGN-dominated bands carry an error of roughly 10 to 20% on this path, because the AGN terms are evaluated at effective wavelengths.
- Dust emission from the MBB and Dale+2014 templates approximates the absorbed luminosity from broadband fluxes.

Nebular emission is already part of the SSP templates and adds no separate term.

## References

Google. 2017. *XLA: Optimizing Compiler for Machine Learning*. <https://www.tensorflow.org/xla>.
