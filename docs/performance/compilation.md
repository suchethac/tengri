# Compilation and the compile cache

The first call of a JIT-compiled function compiles it, and that is the slowest call. Later calls reuse the compiled code. tengri also keeps the compiled code on disk, so later processes, notebook restarts, and cluster jobs load it instead of compiling again. Building a free-redshift model has its own cost, described below.

## Default behavior

```python
import tengri  # cache enabled at ~/.cache/tengri_jax_cache
```

The cache is enabled on import. To check its size:

```python
import tengri
print(tengri.cache_size_bytes() / 1024**2, "MB")
```

## Configuration

Change the cache location:

```bash
export TENGRI_JAX_CACHE_DIR=/scratch/$USER/jax_cache
```

Disable it:

```bash
export TENGRI_DISABLE_JAX_CACHE=1
```

Or set the location from a notebook cell, before fitting:

```python
import tengri
tengri.enable_persistent_cache("/scratch/jax_cache")
```

## What invalidates the cache

- **Upgrading JAX or jaxlib.** Clear the cache afterwards: `tengri.clear_cache()`.
- **Moving to a different CPU or GPU model.** Clear the cache.
- **Changing the number of samples** (`n_samples`). This is a different compiled function, so it compiles once.
- **Changing the random seed.** This does not invalidate the cache. Different `PRNGKey` values reuse the same compiled code.

## Build cost: the free-redshift cliff

Building a free-redshift model with `approx=WavePrecomp()` takes much longer than building a fixed-redshift model, because the IGM transmission has to be folded into the precomputed table:

| Build | Time |
|---|---|
| Free redshift, `WavePrecomp()` | about 9 s (about 37 s on the first build of a new SSP, filter set, and z grid) |
| Free redshift, `WavePrecomp()`, `igm={'type': 'none'}` | about 0.3 s |
| Fixed redshift, `WavePrecomp()` | about 0.4 s |
| Free redshift, `approx=None` | negligible |

Fixing the redshift is the cheapest option when your science allows it. The cost is paid on every build, not once per process, so build once and vary the parameters, which are runtime inputs.

## Runtime cost: free redshift is about seven times a gradient

A free redshift makes each gradient about seven times more expensive than a fixed-redshift gradient. The sampler pays this on every leapfrog step. To estimate a run before you start it, multiply:

```
gradients = (n_warmup + n_samples) * n_leapfrog_steps
```

For example, `fit_interim(n_warmup=300, n_samples=1000, n_leapfrog_steps=100)` takes 130,000 gradients per galaxy. If a fit takes longer than you expect, compute this product first.

`n_z` sets the accuracy of the redshift interpolation, and its default of 250 gives less than 1% error. Lowering it saves build time and memory. It does not speed up gradients.

## The redshift must be stated

`SEDModel.build(...)` has no redshift default. A build without `redshift=` is refused, because a silent default would put every galaxy at one distance.

```python
model = SEDModel.build(ssp_data=ssp, observation=obs,
                       sfh={'type': 'dpl', 'all_params': FREE},
                       redshift=Fixed(0.1))              # known redshift

model = SEDModel.build(ssp_data=ssp, observation=obs,
                       sfh={'type': 'dpl', 'all_params': FREE},
                       redshift=Uniform(0.0, 3.0))       # free, and fitted
```

## Clearing in-memory caches

Compiled functions are also kept in memory while a process runs. When you loop over many different model configurations, call `tengri.gc()` between iterations to release them.

## Large shapes

At very large shapes the first compile can take a very long time. For example, geoVI with N ≥ 8192 galaxies in one batch. Split the catalog into smaller batches to keep the compile time down.
