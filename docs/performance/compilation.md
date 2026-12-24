# Compilation and the compile cache

The first call of a JIT-compiled function compiles it, and that is the slowest call. Later calls reuse the compiled code. tengri also keeps the compiled code on disk, so later processes, notebook restarts, and cluster jobs load it instead of compiling again. Building a free-redshift model has its own cost, described below.

## Default behavior

```python
import tengri  # cache enabled at ~/.cache/tengri_jax_cache
```

The cache is enabled on import. Every compiled kernel is persisted (`min_compile_time_secs=0`), including the short eager primitives that `Fitter` construction dispatches one at a time, so a later process reads them instead of recompiling. To check its size:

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

Calling it again with the same directory is a no-op.

The cache is held to 8 GiB: on import, tengri deletes the least recently used
entries once the cache passes that size. Set a different budget, or `0` for no
limit:

```bash
export TENGRI_JAX_CACHE_MAX_GB=16
```

`cache_stats()` shows whether the cap is reached, and whether a few large
entries or many small ones fill it:

```python
from tengri.utils.jax_cache import cache_stats

s = cache_stats()
print(s["fraction_of_cap"])                    # is the cap reached at all
print(s["top100_bytes"] / s["total_bytes"])    # a few big entries, or many small ones
print(s["n_entries_under_64kb"], s["bytes_under_64kb"])
```

## What invalidates the cache

- **Upgrading JAX or jaxlib.** Clear the cache afterwards: `tengri.clear_cache()`.
- **Moving to a different CPU or GPU model.** Clear the cache.
- **Changing the number of samples** (`n_samples`). This is a different compiled function, so it compiles once.
- **Changing the random seed.** This does not invalidate the cache. Different `PRNGKey` values reuse the same compiled code.

## Build cost: the free-redshift cliff

Building a free-redshift model with `approx=WavePrecomp()` takes much longer than building a fixed-redshift model:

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

`n_z` sets the accuracy of the redshift interpolation. The default of 250 gives less than 1% error over the full range; with a `catalog_z_range` and no explicit `n_z`, the table has one node per 0.0018 in ln(1+z), at least 25 and at most 250, so a narrow range builds a smaller photometry table (spectrum tables keep 250; the interpolation error stays below 4e-4 against a 1.6e-3 error of the lookup table itself; a range wider than 0.45 in ln(1+z) keeps the 250 cap). Lowering it saves build time and memory. It does not speed up gradients.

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

A fit keeps its compiled inference program for the next fit with the same model
and method, so a catalog loop compiles once, and peak memory stays at one inference body, never two.
Two context managers change that:

| Policy | How to select it | Effect |
|---|---|---|
| default | nothing to do | keep the program that matches the next fit, drop stale ones |
| sweep | `CompileCache(mode='lean')` or `TENGRI_LEAN=1` | drop every kept program |
| persistent | `CompileCache(mode='persistent')` or `TENGRI_PERSISTENT=1` | keep every program, matching or not |

A process that is short of memory rather than compile time can also be tuned from
the environment:

```bash
export TENGRI_ENGINE_CACHE_MAXSIZE=1   # default 2; compiled programs kept before eviction
export TENGRI_DISABLE_SHARED_CACHES=1  # keep nothing between fits
```

Each kept program holds a compiled XLA executable, so `TENGRI_ENGINE_CACHE_MAXSIZE=1`
trades one extra compile for a smaller resident set. `TENGRI_DISABLE_SHARED_CACHES=1`
compiles every fit afresh. The disk cache still applies, so a recompile after
`tengri.gc()` reads the optimized binary from disk instead of compiling from scratch.

## Finding recompilations

To see which functions compile and when, enable the compile log before starting
Python:

```bash
export TENGRI_LOG_COMPILES=1
export TENGRI_COMPILE_LOG_PATH=/path/to/compile.log   # default ~/.cache/tengri_jax_cache/compile.log
```

The log is off by default and adds no overhead when off. Events that complete in under 1.0 s are marked as cache hits (true hits are typically 0.1–0.5 s, cold compiles 5–30 s or more), so on fast hardware a slow load may be marked as a hit. Writes are thread-safe, timestamps are UTC ISO 8601, and the log grows without limit; clean it up as needed.

## Large shapes

At very large shapes the first compile can take a very long time: MGVI with K = 1 and N ≥ 16384, or geoVI with K = 1 and N ≥ 8192 galaxies in one batch, is where XLA's optimizer goes from about 10 s to unbounded. Split the catalog into smaller batches to keep the compile time down.
