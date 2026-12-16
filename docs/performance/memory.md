# Memory expectations

The forward model uses little memory. Most of the peak comes from JIT compilation and from sampler warmup. This page lists typical peak memory for common fits, the two out-of-memory patterns that come up most, and how to avoid them.

## What to expect

| Workload | Steady-state RSS | Peak RSS during compile |
|---|---:|---:|
| Smooth D = 7 photometric fit (NUTS) | ~100 MB | 3–6 GB |
| Smooth D = 7 photometric fit (MAP / Laplace / Pathfinder) | ~100 MB | ~1 GB |
| Stochastic D ≈ 137 SFH (geoVI) | ~1.5 GB | 5–6 GB |
| Spectroscopy (1000-pixel optical, NUTS) | ~300 MB | 4–8 GB |
| Joint photo + spec (NUTS) | ~500 MB | 6–10 GB |

NUTS warmup with `dense_mass_matrix=True` can peak 3–6 times above steady state. At D ≥ 8 with a `dense_basis` SFH it can exceed 20 GB. **Multi-fit notebooks need `dense_mass_matrix=False`.** GPU peaks are usually lower, but GPU memory is more limited.

## Pattern: multiple NUTS fits per process

**Symptom:** the first fit runs, the second compiles slowly, and the third runs out of memory.

**Fixes, in order:**

1. **One NUTS fit per notebook.** Use MAP for cheap "before" fits.
2. **Share state.** Keep the same model and observation type, and change only the data. The compiled code is then reused.
3. **Drop the dense mass matrix:** `forward.fit(..., method="mcmc_nuts", dense_mass_matrix=False)`. This lowers the compile cost, at the price of more samples.
4. **Use HMC:** `forward.fit(..., method="mcmc_hmc")`. Its compiled graph is smaller.

## Pattern: background compile on macOS

On macOS, the background compile that runs when a fit is set up can use enough memory for the system to kill the process before the first call. Disable it before importing tengri:

```python
import os
os.environ.setdefault("TENGRI_NO_BACKGROUND_COMPILE", "1")
import tengri
```

The emission-line notebook (08) does this. Copy the pattern for any model that runs out of memory.

## Persistent compile cache

tengri caches compiled code at `~/.cache/tengri_jax_cache`. Nothing is skipped by compile time (`min_compile_time_secs=0`), so an empty directory after a notebook run means the cache is disabled or unwritable: check that it is writable, and check `TENGRI_JAX_CACHE_DIR` if you set it. After upgrading JAX, clear the cache:

```python
import tengri
tengri.clear_cache()
```

See [Compilation](compilation.md) for details.

## Guards for small machines

Two optional scripts in `scripts/` protect a machine with less than 32 GB while you run many notebooks or tests:

- `scripts/python_oom_guard.sh` sends SIGKILL to any **single** python process whose RSS exceeds `LIMIT_GB` (default 10).
- `scripts/python_total_oom_guard.sh` watches the **machine-wide total** RSS of all python processes and sheds the most memory-hungry ones first. It catches what the per-process guard cannot: many individually modest workers (pytest-xdist, parallel sessions, orphaned kernels) that together sum past physical RAM.

NUTS on a model with template dust emission can briefly cross 10 GB during compile.

## When to file a bug

A single fit that peaks far above the table is a regression. Report it with the model configuration and the observed peak RSS.
