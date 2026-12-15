# Performance guide

The forward model is pure JAX, and every backend (MAP, NUTS, geoVI, …) runs against the same compiled graph. A fit's wall time is therefore set by three things: how many gradient evaluations the sampler takes, how long one evaluation costs, and whether the first call has to compile.

## Quickstart timings

These timings use the [README quickstart](https://github.com/suchethac/tengri/blob/main/README.md) fit calls: SDSS *ugriz* at fixed z = 0.05, a DPL star-formation history, single-screen Calzetti dust, nebular emission from the SSP grid, `approx=WavePrecomp()`, and 6 free parameters. They were run on a desktop AMD Ryzen 9 5900X under Linux, in 64-bit mode.

| Step | First call | Each further galaxy |
|---|---:|---:|
| Build model and fitter | 0.9 s | — |
| One forward evaluation (jitted) | — | 0.17 ms |
| `fitter.run("map")` | 0.9 s | 0.20 s |
| `fitter.run("laplace")` | 3.4 s | 0.28 s |
| `fitter.run("mcmc_hmc")` (default, 60,000 gradient evaluations) | 13 s | 12.3 s |

"Each further galaxy" is the median over five mock galaxies drawn across the prior; the spread is under 5% for each method. "First call" includes JIT compilation. On a fresh install, with the compile cache empty, the first call takes longer, typically under a minute for the default sampler.

## What makes a fit faster

- **Precompute the photometry.** Build with `approx=WavePrecomp()`. Every recipe in `tengri.recipes` does this already. For AGN-dominated models, precompute gives little or no speedup, so use the exact path (`approx=None`).
- **Fix the redshift when the science allows it.** A free redshift makes each gradient about seven times more expensive, and the build takes longer. See [Compilation](compilation.md#build-cost-the-free-redshift-cliff).
- **Budget the sampler.** The sampler's cost is about `(n_warmup + n_samples) × n_leapfrog_steps` gradients per galaxy. Multiply this out before a catalog run.
- **Batch many galaxies.** Batching evaluates a whole catalog through one compiled function. [Batched spectroscopy](../batched_spectroscopy.md) describes the batched path for spectra.
- **Use a GPU for batches only.** On one galaxy the CPU is faster. The crossover is between 128 and 512 galaxies. At 2048 galaxies a CUDA GPU is about 4 times faster than the CPU for forward evaluation, and up to 15 times faster for float32 gradients. Consumer GeForce cards are slow at float64. See [Memory expectations](memory.md) for the memory side.

## Inference backends

`vi_nonlinear_fast` is much faster than `vi` (NIFTy.re) on smooth-SFH fits. It is a pure-JAX implementation of geoVI. Check that its posterior agrees with `vi` on your problem before you use it for science; on stochastic fits the posterior geometry can differ.

## Hardware

- **CPU** is the reference platform. Set `JAX_PLATFORMS=cpu` to make sure a fit runs on it.
- **CUDA GPUs** need no changes to the code. float64 results match the CPU closely.
- **Apple GPUs** are reached through the community `jax-mps` plugin, in float32 only. See `notebooks/apple_mps.py` for setup.
- **Float32** (`JAX_ENABLE_X64=0`, set before Python starts) is supported end to end. It converges to the float64 optimum to about 1e-5 on CPU and CUDA. Its main benefit is memory: about twice as many galaxies fit per GiB at a large batch size. It is not faster.

## Compile cache

The first call of a given function compiles it. Later calls reuse the compiled code, and so do later processes: tengri keeps a persistent cache at `~/.cache/tengri_jax_cache`, so notebook restarts and cluster jobs skip most of the compile. See [Compilation](compilation.md) for the cache settings.

## Memory

A smooth photometric fit needs about 100 MB at steady state. Sampler warmup can need several GB, and some configurations need more. See [Memory expectations](memory.md).
