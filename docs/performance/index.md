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

- **Precompute the photometry.** Build with `approx=WavePrecomp()`. Six of the ten recipes in `tengri.recipes` do this already; `high_z`, `photoz`, `dust_demo` and `unified_agn` leave it unset. **Exact** (`approx=None`, the construction default) does a full-wavelength SED plus filter integration. Every fit surface (`Fitter`, `PopulationFitter`, `CatalogFitter`) resolves `approx="auto"` to the lookup table at fit time (to the exact path when `agb_dust_weight` is free); pass `approx=None` to a fitter to force the exact path. A Cue fit with emission-line fluxes also reads the lines from a table; [known limitations](../known_limitations.md) gives its accuracy. For AGN-dominated models with the K&D 3-zone disc or a SKIRTOR torus, precompute gives little or no speedup; use exact mode, or the composable (disc+torus) or analytic (QSOgen) variants, which do benefit from precompute (2–2.1×).
- **The spectroscopy table** (`approx=SpectrumPrecomp()`) applies the stellar velocity dispersion, the IGM and the instrument kernel on the same 15 km/s ln-lambda lattice as the exact path. With a free `sigma_v_kms` the velocity kernel is applied on the lattice every draw, which is slower than the exact path. The table takes 334 MB for 1,800 pixels on MILES.
- **Fix the redshift when the science allows it.** A free redshift makes each gradient about seven times more expensive, and the build takes longer. See [Compilation](compilation.md#build-cost-the-free-redshift-cliff).
- **Budget the sampler.** The sampler's cost is about `(n_warmup + n_samples) × n_leapfrog_steps` gradients per galaxy. Multiply this out before a catalog run.
- **Batch many galaxies.** Batching evaluates a whole catalog through one compiled function. [Batched spectroscopy](../batched_spectroscopy.md) describes the batched path for spectra.
- **Use a GPU for batches.** On one galaxy the CPU is faster. The crossover is between 128 and 512 galaxies; at 2048 galaxies the GPU leads by 4.3× (forward) to 14.7× (gradient, float32). Consumer GeForce cards are slow at float64. **Set the batch size yourself:** `predict_photometry_batch` and `Catalog.predict` send 32 galaxies at a time by default, which is slow on a GPU. With a precomputed-photometry model, pass `chunk_size=1000` to `5000`: on an RTX 3060 with five bands this is about 8× faster in float64 and 30–65× faster in float32 than the default, and uses about 2.3 GB. A model without precomputed photometry needs far more memory per galaxy (8 MB or more), so raise the number in steps there. See [Memory expectations](memory.md) for the memory side.

## Inference backends

`vi_nonlinear_fast` is much faster than `vi` (NIFTy.re) on smooth-SFH fits. It is the pure-JAX geoVI path. Check that its posterior agrees with `vi` on your problem before you use it for science, because differences in posterior geometry have been seen on stochastic fits.

## Hardware

- **CPU** is the reference platform. Set `JAX_PLATFORMS=cpu` to make sure a fit runs on it.
- **CUDA GPUs** need no changes to the code, and float64 results are bit-comparable with the CPU.
- **Apple GPUs** are reached through the community `jax-mps` plugin, in float32 only. See `notebooks/apple_mps.py` for setup.
- **Float32** (`JAX_ENABLE_X64=0`, set before Python starts) is supported end to end. The full panchromatic model and the default photometry plus emission-line fit converge to the float64 optimum to about 1e-5 on CPU and CUDA, and to about 4e-5 on Apple GPU via `jax-mps`. Its main benefit is memory: about twice as many galaxies fit per GiB at a large batch size. It is not faster.

## Compile cache

The first call of a given function compiles it. Later calls reuse the compiled code, and so do later processes: tengri keeps a persistent cache at `~/.cache/tengri_jax_cache`, so notebook restarts and cluster jobs skip most of the compile. See [Compilation](compilation.md) for the cache settings.

## Memory

A smooth photometric fit needs about 100 MB at steady state. Sampler warmup can need several GB, and some configurations need more. See [Memory expectations](memory.md).

```{toctree}
:hidden:

memory
compilation
```
