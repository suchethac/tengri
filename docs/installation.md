# Installation

## From PyPI

The package is published on [PyPI](https://pypi.org/project/astro-tengri/) as `astro-tengri` and is imported as `tengri`.

[![PyPI](https://img.shields.io/pypi/v/astro-tengri?include_prereleases)](https://pypi.org/project/astro-tengri/)
[![Downloads](https://img.shields.io/pepy/dt/astro-tengri)](https://pepy.tech/projects/astro-tengri)

Latest final release:

```bash
pip install "astro-tengri[all]"
```

Latest alpha or release candidate:

```bash
pip install --pre "astro-tengri[all]"
```

Current development version (today's `main`):

```bash
pip install "astro-tengri[all] @ git+https://github.com/suchethac/tengri.git"
```

Until 0.1.0 is released the only versions on PyPI are alphas, so pip installs the alpha even without `--pre`.

The SSP grids are not part of the package; see [SSP grids](#ssp-grids) below.

## From source

```bash
git clone https://github.com/suchethac/tengri.git
cd tengri
pip install -e ".[all]"
```

This installs the package in editable mode with all optional dependencies
needed for fitting workflows and reproducible results. For development,
use `.[dev]` instead. Editable installs are recommended for any work that
touches the forward model.

## Optional extras

| Extra | Adds | When you need it |
|---|---|---|
| `[nuts]` | BlackJAX | NUTS / HMC sampling |
| `[optax]` | optax | MAP optimization |
| `[grain-dust]` | dust-extinction | Grain-model dust attenuation laws (wd01, d03, hd23) |
| `[filters]` | astroquery | Downloading filter curves from SVO Filter Profile Service |
| `[gpu]`  | jax with CUDA wheels | NVIDIA GPU fits |
| `[mps]` | jax-mps | Apple Silicon GPU, float32 only, in its own environment (experimental; see the Apple MPS notebook) |
| `[all]`  | nuts, optax, grain-dust, filters | recommended for new users; does not include GPU backends |
| `[dev]`  | pytest, ruff, jupytext, and testing backends | development |

```bash
pip install "astro-tengri[all]"
```

## Requirements

- Python ≥ 3.12
- JAX ≥ 0.12.1 and jaxlib ≥ 0.12.1 (macOS: ≥ 0.6.1)
- DSPS 0.4.6–0.4.7 (0.4.8 is excluded)
- NumPy ≥ 1.24
- Matplotlib ≥ 3.7
- h5py ≥ 3.0
- NIFTy ≥ 8.5 with the `re` extra
- filelock ≥ 3.0 (required for persistent JAX cache)

## JAX backends

**CPU.** Default. No extra setup; reliable across operating systems.

**CUDA (NVIDIA GPU).** Install with the `[gpu]` extra and then follow
[JAX's CUDA notes](https://jax.readthedocs.io/en/latest/installation.html#gpu-support)
to match the driver and CUDA versions on the host.

**Apple Silicon:** Apple's own `jax-metal` (0.1.1, 2024-10) is not viable with this JAX version. The supported path is the community `jax-mps` plugin (MLX-backed, float32 only). See [`notebooks/apple_mps.py`](https://github.com/suchethac/tengri/blob/main/notebooks/apple_mps.py) for setup and [`bench/scripts/benchmark_float32_mps_parity.py`](https://github.com/suchethac/tengri/blob/main/bench/scripts/benchmark_float32_mps_parity.py) for the float32 accuracy check. Set `JAX_PLATFORMS=cpu` for any fit you intend to trust without it.

On every backend, `import tengri` enables 64-bit precision globally (`jax_enable_x64`), with float64 as the reference. Pure float32 is available: set `JAX_ENABLE_X64=0` before Python starts (not after `import tengri`). It gives 2x the galaxies per GiB, and forward values agree with float64 (photometry and SED to about 1e-5 relative). Reverse-mode gradients of the photometry likelihood agree with float64 to 0.7% for every parameter that carries gradient, measured at the declared defaults of `star_forming_photometry`, `quiescent_z0`, `mock_recovery_minimal`, `agn_panchromatic` and `composable_agn` ([#1415](https://github.com/suchethac/tengri/issues/1415)). The SED is carried in a fixed internal unit, 2^100 erg/s/Hz, so the cotangents stay in float32's range ([#1388](https://github.com/suchethac/tengri/issues/1388)). Two limits remain. The gradient of a raw, unweighted flux with respect to `log_total_mass` is exactly zero in float32, because its terms are near 1e-40: differentiate a weighted loss instead. A model with a component of your own that does not declare `supports_sed_unit` runs without the unit, and its gradients can be biased. **Use float64 (the default) for any fit you intend to trust.** Whole fits have not been compared between the two precisions. Apple MPS is float32 only: run those fits with `JAX_PLATFORMS=cpu`. Quantities that overflow float32 (e.g., `4 pi d_L^2` at ~1e57 cm^2 at any redshift, erg/s luminosities) are carried as log10 offsets internally. This is why linear line and X-ray luminosity properties are in `Lsun` and the ionizing rate is `log_q_h` only. `import tengri` also raises the default matmul precision to `"highest"`, ensuring float32 matmuls never lower to TF32 on Ampere+ GPUs.

## SSP grids

Tengri needs a pre-computed Simple Stellar Population grid in DSPS HDF5 format. You choose the grid by name; there is no default, and `load_ssp()` or `download_ssp()` without a name raises an error that lists a few. The quickstart notebook uses `mist_c3k_hr_chabrier_wNE`: FSPS with MIST isochrones and the C3K HR library (Chabrier IMF), with nebular emission included. The Padova grids (PARSEC, PADOVA) give old populations almost no far-UV.

`tengri.download_ssp("mist_c3k_hr_chabrier_wNE")` fetches it on first use. This grid and its stellar-only twin `mist_c3k_hr_chabrier_noNE` are hosted on the project's [GitHub releases](https://github.com/suchethac/tengri/releases/tag/ssp-data-v1), with the SSP archive as the second source; every file is checked against a pinned SHA-256.

```python
import tengri
tengri.download_ssp("mist_c3k_hr_chabrier_wNE")          # → data/ssp_mist_c3k_hr_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5 (or $TENGRI_DATA_DIR)
tengri.list_known_ssps()       # every grid name
```

Or via shell, from a clone of the repository:

```bash
bash scripts/setup_ssp.sh mist_c3k_hr_chabrier_wNE
```

The other pre-formatted grids (BC03, BPASS, FSPS,
ProGeny) are downloaded by
name from the [SSP archive](https://halos.as.arizona.edu/suchethacooray/ssp-spectra/).
Use `tengri.list_known_ssps()` to list the hosted SSP grids.
The binary-population (BPASS) grid is ``bpss_stars_c3k_a_chabrier``: BPASS
binary isochrones with C3K atmospheres and a Chabrier IMF, 13 metallicities
from Z = 1e-5 to 0.04.

## Verify your install

```python
import tengri
tengri.doctor()        # install + JAX backend + SSP files
```

The same check runs from the shell as `python -m tengri doctor`.

From a clone of the repository, you can also run:

```bash
pytest tests/components/sps/test_alpha_fe.py \
       tests/components/stellar/test_stellar_skeleton.py -q --no-header
```

The same two-file selection runs as the smoke gate on every PR. If it
passes, `import tengri` and the SSP-loading path are healthy.

## Persistent JAX cache

`import tengri` enables a persistent on-disk JAX compile cache at `~/.cache/tengri_jax_cache`, allowing notebook restarts, slurm tasks, and benchmark worker subprocesses to skip the expensive first compile. After upgrading JAX, wipe stale entries:

```python
import tengri; tengri.clear_cache()
```

A sibling cache at `~/.cache/tengri_precomp` persists the photometry redshift table that models with a free or per-galaxy redshift precompute at build time. The cost is paid once per SSP, filter set and redshift range; later builds with the same three, in any session, take seconds. When you fit a catalog in chunks, each chunk covers a different range and builds its own table unless you declare the range of the whole catalog, so that all chunks share one:

```python
import tengri
from tengri import FREE, Fixed, Observation, Photometry, SEDModel, WavePrecomp, load_ssp_data

model = SEDModel.build(
    ssp_data=load_ssp_data(tengri.download_ssp("mist_c3k_hr_chabrier_wNE")),
    observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])),
    sfh={"type": ["dpl", "field"], "all_params": FREE},
    redshift=Fixed(0.1),
    approx=WavePrecomp(catalog_z_range=(0.05, 1.5)),
)
```

The same directory keeps the nebular table of a Cue model. Tabulating it takes minutes when metallicity, `neb_logU` and `neb_logZ_gas` are all free, and a message gives the number of grid nodes when a build starts. A later process with the same configuration reads the table back. Changing the stellar grid, the bands or lines, a prior range of a tabulated parameter, a fixed nebular parameter, or the NumPy, JAX or tengri version builds a new one.

With a declared range the photometry table has one node per 0.0018 in ln(1+z), up to 250 nodes, so a range wider than about 0.45 in ln(1+z) is sampled more coarsely; set `n_z` in `WavePrecomp` to choose the number yourself.

Override the location or disable via env:

```bash
export TENGRI_JAX_CACHE_DIR=/scratch/$USER/jax_cache
export TENGRI_DISABLE_JAX_CACHE=1
export TENGRI_PRECOMP_CACHE_DIR=/scratch/$USER/tengri_precomp
export TENGRI_DISABLE_PRECOMP_CACHE=1
export TENGRI_PRECOMP_CACHE_MAX_GB=8  # Default is 8 GiB; 0 is unbounded
```
