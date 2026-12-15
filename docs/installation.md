# Installation

## From source

```bash
git clone https://github.com/suchethac/tengri.git
cd tengri
pip install -e ".[all]"
```

This installs the package in editable mode with the optional dependencies needed for fitting workflows. For development, use `.[dev]` instead.

## Optional extras

| Extra | Adds | When you need it |
|---|---|---|
| `[nuts]` | BlackJAX | NUTS / HMC sampling |
| `[optax]` | optax | MAP optimization |
| `[grain-dust]` | dust-extinction | Grain-model dust attenuation laws (wd01, d03, hd23) |
| `[filters]` | astroquery | Downloading filter curves from SVO Filter Profile Service |
| `[gpu]` | jax with CUDA wheels | NVIDIA GPU fits |
| `[mps]` | jax-mps | Apple Silicon GPU, float32 only, in its own environment (experimental; see the Apple MPS notebook) |
| `[all]` | nuts, optax, grain-dust, filters | recommended for new users; does not include GPU backends |
| `[dev]` | pytest, ruff, jupytext, and testing backends | development |

```bash
pip install -e ".[all]"
```

## Requirements

- Python ≥ 3.12
- JAX ≥ 0.4.20 and jaxlib ≥ 0.4.20
- DSPS 0.4.6–0.4.7 (0.4.8 excluded: its PyPI sdist breaks at install time)
- NumPy ≥ 1.24
- Matplotlib ≥ 3.7
- h5py ≥ 3.0
- NIFTy ≥ 8.5 with the `re` extra
- filelock ≥ 3.0

## JAX backends

**CPU.** The default. No extra setup, and it works on all major operating systems.

**CUDA (NVIDIA GPU).** Install with the `[gpu]` extra, then follow [JAX's CUDA notes](https://jax.readthedocs.io/en/latest/installation.html#gpu-support) to match the driver and CUDA versions on your host.

**Apple Silicon.** Use the community `jax-mps` plugin, in its own environment. It runs in float32 only. See `notebooks/apple_mps.py` for setup. Use `JAX_PLATFORMS=cpu` for any fit you need to trust.

**Precision.** On every backend, `import tengri` enables 64-bit precision (`jax_enable_x64`), which is the reference. Pure float32 is supported end to end: set `JAX_ENABLE_X64=0` before Python starts, not after `import tengri`. The forward model, the emission-line channel, and the default photometry plus line fit then reproduce the float64 optimum to about 1e-5 on CPU and CUDA. The ionizing rate is available only as `log_q_h`. `import tengri` also sets the matmul precision to `"highest"`, so float32 matmuls do not use TF32 on Ampere and later GPUs.

## SSP grids

Tengri needs a pre-computed Simple Stellar Population grid in DSPS HDF5 format. The default is `mist_c3k_hr_chabrier_wNE`: FSPS with MIST isochrones and the C3K HR library (Chabrier IMF), with nebular emission included. The Padova grids (PARSEC, PADOVA) are available by name, but old populations in them have almost no far-UV, so they are not the default. The quickstart notebook uses the default.

```python
import tengri
tengri.download_ssp()          # → data/ssp_mist_c3k_hr_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5 (or $TENGRI_DATA_DIR)
tengri.list_known_ssps()       # other grids
```

Or via shell, using either the wrapper script or a direct fetch:

```bash
bash scripts/setup_ssp.sh
# or
wget https://halos.as.arizona.edu/suchethacooray/ssp-spectra/fsps_prsc_miles_chabrier.h5 -P data/
```

The full catalog of pre-formatted grids (BC03, BPASS, FSPS, ProGeny) is at the [public mirror](https://halos.as.arizona.edu/suchethacooray/ssp-spectra/). `tengri.list_known_ssps()` lists the hosted grids.

## Verify your install

```python
import tengri
tengri.doctor()        # install + JAX backend + SSP files
```

From the shell: `python -m tengri doctor`.

## Persistent JAX cache

`import tengri` enables an on-disk JAX compile cache at `~/.cache/tengri_jax_cache`, so notebook restarts and cluster jobs skip most of the first compile. After upgrading JAX, clear it:

```python
import tengri; tengri.clear_cache()
```

The photometry redshift table for free-redshift models is cached in `~/.cache/tengri_precomp`, so later `SEDModel.build` calls with the same SSP and filters are fast.

Change the locations, or turn either cache off, with environment variables:

```bash
export TENGRI_JAX_CACHE_DIR=/scratch/$USER/jax_cache
export TENGRI_DISABLE_JAX_CACHE=1
export TENGRI_PRECOMP_CACHE_DIR=/scratch/$USER/tengri_precomp
export TENGRI_DISABLE_PRECOMP_CACHE=1
```
