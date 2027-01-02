# tengri

[![Tests](https://github.com/suchethac/tengri/actions/workflows/tests.yml/badge.svg)](https://github.com/suchethac/tengri/actions/workflows/tests.yml)
[![Docs](https://github.com/suchethac/tengri/actions/workflows/docs.yml/badge.svg)](https://suchethacooray.com/tengri/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: BSD-3](https://img.shields.io/badge/license-BSD--3--Clause-green.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/astro-tengri?include_prereleases)](https://pypi.org/project/astro-tengri/)
[![Downloads](https://img.shields.io/pepy/dt/astro-tengri)](https://pepy.tech/projects/astro-tengri)

Tengri is a differentiable framework for high-dimensional Bayesian inference
from galaxy SEDs, written in JAX. It is built around three requirements:

- **Speed.** The forward model is JIT-compiled and runs on CPU or GPU, fast
  enough for catalog-scale fits.
- **Flexible modeling choices.** Stellar populations, dust, nebular emission,
  AGN, IGM, radio, and X-ray are modular components. Each can be swapped or
  extended, so the code is a platform for building physics models and testing
  systematics.
- **Gradients.** Exact gradients make inference practical in high-dimensional
  models.

Tengri is pre-1.0, and the API is still moving in places.

**Documentation:** [suchethacooray.com/tengri](https://suchethacooray.com/tengri/) · **Notebooks:** [`notebooks/`](https://github.com/suchethac/tengri/tree/main/notebooks)

## Why tengri

Galaxy SED inference needs speed, differentiability, and modularity at
once. The forward model is JIT-compiled, so it is fast enough for
catalog-scale inference. Exact gradients make HMC, variational
inference, and Laplace approximation practical in the 100+ parameter
spaces of bursty star formation histories and hierarchical population
fits. The physics and the instrument models are separate, swappable
pieces, so a new SFH family, dust law, or AGN template does not
touch the sampling machinery. Nebular emission comes from the SSP grid
(`ssp`), the Cue emulator (`cue`), CLOUDY grids (`cloudy`), or the
Gutkin et al. (2016) and Charlot & Bruzual (2019) models (`gutkin16`, `cb19`).

The inference backends build on existing libraries: optimizers from
`optax`, samplers from `BlackJAX`, and variational inference from `NIFTy.re`.

The philosophy and an architecture overview are on the
[Overview](https://suchethacooray.com/tengri/overview.html) page.

## Installation

The package is named `astro-tengri` and is imported as `tengri`. Three install channels are available from PyPI and git:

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

Or clone and install for development:

```bash
git clone https://github.com/suchethac/tengri.git
cd tengri
pip install -e ".[all]"
```

The `[all]` extra pulls in the optimizer and sampler backends (`optax`, `blackjax`) that the quick start below uses. A bare install can build models and predict but not fit.

**Requirements:** Python ≥ 3.12, JAX ≥ 0.12.1 (≥ 0.6.1 on macOS), DSPS 0.4.6 or 0.4.7, NIFTy 8.5+ with the `re` extra.

**JAX backends:**

- **CPU**: default, no extra setup.
- **CUDA**: `pip install "astro-tengri[gpu]"`, then follow [JAX's CUDA notes](https://jax.readthedocs.io/en/latest/installation.html#gpu-support).
- **Apple Silicon**: use the community `jax-mps` plugin (0.11.0 or later) in its own environment; [`notebooks/apple_mps.py`](https://github.com/suchethac/tengri/blob/main/notebooks/apple_mps.py) shows the setup. It runs in float32 only, so use `JAX_PLATFORMS=cpu` for any fit you need to trust.

**Precision:** float64 by default. Pure float32 (`JAX_ENABLE_X64=0` set before Python starts) runs the full model and the default photometry + emission-line fit on CPU, CUDA and Apple GPU, converging to the float64 optimum to about 1e-5 (about 4e-5 on Apple GPU).

Check the install with:

```bash
python -m tengri doctor
```

## SSP grids

Tengri needs a pre-computed Simple Stellar Population grid in DSPS HDF5 format. You choose the grid by name; there is no default. The examples here use `mist_c3k_hr_chabrier_wNE` (FSPS MIST isochrones with the C3K HR library, Chabrier IMF, nebular emission included), which `tengri.download_ssp("mist_c3k_hr_chabrier_wNE")` fetches on first use. It and its stellar-only twin `mist_c3k_hr_chabrier_noNE` are hosted on the project's [GitHub releases](https://github.com/suchethac/tengri/releases/tag/ssp-data-v1), with the [SSP archive](https://halos.as.arizona.edu/suchethacooray/ssp-spectra/) as the second source; every file is checked against a pinned SHA-256. The other pre-formatted grids (BC03, BPASS, FSPS, ProGeny, including the Padova grids) are downloaded by name from the archive:

```python
import tengri
tengri.download_ssp("mist_c3k_hr_chabrier_wNE")           # -> data/ssp_mist_c3k_hr_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5 (or $TENGRI_DATA_DIR)
tengri.list_known_ssps()        # every grid name
```

Or via shell, from a clone of the repository:

```bash
bash scripts/setup_ssp.sh mist_c3k_hr_chabrier_wNE
```

## Quick start

```python
import jax
import tengri
from tengri import (
    SEDModel, Fitter, Fixed, FREE, ForwardModel,
    Observation, Photometry, Uniform, WavePrecomp, load_ssp_data, recipes,
)

# download_ssp fetches the named grid on first run and
# skips on subsequent runs. See "SSP grids" above for other grids or shell setup.
ssp = load_ssp_data(tengri.download_ssp("mist_c3k_hr_chabrier_wNE"))
obs = Observation(photometry=Photometry.from_names(
    ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]
))

# Build a compact photometric model with nebular emission from the SSP grid.
sed = SEDModel.build(
    ssp_data=ssp,
    observation=obs,
    approx=WavePrecomp(),
    sfh={"type": "dpl", "all_params": FREE, "age_frac": Fixed(1.0)},
    dust_attenuation={
        "type": "single_component",
        "law": "calzetti",
        "tau_v": Uniform(0.0, 4.0),
    },
    neb={"type": "ssp"},
    met={"type": "delta", "logzsol": Uniform(-2.0, 0.2)},
    redshift=Fixed(0.05),
)
forward = ForwardModel.build(sed=sed, observation=obs)

key = jax.random.PRNGKey(0)
mock = sed.mock(sed.spec.sample(key), key=key)

# This hand-built model has 6 free parameters. See
# docs/method_selection.md for the sampler decision table.
fitter = Fitter(forward, mock.flux_obs, mock.noise)
result = fitter.run("mcmc_hmc")
print(result.summary_table())
```

See the [performance guide](https://suchethacooray.com/tengri/performance/index.html) for what affects fit time. For real data, pass your own `(flux, noise)` to `Fitter`. Use `"map"` for a quick point estimate and a sampler for credible intervals; [Choosing an inference method](https://suchethacooray.com/tengri/method_selection.html) says which sampler suits your model. The full walkthrough is in [`notebooks/00_quickstart.py`](notebooks/00_quickstart.py).

For a Cue-emulator model, start from `recipes.star_forming_photometry()` and free its ionization parameter. Cue then predicts nebular emission from the ionizing spectrum, while the recipe also configures two-component dust attenuation and a free redshift.

```python
config = recipes.star_forming_photometry()
config["neb"]["logU"] = Uniform(-4.0, -1.0)
sed = SEDModel.build(ssp_data=ssp, observation=obs, **config)
```

If you want more control than a recipe gives you, build the model with the nested-dict grammar. Import the sentinel it uses first (`FREE` is a singleton, distinct from the `Fixed(...)` prior above):

```python
from tengri import DEFAULT, Fixed, FREE, Uniform

sed = SEDModel.build(
    ssp_data=ssp, observation=obs, redshift=Fixed(0.05),
    sfh={'type': 'dpl', 'all_params': FREE, 'beta': Uniform(1, 3)},
    met={'type': 'delta', 'logzsol': Uniform(-2.0, 0.2)},
    dust_attenuation={'type': 'two_component', 'law': 'calzetti', 'all_params': Fixed(DEFAULT)},
    neb={'type': 'cue', 'ionizing_combine': 'per_age', 'all_params': Fixed(DEFAULT)},
)
```

`all_params` sets every parameter in the group at once (default: fixed at the registry default); per-parameter keys (like `beta` above) override it.

## Where to read next

- [Overview](https://suchethacooray.com/tengri/overview.html): the design and the modular components
- [Choosing an inference method](https://suchethacooray.com/tengri/method_selection.html): which sampler or optimizer to use
- [Known limitations](https://suchethacooray.com/tengri/known_limitations.html): read before using results for science
- [Model grammar](https://suchethacooray.com/tengri/model_grammar_design.html) and [`notebooks/04_building_models.py`](notebooks/04_building_models.py): the nested-dict grammar; `tengri.recipes` shows the curated starting points
- [Examples gallery](https://suchethacooray.com/tengri/auto_examples/index.html): single-figure recipes

## Tutorials

The notebook spine in [`notebooks/`](https://github.com/suchethac/tengri/tree/main/notebooks) is the main learning path. The `.py` files are Jupytext source.

| #  | Notebook                       | Topic                                                       |
|----|--------------------------------|-------------------------------------------------------------|
| 00 | `00_quickstart.py`             | mock galaxy → posterior, end to end                         |
| 01 | `01_why_jax.py`                | JIT, `vmap`, `grad` in the context of galaxy SED inference  |
| 02 | `02_sed_anatomy.py`            | the panchromatic SED, component by component                |
| 03 | `03_discovering_the_menu.py`   | discovery API (`list_*`, `describe`, `search`)              |
| 04 | `04_building_models.py`        | the nested-dict / recipe grammar                            |
| 05 | `05_fitting_photometry.py`     | photometric fit, end to end                                 |
| 06 | `06_fitting_spectroscopy.py`   | spectroscopy with calibration nuisance parameters           |
| 07 | `07_joint_photo_spec.py`       | joint photo + spec to break degeneracies                    |
| 08 | `08_emission_lines.py`         | BPT diagnostics, line ratios, Hα-based SFR                  |
| 09 | `09_parameter_sweeps.py`       | one knob at a time: how each parameter moves the SED        |
| 10 | `10_fastspecfit_joint_fit.py`  | joint DESI photometry + emission-line fluxes                |
| 11 | `11_catalog_fits.py`           | a catalog fit in parallel: LSST+Euclid photo-z              |
| 12 | `12_simulation_populations.py` | simulation SFH + Z(t) → photometry and lines                |

## Discover what's installed

```python
import tengri
tengri.summary()                    # live counts from every registry
tengri.help()                       # curated cheatsheet
tengri.list_filters()               # also list_sfh_models, list_nebular_backends, ...
tengri.list_inference_methods()
tengri.describe("skirtor")
tengri.search("torus")
tengri.doctor()                     # install + JAX backend + SSP files
```

The same commands are available from the shell:

```bash
python -m tengri summary
python -m tengri describe skirtor
python -m tengri doctor
```

## Physics reproduction

tengri reproduces the physics of established panchromatic SED codes, so you can check every assumption and compare models side by side. The comparisons with CIGALE, BAGPIPES, Prospector/FSPS, AGNfitter-RX, ProSpect, GRAHSP, and BEAGLE are in [docs/reproduction/](https://suchethacooray.com/tengri/reproduction/index.html). Not every component has been fully cross-checked against an external code yet, so check [Known limitations](https://suchethacooray.com/tengri/known_limitations.html) before using a fit for publication-grade results.

## Citation

While Paper I is in preparation, the shortest correct in-text citation is:

> Cooray et al., *tengri: A Differentiable Framework for
> High-Dimensional Bayesian Inference from Galaxy Spectral Energy
> Distributions*, in prep. (2026).

See [CITATION.cff](CITATION.cff) for the machine-readable form and the
[Citing tengri](https://suchethacooray.com/tengri/citation.html) page
for the BibTeX + acknowledgement block. For automatic, fit-specific
citations (every SSP grid, model, and sampler that actually ran),
pass the fit to `cite`, which prints the component table and BibTeX:

```python
tengri.cite(result)
```

## Community

Contributors at every level are welcome. If a science case you care
about isn't supported yet, that's exactly the conversation we want to
have. Read [CONTRIBUTING.md](CONTRIBUTING.md) for bug reports, feature
requests, and pull requests, and [CHANGELOG.md](CHANGELOG.md) for
release notes.

For anything that doesn't fit in an issue (collaborations, joining the
project), write to [astro.tengri@gmail.com](mailto:astro.tengri@gmail.com)
or [cooraysuchetha@gmail.com](mailto:cooraysuchetha@gmail.com).

## License

BSD-3-Clause. See [LICENSE](LICENSE) and [NOTICE](NOTICE) (which lists every project whose models tengri implements or depends on).
