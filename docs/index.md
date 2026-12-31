<div class="tg-hero" markdown="0">
  <img src="_static/tengri-logo.png" alt="" class="tg-hero__logo" />
  <h1 class="tg-hero__title">tengri</h1>
  <p class="tg-hero__tagline">
    A differentiable framework for high-dimensional Bayesian inference
    from galaxy spectral energy distributions.
  </p>
  <p class="tg-hero__badges">
    <a href="https://pypi.org/project/astro-tengri/"><img
      src="https://img.shields.io/pypi/v/astro-tengri?include_prereleases" alt="PyPI" /></a>
    <a href="https://pepy.tech/projects/astro-tengri"><img
      src="https://img.shields.io/pepy/dt/astro-tengri" alt="Downloads" /></a>
  </p>
</div>

Tengri is written in JAX and built around three requirements:

- **Speed.** The forward model is JIT-compiled and runs on CPU or GPU, fast
  enough for catalog-scale fits.
- **Flexible modeling choices.** Stellar populations, dust, nebular emission,
  AGN, IGM, radio, and X-ray are modular components. Each can be swapped or
  extended, so the code is a platform for building physics models and testing
  systematics.
- **Gradients.** Exact gradients make inference practical in high-dimensional
  models.

Pre-1.0: the public API is still moving in places.

---

*The name [Tengri](https://en.wikipedia.org/wiki/Tengri) comes from
the all-encompassing God of Heaven in traditional Turkic, Mongolic,
and other Central Asian nomadic religions. A fitting name for a code
that models the light of galaxies across cosmic time. This name is
chosen with respect for the cultural and spiritual traditions it
originates from; no religious claim or appropriation is intended.*

---

## At a glance

Every component (stellar, dust, nebular, AGN, IGM, radio, X-ray) registers into a single SED chain. Because the forward model is pure JAX, JIT, `vmap`, and autodiff work from the SSP grid to the log-likelihood, and the same model serves grid exploration and Bayesian inference.

Build a model with `SEDModel.build(sfh={...}, dust_attenuation={...}, neb={...})`, or start from a curated entry in `tengri.recipes`.

```python
import jax
import tengri
from tengri import (
    SEDModel, Fixed, ForwardModel,
    Observation, Photometry, load_ssp_data, recipes,
)

# Downloads a stellar-population grid on first use, then caches it locally.
ssp = load_ssp_data(tengri.download_ssp("fsps_prsc_miles_chabrier"))
obs = Observation(photometry=Photometry.from_names(
    ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]
))

# Known-z mock: fix the redshift here; leave the recipe's free z for real catalogs.
config  = recipes.star_forming_photometry()
config["redshift"] = Fixed(0.05)
sed     = SEDModel.build(ssp_data=ssp, observation=obs, **config)
forward = ForwardModel.build(sed=sed, observation=obs)

key  = jax.random.PRNGKey(0)
mock = sed.mock(sed.spec.sample(key), key=key)

result = forward.fit(mock.flux_obs, mock.noise, method="mcmc_nuts")
print(result.summary_table())
```

## Discover what's installed

```python
import tengri

tengri.summary()            # live counts across every registry
tengri.help()               # curated cheat-sheet
tengri.list_sfh_models()    # also list_nebular_backends, list_dust_laws, ...
tengri.describe("skirtor")  # paper, parameters, units, citation
tengri.search("torus")      # full-text across the registry
tengri.doctor()             # install + JAX backend + SSP files
```

Available from the CLI: `python -m tengri summary`.

## Citation

Every model, SSP grid, and backend carries its own citation.

```python
tengri.print_components_bibtex(result)   # BibTeX for components that ran
```

While Paper I is in preparation, cite tengri as:

> Cooray et al., *tengri: A Differentiable Framework for
> High-Dimensional Bayesian Inference from Galaxy Spectral Energy
> Distributions*, in prep. (2026).

## Get involved

Contributors at every level are welcome. If a science case you care about is not yet supported (a new emission mechanism, an observation mode, a sampler from a paper you read last week), that is the conversation we want to have.

Contribute via the issue tracker at [github.com/suchethac/tengri](https://github.com/suchethac/tengri), or write to [astro.tengri@gmail.com](mailto:astro.tengri@gmail.com) for anything that does not fit in an issue (collaborations, joining the project).

## License

BSD-3-Clause. See [LICENSE](https://github.com/suchethac/tengri/blob/main/LICENSE)
and [NOTICE](https://github.com/suchethac/tengri/blob/main/NOTICE).

```{eval-rst}
.. toctree::
   :caption: Getting started
   :maxdepth: 1
   :hidden:

   overview
   installation
   spine/00_quickstart
   spine/model_catalog
   known_limitations
   citation

.. toctree::
   :caption: Foundations
   :maxdepth: 1
   :hidden:

   spine/01_why_jax
   spine/02_sed_anatomy
   spine/03_discovering_the_menu
   spine/04_building_models
   forward_model
   spine/08_emission_lines
   spine/12_simulation_populations

.. toctree::
   :caption: Fitting workflows
   :maxdepth: 1
   :hidden:

   method_selection
   spine/05_fitting_photometry
   spine/06_fitting_spectroscopy
   spine/07_joint_photo_spec
   spine/10_fastspecfit_joint_fit
   spine/11_catalog_fits
   batched_spectroscopy
   performance/index

.. toctree::
   :caption: Example gallery
   :maxdepth: 1
   :titlesonly:
   :hidden:

   auto_examples/index

.. toctree::
   :caption: Physics reproduction
   :maxdepth: 1
   :hidden:

   reproduction/index

.. toctree::
   :caption: Reference
   :maxdepth: 1
   :hidden:

   model_reference/index
   model_configuration
   units
   api/index

.. toctree::
   :caption: Experimental
   :maxdepth: 1
   :hidden:

   spine/experimental/index
```
