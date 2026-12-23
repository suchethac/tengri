# Recipe: Fit SDSS photometry with one function call

You have 5-band SDSS photometry (u, g, r, i, z) for a galaxy and want to fit
the stellar mass, star formation rate, and dust content with a single function
call. Build the model from a curated recipe, wrap it with `ForwardModel.build`,
and fit: `ForwardModel.fit` is the one way to fit and returns a `Posterior`.

For a spectroscopic equivalent, see [JWST NIRSpec](jwst_nirspec_spectroscopy.md).

```python
import numpy as np
import tengri
from tengri import (
    Fixed, ForwardModel, Observation, Photometry,
    SEDModel, load_ssp_data, recipes, units,
)

ssp = load_ssp_data(tengri.download_ssp())
obs = Observation(photometry=Photometry.from_names(
    ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]
))

# The recipe replaces the old preset="starforming": it returns the
# nested-dict grammar (SFH, dust, metallicity, nebular, IGM, free redshift)
# that SEDModel.build consumes.
config = recipes.star_forming_photometry()
config["redshift"] = Fixed(0.1)          # known-z fit; drop for photo-z mode
sed = SEDModel.build(ssp_data=ssp, observation=obs, **config)

flux_mjy  = np.array([1.2, 2.5, 3.1, 2.8, 2.3])       # mJy
noise_mjy = np.array([0.10, 0.15, 0.12, 0.14, 0.11])  # mJy
flux  = units.jy_to_fnu(flux_mjy * 1e-3)              # -> erg/s/cm^2/Hz
noise = units.jy_to_fnu(noise_mjy * 1e-3)

forward = ForwardModel.build(sed=sed, observation=obs)
result = forward.fit(flux, noise, method="map")       # result is a Posterior
print(result.summary_table())
```

**Steps:**

- `recipes.star_forming_photometry()`: one of the curated entries in
  `tengri.recipes` (`quiescent_z0`, `high_z`, `photoz`, `agn_panchromatic`, ...).
  Each returns the grammar dict for `SEDModel.build`.
- `config["redshift"] = Fixed(0.1)`: pin the redshift for a known-z fit; keep
  the recipe's free redshift (`Uniform(0.01, 6.0)`) for photo-z mode.
- Fluxes go to `forward.fit`, not into the observation: `Photometry` holds only
  the band set. `fit` expects `erg/s/cm^2/Hz`; convert with `tengri.units`
  (`jy_to_fnu`, `ujy_to_fnu`, `maggies_to_fnu`, ...).
- `method`: inference method — `"map"` (point estimate, fast), `"vi"` (full posterior, slower),
  `"mcmc_nuts"`, `"laplace"`, etc. See `tengri.list_inference_methods()` for all available.

**Get credible intervals:**

For credible intervals on photometry (where `map` gives only a point estimate),
the fastest option is `laplace` (Laplace approximation around the MAP):

```python
result = forward.fit(flux, noise, method="laplace")
result.summary()    # per-parameter median ± 68% credible interval
```

Laplace is cheap (warm ~1–2 s, ~3 GB) and works well on small photometry problems.
For full posterior samples (VI or MCMC), note that `method="vi"` is memory-heavy
(cold ~100 s, ~20 GB RSS on D=6–7 photometry) and intended for high-dimensional
problems. For most photometry fits, `laplace` is the practical choice.

**Bibliography:**

Every component, grid, and sampler that ran carries its citation:

```python
tengri.print_citations(result)     # human-readable list
tengri.print_bibtex(result)        # BibTeX for the paper
```

See the [spine notebooks](../spine/00_quickstart) for full end-to-end examples.
