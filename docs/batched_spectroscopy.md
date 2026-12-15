# Fitting a catalog of spectra in one batch

Use the batched spectroscopic stack when many galaxies share one instrument setup and one
model family, and differ only in their data: pixel grid, redshift, resolution, masks and
photometry. The stack compiles the forward model once per bucket of galaxies and evaluates
every galaxy in the bucket through that compiled function.

Use the per-galaxy `Fitter` when the model differs between galaxies: a different parameter
set, a different line catalog, a Gaussian-process star formation history, or spectral indices.

## When to use it

| Situation | Path |
|---|---|
| Many spectra, one instrument, one model family, free redshift | Batched stack |
| Different model per galaxy, or a model feature the batch does not evaluate | Per-galaxy `Fitter` |
| A handful of spectra with a fixed redshift each | Per-galaxy `Fitter` |

## The workflow

The stack has four steps. Each galaxy is an observation record, the template is one
`SEDModel` that fixes everything the galaxies share, and the fits run on buckets of records.

```python
import numpy as np
import jax.numpy as jnp
from tengri import (
    DEFAULT,
    FREE,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Spectroscopy,
    Uniform,
    make_agebins_from_zred,
)
from tengri.observation.banded import gaussian_resolution_bands
from tengri.observation.line_list import LineList
from tengri.observation.line_treatment import LineTreatment

wave = np.linspace(4000.0, 7500.0, 600)
resolution = 2000.0 + 3000.0 * (wave - 3600.0) / (9800.0 - 3600.0)
spectroscopy = Spectroscopy(
    wave_obs=jnp.asarray(wave),
    resolution=resolution,
    resolution_matrix=gaussian_resolution_bands(jnp.asarray(wave), resolution, 11),
    resample="conserving",
)
line_treatment = LineTreatment(
    mode="marginalized",
    catalog=LineList.default_optical(),
    prior_sigma=1e-27,
    prior_type="flat",
)
template = SEDModel.build(
    ssp_data=ssp,
    observation=Observation(
        spectroscopy=spectroscopy,
        line_treatment=line_treatment,
        photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]),
    ),
    sfh={
        "type": "continuity",
        "all_params": FREE,
        "bin_edges_gyr": [float(e) for e in make_agebins_from_zred(zred=0.2)],
        "log_total_mass": Uniform(6.0, 10.5),
    },
    dust_attenuation={
        "type": "two_component",
        "law": "calzetti",
        "tau_bc": Uniform(0.0, 2.0),
        "tau_diff": Uniform(0.0, 1.5),
        "other_params": Fixed(DEFAULT),
    },
    met={"logzsol": Uniform(-1.5, 0.2), "all_params": Fixed(DEFAULT)},
    neb={"type": "none"},
    redshift=Uniform(0.0, 0.2),
)
```

<!-- no-exec -->
```python
from tengri.observation.batched import GalaxySpectrum, build_spectro_batches
from tengri.inference.batched_spectro import fit_spectra_map_vmap, fit_spectra_catalog_mcmc

records = [
    GalaxySpectrum(
        wave=w_i, flux=f_i, ivar=iv_i, resolution=bands_i, z=z_i,
        mask=m_i, phot_flux=pf_i, phot_err=pe_i,
    )
    for (w_i, f_i, iv_i, bands_i, z_i, m_i, pf_i, pe_i) in catalog
]
batches = build_spectro_batches(records, quantum=256, model=template)
map_fit = fit_spectra_map_vmap(template, batches, n_steps=300)
posterior = fit_spectra_catalog_mcmc(template, batches, n_warmup=200, n_samples=200)
```

1. **Records.** `GalaxySpectrum` holds one galaxy: the observed grid `wave` [Angstrom],
   `flux` and `ivar` in F_nu [erg/s/cm^2/Hz], the resolution as a banded matrix (the
   `resolution` field also accepts a scalar or per-pixel R), the redshift `z`, an optional pixel
   `mask`, and optional photometry `phot_flux` and `phot_err`. Pixels with a non-finite or
   non-positive `ivar` drop out. The template must use the same kind of resolution as the records.
2. **Template.** One `SEDModel` with a free redshift fixes the model family, the parameter
   set, the line catalog, the filter union and the SFH ladder. `Fixed(z)` is refused, because the
   batch carries each galaxy's redshift.
3. **Buckets.** `build_spectro_batches(records, quantum=..., model=template)` pads each pixel
   count up to a multiple of `quantum`, groups galaxies with the same static specification, and
   stacks each group into one batch.
4. **Fits.** `fit_spectra_map_vmap` runs a MAP optimization for every galaxy in a bucket with one
   Adam scan. `fit_spectra_catalog_mcmc` samples the posterior of every galaxy with the catalog
   engine. Treat MAP as a warm start for the sampler. For a non-parametric star formation history,
   MAP is not an estimate of the posterior median .

## What the template fixes

The template fixes everything that changes a shape or a branch of the compiled function: the
SED family and its parameter set, the emission-line catalog, the filter union, the SFH type and
the number of its edges, the resolution form, the number of calibration segments, the covariance
offsets, and `quantum`. A change to any of these is a new bucket and a new compile.

## Choosing `quantum`

`quantum` sets how many distinct padded pixel counts the stack creates. Each distinct padded
count is one bucket, and each bucket compiles once. Larger `quantum` means fewer buckets and more
padding, so more pixels evaluated per galaxy.

For 24 galaxies with fitted pixel counts from 4,159 to 4,751. Padding is the padded pixels minus the fitted pixels, divided by the fitted pixels summed over the 24 galaxies:

| `quantum` | Buckets | Padded counts (`n_max`) | Padding |
|---|---|---|---|
| 256 | 3 | 4,352, 4,608, 4,864 | 3.0% |
| 4864 | 1 | 4,864 | 9.2% |

One bucket means `quantum` is at least the span of the pixel counts. Choose the value by how many
compiles you can afford against how much padding you can accept. The padded pixels carry zero
weight and do not change the likelihood of any real pixel.

## Emission lines and calibration

**Emission lines.** `LineTreatment.mode` sets how the catalog lines enter the likelihood. `"fitted"`
samples each amplitude. `"marginalized"` with `prior_type="flat"` integrates the amplitudes
out analytically, so no line parameters are sampled. The marginal is exact for a Gaussian
amplitude prior and a linear design. Use `"marginalized"` for catalog-wide fits where the line
amplitudes are nuisance parameters.

**Model-centered line prior.** `Spectroscopy(mode="marginalized", prior_type="model")`
replaces the flat prior with a Gaussian on each line amplitude, centered on the model's own
prediction for that line. The width is `LineTreatment.prior_width_dex`, in dex
(default 0.3). The parameter `eline_aperture_frac` scales the prior mean by the fraction of the
line flux that falls inside the fiber. It is `Fixed(1.0)` by default, and
`SEDModel.build(eline_aperture_frac=...)` frees it or sets it to a prior. A line
outside a galaxy's grid or under a pixel mask contributes nothing. Use it instead of the flat prior
when the lines should follow the model's dust and star formation history, so that the Balmer
decrement constrains the attenuation.

**Lines outside a galaxy's grid.** A catalog line that falls outside a galaxy's observed grid at
its redshift contributes nothing to that galaxy. Its column is removed from the design, so it
neither adds to the model nor changes the marginal.

**Balmer series.** `LineList.default_optical()` carries H8 to H14, He I 3889 and [Ne III] 3968
beside the lower-order lines. With `neb={"type": "cue", "balmer_series_n_max": 50}`, the default,
Cue's emission appends H11 to H50 at the Case-B ratios of Storey and Hummer (1995) to H-beta.
`balmer_series_n_max=None` leaves the series at Cue's own last line.

**Calibration.** `calibration_marginalize=True` with `cal_n_poly=3` integrates a Chebyshev
calibration polynomial out of the spectral term, with the prior width `cal_prior_sigma`. The
joint marginal of calibration and lines is exact, so the two marginals are not applied one after
the other. The calibration marginal requires `calibration_order=0` in the template, and the
combination with fitted lines (`mode="fitted"`) is refused. Use `"marginalized"` lines
with it.

**Per-segment calibration scales.** For a spectrum made of several camera segments, give the
template `Spectroscopy(calibration_segments=...)`, either the pixel count of each segment or one
integer id per pixel, and each segment gets its own free scale in the calibration marginal. A
galaxy supplies its own ids with `GalaxySpectrum(segment_ids=...)`. Galaxies with different segment
counts form separate buckets. `cal_prior="scale_free"` replaces the Gaussian prior on the
coefficients with a prior flat in data-flux units; the default is `"gaussian"`.

**Fiber-fraction prior.** `Spectroscopy(cal_scale_prior=(log10_center, sigma_dex))` puts a
log-normal prior on the mean calibration multiplier q over a window, and q enters the fit as one
sampled latent, `cal_log_q`. `cal_scale_window=(lo, hi)` [Angstrom] sets the window; the default
is the segment that holds the r band's effective wavelength. `GalaxySpectrum(cal_scale_prior=...)`
sets the prior galaxy by galaxy.

## Correlated noise

`GalaxySpectrum(covariance=BandedMatrix)` gives a galaxy a symmetric banded pixel covariance
[(erg/s/cm^2/Hz)^2]. Every galaxy that carries one uses the same diagonal offsets, and the
template is built without a `Spectroscopy.covariance` of its own. `ivar` still selects the good pixels.

## Star formation history and stellar grids

**Young-fraction coordinates.** `sfh={"type": "continuity", "coordinates": "young_fraction"}`
samples the mass fractions of the continuity SFH from the youngest bin outward, each
Uniform(0, 1). Use it when the photometry pins the young mass: the posterior then has its own
axis for that mass. The default, `"ratios"`, samples the log SFR ratios.

**[alpha/Fe] grids.** A 4-D SSP grid with an [alpha/Fe] axis is supported.

## Choosing a sampler

`fit_spectra_catalog_mcmc` takes `sampler="nuts"` (the default), `"hmc"`, `"chees"` or `"ghmc"`.
Use `"chees"` for catalog-wide posteriors. `"ghmc"` runs MEADS (Hoffman & Sountsov 2022) with a fixed-length warmup in two phases and returns the per-galaxy `nested_rhat`. The first phase samples in coordinates whitened at each galaxy's MAP with the analytic metric of `precondition=`, and MEADS adapts a diagonal scale per fold, the step size, the damping and the slice translation. At `rewhiten_at` (default 0.5) of the warmup the coordinates are re-estimated from the ensemble (the mean and the Stan-regularized covariance of every chain's positions over the second half of the first phase), and the adaptation continues. Sampling is plain GHMC with the warmup's fold-averaged parameters held fixed.

Each fold needs at least `2 D` chains, where `D` is the number of sampled coordinates. Fewer raises `ConfigError` naming the minimum `n_chains` (`2 D` times `n_folds`). A galaxy whose metric or ensemble covariance cannot be
factorized returns NaN draws with every transition flagged divergent. At DESI-like signal to noise
on the two-galaxy mock catalog the posterior medians agree with NUTS to within 0.07 of the NUTS
full 16-84 percent width, and the nested R-hat is at most 1.01.

## Accuracy against the per-galaxy fit

On the mock spectra tested, the batched and per-galaxy posteriors agree within Monte Carlo error, and the batched MAP estimates are within 0.002 dex of truth on all 12 mocks. The MAP is a warm start for the sampler, not a posterior estimate: after a few hundred Adam steps, the MAP of the two paths can differ by about 0.05 dex on the same mock. For a non-parametric star formation history, use `fit_spectra_catalog_mcmc` for the posterior.

## Float32

Float32 is a supported mode. It needs the data and σ in the model's flux units (F_nu,
erg/s/cm²/Hz), and σ must be representable in float32 (above about 1e-38).

## What the stack does not do

Each limit below names what to do instead.

- **A template covariance.** Give each `GalaxySpectrum` its own `covariance=BandedMatrix` and
  build the template without one.
- **Student-t noise and a calibration floor.** The batched likelihood is Gaussian with no floor,
  and a template with `NoiseModel(student_t_dof=...)` or a nonzero `calibration_floor` is
  refused. Use the per-galaxy `Fitter`, which takes both with marginalized calibration and
  marginalized lines: a floor gives an exact marginal, and Student-t noise gives a Laplace
  approximation at the iteratively reweighted least-squares mode (a pixel covariance makes it
  one multivariate Student-t).
- **The Cloudy line prior.** Use `prior_type="flat"` or `"model"`, or `mode="fitted"`
  or `"off"`. Lines in kinematic groups (`LineTreatment.kinematics`) are fitted on the batch as on the
  per-galaxy `Fitter`, each line at its group's width and offset.
- **Spectral indices.** Use the per-galaxy `Fitter`.
- **Gaussian-process star formation histories.** Use a parametric history with the batch, or the
  per-galaxy `Fitter` for a Gaussian-process history.
- **Line-flux and line-ratio channels.** Remove them from the template, or use the per-galaxy
  `Fitter`.
