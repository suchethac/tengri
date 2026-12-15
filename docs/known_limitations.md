# Known limitations

Tengri is research code (v0.1.0). The forward model and inference pipeline work, but several capabilities are partial. This page lists the caveats you are most likely to encounter, with what to do about each.

## Verification status

No physics component has completed full external cross-validation against FSPS, Prospector, or CIGALE. The [reproduction studies](reproduction/index.md) compare specific components against established codes. Do not treat fitted parameters as publication-grade until every component you use has been cross-validated.

## Approximations

Both precompute paths trade a small, quantified error for a large speedup. Each integrates everything that does not depend on a free parameter once at build time, and reduces each likelihood call to a small contraction.

- **`WavePrecomp` accelerates the photometry channel.** Against the exact path, `star_forming_photometry` differs by at most 5.4e-4 in SDSS *ugriz* and 2MASS *JHK*s at z = 0.01, 0.5 and 2, and in the `high_z` and `photoz` measurements (z = 0.3 to 10) no band's absolute error exceeds 1.9e-3 of the brightest band's flux. It is larger under heavy dust: with two-component Calzetti dust at `tau_diff` = 4 the error reaches 7.5e-3 in GALEX NUV at z = 0.01, and in NUV at z = 2 it reaches 0.185 for a band 20 mag below its dust-free flux. Bands far below the brightest band (about 1e-8 of it or less) can show relative errors of 1e-2 or more. Other recipes and bands are not covered by these numbers, and nothing is measured above z = 10. Nebular lines, AGN and dust IR emission are still projected at each filter's effective wavelength rather than integrated over the band. Use `approx=None` to check a result in these cases.
- **`WavePrecomp(n_subbands=0)` biases rest-UV bands.** It extrapolates the dust screen linearly from each filter's effective wavelength. That is accurate for smooth optical and IR attenuation, but at z ≈ 2 with τ ≈ 0.5 it runs SDSS *u/g* 5–10% high and GALEX FUV more than 10× high. A build-time `UserWarning` flags such configurations. Do not use it for new results.
- **`SpectrumPrecomp` is used for spectroscopy only where it agrees with the exact path.** `approx="auto"` takes the spectrum table for a spectroscopy fit when the table can serve the pixels, `sigma_v_kms` is Fixed, no dust law has a step inside the spectrum's rest range (for Calzetti, at 0.63 µm), and no IGM acts blueward of rest Lyman-alpha. Otherwise the fit stays on the exact path, and the precompute report says why. The table cannot serve a banded resolution matrix, point-sampled pixels whose kernel can be narrower than 20 km/s, a runtime redshift with no declared range, or a redshift prior wider than the table was built for. Set `z_min` and `z_max` to cover the prior. `approx=None` always stays exact.
- **An explicit `SpectrumPrecomp()` warns at a dust-law step or an IGM edge.** The error is 4.5e-4 of peak at the Calzetti join (R = 2000, σ_v = 150 km/s), and 1.0e-2 of peak next to 912 and 1216 Å on a 10 Å model grid at z = 3.
- **With a free `sigma_v_kms` the spectrum table is slower than the exact path.** Fix `sigma_v_kms` to keep the fast path.
- **`SpectrumPrecomp` accuracy and size.** Against the exact path (MILES, R = 2000, σ_v = 150 km/s) it agrees to 1e-6 to 1e-4 of peak. The table takes 334 MB for 1,800 pixels on MILES. It covers stellar, dust IR, radio, X-ray, AGN, and non-baked nebular emission. BakedIn nebular emission is carried by the stellar table.
- **Joint photometry and spectroscopy is supported under precompute.** `approx="auto"` applies the spectrum table under the same conditions as for a spectroscopy fit. For separate per-channel settings, pass `approx=(WavePrecomp(n_z=200), SpectrumPrecomp())`. A free `sigma_v_kms` keeps the spectrum channel on the exact path.

## Inference backends

Each backend is tagged `primary` or `experimental`. Experimental backends carry explicit `[POOR MIXING]` or `[UNSTABLE]` flags in `tengri.list_inference_methods()`. Use `primary` backends for science. See [Choosing an inference method](method_selection.md).

## Memory

NUTS and VI warmup can use far more memory than the forward model. On `dense_basis` with D ≈ 8 and `dense_mass_matrix=True`, the peak exceeds 20 GB. Rules:

- Run **one** NUTS or VI fit per Python process.
- On D ≥ 8, use `dense_mass_matrix=False` or `mcmc_hmc`.
- `WavePrecomp` keeps photometry fits in the few-GB range.

## Physics caveats

- **The `cb19` nebular backend cannot run.** `data/cb19_templates.h5` is not in the repository, so a build that reads it raises `FileNotFoundError`. Use `cloudy` or `cue`. `tengri.list_nebular_backends()` still lists `cb19` with status `production`, so do not infer availability from that status.
- **BPASS surviving mass is not metallicity-dependent.** A BPASS build refuses the default mass-remaining source. Pass `mass_remaining="dsps_fit"`, which uses DSPS's metallicity-independent fit and does not track the metallicity dependence of the surviving mass.
- **One filter convention per `Photometry`.** Every band in a `Photometry` uses one convention: `"bessell"` (photon-counting, the default) or `"energy"` (CIGALE's energy-type bands such as 2MASS, MIPS, PACS, and SPIRE). The two differ by 5 to 40 mmag, depending on band and SED slope. Set the convention to match each detector. Expect about 0.5 to 4% error on bolometer bands if they are measured under the photon-counting convention.
- **The analytic torus models are not for science.** Use `agn_model="skirtor"` (Stalevski et al. 2016).
- **Dust IR emission templates must be loaded from `data/`.** Analytic fallbacks are not suitable for science.
- **DL07-family dust emission is very slow in nested sampling when `dust_umin` is free.** The compiled graph becomes very large, and the fit can run about 150 times slower. Either fix `dust_umin` rather than fitting it, or use a fixed-redshift model with `approx=WavePrecomp()`.
- **Nebular backends need matching SSP grids.** `Cue` and `CloudyGrid` require bare-stellar SSP grids. `BakedIn` cannot vary `neb_logU` or `neb_fesc`. Four of the six `tengri.recipes` need bare-stellar grids.
- **Metallicity conventions.** The SSP grid uses `log10(Z)` in absolute units. The user-facing `neb_logZ_gas` is `log10(Z/Z_sun)`.
- **Super-solar metallicity above Z = 0.04 in the PARSEC grids is held at Z = 0.04 for young stars.** The PARSEC massive-star tracks stop at Z = 0.04 (Chen et al. 2015), so the Z = 0.06 node has no stars above about 12 M☉ at log(age/yr) ≤ 7.15. Used as shipped, that node is about 800–2700 times low in ionizing photons at those ages. tengri therefore uses the Z = 0.04 population for a metallicity above Z = 0.04 at log age ≤ 7.15. Older populations are unchanged. A model warns at build time when its metallicity prior can reach the Z = 0.06 node. The default `Uniform(-2, 0.2)` prior does not. To use the MIST [Z/H] = +0.5 node at young ages instead, load the grid with `tengri.load_ssp(name, top_z="mist")`. `top_z="raw"` keeps the file as shipped, for cross-code comparison with FSPS only. MIST grids are complete at their top node and are not affected.
- **`top_z="mist"` mixes isochrone sets.** Between Z = 0.040 (PARSEC) and 0.0449 (MIST), the young part of the metallicity axis changes isochrone physics as well as metallicity. A gradient in `met_logzsol` of about 0.45–0.50 at young ages reflects that switch, not a real metallicity effect. The default `top_z="clip"` has no such switch.

## Reporting

Found something not listed here? Open an issue at
<https://github.com/suchethac/tengri/issues>.
