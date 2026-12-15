(app-observation-details)=

# Observation Models

This appendix details the observation-layer models that project the intrinsic SED into observable space.

(app-photometry)=

## Photometry

Observed flux densities are computed by convolving the redshifted SED through filter transmission curves in the AB system: $$f_\nu^{\rm obs}(b) = \frac{1+z}{4\pi d_L^2} \cdot \frac{\int L_\nu\bigl(\lambda/(1+z)\bigr)\, T_b(\lambda)\, w(\lambda)\, d\lambda}{\int T_b(\lambda)\, w(\lambda)\, d\lambda},

$$ (eq-photometry)
 where $T_b(\lambda)$ is the filter transmission, $d_L$ is the luminosity distance, the factor $(1+z)$ converts the rest-frame $L_\nu$ to the observed frame, and $w(\lambda) = 1/\lambda$ is the photon-counting weight of the default `bessell` convention (the `energy` convention uses $w = 1/\lambda^2$; the units page lists both). AB magnitudes follow as $m_{\rm AB} = -2.5\,\log_{10}(f_\nu) - 48.6$.

(app-spectroscopy)=

## Spectroscopy

#### Pixel-level model.

The model spectrum at observed pixel wavelengths $\lambda_j$ is $$f(\lambda_j) = \frac{1+z}{4\pi d_L^2} \cdot L_\nu\!\left(\frac{\lambda_j}{1+z}\right).$$

#### Velocity broadening.

Stellar velocity dispersion $\sigma_v$ is applied via FFT convolution in log-wavelength space (equivalent to velocity space, $\Delta v/c = \Delta\ln\lambda$). The kernel is a Gaussian with width $\sigma_{\rm pix} = (\sigma_v/c) / \Delta\ln\lambda$ pixels.

#### Line spread function (LSF).

The model is loaded onto a uniform ln-lambda lattice (15 km/s cells) as exact cell means of $\lambda L_\nu$, and the spectrum is built there in three stages: (1) the stellar piece is broadened by $\sigma_v$; (2) the IGM transmission multiplies it; (3) the instrument kernel is applied. For the stellar piece the kernel subtracts the SSP library resolution in quadrature: $$\sigma_{\rm eff}(\lambda) = \sqrt{\sigma_{\rm inst}(\lambda)^2 s^2 - \sigma_{\rm lib}^2},$$ where $\sigma_{\rm inst} = c/(2.355\, R(\lambda))$ in km s$^{-1}$ and $s$ is `lsf_scale` (default 1). The nebular piece is convolved with $\sigma_{\rm inst}\, s$. For constant $R$ (e.g., a grating), a single FFT convolution suffices. For wavelength-dependent $R$ (e.g., JWST NIRSpec PRISM, $R \approx 30$--$330$), the convolution is evaluated in segments; for $R$ rising from 1000 to 3000 across the spectrum the result is within $1.5\times10^{-3}$ of the peak of a direct convolution.

#### Pixel readout and the precomputed table.

Pixels are read at their centers (point-sampled) or as the mean between the pixel edges (flux-conserving). `approx="auto"` uses a precomputed spectral table when the request allows it: $\sigma_v$ is fixed, no dust-law step lies in the spectrum's rest range, and no IGM acts blueward of rest Lyman-alpha. Otherwise the spectrum is computed exactly, and the precompute report states which condition failed. A banded resolution matrix, point-sampled pixels with a kernel narrower than 20 km/s, and a redshift outside the table's range also use the exact path. `approx=SpectrumPrecomp()` requests the table explicitly; with a fixed $\sigma_v$ the templates are broadened once, at build. The table applies dust after the velocity kernel and the exact path before it, so where a dust law has a step the two paths differ, by up to $4.5\times10^{-4}$ of peak (at the 0.63 $\mu$m join of the Calzetti branches, $R = 2000$, $\sigma_v = 150$ km/s).

#### Chebyshev calibration polynomial.

A multiplicative polynomial absorbs flux-calibration uncertainties (Johnson 2021): $$C(\lambda) = \sum_{k=0}^{K} c_k\, T_k(u), \quad
u \equiv \frac{2\lambda - \lambda_{\min} - \lambda_{\max}}{\lambda_{\max} - \lambda_{\min}},

$$ (eq-chebyshev)
 where $T_k$ are Chebyshev polynomials of the first kind, $c_0 = 1$ (fixed), and $c_1, \ldots, c_K$ are free parameters with priors $c_k \sim \mathcal{N}(0, \sigma_c)$. The default is $K = 0$, i.e. calibration is disabled and the predicted spectrum is returned unmodified; $K = 3$ with $\sigma_c = 0.1$ is the recommended configuration when continuum systematics are expected, and both $K$ and $\sigma_c$ are configurable via `Parameters`. The model spectrum is $f_{\rm obs}(\lambda) = C(\lambda) \cdot f_{\rm model}(\lambda)$.

(app-ew-conventions)=

## Equivalent-Width Conventions

Three equivalent-width (EW) measures differ in sign and in the continuum they subtract. They agree only on a flat continuum.

| Implementation | Sign | Continuum |
|---|---|---|
| `SpectralIndexDef` with `index_type="EW"` (Lick form) | absorption positive: $W\,(F_{\rm cont} - F_{\rm line})/F_{\rm cont}$ over the feature width $W$ | mean of the two sideband mean fluxes |
| `equivalent_width` (analysis diagnostics) | emission positive | mean flux of two symmetric sidebands |
| CIGALE `restframe_parameters` (`EW`) | emission positive in the returned value | linear, interpolated between the centers of the two sidebands |

: Equivalent-width conventions.

**Which to use.** Measure absorption features with `SpectralIndexDef` (`index_type="EW"`), whose value is absorption-positive in the Lick convention. Measure emission lines with `equivalent_width` in `tengri.analysis.diagnostics.spectral`, whose value is emission-positive. Do not place both kinds of value in one table without flipping the sign of one of them. To compare with CIGALE, flip the sign of the `SpectralIndexDef` value, measure on $L_\lambda$, and use the same windows.

## Joint Fitting

Photometry and spectroscopy can be fit simultaneously by concatenating their data vectors and noise vectors. Each data type uses its own forward model (Equations {eq}`eq-photometry` and {eq}`eq-chebyshev`) but shares the same physical parameters.

## References

Johnson, Benjamin D. 2021. *bd-j/sedpy: sedpy v0.2.0*. Version v0.2.0. Zenodo. <https://doi.org/10.5281/zenodo.4582723>.
