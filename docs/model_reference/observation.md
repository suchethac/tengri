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

The effective LSF subtracts the SSP library resolution in quadrature: $$\sigma_{\rm eff}(\lambda) = \sqrt{\sigma_{\rm inst}(\lambda)^2 - \sigma_{\rm lib}^2},$$ where $\sigma_{\rm inst} = c/(2.355\, R(\lambda))$ in km s$^{-1}$. For constant $R$ (e.g., a grating), a single FFT convolution suffices. For wavelength-dependent $R$ (e.g., JWST NIRSpec PRISM, $R \approx 30$--$330$), the wavelength range is split into $\mathord{\sim}16$ segments of constant width and the segment results are blended between neighboring segments; for $R$ rising from 1000 to 3000 across the spectrum the result is within $1.5\times10^{-3}$ of the peak of a direct convolution.

#### Order of the stages and the spectrum lookup table.

The model is loaded onto a uniform ln-lambda lattice (15 km/s cells) as exact cell means of $\lambda L_\nu$, and the spectrum is built there in three stages: (1) the stellar piece is broadened by $\sigma_v$; (2) the IGM transmission multiplies it; (3) the instrument kernel is applied, with width $\sqrt{\sigma_{\rm inst}^2 s^2 - \sigma_{\rm lib}^2}$ for the stellar piece and $\sigma_{\rm inst}\, s$ for the nebular piece ($s$ is `lsf_scale`). The pixels are then read at their centers (point-sampled) or as the mean between the pixel edges (flux-conserving). `approx=SpectrumPrecomp()` stores the SSP templates as the same cell means and ends in the same kernel and readout; with a fixed $\sigma_v$ the templates are broadened once at build, for a fixed or a free redshift. The table applies dust after the velocity kernel and the exact path before it, which differ only where a dust law has a step (4.5e-4 of peak at the 0.63 micron join of the Calzetti branches at R = 2000 and $\sigma_v$ = 150 km/s). `approx="auto"` selects the table when it can serve the pixels, $\sigma_v$ is fixed, no dust-law step lies in the spectrum's rest range and no IGM acts blueward of rest Lyman-alpha; otherwise it keeps the spectrum channel exact and the precompute report states the reason. A banded resolution matrix, point-sampled pixels with a kernel narrower than 20 km/s, and a redshift outside the range the table was built for are not carried by the table and fall back to the exact path.

#### Chebyshev calibration polynomial.

A multiplicative polynomial absorbs flux-calibration uncertainties (Johnson 2021): $$C(\lambda) = \sum_{k=0}^{K} c_k\, T_k(u), \quad
u \equiv \frac{2\lambda - \lambda_{\min} - \lambda_{\max}}{\lambda_{\max} - \lambda_{\min}},

$$ (eq-chebyshev)
 where $T_k$ are Chebyshev polynomials of the first kind, $c_0 = 1$ (fixed), and $c_1, \ldots, c_K$ are free parameters with priors $c_k \sim \mathcal{N}(0, \sigma_c)$. The polynomial is applied only when the observation asks for it, with `Spectroscopy(calibration=PolynomialCalibration(order=K, prior_sigma=sigma_c))`. Neither `order` nor `prior_sigma` has a default: state how well the flux calibration of the spectrum is known. With `marginalize=True` the coefficients are integrated out analytically instead of being sampled as `cal_c1` to `cal_cK`. The model spectrum is $f_{\rm obs}(\lambda) = C(\lambda) \cdot f_{\rm model}(\lambda)$.

#### Photometric zero points.

The calibration of each band is uncertain too. `Photometry.from_names(..., calibration=ZeroPoints(prior_sigma=...))` multiplies the model flux of band $b$ by its own factor: $$f_b = (1 + e_b)\, f_{{\rm model},b}, \quad e_b \sim \mathcal{N}(0, \sigma_b^2).$$ The width $\sigma_b$ (`prior_sigma`) has no default: give one number, or one per band. The offsets are sampled as `phot_zp_offset_<filter>`, or integrated out with `marginalize=True`, which is exact for Gaussian flux errors. Each fitted object has its own offsets; an offset shared by all galaxies of a survey is not described. An offset common to all bands cannot be told apart from a change in stellar mass, so the uncertainty of the mass grows with `prior_sigma`.

(app-ew-conventions)=

## Equivalent-Width Conventions

Three implementations of an equivalent width (EW) coexist. They differ in sign and in the continuum they subtract:

| Implementation | Sign | Continuum |
|---|---|---|
| `SpectralIndexDef` with `index_type="EW"` (Lick form) | absorption positive: $W\,(F_{\rm cont} - F_{\rm line})/F_{\rm cont}$ over the feature width $W$ | mean of the two sideband mean fluxes |
| `equivalent_width` (analysis diagnostics) | emission positive | mean flux of two symmetric sidebands |
| CIGALE `restframe_parameters` (`EW`) | emission positive in the returned value (its parameter help states the opposite) | linear, interpolated between the centers of the two sidebands |

: Equivalent-width conventions.

The three agree only on a flat continuum. For a Gaussian emission line ($\sigma = 1.5\,$Å, unit amplitude, at 6563 Å) on a continuum $L_\lambda \propto \lambda^{-4}$ the analytic EW is 3.76 Å. Measured on the $L_\lambda$ array with sidebands 6500–6525 Å and 6610–6635 Å and the feature window 6535–6600 Å, CIGALE returns 3.73 Å and `SpectralIndexDef` $-3.73$ Å; `equivalent_width` with a line window of $\pm 20\,$Å and sidebands 50 Å wide returns 3.74 Å (3.75 Å and 3.70 Å for sidebands 20 Å and 100 Å wide). `SpectralIndexDef` takes ratios of window means of the array it is given, and the forward model passes $L_\nu$: on the $L_\nu$ array the same line gives $-3.75$ Å. On a continuum that is flat in $L_\lambda$ CIGALE and `equivalent_width` give 3.76 Å (`equivalent_width` converts its input to $f_\lambda$; on a continuum flat in $L_\nu$ it gives 3.75 Å), and `SpectralIndexDef` gives $-3.76$ Å on a continuum that is flat in the unit of the array it is given. The mean-of-sidebands continuum equals the linear one at the center of the line window only when the two sidebands are symmetric about it. To compare with CIGALE, flip the sign of the `SpectralIndexDef` value, measure on $L_\lambda$ and use the same windows.

**Which to use.** Measure absorption features with `SpectralIndexDef` (`index_type="EW"`), whose value is absorption-positive in the Lick convention. Measure emission lines with `equivalent_width` in `tengri.analysis.diagnostics.spectral`, whose value is emission-positive. Do not place both kinds of value in one table without flipping the sign of one of them.

(app-joint-fitting)=

## Joint Fitting

Photometry and spectroscopy can be fit simultaneously by concatenating their data vectors and noise vectors. Each data type uses its own forward model (Equations {eq}`eq-photometry` and {eq}`eq-chebyshev`) but shares the same physical parameters.

## References

Johnson, Benjamin D. 2021. *bd-j/sedpy: sedpy v0.2.0*. Version v0.2.0. Zenodo. <https://doi.org/10.5281/zenodo.4582723>.
