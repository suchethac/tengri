(app-sps-details)=

# Stellar Population Synthesis

tengri uses DSPS (Hearin et al. 2023) as its differentiable SPS engine. This page covers the SSP template format ({ref}`app-sps-templates`), the five CSP integration modes ({ref}`app-sps-csp`), the photometric integration and its accuracy ({ref}`app-sps-precompute`), and the surviving mass fraction ({ref}`app-sps-mass-remaining`). Metallicity interpolation and chemical evolution are covered in Appendix {ref}`app-met-details`; $\alpha$-element enhancement in Appendix {ref}`app-alpha-details`.

(app-sps-templates)=

## SSP Template Structure

Each SSP library is stored as a three-dimensional flux tensor $\mathbf{F} \in \mathbb{R}^{n_Z \times n_{\rm age} \times n_\lambda}$ in units of $L_\odot\,\mathrm{Hz}^{-1}\,M_\odot^{-1}$, loaded from an HDF5 file in the DSPS format (Hearin et al. 2023). The three axes are:

- **Metallicity grid** $\{Z_i\}_{i=1}^{n_Z}$ in $\log_{10}(Z/Z_\odot)$, typically 4--22 points depending on the library;

- **Age grid** $\{t_j\}_{j=1}^{n_{\rm age}}$ in $\log_{10}(t_{\rm age}/\mathrm{Gyr})$, logarithmically spaced from ${\sim}1\,\mathrm{Myr}$ to $t_{\rm Hubble}$ (typically 94--188 points);

- **Wavelength grid** $\{\lambda_k\}_{k=1}^{n_\lambda}$ in Å (rest-frame), from ${\sim}100$ Å to ${\sim}2\,\mu$m (typically 1200--5000 points).

Each file also carries a surviving mass fraction array $f_{\rm surv}(Z, t_{\rm age})$ of shape $(n_Z, n_{\rm age})$ and, optionally, a wavelength-integrated bolometric luminosity array for energy-balance dust emission. tengri supports templates from Bruzual and Charlot (2003) (BC03), BPASS (Eldridge et al. 2017; the shipped grid is ProSpect's repackaging of BPASS v2.2.1 binary populations with the `imf_chab300` IMF, and its surviving mass is not available from BPASS's own outputs, so it loads only with `mass_remaining="dsps_fit"`), FSPS (Conroy et al. 2009; Conroy and Gunn 2010), and ProGeny (Bellstedt and Robotham 2024). The IMF is encoded entirely in the templates; switching from Chabrier (2003) to Kroupa or Salpeter requires loading a different SSP file with no code changes.

(app-sps-csp)=

## CSP Integration Schemes

The composite stellar population (CSP) flux is the convolution of the SFH with the SSP template library: $$F_\nu(\lambda) = \int_0^{t_{\rm obs}} \mathrm{SFR}(t)\,
S_\nu(\lambda,\,t,\,Z)\,dt,

$$ (eq-csp-integral)
 where $S_\nu$ is the SSP spectrum (in $L_\odot\,\mathrm{Hz}^{-1}\,M_\odot^{-1}$), $t$ is lookback time, and $Z$ is the stellar metallicity interpolated as described in {ref}`app-sps-metallicity`. Both $\mathrm{SFR}(t)$ and $S_\nu(t)$ are known only on the discrete age grid $\{t_j\}_{j=0}^{N-1}$, so the integral is approximated numerically. tengri provides five integration modes, selected with the model flag `csp_integration`. The default is `dsps_native`; the other four are for comparison and specialized use.

#### DSPS native (`dsps_native`).

This is the recommended mode. It delegates both age integration and metallicity marginalization to the dsps library (Hearin et al. 2023).

The SFH is integrated on *cosmic* time $t_{\rm cosmic}$ (not lookback time), which avoids the endpoint half-width ambiguity of the trapezoidal lookback-time schemes. The metallicity distribution at each age is a lognormal (Gaussian in $\log_{10}Z$) with scatter $\sigma_{\log Z}$ (default 0.2 dex), following the Prospector convention (Johnson 2021): $$P(\log_{10}Z) \propto
  \exp\!\left[-\frac{(\log_{10}Z - \mu_Z)^2}{2\sigma_{\log Z}^2}\right],

$$ (eq-lognormal-mdf)
 where $\mu_Z = \log_{10}Z_{\rm gal}$ is the mean galaxy metallicity. DSPS evaluates this integral with the triweight kernel ({ref}`app-sps-metallicity`; Hearin et al. 2023, Eq. 10), giving the metallicity-weighted SSP flux $\bar{S}_\nu(\lambda, t)$ at each age together with the age weights. The age weights are normalized (sum $= 1$) and then scaled to absolute mass by $M_{\star} = \int \mathrm{SFR}\,dt$.

#### DSPS met-table (`dsps_met_table`).

This mode extends `dsps_native` to a *time-evolving* metallicity $Z(t)$, replacing the single-$\mu_Z$ lognormal with a per-age metallicity table $\{\log_{10}Z(t_j)\}$. The weight tensor has shape $(n_{\rm met}, n_{\rm age})$: $$w_{mj} = P\!\left(\log_{10}Z_m \mid \log_{10}Z(t_j),\,\sigma_{\log Z}\right)
          \cdot w_j^{\rm age},

$$ (eq-dsps-met-table)
 where $P(\cdot|\mu,\sigma)$ is the lognormal kernel evaluated at SSP metallicity grid point $m$, $w_j^{\rm age}$ is the normalized age weight, and $\sigma_{\log Z}$ (default 0.2 dex) is the intrinsic scatter applied at each age independently. The metallicity-marginalized SSP flux at each age is $$\bar{S}_\nu(\lambda, t_j)
  = \sum_m \tilde{w}_{mj}\, S_\nu(\lambda, Z_m, t_j),

$$ (eq-dsps-met-table-flux)
 where $\tilde{w}_{mj} = w_{mj} / \sum_m w_{mj}$. The main use is chemical evolution: a closed-box or leaky-box model (Bellstedt et al. 2021) supplies $Z(t)$ from an initial and a final metallicity. With constant metallicity, this mode reduces exactly to `dsps_native` up to floating-point rounding.

#### Trapezoidal (`trapz`).

The integrand is held constant within each bin at its grid-point value, yielding mass weights $$w_j = \mathrm{SFR}(t_j)\,\Delta t_j,

$$ (eq-csp-trapz)
 where $\Delta t_0 = (t_1 - t_0)/2$, $\Delta t_j = (t_{j+1} - t_{j-1})/2$ for $0 < j < N-1$, and $\Delta t_{N-1} = (t_{N-1} - t_{N-2})/2$.

#### Log-spaced trapezoidal (`log_trapz`).

Substituting $u = \log_{10}(t)$ transforms the Jacobian as $dt = t\ln(10)\,du$, giving $$w_j = \mathrm{SFR}(t_j)\,t_j\,\ln(10)\,\Delta(\log_{10} t_j),

$$ (eq-csp-logtrapz)
 where $\Delta(\log_{10} t_j)$ are half-widths in log-age. For the exponentially sampled grids used by FSPS and DSPS, this scheme has smaller quadrature error than `trapz`.

#### Log-linear interpolation (`log_interp`).

Following Johnson (2021) Appendix B, the SSP spectrum is taken to vary linearly in $u = \log_{10}(t)$ between adjacent grid points, with hat functions $$\begin{aligned}
a_j(t) &= \frac{\log_{10} t_{j+1} - \log_{10} t}%
               {\log_{10} t_{j+1} - \log_{10} t_j}, \\
b_{j+1}(t) &= 1 - a_j(t),
\end{aligned}

$$ (eq-hat-a)
 so that $S_\nu(t) \approx a_j(t)\,S_\nu(t_j) + b_{j+1}(t)\,S_\nu(t_{j+1})$. The CSP flux then becomes $F_\nu(\lambda) = \sum_j m_j\,S_\nu(\lambda,t_j)$, with $$\begin{aligned}
m_j = {} & \int_{t_{j-1}}^{t_j} \mathrm{SFR}(t)\,b_j(t)\,dt \nonumber \\
    & + \int_{t_j}^{t_{j+1}} \mathrm{SFR}(t)\,a_j(t)\,dt.
\end{aligned}

$$ (eq-csp-loginterp-weights)
 The SFR is linearly interpolated between adjacent grid values within each interval.

(app-sps-precompute)=

## Photometric Integration

The AB mean flux density in filter $b$ is $$f_b = \frac{\int F_\nu(\lambda)\,T_b(\lambda)\,w(\lambda)\,d\lambda}
             {\int T_b(\lambda)\,w(\lambda)\,d\lambda},

$$ (eq-bandpass-flux)
 where $T_b(\lambda)$ is the filter transmission curve and $w(\lambda)$ is the bandpass weight set by the convention. The default is the photon-counting (Bessell) convention, $w(\lambda)=1/\lambda$, which is the standard photon-counting AB mean (Hogg et al. 2002, Eq. 5) used by fsps (Conroy and Wechsler 2009) and dsps (Hearin et al. 2023). Here $F_\nu$ is in $L_\odot\,{\rm Hz^{-1}}$ relative to $AB_0 = 1.13492\times
10^{-13}\,L_\odot\,{\rm Hz^{-1}}$ (Oke and Gunn 1983). tengri also supports the energy convention $w(\lambda)=1/\lambda^2$, which reproduces cigale (Boquien et al. 2019); the two differ by $5$--$40$ mmag for non-flat SEDs.

#### Default: sub-band quadrature.

The SSP flux is integrated once per filter on the wavelength grid, and the dust screen is evaluated at a few nodes per band instead of at a single effective wavelength. Each filter is split into $K=5$ sub-bands of equal filter weight. For each SSP template $(Z_i, t_j)$, the flux restricted to a sub-band and the template's own flux-weighted centroid there are precomputed. The band flux is then $$f_b \approx \sum_{ij} w_{ij} \sum_{k=1}^{K}
    \Phi_{ijbk}\;
    A_{\rm diff}\!\bigl(\lambda^{\star}_{ijbk}\bigr)\,
    A_{\rm bc}\!\bigl(\lambda^{\star}_{ijbk}\bigr)^{y_j} ,

$$ (eq-subband-flux)
 where $\Phi_{ijbk}$ is the filter integral of the SSP flux over sub-band $k$ (normalized as in {eq}`eq-bandpass-flux`), $\lambda^{\star}_{ijbk}$ is the flux-weighted centroid of that sub-band, $w_{ij}$ are the CSP mass weights ({ref}`app-sfh-library`), $A_{\rm diff}$ and $A_{\rm bc}$ are the diffuse and birth-cloud transmissions of the Charlot and Fall (2000) screen, and $y_j \in [0,1]$ is the smooth young-star indicator of age bin $j$. The result is exact when the dust screen is constant across each sub-band.

#### Accuracy.

The single-wavelength dust approximation, $f_b \approx A(\lambda_{\rm eff,b})\sum_{ij}w_{ij}\Phi_{ijb}$ at the transmission-weighted effective wavelength, is the method of Zacharegkas et al. (2025) and of cigale (Boquien et al. 2019). It is exact for a constant attenuation across the bandpass, but pulling $A$ out of the integral neglects the covariance of $F_\nu^{\rm SSP}$ and $A$ within the filter: $$\langle F_\nu A \rangle_b
  = \langle F_\nu\rangle_b\, \langle A\rangle_b
  + \operatorname{Cov}_b(F_\nu, A).

$$ (eq-factorization-error)
 For a $\lambda^{-2}$ SSP with Charlot--Fall dust ($\tau_{\rm BC}=1$, $n=-0.7$), this term reaches $1.1\%$ in SDSS $g$. The sub-band quadrature captures it. At $K=5$, measured against the exact path with the `star_forming_photometry` recipe and the default SSP at a fixed redshift, the worst of SDSS $ugriz$ and 2MASS $JHK_s$ over three prior draws differs by $5.4\times10^{-4}$ at $z=0.01$, $1.5\times10^{-4}$ at $z=0.5$ and $4.1\times10^{-4}$ at $z=2$. Heavy attenuation is the exception: $7.5\times10^{-3}$ in GALEX NUV at $z=0.01$ with `tau_diff` $=4$.

Table {ref}`1 <tab-subband-convergence>` gives the worst-case per-band error against the exact path over $z\le1$ and dust optical depth $\tau\le2$. These values come from a previous default SSP grid and were not re-measured on the current one. At $K=5$ the worst rest-UV band is below ${\sim}0.6\%$, where the single-wavelength approximation reads GALEX FUV $+45\%$ high at $z=0.05$ and $+215\%$ at $z=1$.

(tab-subband-convergence)=

| $K$ (sub-bands) | Worst-band error |
|----------------:|-----------------:|
|               1 |             8.7% |
|               3 |             1.4% |
|               5 |             0.6% |
|               8 |             0.3% |

: Convergence of the sub-band quadrature. Worst-case per-band relative photometry error versus the exact wavelength-grid path, over $z\le1$ and dust optical depth $\tau\le2$; the worst band is GALEX FUV, where the attenuation curve is steepest across the bandpass. $K=1$ is the single-wavelength approximation.

#### Additive components and IGM absorption.

Additive emitters (dust infrared re-emission, radio, X-ray and AGN) are sums of terms $L_\nu(\lambda) = \sum_k A_k(\boldsymbol{\theta})\, S_k(\lambda)$ with fixed shapes $S_k$. By linearity, their band flux is $f_b = \sum_k A_k(\boldsymbol{\theta})\, R_{kb}$, where $R_{kb}$ is the filter response of each shape. This is exact, so no quadrature approximation enters. Only the stellar and nebular continuum need the multiplicative dust screen above.

The mean Inoue et al. (2014) IGM transmission $T_{\rm IGM}(\lambda_{\rm obs}, z)$ has no free parameters and is applied at every redshift in the $z=0$--$8$ range tested, including the Lyman-series features. It must be applied inside the band integral: band-averaging it alone forms $\langle F_\nu\rangle_b\,\langle T_{\rm IGM}\rangle_b$ where the flux requires $\langle F_\nu\,T_{\rm IGM}\rangle_b$. The two differ by $\operatorname{Cov}_b(F_\nu, T_{\rm IGM})$, which reaches ${\approx}-9.5\%$ in GALEX FUV at $z\approx0.8$. Absorption models that read free parameters (patchy reionization, discrete DLAs; Appendix {ref}`app-igm-details`) are evaluated per call.

#### Free redshift.

With a free redshift, the photometric tables are built on a uniform grid of $n_z$ redshifts (default $100$) and interpolated at the current $z$ with the $C^2$-continuous triweight kernel of {ref}`app-sps-metallicity`. At $n_z=100$ on $z\in[0.01,3]$ the maximum interpolation error is $<\!0.05\%$ for smooth spectra.

#### Selecting the path.

Precomputation is selected at model construction with the `approx` argument. `approx=None` gives the exact wavelength-grid path, the reference that every table is checked against. `WavePrecomp`, `SpectrumPrecomp` and `FeaturePrecomp` (singly or in combination) build the corresponding tables. Fitters resolve `approx="auto"` to the table that matches the data; pass `approx=None` to a fitter to force the exact path. For rest-UV-critical high-redshift work, use the exact path. On a mock generated with the exact model, the tabulated photometry recovers MAP parameters to $0.002$ per parameter at $z=0.05$, so it is recovery-unbiased for low-redshift catalogs.

(app-sps-mass-remaining)=

## Mass-Remaining Fraction

When the SSP file contains the surviving mass fraction $f_{\rm surv}(Z, t_{\rm age})$, the surviving stellar mass is $$M_{\star,\rm surv} = \sum_j w_j \cdot f_{\rm surv}(Z, t_j),$$ where $w_j$ are the CSP mass weights ({ref}`app-sfh-library`). This accounts for mass loss from stellar winds, supernovae, and remnant formation, and depends on the assumed IMF and isochrone library.

## References


Bellstedt, Sabine, and Aaron S. G. Robotham. 2024. "ProGeny II: the impact of libraries and model configurations on inferred galaxy properties in SED fitting." *arXiv e-Prints*, arXiv:2410.17698. <https://doi.org/10.48550/arXiv.2410.17698>.

Bellstedt, Sabine, Aaron S. G. Robotham, Simon P. Driver, et al. 2021. "Galaxy and mass assembly (GAMA): the inferred mass-metallicity relation from z = 0 to 3.5 via forensic SED fitting." 503 (3): 3309--25. <https://doi.org/10.1093/mnras/stab550>.

Boquien, M., D. Burgarella, Y. Roehlly, et al. 2019. "CIGALE: a python Code Investigating GALaxy Emission." 622 (February): A103. <https://doi.org/10.1051/0004-6361/201834156>.

Bruzual, G., and S. Charlot. 2003. "Stellar population synthesis at the resolution of 2003." 344 (4): 1000--1028. <https://doi.org/10.1046/j.1365-8711.2003.06897.x>.

Chabrier, Gilles. 2003. "Galactic Stellar and Substellar Initial Mass Function." 115 (809): 763--95. <https://doi.org/10.1086/376392>.

Charlot, Stéphane, and S. Michael Fall. 2000. "A Simple Model for the Absorption of Starlight by Dust in Galaxies." 539 (2): 718--31. <https://doi.org/10.1086/309250>.

Conroy, Charlie, and James E. Gunn. 2010. "The Propagation of Uncertainties in Stellar Population Synthesis Modeling. III. Model Calibration, Comparison, and Evaluation." 712 (2): 833--57. <https://doi.org/10.1088/0004-637X/712/2/833>.

Conroy, Charlie, James E. Gunn, and Martin White. 2009. "The Propagation of Uncertainties in Stellar Population Synthesis Modeling. I. The Relevance of Uncertain Aspects of Stellar Evolution and the Initial Mass Function to the Derived Physical Properties of Galaxies." 699 (1): 486--506. <https://doi.org/10.1088/0004-637X/699/1/486>.

Conroy, Charlie, and Risa H. Wechsler. 2009. "Connecting Galaxies, Halos, and Star Formation Rates Across Cosmic Time." 696 (1): 620--35. <https://doi.org/10.1088/0004-637X/696/1/620>.

Eldridge, J. J., E. R. Stanway, L. Xiao, et al. 2017. "Binary Population and Spectral Synthesis Version 2.1: Construction, Observational Verification, and New Results." 34: e058. <https://doi.org/10.1017/pasa.2017.51>.

Hearin, Andrew P., Jonás Chaves-Montero, Alex Alarcon, Matthew R. Becker, and Andrew Benson. 2023. "DSPS: Differentiable stellar population synthesis." 521 (2): 1741--56. <https://doi.org/10.1093/mnras/stad456>.

Hogg, David W., Ivan K. Baldry, Michael R. Blanton, and Daniel J. Eisenstein. 2002. "The K correction." *arXiv e-Prints*, astro--ph/0210394. <https://doi.org/10.48550/arXiv.astro-ph/0210394>.

Inoue, Akio K., Ikkoh Shimizu, Ikuru Iwata, and Masayuki Tanaka. 2014. "An updated analytic model for attenuation by the intergalactic medium." 442 (2): 1805--20. <https://doi.org/10.1093/mnras/stu936>.

Johnson, Benjamin D., Joel Leja, Charlie Conroy, and John R. Speagle. 2021. "Stellar Population Inference with Prospector." *The Astrophysical Journal Supplement Series* 254: 22. <https://doi.org/10.3847/1538-4365/abef67>.

Oke, J. B., and J. E. Gunn. 1983. "Secondary standard stars for absolute spectrophotometry." 266 (March): 713--17. <https://doi.org/10.1086/160817>.

Zacharegkas, Georgios, Andrew Hearin, and Andrew Benson. 2025. "Bayesian Posteriors with Stellar Population Synthesis on GPUs." *The Open Journal of Astrophysics* 8 (December). <https://doi.org/10.33232/001c.151255>.
