(app-nebular-details)=

# Nebular Emission

Nebular emission arises from gas photoionized by hot stars (in HII regions) or by the AGN accretion disc (in the narrow-line region). tengri provides three stellar nebular backends: `BakedIn`, `CloudyGrid`, and the Cue neural emulator ({ref}`app-cue-details`), plus the CB19 grid ({ref}`app-cb19-details`). The diffuse ionized gas mixing component is set by a mixing fraction, and shock emission ({ref}`app-shock-details`) is a separate additive component that composes with any of them. AGN-ionized nebular emission is described in {ref}`app-agn-nebular`. All backends are selected at model construction and share one interface.

## Ionizing Photon Rate

All nebular models require the hydrogen-ionizing photon production rate $Q_{\rm H}$, computed from the composite stellar population (CSP) spectrum: $$Q_{\rm H} = \int_0^{912\,\text{\AA}} \frac{L_\nu}{h\nu}\, d\nu,

$$ (eq-qh)
 where $L_\nu$ is the CSP luminosity density. $Q_{\rm H}$ is computed for each SSP age bin and metallicity.

## Emission-Line Physics

Line luminosities assume Case B recombination at $T_e = 10^4$ K, with $\alpha_B = 2.58\times10^{-13}\,\mathrm{cm^3\,s^{-1}}$ (Osterbrock and Ferland 2006). The Case B cascade sets every Balmer and Lyman line relative to the ionizing photon rate.

The escape parameter `neb_fesc` multiplies the line and continuum amplitudes by one common factor, $k = (1 - f_{\rm esc} - f_{\rm dust})\,/\,[1 + 0.597\,(f_{\rm esc} + f_{\rm dust})]$, where $f_{\rm dust}$ is `neb_fdust_frac` $\times\,(1 - f_{\rm esc})$. Because the factor is shared, `neb_fesc` leaves line ratios unchanged. A Balmer decrement that is not Case B, as expected for density-bounded gas, cannot be produced by `neb_fesc`. For such gas, treat `dust_tau_bc` as covarying with the nebular escape parameters when you interpret a fit.

The stellar metallicity `met` and the gas-phase metallicity `neb={'logZ_gas': ...}` are independent. `met` selects the stellar templates; `logZ_gas` sets the metallicity of the emitting gas. Set both when they differ.

## BakedIn Backend

When the SSP templates already include nebular emission (for example FSPS "wNE" files with fixed $\log U$ and $\log Z_{\rm gas}$), the `BakedIn` backend adds nothing: the emission is already in the SSP flux. This is the default when no CLOUDY grid is specified.

## CloudyGrid Backend

The `CloudyGrid` backend uses precomputed CLOUDY photoionization grids (Byler et al. 2017) and computes nebular emission as a function of two free parameters: ionization parameter $\log U$ and gas metallicity $\log Z_{\rm gas}$. The grid has dimensions $(n_{\rm met}, n_{\rm age}, n_{\log U})$ for both emission lines and nebular continuum. Line luminosities are in $L_\odot\, Q_{\rm H}^{-1}$ and continuum in $L_\odot\,{\rm Hz}^{-1}\, Q_{\rm H}^{-1}$.

For a CSP with mass weights $w_j$ at SSP ages $t_j$: $$\begin{aligned}
L_{\rm line} = {} & (1 - f_{\rm esc}) \sum_{j} w_j \, Q_{\rm H}(Z, t_j) \nonumber \\
  & \times \ell_{\rm grid}(\log Z_{\rm gas}, \log t_j, \log U),
\end{aligned}$$ where $\ell_{\rm grid}$ is the grid luminosity per $Q_{\rm H}$ and $f_{\rm esc}$ is the ionizing photon escape fraction. The default interpolant is the shape-preserving monotone cubic of Fritsch and Carlson (1980), applied to $\log_{10}\ell_{\rm grid}$ over the three log axes. It returns the tabulated value at every node and does not overshoot between nodes. The lookup clamps to the tabulated hull on each axis. `grid_interp="linear"` selects trilinear interpolation, and `grid_interp="triweight"` selects the smoothing kernel. Only young SSP bins ($\log_{10}(t_{\rm age}/{\rm yr}) < 8.0$) contribute.

Ly-$\alpha$ ($\lambda = 1215.67$ Å) receives a separate escape fraction $f_{\rm esc,Ly\alpha}$ to account for resonant scattering: $$L_{\rm Ly\alpha} \to L_{\rm Ly\alpha} \cdot \frac{1 - f_{\rm esc,Ly\alpha}}{1 - f_{\rm esc}}.$$

### Long-wavelength continuum

The CLOUDY grids and the Cue continuum end at 1 cm. Beyond that, the continuum is extended as optically thin thermal free-free emission, $L_\nu \propto \nu^{-0.1}$, anchored at the last tabulated node. Optically thin bremsstrahlung has this index. A model with the Cue backend and no radio block extends to 1 m. With a radio block, the tail runs to the radio grid end (3$\times10^{11}$ Å).

(app-cue-details)=

## Cue Neural Emulator

The `Cue` backend (Li et al. 2025) is a neural emulator trained on $2\times10^6$ CLOUDY v22.00 photoionization simulations. It predicts line and continuum luminosities per ionizing photon from the gas parameters and the shape of the ionizing spectrum. It is differentiable with respect to all of its input parameters.

Unlike the CloudyGrid backend, which requires a grid tied to specific stellar population models, Cue accepts an *arbitrary* ionizing spectrum parameterized as a 4-segment piecewise power law below the Lyman limit. The same emulator therefore covers stellar populations, AGN, post-AGB stars, Pop III stars, and composite sources.

Each nebular line luminosity is exactly linear in $Q_{\rm H}$ and independent of the shape of the star formation history: $$L_{\rm line} = Q_{\rm H}\,\ell(\boldsymbol{\theta}_{\rm ion}, Z),

$$ (eq-line-per-qh)
 where $\ell$ \[erg s$^{-1}$ per photon s$^{-1}$\] is the per-photon line luminosity, a function of the gas ionization parameters $\boldsymbol{\theta}_{\rm ion}$ (ionization parameter, gas metallicity, escape fraction) and the stellar metallicity $Z$. The SFH enters lines only through the scalar $Q_{\rm H}$. The observed line flux is $$F_{\rm line} = \frac{Q_{\rm H}\,\ell(\boldsymbol{\theta}_{\rm ion}, Z)}{4\pi\,d_L(z)^2},

$$ (eq-line-reconstruct)
 and $\ell$ does not depend on distance, so it is valid at any redshift.

#### Ionizing spectrum parameterization.

The ionizing spectrum below 912 Å is decomposed at four ionization edges into piecewise power-law segments: $$F_\nu = A_k\,\lambda^{\alpha_k}, \quad k = 1,\ldots,4,

$$ (eq-cue-ionspec)
 where the segment boundaries are set by key ionization potentials:

| Segment | Wavelength range | Ion edge        |
|:-------:|:-----------------|:---------------:|
|    1    | $1$--$228$ Å     | He ii (54.4 eV) |
|    2    | $228$--$353$ Å   | O ii (35.1 eV)  |
|    3    | $353$--$504$ Å   | He i (24.6 eV)  |
|    4    | $504$--$912$ Å   | H i (13.6 eV)   |

The 4 slopes $\alpha_1$--$\alpha_4$ and 3 log-integrated-flux ratios $\log(F_2/F_1)$, $\log(F_3/F_2)$, $\log(F_4/F_3)$ give 7 parameters that characterize the ionizing spectrum shape. The normalization is set by $Q_{\rm H}$. For a single power law $f_\nu \propto \nu^{\alpha_{\rm pl}}$ (as for AGN; {ref}`app-agn-nebular`), all four segments share the slope $-\alpha_{\rm pl}$ in wavelength space. For a stellar population, the 7 parameters are fitted to the SSP ionizing spectrum, preserving both its shape and $Q_{\rm H}$.

#### Gas parameters.

- $\log U$: ionization parameter at the illuminated face of the cloud, at $R = 10^{19}$ cm. The default is $-3$ and the free prior is $\log U \in [-5, 0]$. Cue was trained on $\log U \in [-4, -1]$; values outside it are held at the range edge by a straight-through clamp, and the derived outputs `neb_logU_clamped` and `neb_dig_clamped_frac` report how often this happened.
- $\log n_{\rm H} \in [1, 4]$: hydrogen number density ($\mathrm{cm}^{-3}$).
- $\log({\rm O/H})/({\rm O/H})_\odot \in [-2.2, +0.5]$: oxygen abundance. All metals except C and N scale with O.
- $({\rm C/O})/({\rm C/O})_\odot \in [0.1, 5.4]$: carbon-to-oxygen ratio, a *free* parameter.
- $({\rm N/O})/({\rm N/O})_\odot \in [0.1, 5.4]$: nitrogen-to-oxygen ratio, also *free*.

Free C/O and N/O distinguish Cue from CLOUDY grids such as those of Gutkin et al. (2016) and Feltre et al. (2016), which tie nitrogen to oxygen through a fixed relation. This matters for BPT line ratios (Baldwin et al. 1981), where [N II]/H$\alpha$ depends sensitively on N/O.

#### Accuracy.

Hydrogen recombination lines are predicted to $<1\%$ accuracy. Of lines contributing more than 1% of the total line flux, 93% agree with CLOUDY to better than 5%. Three high-ionization lines ([Ne IV] $\lambda 4720$, [Ar IV] $\lambda 7331$, [S IV] $10.5\,\mu$m) have errors of about 20%, because they depend on the hardest ionizing photons (Li et al. 2025).

#### Which stellar ages are counted.

In the default mode, $Q_{\rm H}$ and the ionizing-spectrum shape are combined over every SSP age bin, weighted by the population's mass. Old bins (post-AGB and extreme horizontal-branch stars) therefore contribute, and a quiescent galaxy has nebular emission at about the case-B H$\alpha$ per ionizing photon. To count only ages below 100 Myr, set `neb={'type': 'cue', 'lyc_max_age_yr': 1e8}`. Cue's forbidden-line ratios for post-AGB ionizing shapes are not validated against CLOUDY.

The stellar SED must give up the Lyman-continuum photons of every age that Cue re-emits. When Cue counts every age, the dust key `lyc_reprocessed_by` defaults to `'all'`. With a finite `lyc_max_age_yr`, set `lyc_max_age_yr` at or below `t_birth_yr` to use `'young'`. The other combinations are refused, because they either re-emit energy twice or remove it without re-emitting it.

(app-cb19-details)=

## CB19 Grid Backend

The `CB19` backend uses a CLOUDY c17.01 photoionization grid from the 3MdB_17 database. The grid comprises 2,358,330 models with C&B 2019 SSP and continuous star-formation ionizing spectra. It extends the `CloudyGrid` backend with two abundance axes: the carbon-to-oxygen ratio $\log(\mathrm{C/O})$ and a nitrogen-to-oxygen offset $\Delta(\mathrm{N/O})$.

The six-dimensional interpolation grid spans $\log(\mathrm{O/H})$, $\log t_{\rm age}$, $\log U$, $\log n_{\rm H}$, $\log(\mathrm{C/O})$, and $\Delta(\mathrm{N/O})$. A discrete axis, `HbFrac`, parametrizes matter-bounded nebulae: $$\mathrm{HbFrac}
= \frac{L_{H\beta}(\text{matter-bounded})}{L_{H\beta}(\text{radiation-bounded})},

$$ (eq-hbfrac)
 with $\mathrm{HbFrac} = 1$ the default radiation-bounded case and $f_{\rm esc,\,LyC} \approx 1 - \mathrm{HbFrac}$ for matter-bounded models.

CB19 stores line fluxes as dimensionless H$\beta$ ratios. Their conversion to $L_\odot\,Q_{\rm H}^{-1}$ uses the Case B coefficient: $$\frac{L_{H\beta}}{Q_{\rm H}}
= 4.78 \times 10^{-13}\ \mathrm{erg\,photon}^{-1}
\approx 1.249 \times 10^{-46}\ L_\odot\,\mathrm{s\,photon}^{-1},

$$ (eq-hbeta-per-qh)
 following Byler et al. (2017). The line luminosity is $$\begin{aligned}
L_{\lambda} = {} & (1 - f_{\rm esc})
    \sum_{j} w_j \, Q_{\rm H}(Z, t_j) \nonumber \\
    & \times \tilde{F}_{\lambda}(\boldsymbol{\theta}_{\rm gas})
    \cdot \frac{L_{H\beta}}{Q_{\rm H}},
\end{aligned}

$$ (eq-cb19-line-lum)
 where $\tilde{F}_\lambda(\boldsymbol{\theta}_{\rm gas})$ is the grid ratio to H$\beta$, interpolated linearly in the six gas axes.

**No nebular continuum.** The 3MdB_17 grid has no continuum output, so the CB19 backend returns zero nebular continuum. For the free--bound and two-photon continuum, stack the `CloudyGrid` or `Cue` backend alongside CB19.

**Metallicity axis.** The grid uses the CLOUDY c17.01 solar oxygen abundance $12 + \log(\mathrm{O/H})_\odot = 8.93$, whereas tengri uses absolute $\log_{10}Z$ with $\log_{10}Z_\odot = -1.848$ (Asplund et al. 2009). Assuming ${\rm O/H} \propto Z$, the conversion is $$\log(\mathrm{O/H}) = \log_{10}Z_{\rm gas} + \Delta_{\rm OH},

$$ (eq-oh-offset-cb19)
 where $\Delta_{\rm OH} = -3.07 - (-1.848) = -1.222$.

## DIG Mixing

The `DIG` option mixes HII-region emission at ionization parameter $\log U_{\rm HII}$ with diffuse ionized gas at lower ionization $\log U_{\rm DIG} = \log U_{\rm HII} + \Delta\log U$ (default $\Delta\log U = -1$ dex): $$L_{\rm neb} = (1 - f_{\rm DIG})\, L(\log U_{\rm HII}) + f_{\rm DIG}\, L(\log U_{\rm DIG}),

$$
where $f_{\rm DIG} \in [0, 1]$ is the DIG fraction. In local galaxies, 30--60% of H$\alpha$ emission comes from diffuse gas outside HII regions (Haffner et al. 2009). Ignoring it biases ionization-parameter estimates and line-ratio diagnostics.

(app-shock-details)=

## Shock Emission

The shock component adds emission lines from radiative shocks, using the MAPPINGS V 3MdBs grid (Sutherland and Dopita 2017; Alarie and Morisset 2019). Shocks matter for AGN-driven outflows, post-starburst superwinds and mergers, where fast shocks ($v_s \gtrsim 150$ km s$^{-1}$) produce line ratios above the maximum-starburst demarcation on BPT diagrams (Kewley et al. 2001, 2019).

The grid spans $v_s \in [100, 1000]$ km s$^{-1}$, eight magnetic field strengths, five abundance patterns and six pre-shock densities (Allen et al. 2008; Alarie and Morisset 2019). Shock velocity is interpolated continuously; discrete parameters snap to the nearest grid point. The absolute scale is set by the shock fraction of total H$\alpha$, and the other line luminosities follow from the MAPPINGS V ratios.

The shock is attenuated by the screen that the `dust_attenuation` group's `shock_screen` selects, mirroring `nebular_screen` for the nebular continuum and lines:

- `"diffuse"` (**default**): the diffuse-ISM screen only,
  $$L_{\rm shock}^{\rm att}(\lambda) = L_{\rm shock}(\lambda)\;
  \exp\!\bigl(-\tau_{\rm diff}\,k_{\rm diff}(\lambda)\bigr).

  $$ (eq-shock-attenuation)
  Shocked gas from an AGN outflow is not in general confined to the star-forming birth cloud, so the diffuse-only form is the default for every normalization.
- `"birth_cloud"`: both screens, $\exp\!\bigl(-(\tau_{\rm bc}\,k_{\rm bc}(\lambda) + \tau_{\rm diff}\,k_{\rm diff}(\lambda))\bigr)$. Use it when the shock is embedded in the birth cloud, for example `norm='frac'` in a compact starburst.
- `"none"` (synonym `"off"`): unattenuated.

Table {ref}`1 <tab-shock-params>` lists the parameters.

(tab-shock-params)=

| Parameter | Default | Range | Description |
|:---|:---|:---|:---|
| `shock_frac` | 0.0 | $[0, 1]$ | Fraction of total H$\alpha$ from shocks |
| `shock_velocity` | 300 km s$^{-1}$ | \[100, 1000\] km s$^{-1}$ | Shock velocity |
| `shock_log_density` | 0.0 | $[-2, 3]$ | $\log_{10}(n/\mathrm{cm}^{-3})$ |
| `shock_b_over_sqrt_n` | 1.0 | grid values | $B/\sqrt{n}$ ($\mu$G cm$^{3/2}$) |
| `shock_abundance` | `solar` | 5 choices | Pre-shock abundance pattern |
| `shock_component` | `combined` | 3 choices | `shock`, `precursor`, or `combined` |

: Shock emission parameters. `shock_frac` and `shock_velocity` are typically set free; the others are fixed by default.

## Parameter Support

A grid-backed backend interpolates over the axes of its grid, and the lookup clips outside them. A value past the edge therefore gives the edge value with zero gradient, so the parameter silently does nothing. The build applies four rules:

1. A `Fixed` value outside the backend's support is **refused** at build, naming the parameter, value, component and extent.
2. A `FREE` parameter with a registry prior **resolves to the backend's support**. The parameter summary reads `[resolved to <backend> grid: lo..hi]`.
3. An explicit prior that extends beyond the support is **refused**, naming the extent.
4. An explicit prior inside the support is unchanged.

Cue is the exception. It is an emulator, so it extrapolates past its trained range. Out-of-range values **warn** and never raise.

Gas-phase and stellar metallicity are independent. `neb={'type': 'cloudy', 'logZ_gas': FREE}` infers the gas-phase metallicity, and its prior spans the grid's `neb_logZ_gas` support whatever `met_logzsol` is.

| Backend | `neb_logU` | `neb_logZ_gas` |
|---|---|---|
| `cloudy` | [-4, -1] | [-1.98, 0.2] |
| `cb19` | [-4, -1.5] | [-3.84, -1.36] |
| `cue` | [-4, -1] (extrapolating) | [-2.2, 0.5] (extrapolating) |

`neb_logZ_gas` is $\log_{10}(Z/Z_\odot)$. The `cb19` extent is its 12+log(O/H) axis converted with the backend's solar oxygen abundance.

## Conventions Relative to CIGALE

- **Density.** CIGALE's `ne` selects one of three tabulated electron densities (10, 100 and 1000 cm$^{-3}$). tengri's density axes are hydrogen densities: `gas_logn` for `cue` and `neb_log_nH` (grid range 1 to 4) for `cb19`. The `cloudy` grid has no density axis.
- **Emission-line profile.** tengri uses a Gaussian in $\ln\lambda$ with velocity dispersion `eline_sigma_kms` $= 100$ km s$^{-1}$, which is a FWHM of about 235 km s$^{-1}$. CIGALE uses a Gaussian of FWHM `lines_width` $= 300$ km s$^{-1}$ by default.

## References

Alarie, A., and C. Morisset. 2019. "Extensive Online Shock Model Database." 55 (October): 377--94. <https://doi.org/10.22201/ia.01851101p.2019.55.02.21>.

Allen, Mark G., Brent A. Groves, Michael A. Dopita, Ralph S. Sutherland, and Lisa J. Kewley. 2008. "The MAPPINGS III Library of Fast Radiative Shock Models." 178 (1): 20--55. <https://doi.org/10.1086/589652>.

Alsing, Justin, Hiranya Peiris, Joel Leja, et al. 2020. "SPECULATOR: Emulating Stellar Population Synthesis for Fast and Accurate Galaxy Spectra and Photometry." 249 (1): 5. <https://doi.org/10.3847/1538-4365/ab917f>.

Asplund, Martin, Nicolas Grevesse, A. Jacques Sauval, and Pat Scott. 2009. "The Chemical Composition of the Sun." 47: 481--522. <https://doi.org/10.1146/annurev.astro.46.060407.145222>.

Baldwin, J. A., M. M. Phillips, and R. Terlevich. 1981. "Classification parameters for the emission-line spectra of extragalactic objects." 93 (February): 5--19. <https://doi.org/10.1086/130766>.

Byler, Nell, Julianne J. Dalcanton, Charlie Conroy, and Benjamin D. Johnson. 2017. "Nebular Continuum and Line Emission in Stellar Population Synthesis Models." 840 (1): 44. <https://doi.org/10.3847/1538-4357/aa6c66>.

Feltre, A., S. Charlot, and J. Gutkin. 2016. "Nuclear activity versus star formation: emission-line diagnostics at ultraviolet and optical wavelengths." 456 (3): 3354--74. <https://doi.org/10.1093/mnras/stv2794>.

Fritsch, F. N., and R. E. Carlson. 1980. "Monotone Piecewise Cubic Interpolation." *SIAM Journal on Numerical Analysis* 17 (2): 238--46. <https://doi.org/10.1137/0717021>.

Gutkin, Julia, Stéphane Charlot, and Gustavo Bruzual. 2016. "Modelling the nebular emission from primeval to present-day star-forming galaxies." 462 (2): 1757--74. <https://doi.org/10.1093/mnras/stw1716>.

Haffner, L. M., R.-J. Dettmar, J. E. Beckman, et al. 2009. "The warm ionized medium in spiral galaxies." *Reviews of Modern Physics* 81: 969--1014. <https://doi.org/10.1103/RevModPhys.81.969>.

Kewley, L. J., M. A. Dopita, R. S. Sutherland, C. A. Heisler, and J. Trevena. 2001. "Theoretical Modeling of Starburst Galaxies." 556 (1): 121--40. <https://doi.org/10.1086/321545>.

Kewley, Lisa J., David C. Nicholls, and Ralph S. Sutherland. 2019. "Understanding Galaxy Evolution Through Emission Lines." 57: 511--70. <https://doi.org/10.1146/annurev-astro-081817-051832>.

Li, Yijia, Joel Leja, Benjamin D. Johnson, Sandro Tacchella, et al. 2025. "Cue: A Fast and Flexible Photoionization Emulator for Modeling Nebular Emission Powered by Almost Any Ionizing Spectrum." *The Astrophysical Journal* 986: 9. <https://doi.org/10.3847/1538-4357/adcab4>.

Osterbrock, Donald E., and Gary J. Ferland. 2006. *Astrophysics of gaseous nebulae and active galactic nuclei*. 2nd ed. University Science Books.

Sutherland, Ralph S., and Michael A. Dopita. 2017. "Effects of Preionization in Radiative Shocks. I. Self-consistent Models." 229 (2): 34. <https://doi.org/10.3847/1538-4365/aa6541>.
