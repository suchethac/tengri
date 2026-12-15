(app-dust-models)=

# Dust Models

This section details tengri's dust attenuation and emission models.

(app-dust-details)=

## Attenuation Framework

tengri provides a configurable dust attenuation framework with three modes of increasing physical fidelity. All modes share the same attenuation curve library ({ref}`app-dust-curves`) and support the clumpy geometry of Lower et al. (2022).

### Single-Component (Uniform Screen)

The simplest mode applies a single optical depth $\tau_V$ and attenuation curve $k(\lambda)$ identically to all stellar ages: $$T(\lambda) = f_{\rm obs} + (1 - f_{\rm obs}) \cdot \exp\!\bigl[-\tau_V \cdot k(\lambda)\bigr].

$$ (eq-dust-single)

### Two-Component Framework

The default mode follows Charlot and Fall (2000): stars are attenuated by two physically distinct dust components:

- **Birth cloud** (BC): affects young stars ($t_{\rm age} < t_{\rm birth}$), optical depth $\tau_{\rm BC}$.

- **Diffuse ISM**: affects all stars, optical depth $\tau_{\rm ISM}$.

Birth cloud and diffuse ISM can use different attenuation curves $k_{\rm BC}(\lambda)$ and $k_{\rm ISM}(\lambda)$.

Two evaluation modes are available. The *fast* mode (default) uses a hard age threshold at $t_{\rm birth} = 10$ Myr and splits the population into young and old stars: $$\begin{aligned}

F(\lambda) = {} & f_{\rm obs}\, F_{\rm total}
  + (1 - f_{\rm obs})\, T_{\rm ISM} \nonumber \\
  & \times \bigl[T_{\rm BC}\, F_{\rm young}
  + F_{\rm old}\bigr],
\end{aligned}

$$ (eq-dust-fast)
 where $T_{\rm BC} = \exp(-\tau_{\rm BC}\cdot k_{\rm BC})$ and $T_{\rm ISM} = \exp(-\tau_{\rm ISM}\cdot k_{\rm ISM})$, and $F_{\rm young}$ and $F_{\rm old}$ are the CSP fluxes of young and old stars.

The *exact* mode replaces the hard threshold with a smooth sigmoid age transition, which is differentiable through the age boundary and suits fits where the data constrain that transition: $$w(t_{\rm age}) = \sigma\!\left(-\frac{\log_{10} t_{\rm age} - \log_{10} t_{\rm birth}}{\Delta_{\rm trans}}\right),

$$ (eq-dust-sigmoid)
 where $\sigma(x) = 1/(1 + e^{-x})$ is the logistic sigmoid, $t_{\rm birth} = 10^7$ yr (default), and $\Delta_{\rm trans} = 0.3$ dex (default) controls the transition width. The sigmoid spans approximately 5--20 Myr, consistent with the typical timescale for molecular cloud dispersal (Chevance et al. 2020). The total optical depth is then $$\tau(\lambda, t_{\rm age}) = w(t_{\rm age}) \cdot \tau_{\rm BC}\cdot k_{\rm BC}(\lambda) + \tau_{\rm ISM}\cdot k_{\rm ISM}(\lambda),

$$ (eq-tau-total)
 where $k(\lambda)$ is normalized at $\lambda = 5500$ Å.

#### Total depth and diffuse fraction

Under `parameterization='tauv_mu'` the two screens are set by the total V-band depth $\hat\tau_V$ and the fraction $\mu \in [0, 1]$ of that depth in the diffuse ISM, following Charlot and Fall (2000):

$$ \tau_{\rm BC} = (1 - \mu)\,\hat\tau_V, \qquad \tau_{\rm ISM} = \mu\,\hat\tau_V.

$$ (eq-dust-taumu)

This is the same two-screen model as the native $(\tau_{\rm BC}, \tau_{\rm ISM})$ pair, reparametrized, so equivalent values give identical predictions. The declared free priors are $\hat\tau_V \sim$ Uniform(0, 4), default 1.0, and $\mu \sim$ Uniform(0, 1), default 0.3. Pass another prior on $\hat\tau_V$ to change it.

#### Chevallard et al. (2013) diffuse-ISM law

The `chevallard13` law is an optical-depth-dependent curve for the diffuse screen. It is accepted as `law_diff` only, and the diffuse screen supplies its own depth $\tau_{\rm ISM}$ to the curve. With $\tau_V \equiv \tau_{\rm ISM}$, the curve is

$$ n_V(\tau_V) = \frac{2.8}{1 + 3\sqrt{\tau_V}}, \qquad b(\tau_V) = 0.3 - 0.05\,\tau_V

$$ (eq-dust-c13-index)

$$ n(\lambda, \tau_V) = n_V(\tau_V) + b(\tau_V)\,\left(\frac{\lambda}{\mu\text{m}} - 0.55\right), \qquad k(\lambda, \tau_V) = \left(\frac{\lambda}{5500\,\text{\AA}}\right)^{-n(\lambda, \tau_V)}

$$ (eq-dust-c13)

and the diffuse transmission is $\exp[-\tau_{\rm ISM}\, k(\lambda, \tau_{\rm ISM})]$, with $k = 1$ at 5500 Å for every depth. The slope flattens as the depth grows. The fit of Chevallard et al. (2013) covers 0.1 to 2.5 μm. Outside that range the index is held at its 0.1 μm and 2.5 μm values, an approximation rather than an extrapolation of the fit.

### Age-Binned ($N$-Screen) Framework

The age-binned mode generalizes the two-component model to $N$ independent screens, each with its own attenuation curve $k_i(\lambda)$ and a window $(l_i, h_i)$ in $\log_{10}(t_{\rm age}/{\rm yr})$, either edge of which may be unbounded. Windows need not partition the age axis. The optical depth seen by an SSP of age $t_{\rm age}$ is $$\tau(\lambda, t_{\rm age}) = \sum_{i} w_i(t_{\rm age})\, \tau_i\, k_i(\lambda),
\qquad
w_i(t_{\rm age}) = \sigma\!\left(\frac{\log_{10} t_{\rm age} - l_i}{\Delta_{\rm trans}}\right)
\sigma\!\left(\frac{h_i - \log_{10} t_{\rm age}}{\Delta_{\rm trans}}\right),

$$ (eq-dust-agebinned)
 with $\sigma$ the logistic sigmoid of Equation {eq}`eq-dust-sigmoid` and $\Delta_{\rm trans}$ the shared transition width (default 0.3 dex); an unbounded window side contributes a factor of 1. The two-component model is the $N = 2$ case with screens $(k_{\rm BC}, (-\infty, \log_{10} t_{\rm birth}))$ and $(k_{\rm ISM}, (-\infty, \infty))$, and reproduces Equation {eq}`eq-tau-total` exactly.

Nebular continuum and the discrete emission-line catalog are attenuated at the youngest age, the $t_{\rm age} \to 0$ limit of Equation {eq}`eq-dust-agebinned`. Only screens with an unbounded lower edge contribute there: $$\tau_{\rm neb}(\lambda) = \sum_{i:\; l_i = -\infty} \tau_i\, k_i(\lambda).

$$ (eq-dust-agebinned-neb)
 Each screen carries its own optical depth $\tau_i$ and curve shape parameters; the clumpy geometry of the next section is not applied in this mode.

A finite lower edge must sit at least $5\,\Delta_{\rm trans}$ above the youngest SSP age, or be unbounded. Closer edges give the youngest SSP a weight that the nebular path does not see, so construction refuses them.

When three or more screens tile the age axis with shared finite edges, $\sum_i w_i(t_{\rm age})$ exceeds 1 by up to about 0.6% near the shared edges (for $\Delta_{\rm trans} = 0.3$ dex). The partition is exact only for $N = 2$.

### Clumpy Geometry

All three modes support the clumpy-screen geometry of Lower et al. (2022), in which a fraction $f_{\rm obs}$ of sightlines are unobscured: $$T(\lambda, t_{\rm age}) = f_{\rm obs} + (1 - f_{\rm obs}) \cdot \exp\!\bigl[-\tau(\lambda, t_{\rm age})\bigr].

$$ (eq-dust-transmission)
 Setting $f_{\rm obs} = 0$ recovers the standard uniform screen geometry.

### Per-Source Screen Choice

The two-component framework's birth-cloud and diffuse-ISM screens attenuate the stars directly. Three keys on the `dust_attenuation` group choose which screen (or neither) attenuates a non-stellar source, using the transmission above:

| Key | Default | Governs |
|:---|:---|:---|
| `nebular_screen` | `"birth_cloud"` | The nebular continuum and the discrete line catalog |
| `shock_screen` | `"diffuse"` | The MAPPINGS V shock SED ({ref}`app-shock-details`) |
| `agn_screen` | `"none"` | AGN light |

Each accepts `"birth_cloud"`, `"diffuse"`, `"none"`, or the synonym `"off"`. `agn_screen` cannot be combined with `agn_norm="cigale_joint"`, because both depend on the dust budget; use `agn_norm="independent"` or `"conserving"` instead. `single_component` dust has no birth-cloud/diffuse distinction and accepts only `"none"`/`"off"` or the source's own default.

(app-dust-curves)=

## Attenuation Curve Library

Table {ref}`1 <tab-dust-curves>` lists the attenuation curves registered in tengri. All curves return $k(\lambda)$ normalized such that $k(5500\,\text{\AA}) = 1$.

(tab-dust-curves)=

| Name | Reference | UV Bump | Free Parameters |
|:---|:---|:--:|:---|
| `power_law` | Charlot & Fall 2000 | No | $n$ (slope) |
| `calzetti` | Calzetti+2000 | No | None ($R_V = 4.05$ fixed) |
| `leitherer02` | Leitherer+2002 | No | None (UV extension 970--1800 Å) |
| `kriek_conroy` | Kriek & Conroy 2013 | Yes | $\delta$, $E_b$ |
| `noll09` | Noll+2009 | Yes | $\delta$, $E_b$ |
| `salim_sbl18` | Salim+2018 (modified Calzetti+L02) | Yes | $\delta$, $E_b$ |
| `smc` | Pei 1992 | No | None |
| `gordon03_smcbar` | Gordon et al. 2003 | No | None |
| `lmc` | Pei 1992 | Weak | None |
| `cardelli` | Cardelli+1989 | Yes | $R_V$ |
| `li08` | Li et al. (2008) | Yes | $c_1$, $c_2$, $c_3$, $c_4$ |
| `salim` | Salim+2018 (DSPS default) | Yes | $\delta$, $E_b$ |
| `tea` | Haskell et al. (2024) | Yes | $p$, $b_{\rm UV}$ |
| `narayanan_z` | Narayanan+2018 ($z$-dependent) | Yes | $z$ (redshift) |
| `conroy2010` | Conroy+2010 (CCM89, scaled 2175 Å bump) | Yes | $R_V$, $B$ (bump strength) |

: Attenuation curves available in tengri. Three dust geometry models (`wg00_shell`, `wg00_cloudy`, `wg00_dusty`; Witt and Gordon (2000)) are also available. The registry also includes the grain-model laws `vw07_bc` and `vw07_diff` (the Wild et al. 2007 power laws for the birth-cloud and diffuse-ISM screens), `prevot_smc`, `wd01_smcbar`, `wd01_mwrv31`, `d03_mwrv31` and `hd23_mwrv31`, which take the same interface.

Several curves incorporate the 2175 Å UV bump via a Drude profile: $$D(\lambda; \lambda_0, \gamma_D) = \frac{(\lambda\, \gamma_D)^2}{(\lambda^2 - \lambda_0^2)^2 + (\lambda\, \gamma_D)^2},

$$ (eq-drude)
 with default $\lambda_0 = 0.2175\,\mu{\rm m}$ and $\gamma_D = 0.035\,\mu{\rm m}$. The Kriek--Conroy family of curves (Kriek and Conroy 2013; Salim et al. 2018) modifies the Calzetti base by adding a power-law slope deviation $\delta$ and UV bump amplitude $E_b$: $$k(\lambda) = k_{\rm base}(\lambda) \cdot \left(\frac{\lambda}{5500\,\text{\AA}}\right)^{\delta} + E_b\cdot D(\lambda).

$$ (eq-kriek-conroy)
 The variants differ in operator ordering: Noll09 applies $(\text{base} + \text{bump}) \times \text{slope}$, whereas Kriek--Conroy and SBL18 apply $\text{base} \times \text{slope} + \text{bump}$. SBL18 uses the far-UV Leitherer02 extension, which joins the Calzetti curve at 1800 Å. The TEA curve (Haskell et al. 2024) ties $E_b$ to $\delta$ through a physically motivated calibration, leaving two free parameters.

The Li et al. (2008) analytical curve provides a four-parameter family ($c_1$--$c_4$) that reproduces MW, LMC, SMC and Calzetti-like curves within one functional form (see also Markov et al. 2023, 2025): $$\begin{aligned}

\frac{A_\lambda}{A_V} = {} &
  \frac{c_1}{(\lambda/0.08)^{c_2} + (0.08/\lambda)^{c_2} + c_3} \nonumber \\
  & + \frac{233\,[1 - c_1/D_0 - c_4/4.60]}{(\lambda/0.046)^2 + (0.046/\lambda)^2 + 90} \nonumber \\
  & + \frac{c_4}{(\lambda/0.2175)^2 + (0.2175/\lambda)^2 - 1.95},
\end{aligned}

$$ (eq-li08)
 where $\lambda$ is in $\mu$m, $D_0 = 6.88^{c_2} + 0.145^{c_2} + c_3$, and the three terms represent the UV/optical continuum, far-UV rise, and 2175 Å bump respectively.

The remaining curves, power law (Charlot and Fall 2000), Calzetti (Calzetti et al. 2000), Cardelli (Cardelli et al. 1989), SMC/LMC (Pei 1992) and Leitherer02 (Leitherer et al. 2002), follow their published functional forms without modification.

`narayanan_z` is the exception, because Narayanan et al. (2018) publish no functional form for the redshift dependence. They report median attenuation curves at integer $z = 0$ to $6$ from a cosmological radiative-transfer simulation and distribute them as a table. tengri fits the Kriek and Conroy (2013) form to each published median over 1250 Å to 1 $\mu$m and interpolates the fitted slope and bump linearly in redshift, holding the end value outside $0 \le z \le 6$. The fit reproduces the published medians to a few percent. Redshift is the only free parameter; a fit that needs its own slope or bump should use `kriek_conroy`.

## Dust Emission Models

Dust emission models span parametric (modified blackbody, Casey 2012) and tabulated (Dale et al. 2014, Draine and Li 2007, Draine et al. 2014, Hensley and Draine 2023, Jones et al. 2017, Boquien and Salim 2021) approaches. Every model is normalized by an energy-balance constraint.

### Energy Balance

The absorbed luminosity is computed as $$L_{\rm abs} = \int_0^{\infty} \bigl[1 - T(\lambda)\bigr]\, L_{\nu,\rm intrinsic}(\lambda)\, d\nu,

$$ (eq-energy-balance)
 where $T(\lambda)$ is the SFH-weighted effective dust transmission from Equation {eq}`eq-dust-transmission`. Each emission model is then normalized so that $\int L_{\nu,\rm emit}\, d\nu = \eta \, L_{\rm abs}$, where $\eta$ is the energy-balance relaxation parameter (`dust_eta_balance`, default $\eta = 1$). Setting $\eta = 1$ enforces strict energy conservation; $\eta > 1$ accommodates infrared luminosity from sources not in the line of sight (e.g., embedded AGN); $\eta < 1$ accounts for absorbed energy re-emitted outside the observed aperture.

(app-mbb)=

### Modified Blackbody

The optically thin modified blackbody (2--3 parameters: $T_{\rm dust}$, $\beta_{\rm IR}$, and optionally redshift for the CMB correction): $$L_\nu^{\rm dust} \propto \left(\frac{\nu}{\nu_{\rm ref}}\right)^{\beta_{\rm IR}} B_\nu(T_{\rm eff}),

$$
where $B_\nu(T)$ is the Planck function, $\nu_{\rm ref}$ corresponds to $250\,\mu$m, and $T_{\rm eff}$ is the CMB-corrected dust temperature of {ref}`app-cmb-heating` below.

(app-casey)=

### Casey (2012) MBB + Mid-IR Power Law

The Casey (2012) model adds a mid-IR power-law component to the modified blackbody, capturing the warm dust continuum that a single MBB underestimates at $\lambda \lesssim 50\,\mu$m. Three free parameters: $T_{\rm dust}$, $\beta_{\rm IR}$, and $\alpha_{\rm MIR}$ (mid-IR slope). Setting the power-law term off reduces the model to a pure modified blackbody with two free parameters.

(app-dale)=

### Dale et al. (2014) Templates

A 1-parameter family controlled by the power-law slope $\alpha$ of the radiation field intensity distribution $dM_{\rm dust}/dU \propto U^{-\alpha}$ (Dale et al. 2014). Low $\alpha$ ($\mathord{\sim}1$--$1.5$) produces warm, peaked SEDs characteristic of luminous IR galaxies; high $\alpha$ ($\mathord{\sim}3$--$4$) produces cooler SEDs. Templates are a grid of 64 spectra interpolated in $\alpha$.

(app-draine-li)=

### Draine & Li (2007)

A 3-parameter model ($U_{\min}$, $\gamma_{\rm PDR}$, $q_{\rm PAH}$) following Draine and Li (2007). The radiation field intensity $U_{\min}$ sets the diffuse ISM dust temperature, $\gamma_{\rm PDR}$ controls the fraction arising from photo-dissociation regions, and $q_{\rm PAH}$ modulates mid-IR features.

(app-draine-li2014)=

### Draine et al. (2014) Update

The Draine et al. (2014) model adds a fourth parameter to the 2007 model: the power-law index $\alpha$ of the starlight-intensity distribution, $dM_{\rm dust}/dU \propto U^{-\alpha}$, which is free from 1 to 3 (DL07 fixes $\alpha = 2$). The grid also extends $q_{\rm PAH}$ to 7.32% and $U_{\min}$ to 50. tengri reads the CIGALE packaging of these templates (Boquien et al. 2019).

(app-astrodust)=

### Astrodust+PAH (Hensley & Draine 2023)

The Hensley and Draine (2023) model replaces the silicate-graphite-PAH composition of Draine and Li (2007) with a single composite grain material ("astrodust") plus separate PAH nanoparticles, using laboratory-measured optical properties. The interface is the same ($q_{\rm PAH}$, $U_{\min}$, $\gamma_{\rm PDR}$); the grain composition puts $q_{\rm PAH}$ at 5.91%.

(app-themis)=

### THEMIS (Jones et al. 2017)

The Jones et al. (2017) THEMIS framework models amorphous hydrogenated carbon a-C(:H) nanoparticles and amorphous silicate grains with size distributions and UV-processing-dependent optical properties. The small-grain fraction $q_{\rm hac}$ (analogous to $q_{\rm PAH}$) and $U_{\min}$ are the primary free parameters; templates are tabulated with DustEM.

(app-bosa)=

### Boquien & Salim (2021) Empirical Templates

The Boquien and Salim (2021) templates add sSFR as a second axis alongside $L_{\rm TIR}$, capturing the observation that galaxies at fixed IR luminosity but higher sSFR have warmer dust and stronger MIR features. They are interpolated from a grid of 2584 star-forming galaxies; $L_{\rm TIR}$ is set by the energy balance and sSFR is computed from the SFH.

(app-schreiber2016)=

### Schreiber et al. (2018) Dust Library

`dust_emission={'type': 'schreiber2016'}` evaluates the tabulated dust-continuum and PAH template library of Schreiber et al. (2018), as packaged by CIGALE under its `schreiber2016` module name. The library gives, for each dust temperature from 15 to 99 K in 1 K steps, the spectrum of one kilogram of dust as a continuum plus a PAH component. The two free parameters are $T_{\rm dust}$ and the PAH **mass** fraction $f_{\rm PAH}$ (Schreiber et al. 2018, Sect. 3.2). The two templates are mixed as $(1 - f_{\rm PAH})\,S^{\rm cont}_\nu + f_{\rm PAH}\,S^{\rm PAH}_\nu$, and the mixture is renormalized to $L_{\rm IR}$. At three test nodes the six band powers between 3 and 1000 $\mu$m agree with CIGALE 2025.1 to better than $10^{-4}$.

The template file `data/schreiber2016_templates.h5` is required; the model raises if it is missing. The defaults are $T_{\rm dust} = 35$ K and $f_{\rm PAH} = 0.05$ (other types resolve their own defaults: 30 K for `modified_blackbody`, 25 K for `schreiber2018`; CIGALE's default is 20 K).

**Temperature interpolation.** The templates are interpolated linearly between the 1 K nodes. The model is exact at each node. Its derivative with respect to `dust_T` jumps at each integer temperature.

**CMB heating and contrast.** Opt in with `dust_emission={'type': 'schreiber2016', 'cmb': True}`; see {ref}`app-cmb-heating`. Without the key the redshift is not used, and the sub-millimeter flux of a $z \gtrsim 4$ galaxy is overestimated. The rest-frame CMB contrast is $0.94$, $0.83$ and $0.73$ at rest-frame 250, 500 and 1000 $\mu$m for $T_{\rm dust} = 35$ K at $z = 4$, and $0.79$, $0.64$ and $0.55$ at $z = 6$.

(app-cmb-heating)=

### CMB Heating and Contrast

The CMB heats dust grains and also shows against them. The analytic models (`modified_blackbody`, `graybody`, `casey2012`) apply both effects whenever $z > 0$. The tabulated models (`schreiber2016`, `schreiber2018`, `draine_li2007`, `draine_li2014`, `dale2014`, `dale2014_cigale`, `themis`, `astrodust`, `dh02_ce01`, `bosa`) apply them only when `dust_emission={'type': ..., 'cmb': True}` is set, which is off by default. The redshift enters the CMB correction smoothly, so a free redshift can be fitted.

**Heating.** For models with a single dust temperature, the heated temperature (da Cunha et al. 2013) is $$T_{\rm eff} = \bigl(T_{\rm dust}^{\,n} + T_{\rm CMB}(z)^{\,n} - T_{\rm CMB,0}^{\,n}\bigr)^{1/n},

$$ (eq-cmb-temperature)
 where $n \equiv 4 + \beta_{\rm IR}$, $T_{\rm CMB}(z) = T_{\rm CMB,0}\,(1+z)$, and $T_{\rm CMB,0} = 2.7255$ K (Fixsen 2009). The dust absorbs the CMB as well as starlight, so the emitted total is boosted by $[T_{\rm eff}/T_{\rm dust}]^{n}$ at $z > 0$. For `schreiber2016` and `schreiber2018` the boost uses $\beta = 1.8$, the default emissivity index of the analytic models. A 35 K galaxy at $z = 4$ has a boost of $1.004$; at $z = 6$ it is $1.03$.

**Contrast.** All CMB-corrected models multiply the emission by the contrast against the CMB (da Cunha et al. 2013, Eq. 18): $$C_\nu = 1 - \frac{B_\nu\bigl(T_{\rm CMB}(z)\bigr)}{B_\nu\bigl(T_{\rm eff}\bigr)},

$$ (eq-cmb-contrast)
 evaluated at rest-frame frequency. The contrast removes the part of the boosted emission that is undetectable against the CMB, so the detected power stays near $L_{\rm IR}$. The published `sed_dust_ir` is therefore not normalized to $L_{\rm IR}$ at $z > 0$.

**Radiation-field libraries.** Draine and Li, Dale et al., THEMIS, Astrodust, Dale and Helou (2002) with Chary and Elbaz (2001), and BOSA have no single dust temperature, so there is no heating shift for them; only the contrast applies. Their temperature is read from the template as the temperature of a modified blackbody with the same mean frequency over $\lambda \ge 50\,\mu$m, heated by Equation {eq}`eq-cmb-temperature`. This is exact for a single-temperature modified blackbody. For a two-temperature mixture the detected flux is overestimated by about 5--15% at $z = 4$ and 20--100% at $z = 6$ when a 20--25 K cold component carries a large share. At $z \gtrsim 6$, where the cold grains matter, prefer `schreiber2016` or an analytic model.

## References

Boquien, M., D. Burgarella, Y. Roehlly, et al. 2019. "CIGALE: a python Code Investigating GALaxy Emission." *Astronomy & Astrophysics* 622: A103. <https://doi.org/10.1051/0004-6361/201834156>.

Boquien, Médéric, and Samir Salim. 2021. "New-generation dust emission templates for star-forming galaxies." *Astronomy & Astrophysics* 653: A149. <https://doi.org/10.1051/0004-6361/202140992>.

Calzetti, Daniela, Lee Armus, Ralph C. Bohlin, Anne L. Kinney, Jan Koornneef, and Thaisa Storchi-Bergmann. 2000. "The Dust Content and Opacity of Actively Star-forming Galaxies." 533 (2): 682--95. <https://doi.org/10.1086/308692>.

Cardelli, Jason A., Geoffrey C. Clayton, and John S. Mathis. 1989. "The Relationship between Infrared, Optical, and Ultraviolet Extinction." 345 (October): 245. <https://doi.org/10.1086/167900>.

Casey, Caitlin M. 2012. "Far-infrared spectral energy distribution fitting for galaxies near and far." 425 (4): 3094--103. <https://doi.org/10.1111/j.1365-2966.2012.21455.x>.

Charlot, Stéphane, and S. Michael Fall. 2000. "A Simple Model for the Absorption of Starlight by Dust in Galaxies." 539 (2): 718--31. <https://doi.org/10.1086/309250>.

Chary, R., and D. Elbaz. 2001. "Interpreting the Cosmic Infrared Background: Constraints on the Evolution of the Dust-enshrouded Star Formation Rate." 556: 562--81. <https://doi.org/10.1086/321609>.

Chevallard, Jacopo, Stéphane Charlot, Benjamin Wandelt, and Vivienne Wild. 2013. "Insights into the content and spatial distribution of dust from the integrated spectral properties of galaxies." 432: 2061--91. <https://doi.org/10.1093/mnras/stt523>.

Chevance, Mélanie, J. M. Diederik Kruijssen, Alexander P. S. Hygate, et al. 2020. "The lifecycle of molecular clouds in nearby star-forming disc galaxies." 493 (2): 2872--909. <https://doi.org/10.1093/mnras/stz3525>.

Conroy, Charlie, David Schiminovich, and Michael R. Blanton. 2010. "Dust Attenuation in Disk-dominated Galaxies: Evidence for the 2175 Å Dust Feature." 718 (1): 184--98. <https://doi.org/10.1088/0004-637X/718/1/184>.

da Cunha, Elisabete, Brent Groves, Fabian Walter, et al. 2013. "On the Effect of the Cosmic Microwave Background in High-redshift (Sub-)millimeter Observations." 766: 13. <https://doi.org/10.1088/0004-637X/766/1/13>.

Dale, Daniel A., and George Helou. 2002. "The Infrared Spectral Energy Distribution of Normal Star-forming Galaxies: Calibration at Far-infrared and Submillimeter Wavelengths." 576: 159--68. <https://doi.org/10.1086/341632>.

Dale, Daniel A., George Helou, Georgios E. Magdis, Lee Armus, Tanio Dı́az-Santos, and Yong Shi. 2014. "A Two-parameter Model for the Infrared/Submillimeter/Radio Spectral Energy Distributions of Galaxies and Active Galactic Nuclei." 784: 83. <https://doi.org/10.1088/0004-637X/784/1/83>.

Draine, B. T., and Aigen Li. 2007. "Infrared Emission from Interstellar Dust. IV. The Silicate-Graphite-PAH Model in the Post-Spitzer Era." 657 (2): 810--37. <https://doi.org/10.1086/511055>.

Draine, B. T., G. Aniano, O. Krause, et al. 2014. "Andromeda's Dust." *The Astrophysical Journal* 780: 172. <https://doi.org/10.1088/0004-637X/780/2/172>.

Fixsen, D. J. 2009. "The Temperature of the Cosmic Microwave Background." 707 (2): 916--20. <https://doi.org/10.1088/0004-637X/707/2/916>.

Gordon, K. D., G. C. Clayton, K. A. Misselt, A. U. Landolt, and M. J. Wolff. 2003. "A Quantitative Comparison of the Small Magellanic Cloud, Large Magellanic Cloud, and Milky Way Ultraviolet to Near-Infrared Extinction Curves." 594 (1): 279--93. <https://doi.org/10.1086/376774>.

Haskell, P., S. Das, D. J. B. Smith, R. K. Cochrane, C. C. Hayward, and D. Anglés-Alcázar. 2024. "Beware the recent past: a bias in spectral energy distribution modelling due to bursty star formation." 530 (1): L7--12. <https://doi.org/10.1093/mnrasl/slae019>.

Hensley, Brandon S., and Bruce T. Draine. 2023. "An Updated Model for Interstellar Grain Alignment and the Astrodust+PAH Grain Model." 948: 55. <https://doi.org/10.3847/1538-4357/acc4c2>.

Jones, A. P., M. Köhler, N. Ysard, M. Bocchio, and L. Verstraete. 2017. "The global dust modelling framework THEMIS." 602: A46. <https://doi.org/10.1051/0004-6361/201630225>.

Kriek, Mariska, and Charlie Conroy. 2013. "The Dust Attenuation Law in Distant Galaxies: Evidence for Variation with Spectral Type." 775 (1): L16. <https://doi.org/10.1088/2041-8205/775/1/L16>.

Leitherer, Claus, I. -Hui Li, Daniela Calzetti, and Timothy M. Heckman. 2002. "Global Far-Ultraviolet (912-1800 Å) Properties of Star-forming Galaxies." 140 (2): 303--29. <https://doi.org/10.1086/342486>.

Li, Aigen, S. L. Liang, D. A. Kann, D. M. Wei, S. Klose, and Y. J. Wang. 2008. "On Dust Extinction of Gamma-Ray Burst Host Galaxies." 685: 1046--54. <https://doi.org/10.1086/591049>.

Lower, Sidney, Desika Narayanan, Joel Leja, Benjamin D. Johnson, Charlie Conroy, and Romeel Davé. 2022. "How Well Can We Measure Galaxy Dust Attenuation Curves? The Impact of the Assumed Star-dust Geometry Model in Spectral Energy Distribution Fitting." 931 (1): 14. <https://doi.org/10.3847/1538-4357/ac6959>.

Markov, V., S. Gallerani, A. Pallottini, et al. 2023. "Dust attenuation law in JWST galaxies at z ~ 7--8." *Astronomy & Astrophysics* 679: A12. <https://doi.org/10.1051/0004-6361/202346723>.

Markov, V., S. Gallerani, A. Pallottini, et al. 2025. "Unveiling the trends between dust attenuation and galaxy properties at $z \sim 2$--$12$ with JWST." *Astronomy & Astrophysics* 702: A33. <https://doi.org/10.1051/0004-6361/202555182>.

Noll, S., D. Burgarella, E. Giovannoli, V. Buat, D. Marcillac, and J. C. Muñoz-Mateos. 2009. "Analysis of Galaxy Spectral Energy Distributions from Far-UV to Far-IR with CIGALE: Studying a SINGS Test Sample." *Astronomy & Astrophysics* 507: 1793--1813. <https://doi.org/10.1051/0004-6361/200912497>.

Narayanan, Desika, Romeel Davé, Benjamin D. Johnson, Robert Thompson, Charlie Conroy, and James Geach. 2018. "The IRX-$\beta$ dust attenuation relation in cosmological galaxy formation simulations." 474 (2): 1718--36. <https://doi.org/10.1093/mnras/stx2860>.

Pei, Yichuan C. 1992. "Interstellar Dust from the Milky Way to the Magellanic Clouds." 395 (August): 130. <https://doi.org/10.1086/171637>.

Salim, Samir, Médéric Boquien, and Janice C. Lee. 2018. "Dust Attenuation Curves in the Local Universe: Demographics and New Laws for Star-forming Galaxies and High-redshift Analogs." 859 (1): 11. <https://doi.org/10.3847/1538-4357/aabf3c>.

Schreiber, Corentin, David Elbaz, Maurilio Pannella, Laure Ciesla, Tao Wang, and Maximilien Franco. 2018. "Dust temperature and mid-to-total infrared color distributions for star-forming galaxies at 0<z<4." 609: A30. <https://doi.org/10.1051/0004-6361/201731506>.

Wild, Vivienne, Guinevere Kauffmann, Tim Heckman, et al. 2007. "Bursty stellar populations and obscured active galactic nuclei in galaxy bulges." 381 (2): 543--72. <https://doi.org/10.1111/j.1365-2966.2007.12256.x>.

Witt, Adolf N., and Karl D. Gordon. 2000. "Multiple Scattering in Clumpy Media. II. Galactic Environments." 528 (2): 799--816. <https://doi.org/10.1086/308197>.
