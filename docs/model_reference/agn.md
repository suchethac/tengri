(app-agn-details)=

# AGN Emission

This page gives the physics of tengri's AGN model: the energy flow from the accretion disc outward, the disc and corona, the broad- and narrow-line regions, the dust, and the radio and X-ray components. Each physical zone is served by a selectable backend, listed in {ref}`app-agn-backends`.

(app-unified-agn)=

## Energy Flow from the Accretion Engine

The central engine is a supermassive black hole (SMBH) of mass $M_{\rm BH}$ accreting at Eddington ratio $\dot{m} \equiv L_{\rm bol}/L_{\rm Edd}$, where $L_{\rm Edd} = 4\pi G M_{\rm BH} m_p c / \sigma_T \approx 1.26 \times 10^{38} (M_{\rm BH}/M_\odot)\;\mathrm{erg\,s^{-1}}$. Photons from the disc pass outward through successive zones, and each zone intercepts, reprocesses or transmits part of the radiation. The observed SED depends on which zones lie along the line of sight, set by the inclination $i$ relative to the torus opening angle $\theta_{\rm torus}$ (the AGN unification scheme; Antonucci 1993; Urry and Padovani 1995).

1.  **Accretion disc** (UV/optical, $\sim$1000--10000 Å). Gravitational energy is radiated by an optically thick, geometrically thin disc, producing the big blue bump. The physical disc backends (`qsosed`, `relagn`) stratify the disc into an outer Shakura--Sunyaev disc, a warm Comptonizing region that bridges the UV to soft X-rays, and a hot inner corona (Kubota and Done 2018).

2.  **Hot corona** (X-ray, $\sim$0.1--300 keV). A fraction $f_{\rm hard} \approx 0.02$ of the accretion luminosity is dissipated in a hot, optically thin plasma above the inner disc. Inverse Compton scattering of disc seed photons produces a power-law spectrum $L_\nu \propto E^{1-\Gamma} e^{-E/E_{\rm cut}}$ ({ref}`app-xray-module`).

3.  **Broad-line region** (BLR; FWHM $\sim$1000--10000 km s$^{-1}$). Dense clouds ($n_{\rm H} \sim 10^{9}$--$10^{11}\,{\rm cm}^{-3}$) at $r \sim 0.01$--$0.1\,$pc are photoionized by the disc. They lie inside the torus and are visible only for Type 1 sightlines ({ref}`app-blr`).

4.  **Polar dust** (FIR, $\sim$30--200 $\mu$m). Optically thin dust above the torus opening moderately reddens the disc along Type 1 sightlines and re-emits the absorbed energy as a modified blackbody ({ref}`app-polar-dust`).

5.  **Narrow-line region** (NLR; optical forbidden lines, FWHM $\sim$200--1000 km s$^{-1}$). Lower-density gas on kpc scales is photoionized by the AGN EUV, giving forbidden lines ([O III] $\lambda 5007$, [N II] $\lambda 6583$, [S II] $\lambda\lambda 6716,6731$) and recombination lines. The NLR is visible at all inclinations. Its line ratios depend on the ionizing spectrum shape, metallicity, density and abundances, which is the basis of the BPT diagram (Baldwin et al. 1981) ({ref}`app-agn-nebular`).

6.  **Dusty torus** (MIR/FIR, $\sim$1--100 $\mu$m). Dusty clouds at $r \sim 0.1$--$10\,$pc absorb the disc and corona radiation and re-emit it in the infrared. The torus geometry sets the covering fraction and the viewing-angle dependence of the IR SED. Type 1 sightlines see the disc and BLR through the polar opening, and Type 2 sightlines see them obscured by the torus.

7.  **Galaxy X-ray binaries and radio.** Host-galaxy X-ray binaries and star-forming synchrotron emission are independent of AGN activity ({ref}`app-multiwavelength`). Radio jets are an AGN component ({ref}`app-multiwavelength`).

The total AGN SED at viewing angle $\theta$ is the sum of the disc, torus, polar dust, BLR, NLR, X-ray and radio terms: $$\begin{aligned}

L_\nu^{\rm AGN}(\theta) &= M_{\rm disc}(\theta)\,L_\nu^{\rm disc}
  + L_\nu^{\rm torus}(\theta)
  + L_\nu^{\rm polar}(\theta) \nonumber \\
&\quad + M_{\rm BLR}(\theta)\, L_\nu^{\rm BLR}
  + L_\nu^{\rm NLR}
  + L_\nu^{\rm X\text{-}ray}(\theta)
  + L_\nu^{\rm radio},
\end{aligned}

$$ (eq-agn-total)
 where $M_{\rm disc}$ and $M_{\rm BLR}$ are the sigmoid masks of Equation {eq}`eq-agn-mask`. The NLR emission is isotropic. The galaxy SED is the sum of the stellar component (with its own dust attenuation, HII nebular emission and dust IR emission) and $L_\nu^{\rm AGN}$.

#### Geometric masking.

Type 1 and Type 2 orientations are separated by the inclination $i$ relative to the torus half-opening angle. The disc and BLR are visible only for $i < i_{\rm crit} = 90^\circ - \theta_{\rm torus}$. The transition is a smooth sigmoid, $$M(\cos i) = \sigma\!\left(-\frac{i - i_{\rm crit}}{\Delta_i}\right),

$$ (eq-agn-mask)
 with transition width $\Delta_i = 2^\circ$ (default), which keeps the model differentiable across the Type 1/2 boundary.

(app-kd-disc)=

## Accretion Disc and Corona

The `qsosed` and `relagn` disc backends follow the Kubota and Done (2018) three-zone model. The outer disc is a standard Shakura--Sunyaev disc. The warm Comptonizing zone has $kT_e \sim 0.2$ keV and $\tau \sim 10$--20. The hot corona has $kT_e \sim 100$ keV and $\tau \sim 1$. All zones share the Novikov--Thorne emissivity $T(r) = T_{\rm in}\bigl(r/r_{\rm in}\bigr)^{-3/4}\bigl[1 - \sqrt{r_{\rm in}/r}\bigr]^{1/4}$ and the radiative efficiency $\eta = 1 - \sqrt{1 - 2/(3\,r_{\rm ISCO})}$. The corona dissipates $L_{\rm diss} \approx 0.02\,L_{\rm Edd}$. Its hard X-ray photon index follows from the Beloborodov (1999) relation, $$\Gamma_{\rm hot} = \tfrac{7}{3}\left(\frac{L_{\rm diss}}{L_{\rm seed}}\right)^{\!-0.1},

$$ (eq-beloborodov-text)
 so $\Gamma$ steepens as the corona intercepts more seed photons, which happens as $\dot{m}$ increases. The differentiable reimplementation reproduces the qsosed reference to about 2% in the UV to soft X-ray band; the neglected reprocessing term changes $\Gamma_{\rm hot}$ by at most about 3%. The simpler disc backends have no corona and connect to X-rays through the $\alpha_{\rm ox}$ bridge ({ref}`app-xray-module`).

`relagn` (Hagen and Done 2023) adds general-relativistic corrections. Its disc is sampled from a precomputed grid in $(\log M_{\rm BH}, \log\dot{m}, a_\star)$ over $a_\star \in [-0.998, +0.998]$, with the inclination entering as a $2\cos i$ projection. Its warm-Comptonization component is interpolated from a precomputed `pyNTHCOMP` grid in $(\Gamma, kT_e, kT_{\rm bb})$.

#### Inclination and `agn_log_lbol`.

`agn_log_lbol` is the accretion power $L_{\rm acc}$ radiated in all directions, $\log_{10}(L_{\rm acc}/L_\odot)$. It does not depend on inclination, and neither do $\dot{m} = L_{\rm acc}/L_{\rm Edd}$, $T(r)$ or the zone radii. The outer disc and the warm zone are optically thick and radiate in proportion to $\cos i$. The hot corona is optically thin and isotropic (Kubota and Done 2018). With $D_\nu$ the angle-integrated spectrum of the disc and warm zones and $H_\nu$ that of the corona, the observed spectrum is $$L_\nu(i) = 2\cos i\,D_\nu + H_\nu.

$$ (eq-disc-incl)
 At $\cos i = 0.5$ the line-of-sight power equals $L_{\rm acc}$. Face-on, the disc is twice as luminous, and the average over $\cos i \in [0,1]$ is $L_{\rm acc}$. The AGN publishes the isotropic-equivalent bolometric luminosity of its direct emission as `log_L_agn_direct_los`. Use it to compare with a catalog $L_{\rm bol}$.

#### Dust-tied normalization.

With a SKIRTOR or Fritz torus and `agn_norm="cigale_joint"`, the AGN dust power is set by the fraction `agn_ir_frac` $= f$ (CIGALE's $f_{\rm AGN}$): $P_{\rm AGN} = L_{\rm dust}\,f/(1-f)$. By default $f$ is the fraction of the total dust luminosity and $L_{\rm dust}$ is the host's total dust luminosity. The optional window `agn={'ir_frac_window': (lambda_min_um, lambda_max_um)}` (CIGALE's `lambda_fracAGN`) instead takes $f$ as the AGN fraction of the total light in $[\lambda_1, \lambda_2]$: $P_{\rm AGN} = f/(1-f)\,H\,D/W$, with $H = \int_{\lambda_1}^{\lambda_2} L_{\lambda,{\rm host}}\,d\lambda$ and $W = \int_{\lambda_1}^{\lambda_2} L_{\lambda,{\rm AGN}}\,d\lambda$ the host and AGN window luminosities and $D$ the AGN dust luminosity; the host is the stellar, nebular and dust-emission SED without the AGN. A monochromatic window $\lambda_1 = \lambda_2$ uses the $L_\lambda$ values at that wavelength. The window changes only the scale of $P_{\rm AGN}$. It needs a non-zero `agn_ir_frac` and must lie within the model's rest wavelength grid. The disc is then normalized to $P_{\rm AGN}$ times the library's disc-to-dust ratio at the viewing angle, as in CIGALE's `skirtor2016` and `fritz2006` modules. The corona is not part of the library disc, so it keeps the share that the accretion model assigns it. For a disc with a corona, the AGN's total power therefore exceeds the tied disc's power by the corona's share, $f_{\rm cor}/(1-f_{\rm cor}) = 0.0063$, 2.06 and 2.30 at $\log M_{\rm BH} = 6$, 8 and 10 (Eddington ratios 3, 0.03 and $3\times10^{-4}$ at $\log L_{\rm acc} = 11$). For X-rays on an obscured sightline, absorb with the X-ray component's column density: the corona is attenuated only by the torus screen's dust extinction, which is nearly transparent above about 5 keV. The window requires a composable AGN; a window on a monolithic model is refused at build.

#### Energy ledger.

The composable AGN reports where its power goes. The properties are computed on request, for example `pred.properties["log_L_agn_disc"]` or `model.predict_properties(params, names=(...))`, which works under `jax.jit` and `jax.vmap`. For each piece (disc with corona, torus, emission lines, and polar dust) two powers in dex re erg s$^{-1}$ are reported: `log_L_agn_<piece>`, integrated over all directions, and `log_L_agn_<piece>_los`, integrated along `agn_cos_inc`. The light a piece hides but does not emit, such as disc light absorbed by the torus screen, is reported as `log_L_agn_<piece>_unemitted`. On a recipe whose normalization debits every piece from the accretion power (`agn_norm="conserving"`, or `"cigale_joint"` without line blocks and without an active `agn_ir_frac` tie), the angle-integrated pieces and the unemitted ones add up to `agn_lum_ratio` $\times\,L_{\rm acc}$, and `agn_ledger_closed` is 1. It is 0 for the self-contained quasar templates (`grahsp`, `grahsp_mn12` and `qsogen` tori; the `grahsp_sbpl`, `grahsp_netzer` and `qsogen` discs; the `schartmann2005_skirtor_atten` disc, which removes light inside the block), for `agn_norm="independent"`, for `"cigale_joint"` with lines or with an active tie, and for the `polar_dust` block beside a Fritz, `nenkova_agnfitter` (`_2p`, `_3p`) or `skirtor_agnfitter_1p` torus. Building one of the first two kinds emits a `RecipeWarning` that names the reason. Each power equals the integral of its piece of the SED to $10^{-6}$, and a conserving recipe closes on $L_{\rm acc}$ to $10^{-6}$, except the `richards2006` disc, whose spectrum integrates to $1.2\times10^{-4}$ above $L_{\rm acc}$, and the toy `nenkova` torus, $2.1\times10^{-4}$ above its share.

#### Conserving normalization.

Under `agn_norm="conserving"`, the emission lines are debited from the disc as the fraction $E_{\rm lines}/L_{\rm acc}$ of its accretion power.

(app-adaf)=

## ADAF for Low-Luminosity AGN

At sub-Eddington accretion ($\dot{m} \lesssim 0.01$) the inner flow becomes an advection-dominated accretion flow (ADAF), in which most viscously dissipated energy is advected into the black hole (Narayan and Yi 1994; Mahadevan 1997). The ADAF backend has three spectral components.

1.  **Synchrotron** (radio/mm). The emission is self-absorbed, $L_\nu \propto \nu^{2}$, below a self-absorption frequency $\nu_{\rm sa}$, and optically thin, $L_\nu \propto \nu^{1/3}\exp(-\nu/\nu_c)$, above it (Mahadevan 1997). The peak frequency lies in the sub-mm band for typical SMBH masses. The magnetic pressure fraction $\beta$ sets the synchrotron strength.

2.  **Bremsstrahlung** (X-ray). $L_\nu \propto \exp(-h\nu/kT_e)$, flat below the exponential cutoff. The electron temperature follows from the ion--electron energy balance (Mahadevan 1997), with $T_e \sim 10^{9}$--$10^{10}$ K.

3.  **Inverse Compton** (hard X-ray). $L_\nu \propto \nu^{-\alpha_c}$, with $\alpha_c = -\ln\tau_{\rm es}/\ln A$ and $A = 1 + 4\theta_e + 16\theta_e^2$, where $\theta_e = kT_e/m_e c^2$ (Mahadevan 1997). Comptonization dominates the sub-mm to X-ray band when $\alpha_c < 1$, at high $\dot{m}$.

The outer disc is a standard Shakura--Sunyaev disc truncated at a transition radius $r_{\rm tr}$ (in gravitational radii), a free parameter. Larger $r_{\rm tr}$ gives weaker ADAF emission and stronger outer-disc emission. The ADAF model is for low-luminosity AGN (LINERs, FR I radio galaxies), where the thin disc over-predicts the UV/optical.

(app-qsogen)=

## QSOGen Empirical Quasar SED

The `qsogen` backend (Temple et al. 2021) is an empirical quasar SED calibrated on SDSS composite spectra. It has a blue UV power law, a turnover in the optical, and a rise in the infrared from hot dust. It is built in $f_\nu$ space from four additive terms: $$\begin{aligned}

f_\nu = {} & f_\nu^{\rm disc}(\alpha_1, \alpha_2, \lambda_{\rm break})
  + f_\nu^{\rm dust}(T_{\rm bb}, A_{\rm bb}) \nonumber \\
  & + f_\nu^{\rm lines}(\eta_{\rm line})
  + f_\nu^{\rm reddening}(E(B{-}V)),
\end{aligned}$$ where $\alpha_1$ (default $-0.349$) and $\alpha_2$ (default $+0.593$) are the blue and red power-law slopes, $\lambda_{\rm break} = 3880$ Å, $T_{\rm bb} = 1240$ K is the hot-dust temperature, $A_{\rm bb} = 3.96$ is the dust normalization at 2 $\mu$m, $\eta_{\rm line}$ scales the emission-line equivalent widths, and $E(B{-}V)$ is SMC-like reddening. It is a single analytic evaluation.

(app-blr)=

## Broad-Line Region

The BLR produces broad permitted lines with FWHM $\sim 1000$--$10000$ km s$^{-1}$. The model has broad Gaussian profiles at nine permitted lines (Ly$\alpha$, N V $\lambda 1240$, Si IV+O IV] $\lambda 1400$, C IV $\lambda 1549$, C III] $\lambda 1909$, Mg II $\lambda 2800$, H$\gamma$, H$\beta$, H$\alpha$). Their relative strengths are calibrated on the SDSS composite quasar spectrum (Vanden Berk et al. 2001). The total line luminosity is $$L_{\rm BLR} = \eta_{\rm BLR}\, f_{\rm cov}^{\rm BLR}\, L_{\rm disc},$$ with covering fraction $f_{\rm cov}^{\rm BLR} \sim 0.1$ and $\eta_{\rm BLR} \approx 0.08$, the fraction of intercepted continuum re-emitted as broad lines.

An optional Fe II pseudo-continuum adds broad features at 2200--3000 Å and 4400--5400 Å, built from Gaussians at the principal Fe II multiplet wavelengths (Tsuzuki et al. 2006; Kovačević et al. 2010). Its strength is set by the Fe II/H$\beta$ ratio (Boroson and Green 1992).

The BLR is visible only for Type 1 sightlines, through the mask of Equation {eq}`eq-agn-mask`.

(app-polar-dust)=

## Polar Dust

Optically thin dust above the torus opening, along Type 1 sightlines, attenuates the disc as SMC-like dust (Pei 1992) with color excess $E(B{-}V)$ and $R_V = 2.93$. Its visibility is a sigmoid in $\cos i$ with the same boundary as the torus screen, $$M(\cos i) = \sigma\!\left[s\,(\cos i - \cos i_{\rm crit})\right],
\quad i_{\rm crit} = 90^\circ - \theta_{\rm torus},

$$ (eq-polar-mask)
 with sharpness $s = 40$ (a width of 0.025 in $\cos i$). Type 2 sightlines are unaffected by polar dust.

The `law` option sets the extinction curve: `smc` (Pei 1992, the default), `calzetti` (Calzetti et al. 2000, zero beyond 3.1 $\mu$m), `gaskell` (Gaskell et al. 2004), or `bongiorno` (Bongiorno et al. 2012; $k = 1.39\,\lambda_{\mu\rm m}^{-1.2}$ above 100 nm).

The polar cone shares the opening angle of the selected torus. For SKIRTOR this is `agn_oa_skirtor`, and the polar cone is $i_{\rm crit} = 90^\circ - \texttt{agn\_oa\_skirtor}$. For the Fritz et al. (2006) library it is `agn_fritz_oa` $\in \{20, 40, 60\}$, the half-angle of the dust-free polar cone. `agn_polar_oa`, when positive, overrides the angle for the cone alone.

The absorbed luminosity is re-emitted as a modified blackbody: $$L_\nu^{\rm polar} \propto \left[1 - \exp\!\left(-\!\left(\frac{\lambda_0}{\lambda}\right)^{\!\beta}\right)\right] B_\nu(T),

$$ (eq-polar-reemit)
 with $T = 100$ K, $\beta = 1.6$ and $\lambda_0 = 200\,\mu$m by default. The normalization conserves energy, $\int L_\nu^{\rm polar}\,d\nu = \int L_\nu^{\rm abs}\,d\nu$.

Polar dust is disabled with the CAT3D-Wind torus (Hönig and Kishimoto 2017), whose wind component already covers polar-direction reprocessing.

(app-agn-nebular)=

## AGN-Ionized Nebular Emission

Hard ionizing photons from the disc photoionize the NLR. Three backends are available, with different trade-offs.

- **Analytic** (Groves et al. 2004). Fixed line ratios with Gaussian profiles of FWHM 500 km s$^{-1}$, scaled by $f_{\rm cov}^{\rm NLR} L_{\rm acc}$. Line ratios do not change with luminosity or gas conditions.
- **Feltre et al. (2016) CLOUDY grids.** Interpolated in $\alpha_{\rm pl}$, $\log U$, $\log n_{\rm H}$, $\log Z/Z_\odot$ and the dust-to-metal ratio $\xi_d$, with a $C^2$-continuous triweight kernel. The EUV slope and $\xi_d$ are tabulated on four and three nodes ($\alpha_{\rm pl} \in \{-2.0, -1.7, -1.4, -1.2\}$, $\xi_d \in \{0.1, 0.3, 0.5\}$), so they are sampled coarsely. Nitrogen tracks oxygen at solar N/O.
- **Cue** (Li et al. 2025). Accepts a continuous 7-parameter ionizing spectrum and free N/O and C/O. Its accuracy is about 5% in log line luminosities relative to CLOUDY. The Cue training set does not include $\xi_d$. This is the recommended choice for a finely resolved ionizing spectrum and free abundance ratios.

With the Cue backend and a physical disc, the disc sets the NLR input. The EUV spectrum below 912 Å is characterized by $\alpha_{\rm pl}$ (for a single power law all four Cue segment slopes equal $-\alpha_{\rm pl}$ in wavelength space). The ionizing rate $Q_{H,\rm AGN}$ follows from $L_{\rm acc}$ and $\alpha_{\rm pl}$. As $\dot{m}$ rises, the EUV hardens, $Q_{H,\rm AGN}$ increases and the predicted BPT position moves. A fixed-$\alpha_{\rm pl}$ model cannot capture this.

The galaxy's total nebular emission is the sum of the stellar HII-region term and the AGN NLR term: $$L_\nu^{\rm neb} =
  (1 - f_{\rm esc})\,Q_{H,\star}\,\ell_\nu^{\rm Cue}(\boldsymbol{\theta}_{\rm HII})
  \;+\;
  f_{\rm cov}^{\rm NLR}\,Q_{H,\rm AGN}\,\ell_\nu^{\rm Cue}(\boldsymbol{\theta}_{\rm NLR}),

$$ (eq-total-nebular)
 where $\ell_\nu^{\rm Cue}$ is the Cue luminosity per ionizing photon and $\boldsymbol{\theta}_{\rm HII}$ and $\boldsymbol{\theta}_{\rm NLR}$ are independent gas parameter vectors.

(app-agn-backends)=

## Backends and Presets

Each zone is served by a backend, selected at model construction with its `type`. Table {ref}`1 <tab-agn-backends>` lists them. The parameter counts give the free parameters beyond the shared engine parameters ($M_{\rm BH}$, $\dot{m}$, $a_\star$, $\cos i$).

(tab-agn-backends)=

| Node | Backend | Params | Source | Notes |
|:---|:---|:--:|:---|:---|
| Disc | `powerlaw` | 3 | --- | $f_\nu \propto \nu^\alpha e^{-h\nu/kT_{\max}}$ |
|  | `broken_pl` | 2 | X-CIGALE (Yang et al. 2020) | Broken power law; optional tilt $\delta_{\rm AGN}$ |
|  | `multicolor` | 6 | --- | Shakura--Sunyaev with spin |
|  | `qsosed` | 3 | Kubota and Done 2018 | Three-zone disc; geometry fixed |
|  | `relagn` | 10 | Hagen and Done 2023 | Three-zone disc with GR corrections |
|  | `adaf` | 6 | --- | ADAF with truncated disc |
|  | `adaf_lopez2024` | 1 | CIGALE `skirtor2016` `disk_type = 2` | ADAF-to-thin-disc blend; `agn_cigale_adaf_delta` $\in [0, 1]$ (0 = ADAF) |
|  | `qsogen` | 9 | Temple et al. 2021 | Empirical quasar SED |
| Torus | `skirtor_grid` | 7 | Stalevski et al. 2016 | Clumpy RT templates (default) |
|  | `cat3d_wind` | 3 | AGNfitter-rX (Martínez-Ramírez et al. 2024) | Clumpy disc with polar wind; replaces polar dust |
|  | `simple` | 4 | --- | Single-temperature toy model; deprecated |
| NLR | `analytic` | 3 | Groves et al. 2004 | Fixed line ratios |
|  | `feltre` | 5 | Feltre et al. 2016 | CLOUDY grids; $\xi_d$ |
|  | `cue` | 7 | Li et al. 2025 | Neural emulator; free N/O, C/O |
| X-ray | `alpha_ox` | 2 | X-CIGALE (Yang et al. 2020) | Just et al. 2007 $\alpha_{\rm ox}$ bridge |
|  | `alpha_ox_aniso` | 2 | CIGALE | Adds viewing-angle anisotropy |
|  | `physical` | 0 | qsosed/RELAGN | Corona from the disc model |
| Radio | `bell2003` | 2 | Bell 2003 | Constant $q_{\rm IR}=2.64$ |
|  | `delvecchio2021` | 4 | Delvecchio et al. 2021 | $q(M_\star,z)$ |
|  | `mccheyne2022` | 4 | McCheyne et al. 2022 | $q(M_\star,z)$ |
|  | `+ free-free` | +2 | Murphy et al. 2011 | Thermal term ($T_e$, $\alpha_{\rm ff}$) |
|  | `+ AGN power law` | +2 | --- | Radio loudness and $\alpha_{\rm jet}$ |
|  | `+ AGN double power law` | +4 | AGNfitter-rX | Adds turnover $\nu_t$ and curvature |

: AGN backends at each node. Radio entries are described in {ref}`app-radio-module`.

Presets select a backend at every node to reproduce a published configuration. Users can override any single backend within a preset.

| Preset | Disc | Torus |
|:---|:---|:---|
| `simple` | power law | simple (single temperature) |
| `standard` | multicolor (Shakura--Sunyaev) | two-temperature |
| `multicolor_agn` | multicolor with spin | two-temperature |
| `kubota_done_full` | three-zone K&D | two-temperature |
| `skirtor` | power law | SKIRTOR clumpy torus |
| `adaf` | ADAF with truncated disc | simple |
| `unified_nlr_blr` | three-zone K&D with NLR/BLR | two-temperature with polar dust |

: AGN presets.

## References

Antonucci, Robert. 1993. "Unified models for active galactic nuclei and quasars." 31 (January): 473--521. <https://doi.org/10.1146/annurev.aa.31.090193.002353>.

Baldwin, J. A., M. M. Phillips, and R. Terlevich. 1981. "Classification parameters for the emission-line spectra of extragalactic objects." 93 (February): 5--19. <https://doi.org/10.1086/130766>.

Beloborodov, Andrei M. 1999. "Plasma Ejection from Magnetic Flares and the X-Ray Spectrum of Cygnus X-1." 510: L123--26. <https://doi.org/10.1086/311810>.

Bongiorno, A., A. Merloni, M. Brusa, et al. 2012. "Accreting Supermassive Black Holes in the COSMOS Field and the Connection to Their Host Galaxies." *Monthly Notices of the Royal Astronomical Society* 427: 3103. <https://doi.org/10.1111/j.1365-2966.2012.22089.x>.

Boroson, Todd A., and Richard F. Green. 1992. "The Emission-Line Properties of Low-Redshift Quasi-stellar Objects." 80 (May): 109. <https://doi.org/10.1086/191661>.

Calzetti, Daniela, Lee Armus, Ralph C. Bohlin, Anne L. Kinney, Jan Koornneef, and Thaisa Storchi-Bergmann. 2000. "The Dust Content and Opacity of Actively Star-forming Galaxies." 533 (2): 682--95. <https://doi.org/10.1086/308692>.

Delvecchio, I., E. Daddi, M. T. Sargent, et al. 2021. "The infrared-radio correlation of star-forming galaxies is strongly $M_{\star}$-dependent but nearly redshift-invariant since $z \sim 4$." 647 (March): A123. <https://doi.org/10.1051/0004-6361/202039647>.

Feltre, A., S. Charlot, and J. Gutkin. 2016. "Nuclear activity versus star formation: emission-line diagnostics at ultraviolet and optical wavelengths." 456 (3): 3354--74. <https://doi.org/10.1093/mnras/stv2794>.

Gaskell, C. M., U. Goosmann, R. F. Antonucci, et al. 2004. "The Nuclear Reddening Curve for Active Galactic Nuclei and the Shape of the Infrared to X-Ray Continuum." *The Astrophysical Journal*. <https://doi.org/10.1086/423885>.

Groves, Brent, Michael Dopita, and Ralph Sutherland. 2004. "Dusty, radiation pressure dominated photoionization: The solution to the narrow line region problem." In *The Interplay Among Black Holes, Stars and ISM in Galactic Nuclei*, edited by Thaisa Storchi-Bergmann, Luis C. Ho, and Henrique R. Schmitt, vol. 222. IAU Symposium. <https://doi.org/10.1017/S1743921304002224>.

Hagen, Scott, and Chris Done. 2023. "RELAGN: a relativistic multi-component AGN spectral model." 525: 3455--67. <https://doi.org/10.1093/mnras/stad2499>.

Hönig, Sebastian F., and Makoto Kishimoto. 2017. "Dusty Winds in Active Galactic Nuclei: Reconciling Observations with Models." 838: L20. <https://doi.org/10.3847/2041-8213/aa6838>.

Kovačević, Jelena, Luka Č. Popović, and Milan S. Dimitrijević. 2010. "Analysis of Optical Fe II Emission in a Sample of Active Galactic Nucleus Spectra." 189: 15--36. <https://doi.org/10.1088/0067-0049/189/1/15>.

Kubota, Aya, and Chris Done. 2018. "A physical model of the broad-band continuum of AGN and its implications for the UV/X relation and optical variability." 480 (1): 1247--62. <https://doi.org/10.1093/mnras/sty1890>.

Li, Yijia, Joel Leja, Benjamin D. Johnson, Sandro Tacchella, et al. 2025. "Cue: A Fast and Flexible Photoionization Emulator for Modeling Nebular Emission Powered by Almost Any Ionizing Spectrum." *The Astrophysical Journal* 986: 9. <https://doi.org/10.3847/1538-4357/adcab4>.

Mahadevan, Rohan. 1997. "Scaling Laws for Advection-dominated Flows: Applications to Low-Luminosity Galactic Nuclei." 477: 585--601. <https://doi.org/10.1086/303727>.

Martínez-Ramírez, Gabriela C., Gabriela Calistro Rivera, Elisabeta Lusso, and Francesco Shankar. 2024. "AGNFITTER-RX: Modeling the radio-to-X-ray spectral energy distributions of AGNs." *Astronomy & Astrophysics*. <https://doi.org/10.1051/0004-6361/202449329>.

Murphy, E. J., J. J. Condon, E. Schinnerer, et al. 2011. "Calibrating Extinction-free Star Formation Rate Diagnostics with 33 GHz Free-free Emission in NGC 6946." 737 (2): 67. <https://doi.org/10.1088/0004-637X/737/2/67>.

Narayan, Ramesh, and Insu Yi. 1994. "Advection-dominated Accretion: A Self-similar Solution." 428: L13. <https://doi.org/10.1086/187381>.

Pei, Yichuan C. 1992. "Interstellar Dust from the Milky Way to the Magellanic Clouds." 395 (August): 130. <https://doi.org/10.1086/171637>.

Stalevski, Marko, Claudio Ricci, Yoshihiro Ueda, Paulina Lira, Jacopo Fritz, and Maarten Baes. 2016. "The dust covering factor in active galactic nuclei." 458: 2288--302. <https://doi.org/10.1093/mnras/stw444>.

Temple, Matthew J., Paul C. Hewett, and Manda Banerji. 2021. "QSOgen: a model of the UV-to-submillimetre spectral energy distributions of quasars." 508: 737--54. <https://doi.org/10.1093/mnras/stab2586>.

Tsuzuki, Yuka, Kimiaki Kawara, Yuzuru Yoshii, Shinki Oyabu, Toshihiko Tanabé, and Yoshiki Matsuoka. 2006. "Fe II Emission in 14 Low-Redshift Quasars. I. Observations." 650: 57--79. <https://doi.org/10.1086/506376>.

Urry, C. Megan, and Paolo Padovani. 1995. "Unified Schemes for Radio-Loud Active Galactic Nuclei." 107: 803. <https://doi.org/10.1086/133630>.

Vanden Berk, Daniel E., Gordon T. Richards, Amanda Bauer, et al. 2001. "Composite Quasar Spectra from the Sloan Digital Sky Survey." 122: 549--64. <https://doi.org/10.1086/321167>.

Yang, Guang, Médéric Boquien, Véronique Buat, et al. 2020. "X-CIGALE: fitting AGN/galaxy SEDs from X-ray to infrared." 491: 740--57. <https://doi.org/10.1093/mnras/stz3001>.

