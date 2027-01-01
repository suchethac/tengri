(app-agn-details)=

# AGN Emission

(app-agn-design)=

## Design Philosophy

Existing SED-fitting codes each cover a subset of AGN physics: X-CIGALE (Yang et al. 2020, 2022) provides an $\alpha_{\rm ox}$ disc--corona bridge, SKIRTOR torus, and polar dust but no AGN-ionized emission lines; BEAGLE-AGN (Vidal-Garcı́a et al. 2024) uses CLOUDY grids to predict NLR emission but fixes nitrogen abundance; AGNfitter-rX (Martı́nez-Ramı́rez et al. 2024) provides flexible torus and radio backends but no nebular emission; Synthesizer (Lovell et al. 2025) introduces an emission-tree architecture but is a forward-modeling code without fitting infrastructure (see Table {ref}`4 <tab-agn-comparison>` for a detailed comparison).

tengri's unified AGN framework synthesizes these capabilities into a single, modular, differentiable pipeline. The guiding principle is *causal energy flow with backend-swappable nodes*: the accretion engine ($M_{\rm BH}$, $\dot{m}$) sets the bolometric luminosity, photons propagate outward through successive emission zones, and at each zone the radiation is decomposed into incident, nebular, transmitted, and escaped channels. Every zone is served by an interchangeable backend, and presets wire backends together to reproduce existing codes' configurations. The emission-tree architecture follows Synthesizer (Lovell et al. 2025); disc physics from qsosed/RELAGN (Kubota and Done 2018; Hagen and Done 2023); the $\alpha_{\rm ox}$ bridge and polar dust from X-CIGALE; the CAT3D-Wind torus from AGNfitter-rX; the Feltre NLR grids from BEAGLE-AGN, all reimplemented in pure JAX for differentiability. The novel contributions are: (1) a self-consistent disc$\to$NLR pipeline via the Cue emulator ({ref}`app-agn-nebular`), where NLR line ratios shift with accretion rate; (2) free N/O and C/O abundance ratios enabling BPT-diagram fitting; and (3) full JAX differentiability of $\sim$20 AGN parameters.

(app-unified-agn)=

## Unified AGN Emission Framework

#### Physical picture: energy flow from the accretion engine outward.

The central engine is a supermassive black hole (SMBH) of mass $M_{\rm BH}$ accreting at Eddington ratio $\dot{m} \equiv L_{\rm bol}/L_{\rm Edd}$, where $L_{\rm Edd} = 4\pi G M_{\rm BH} m_p c / \sigma_T
\approx 1.26 \times 10^{38} (M_{\rm BH}/M_\odot)\;\mathrm{erg\,s^{-1}}$. Gravitational energy released in the accretion disc is the primary power source for the entire AGN. Photons produced in the disc propagate outward through successive physical zones, each of which intercepts, reprocesses, or transmits a fraction of the radiation. The observed SED depends on which zones lie along the line of sight, which is set by the inclination angle $i$ relative to the torus opening angle $\theta_{\rm torus}$ (the AGN unification scheme; Antonucci (1993; Urry and Padovani 1995)).

The energy flow proceeds as follows:

1.  **Accretion disc** (UV/optical, $\sim$1000--10000 Å). Gravitational energy is radiated as thermal emission from an optically thick, geometrically thin disc, producing the "big blue bump" that dominates the rest-frame UV. For the physical disc backends (`qsosed`, `relagn`), the disc is further stratified into three radial zones: an outer standard disc (Shakura--Sunyaev), a warm Comptonization region that bridges the UV to soft X-rays, and a hot inner corona ({ref}`app-xray-module`).

2.  **Hot corona** (X-ray, $\sim$0.1--300 keV). A fraction $f_{\rm hard} \approx 0.02$ of the accretion luminosity is dissipated in a hot, optically thin plasma above the inner disc. This corona upscatters seed photons from the disc via inverse Compton scattering, producing a power-law X-ray spectrum $L_\nu \propto E^{1-\Gamma} e^{-E/E_{\rm cut}}$. The corona emission is moderately anisotropic ($L_X \propto 1 + \cos\theta$; Yang et al. (2022)).

3.  **Broad-line region** (BLR; optical/UV emission lines, FWHM $\sim$1000--10000 km s$^{-1}$). Dense gas clouds ($n_{\rm H} \sim 10^{9}$--$10^{11}\,{\rm cm}^{-3}$) orbiting at $r \sim 0.01$--$0.1\,$pc are photoionized by the disc UV/EUV radiation. A covering fraction $f_{\rm cov}^{\rm BLR}
      \sim 0.1$ of the disc luminosity is intercepted. The BLR lies inside the torus and is visible only for Type 1 sightlines ($i < 90^\circ - \theta_{\rm torus}$); for Type 2 orientations it is obscured.

4.  **Polar dust** (FIR, $\sim$30--200 $\mu$m). Along Type 1 sightlines, optically thin dust at polar latitudes (above the torus opening) moderately reddens the disc continuum with SMC-like extinction, and re-emits the absorbed energy as a modified blackbody at $T \sim 100$ K ({ref}`app-polar-dust`).

5.  **Narrow-line region** (NLR; optical forbidden lines, FWHM $\sim$200--1000 km s$^{-1}$). Lower-density gas ($n_{\rm H} \sim 10^{2}$--$10^{4}\,{\rm cm}^{-3}$) on kpc scales is photoionized by the AGN EUV radiation, producing forbidden lines (\O [iii\] $\lambda 5007$, \N [ii\] $\lambda 6583$, \S [ii\] $\lambda\lambda 6716,6731$) and recombination lines (H$\alpha$, H$\beta$). The NLR extends beyond the torus opening and is visible at *all* inclinations. A covering fraction $f_{\rm cov}^{\rm NLR} \sim 0.1$ determines the fraction of ionizing photons intercepted. The line ratios depend on the shape of the ionizing spectrum, the gas metallicity, density, and abundance ratios, this is the physical basis for the BPT diagnostic diagram (Baldwin et al. 1981).

6.  **Dusty torus** (MIR/FIR, $\sim$1--100 $\mu$m). A geometrically thick distribution of dusty clouds surrounding the central engine at $r \sim 0.1$--$10\,$pc absorbs the UV/optical disc and corona radiation and reprocesses it as thermal infrared emission. The torus geometry (opening angle $\theta_{\rm torus}$, radial and angular density profiles) determines the covering fraction and the viewing-angle-dependent IR SED. The torus is responsible for the AGN unification: Type 1 AGN are viewed through the polar opening (disc and BLR visible), while Type 2 AGN are viewed through the torus (disc and BLR obscured).

7.  **X-ray binaries** (XRBs; X-ray, $\sim$0.5--10 keV). High-mass X-ray binaries (HMXBs, scaling with star-formation rate) and low-mass X-ray binaries (LMXBs, scaling with stellar mass) contribute galaxy-origin X-ray emission independent of the AGN.

8.  **Radio** (synchrotron, $\sim$0.1--100 GHz). Synchrotron emission from supernova remnants (scaling with SFR via the FIR--radio correlation) and, for radio-loud AGN, relativistic jets produce radio continuum.

#### Photon-path decomposition.

Following the Synthesizer `UnifiedAGN` formalism (Lovell et al. 2025), we track photons through each emission zone using an explicit incident/nebular/transmitted/escaped decomposition. For each zone (BLR, NLR, torus), the incident radiation from the disc is partitioned into three channels governed by the covering fraction $f_{\rm cov}$: $$L_\nu^{\rm zone} = f_{\rm cov}\bigl[L_\nu^{\rm neb} + L_\nu^{\rm trans}\bigr]
  + (1 - f_{\rm cov})\,L_\nu^{\rm esc},

$$ (eq-agn-zone-decomp)
 where $L_\nu^{\rm neb}$ is the nebular emission (lines $+$ continuum) produced by the photoionized gas, $L_\nu^{\rm trans}$ is the transmitted continuum (the disc spectrum attenuated by passage through the gas), and $L_\nu^{\rm esc}$ is the fraction of the incident radiation that escapes without interacting with the zone. Energy conservation requires that the absorbed luminosity, $$L_{\rm abs} = \int \bigl(L_\nu^{\rm inc} - L_\nu^{\rm trans}
  - L_\nu^{\rm neb}\bigr)\,d\nu,$$ is reprocessed: as thermal IR emission (for the torus and polar dust), or as emission lines and free--free/bound--free continuum (for the BLR and NLR). This decomposition ensures that the covering fractions $f_{\rm cov}^{\rm BLR}$ and $f_{\rm cov}^{\rm NLR}$ simultaneously and self-consistently control the disc attenuation, the nebular line normalization, and the torus reprocessing budget.

#### Total observed AGN SED.

The complete AGN SED at viewing angle $\theta$ is: $$\begin{aligned}

L_\nu^{\rm AGN}(\theta) &= M_{\rm disc}(\theta)\,
  \bigl[L_\nu^{\rm disc,trans} + L_\nu^{\rm disc,esc}\bigr]
  \nonumber \\
&\quad + L_\nu^{\rm torus}(\theta)
  + L_\nu^{\rm polar}(\theta) \nonumber \\
&\quad + M_{\rm BLR}(\theta)\, L_\nu^{\rm BLR}
  + L_\nu^{\rm NLR} \nonumber \\
&\quad + L_\nu^{\rm X\text{-}ray}(\theta)
  + L_\nu^{\rm radio},
\end{aligned}

$$ (eq-agn-total)
 where $M_{\rm disc}$ and $M_{\rm BLR}$ are hard Type 1/2 masks (Equation {eq}`eq-agn-mask`) that suppress the disc and BLR for Type 2 sightlines: weight 1 where $\cos i > \sin\Phi$ ($\Phi$ the torus half-opening angle from the equator), 0 otherwise, so a sightline exactly at the edge is obscured; zero gradient in the inclination through the mask. CIGALE uses the same step, except that its `skirtor2016` module still applies polar reddening exactly at the edge. The NLR emission is isotropic (no mask). The total galaxy SED is the sum of the stellar component (with its own dust attenuation, HII nebular emission, and dust IR emission) and $L_\nu^{\rm AGN}$.

#### Self-consistency chains.

Three internal consistency relations wire components together, ensuring that changes to the accretion engine propagate causally through the tree:

1.  **Chain 1: Disc $\to$ Corona** (reimplemented from qsosed/RELAGN). For the physical disc backends, the accretion flow is stratified into three radial zones following Kubota and Done (2018): an outer standard disc (Shakura--Sunyaev), a warm Comptonization region ($kT_e \sim 0.2$ keV, $\tau \sim 10$--20), and a hot inner corona ($kT_e \sim 100$ keV, $\tau \sim 1$). All three zones share a single Novikov--Thorne emissivity profile. The corona dissipates a luminosity $L_{\rm diss} \approx 0.02\,L_{\rm Edd}$, and the hard X-ray photon index is derived self-consistently from the energy balance via the Beloborodov (1999) relation (Equation {eq}`eq-beloborodov`). As $\dot{m}$ increases, the corona truncation radius $R_{\rm hot}$ shrinks, the corona intercepts more seed photons, and $\Gamma_{\rm hot}$ steepens,  matching the observed $\Gamma$--$\dot{m}$ correlation. Our JAX reimplementation follows the qsosed code (Quera-Bofarull) and RELAGN (Hagen and Done 2023) as reference; those codes use numpy/scipy and are not JIT-compatible. For simpler disc backends, the corona is connected via the empirical $\alpha_{\rm ox}$ bridge ({ref}`app-xray-module`).

2.  **Chain 2: Disc $\to$ Ionizing field $\to$ NLR lines** (novel to tengri). The disc EUV output (below 912 Å) determines the shape of the ionizing spectrum incident on the NLR. This spectrum is characterized by the 7-parameter piecewise power-law accepted by the Cue neural emulator (Li et al. 2025), which predicts physically consistent NLR emission-line luminosities as a function of the ionizing shape and five gas parameters ($\log U$, $\log n_{\rm H}$, $\log Z$, $\log {\rm N/O}$, $\log {\rm C/O}$). As $\dot{m}$ varies, the EUV spectrum hardens, the ionizing photon production rate $Q_H$ increases, and the predicted position on the BPT diagram shifts accordingly. No other SED-fitting code implements this self-consistent coupling between the accretion physics and the narrow-line emission ({ref}`app-agn-nebular`).

3.  **Chain 3: Polar dust $\leftrightarrow$ Torus energy budget** (following X-CIGALE). Following Yang et al. (2020), optically thin polar dust along Type 1 sightlines attenuates the disc before the torus intercepts radiation. The absorbed luminosity is reemitted as a gray body with strict energy conservation ({ref}`app-polar-dust`). When the CAT3D-Wind torus model (Hönig and Kishimoto 2017) is selected, the separate polar-dust node is disabled because the wind component already accounts for polar-direction reprocessing.

#### Geometric masking.

Type 1 and Type 2 orientations are distinguished by the inclination angle $i$ relative to the torus half-opening angle $\theta_{\rm torus}$. The disc and BLR are visible only for Type 1 sightlines ($i < 90^\circ - \theta_{\rm torus}$); the NLR extends beyond the torus and is visible at all angles. The mask is a hard step $$M(\cos i) = \begin{cases} 1 & \cos i > \sin\theta_{\rm torus} \\ 0 & \text{otherwise} \end{cases},
\quad i_{\rm crit} = 90^\circ - \theta_{\rm torus},

$$ (eq-agn-mask)
 with zero gradient in the inclination through the mask. A sightline exactly on the edge is obscured. CIGALE uses the same step.

(app-kd-approximations)=

## K&D Three-Zone Disc Model

The physical disc backend (`qsosed`) implements the Kubota and Done (2018) three-zone accretion disc model in JAX. Three radial zones: (1) outer standard disc (Shakura--Sunyaev), (2) warm Comptonization region ($kT_e \sim 0.2$ keV, $\tau \sim 10$--20), (3) hot inner corona ($kT_e \sim 100$ keV, $\tau \sim 1$). All zones share the Novikov--Thorne emissivity $T(r) = T_{\rm in}\bigl(r/r_{\rm in}\bigr)^{-3/4}\bigl[1 - \sqrt{r_{\rm in}/r}\bigr]^{1/4}$ and radiative efficiency $\eta = 1 - \sqrt{1 - 2/(3\,r_{\rm ISCO})}$.

Corona dissipates $L_{\rm diss} \approx 0.02\,L_{\rm Edd}$; hard X-ray photon index derived self-consistently from $$\Gamma_{\rm hot} = \tfrac{7}{3}\left(\frac{L_{\rm diss}}{L_{\rm seed}}\right)^{\!-0.1}.

$$ (eq-beloborodov-text)

#### Inclination and the meaning of `agn_log_lbol`.

`agn_log_lbol` is the accretion power $L_{\rm acc}$ radiated into all directions, $\log_{10}(L_{\rm acc}/L_\odot)$; it does not depend on the inclination, and neither do $\dot{m} = L_{\rm acc}/L_{\rm Edd}$, $T(r)$, $R_{\rm hot}$ or $R_{\rm warm}$. The outer disc and the warm Comptonization region are optically thick and radiate $\propto\cos i$; the hot corona is optically thin and isotropic (Kubota and Done 2018, Sects. 2.1 and 2.2). With $D_\nu$ the angle-integrated spectrum of the disc and warm zones (both faces), $H_\nu$ that of the corona and $L_{\rm acc} = \int (D_\nu + H_\nu)\,d\nu$, the observed spectrum is $$L_\nu(i) = 2\cos i\,D_\nu + H_\nu,$$ the luminosity density an observer at inclination $i$ assigns assuming isotropy. At $\cos i = 0.5$ the line-of-sight power equals $L_{\rm acc}$, face-on the disc is twice as luminous, and the mean of $\int L_\nu(i)\,d\nu$ over $\cos i \in [0, 1]$ is $L_{\rm acc}$. The `multicolor` and `relagn` discs follow the same law, $L_\nu(i) = 2\cos i\,D_\nu$.

With a SKIRTOR or Fritz torus and `agn_norm="cigale_joint"`, an active `agn_ir_frac` (the CIGALE $f_{\rm AGN}$) sets one power, $P_{\rm AGN} = L_{\rm dust}\,f/(1-f)$, for the whole AGN. Which light the fraction is taken of is set by the window `agn={'ir_frac_window': (lambda_min_um, lambda_max_um)}` (CIGALE's `lambda_fracAGN`, also spelled `'5/20'`). With the default `(0, 0)`, $f$ is the fraction of the total dust luminosity and $L_{\rm dust}$ is the host's total dust luminosity. With a window $[\lambda_1, \lambda_2]$, $f$ is the AGN fraction of the total light in that window: $P_{\rm AGN} = f/(1-f)\,H\,D/W$, with $H$ and $W$ the host and AGN window luminosities, $H = \int_{\lambda_1}^{\lambda_2} L_{\lambda,{\rm host}}\,d\lambda$ and $W = \int_{\lambda_1}^{\lambda_2} L_{\lambda,{\rm AGN}}\,d\lambda$, and $D$ the AGN dust luminosity; the host is the stellar, nebular and dust-emission SED without the AGN. A monochromatic window $\lambda_1 = \lambda_2$ replaces $H$ and $W$ by the $L_\lambda$ values at that wavelength. This is the definition of CIGALE's `skirtor2016` module (`lambda_fracAGN`, `skirtor2016.py:473-498`). The window changes only the scale of $P_{\rm AGN}$; the disc and torus split and the energy ledger are unchanged. A window needs a non-zero `agn_ir_frac` and must lie within the model's rest wavelength grid. and the disc is tied to it as in CIGALE's `skirtor2016` and `fritz2006` modules: the disc carries $P_{\rm AGN}\,R$, with $R$ the library's disc-to-dust ratio at the viewing angle. The tie normalizes the optically thick disc and warm zone $D_\nu$ only. A hot corona is not reprocessed by the library's disc, so it keeps the ratio the accretion model assigns it, in angle-integrated powers: $P_H = [f_{\rm cor}/(1-f_{\rm cor})]\,P_{D,{\rm tied}}$, with $f_{\rm cor}$ the corona's share of the accretion power at the declared $M_{\rm BH}$ and Eddington ratio and $P_{D,{\rm tied}}$ the tied disc's power over all directions (its face-on library power times the mean of the library's anisotropy $\cos i\,(1+2\cos i)/3$ over the viewing hemisphere, $7/18$; a Fritz disc is isotropic). The corona is isotropic: per unit intrinsic disc power it is the same at every viewing angle (at fixed $P_{\rm AGN}$ it rises with inclination together with the intrinsic disc, because the library normalizes each viewing-angle record to its own observed dust luminosity, as CIGALE does), and on a Type-2 sightline it is dimmed by the torus screen's dust extinction. **For a disc with a corona the AGN's total power therefore exceeds the tied disc's power by the corona's share**: $f_{\rm cor}/(1-f_{\rm cor}) = 0.0063,\ 2.06,\ 2.30$ at $\log M_{\rm BH} = 6,\ 8,\ 10$ (Eddington ratios 3, 0.03, 3$\times10^{-4}$ at $\log L_{\rm acc} = 11$); at $\log M_{\rm BH} = 8$ disc plus corona is about three times the disc alone. For X-rays on an obscured sightline, absorb with the X-ray component's column density: the corona of the disc block is attenuated only by the screen's dust extinction, which is nearly transparent above about 5 keV. A disc without a corona is tied whole. The intrinsic 2500 and 4400 Å luminosities that anchor $\alpha_{\rm ox}$ and the radio loudness (`L_2500_intrinsic`, `L_4400_intrinsic`) are those of the disc as normalized in the model, so the X-ray and radio components follow $f_{\rm AGN}$ with the torus; they are read at the 30° reference of CIGALE's `intrin_Lnu_2500A_30deg`. The window needs the composable AGN (its disc, torus and polar pieces supply the dust luminosity); a window on a monolithic model is refused at build.

Under `agn_norm="conserving"` the emission lines are debited from the disc as the fraction $E_{\rm lines}/L_{\rm acc}$ of its accretion power, $L_{\rm acc} = 10^{\mathtt{agn\_log\_lbol}} L_\odot$, which the `kubota_done` and `multicolor` discs report in closed form.

The AGN publishes the line-of-sight isotropic-equivalent bolometric luminosity of its direct emission (before the torus screen and the polar dust) as `log_L_agn_direct_los`, $\log_{10}\int L_\nu(i)\,d\nu$ in dex re erg s$^{-1}$. This is the key to compare with a catalog $L_{\rm bol}$ obtained from a bolometric correction; `L_agn_bol` is $L_{\rm acc}$.

#### Energy ledger of the composable AGN.

The composable AGN reports where its power goes, as properties computed when you ask for them: `pred.properties["log_L_agn_disc"]`, `pred.log_L_agn_disc`, or `model.predict_properties(params, names=("log_L_agn_disc", ...))`, which works under `jax.jit` and `jax.vmap`. They are listed in `model.available_properties`. The ledger evaluates the AGN along a set of sightlines, which takes a few seconds to compile the first time; `model.predict` and `model.predict_photometry` do not compute it. For each piece of the SED, the disc (with its corona), the torus, the emission lines (NLR, BLR and FeII together) and the polar dust, it reports two powers in dex re erg s$^{-1}$, each with a solar-luminosity sibling (`L_agn_<piece>_lsun`):

- `log_L_agn_<piece>`, the power integrated over all directions, $\int_0^1 P(\mu)\,d\mu$ with $P(\mu)$ the frequency integral of the piece as emitted along $\mu = \cos i$;
- `log_L_agn_<piece>_los`, the frequency integral of the piece as emitted along `agn_inc_deg` (degrees from the polar axis, 0 = face-on, 90 = edge-on), which is the integral of that piece of the SED.

`log_L_agn_los` is the sum of the line-of-sight pieces, the integral of `sed_agn`. The power a piece carries but does not emit, because the torus screen, the polar dust, an attenuation block or the disc reddening removes it, is `log_L_agn_disc_unemitted`, `log_L_agn_lines_unemitted` and `log_L_agn_torus_unemitted` (integrated over all directions). The torus does not re-emit the disc light it hides; that light is in `log_L_agn_disc_unemitted`. `log_L_agn_power` is the AGN dust power the torus and the polar dust are normalized on, CIGALE's $P_{\rm AGN}$. All powers are scaled by `agn_lum_ratio` with the SED.

On a recipe whose normalization debits every piece from the accretion power (`agn_norm="conserving"`, or `"cigale_joint"` without line blocks and without an active `agn_ir_frac` tie), the angle-integrated pieces and the unemitted ones add up to `agn_lum_ratio` $\times\,L_{\rm acc}$, and `agn_ledger_closed` is 1. It is 0 for the self-contained quasar templates (`grahsp`, `grahsp_mn12` and `qsogen` tori; the `grahsp_sbpl`, `grahsp_netzer` and `qsogen` discs, whose parameter is their 5100 Å or template scale; the `schartmann2005_skirtor_atten` disc, which removes light inside the block), for `agn_norm="independent"`, for `"cigale_joint"` with lines (added on top of the disc, as CIGALE adds nebular emission) or with an active tie (normalized on $P_{\rm AGN}$, not on $L_{\rm acc}$), and for the `polar_dust` block beside a Fritz, `nenkova_agnfitter` (`_2p`, `_3p`) or `skirtor_agnfitter_1p` torus, whose dust budget is split on the torus's line-of-sight power. Building one of the first two kinds emits a `RecipeWarning` that names the reason. Each power equals the integral of its piece of the SED to $10^{-6}$, and a conserving recipe closes on $L_{\rm acc}$ to $10^{-6}$. The exceptions are the `richards2006` disc, whose spectrum integrates to $1.2\times10^{-4}$ above $L_{\rm acc}$, and the toy `nenkova` torus, $2.1\times10^{-4}$ above its share.


Translating this model into a fully differentiable JAX pipeline requires replacing several non-differentiable operations with smooth approximations. Table {ref}`1 <tab-kd-approximations>` summarizes the key choices and their accuracy relative to the reference qsosed implementation (Kubota and Done 2019).

(tab-kd-approximations)=

| Component | Approximation | Accuracy |
|:---|:---|:---|
| $R_{\rm hot}$ | 40-step bisection on N--T integral | exact ($10^{-12}$) |
| Warm Compton. | Precomputed `nthcomp` templates, interpolated in $(\Gamma_w, kT_e)$ | $\lesssim 2\%$ |
| Seed photons | K&D Eq. 3, 100-pt log grid | exact |
| Reprocessing | Omitted | $\lesssim 3\%$ on $\Gamma_{\rm hot}$ |
| Energy balance | Per-annulus renormalization | exact |
| $R_{\rm out}$ | Laor & Netzer self-gravity | $2$--$4\times$ improved |

: Differentiable approximations in the K&D disc model and their accuracy relative to the qsosed reference.

The precomputed `nthcomp` templates replaced an earlier analytic approximation that had $\lesssim 20\%$ shape error; the template-based approach achieves $\lesssim 2\%$ accuracy across the UV--soft-X-ray range. Full zone-by-zone derivations, error budgets, and comparison figures are documented in the code's online reference (`docs/dev/design/agn_kd_model.md`).

(app-adaf)=

## ADAF Model for Low-Luminosity AGN

At sub-Eddington accretion rates ($\dot{m} \lesssim 0.01$), the inner accretion flow transitions from a geometrically thin, optically thick disc to an advection-dominated accretion flow (ADAF) in which most of the viscously dissipated energy is advected into the black hole rather than radiated (Narayan and Yi 1994; Mahadevan 1997). The tengri ADAF backend implements a three-component spectral model:

1.  **Synchrotron** (radio/mm): self-absorbed ($L_\nu \propto \nu^{2}$, Rayleigh--Jeans) below the self-absorption frequency $\nu_{\rm sa}$, transitioning to optically thin ($L_\nu \propto \nu^{1/3}\,\exp(-\nu/\nu_c)$) above it (Mahadevan 1997, Eqs. 19--25). The peak frequency $\nu_p \propto m^{-1/2}\,\dot{m}^{1/2}\,T_e^2\,r_{\rm min}^{-5/4}$ (Eq. 24) places the peak in the sub-mm band for typical SMBH masses. The magnetic pressure fraction $\beta$ controls the synchrotron emission strength.

2.  **Bremsstrahlung** (X-ray): $L_\nu \propto \exp(-h\nu/kT_e)$, spectrally flat below the exponential cutoff (Mahadevan 1997, Eq. 30). The electron temperature is solved self-consistently from the coupled ion--electron energy balance (Mahadevan 1997, §5.1); the approximate scaling is $T_e \sim 10^{9}$--$10^{10}$ K, where $\delta$ (the fraction of viscous energy directly heating electrons, typically $\delta \sim 0.01$) and $\dot{m}$ set the equilibrium.

3.  **Inverse Compton** (hard X-ray): $L_\nu \propto \nu^{-\alpha_c}$, where $\alpha_c = -\ln\tau_{\rm es}/\ln A$ is the Compton spectral slope, $A = 1 + 4\theta_e + 16\theta_e^2$ is the mean amplification factor per scattering, and $\theta_e = kT_e/m_e c^2$ (Mahadevan 1997, Eqs. 33--34). Comptonization dominates bremsstrahlung in the sub-mm to X-ray band when $\alpha_c < 1$ (high $\dot{m}$).

The outer disc remains as a standard Shakura--Sunyaev disc truncated at a transition radius $r_{\rm tr}$ (in gravitational radii), which is a free parameter. The total ADAF luminosity scales as $L_{\rm ADAF} \sim L_{\rm bol}\,r_{\rm ISCO}/r_{\rm tr}$: larger truncation radii produce weaker ADAF emission and stronger outer disc emission. This model is appropriate for low-luminosity AGN (LINERs, FR I radio galaxies), where the standard thin-disc model over-predicts the UV/optical emission.

(app-kyconv-relagn)=

## Relativistic Outer Disc and Warm Comptonization

For sources where the inner accretion flow is not adequately described by a stationary multi-color blackbody, tengri exposes two optional extensions of the K&D disc that can be enabled at configuration time without altering the rest of the pipeline.

#### The relagn disc backend (`relagn`).

The standard Kubota and Done (2018) parameterization assumes a non-relativistic disc; for moderate-to-high black-hole spins this under-predicts the redward asymmetry of the UV/optical continuum, and the warm-Comptonized intermediate zone is more accurately described by the `nthcomp` kernel than by an analytic power-law (Hagen and Done 2023). The `relagn` backend addresses both points in a single registered model. A pre-computed disc grid is sampled at runtime by triweight trilinear interpolation in $(\log\,M_{\rm BH},\,\log\,\dot{m},\,a_\star)$ over the spin range $a_\star \in [-0.998,\,+0.998]$, with the inclination dependence applied analytically as a $2\cos i$ projection rather than as an explicit grid axis. The warm-Compton component reads a separate pre-computed `pyNTHCOMP` grid of $\sim 1.5\times10^4$ Kompaneets solves indexed by photon index $\Gamma$, electron temperature $kT_e$, and seed-photon temperature $kT_{\rm bb}$, and is reconstructed by log-space trilinear interpolation, which preserves accuracy in the Wien tail far better than linear interpolation in $L_\nu$. When either pre-computed grid is absent on disk, tengri emits a structured warning and falls back to the analytic proxy, so the dependency is opt-in; build scripts (`scripts/build_relagn_disc_grid.py` and `scripts/build_nthcomp_templates.py`) regenerate the grids in of order minutes on a single core.

#### Planned: standalone differentiable Kerr ray-tracing backend.

 In the current implementation, KYCONV-style relativistic effects are folded into the `relagn` disc grid above, with inclination entering only through the projection factor $2\cos i$, with $i$ = `agn_inc_deg`.

(app-qsogen)=

## QSOGen Empirical Quasar SED

The `qsogen` backend (Temple et al. 2021) provides an empirical quasar SED model calibrated on SDSS composite spectra, producing the characteristic "V-shaped" spectrum: a blue power-law from the accretion disc in the UV, turning over in the optical, then rising again in the infrared from hot dust emission. The SED is constructed from four additive components in $f_\nu$ space: $$\begin{aligned}
f_\nu = {} & f_\nu^{\rm disc}(\alpha_1, \alpha_2, \lambda_{\rm break})
  + f_\nu^{\rm dust}(T_{\rm bb}, A_{\rm bb}) \nonumber \\
  & + f_\nu^{\rm lines}(\eta_{\rm line})
  + f_\nu^{\rm reddening}(E(B{-}V)),
\end{aligned}$$ where $\alpha_1$ (default $-0.349$) and $\alpha_2$ (default $+0.593$) are the blue/UV and red/optical power-law slopes, $\lambda_{\rm break} = 3880$ Å is the break wavelength, $T_{\rm bb} = 1240$ K is the hot dust temperature, $A_{\rm bb} = 3.96$ is the dust blackbody normalization at 2 $\mu$m, $\eta_{\rm line}$ scales all emission-line equivalent widths, and $E(B{-}V)$ applies SMC-like reddening. This 7-parameter model is computationally inexpensive (a single analytic evaluation) and well-suited for broadband photometric fitting where a physical disc model is unnecessary.

## GRAHSP Netzer Disc Template

The `grahsp_netzer` disc reads a grid of 16 accretion-disc spectra over black-hole mass, spin and accretion rate (Mor & Netzer 2012), normalized to $\lambda L_\lambda(5100\,\text{\AA}) = $ `l5100`. Two conventions differ from the GRAHSP code that supplies the same table. First, GRAHSP assigns the table's columns to $(\log M, a, \dot m)$ in its own enumeration order rather than in the order of the table header; tengri follows the header, so the disc GRAHSP labels $(8, 0, 0.3)$ is the node tengri labels $(8, 0, 0.03)$, and the two agree to $10^{-15}$ at that node over 91.2 nm to 10 $\mu$m when both read the template by linear interpolation. Second, tengri interpolates the template in log wavelength and log luminosity. Beyond 3 $\mu$m the template falls as a power law with log slope from $-3.2$ to $-3.8$ and has three nodes between 3 and 10 $\mu$m, so linear interpolation overestimates it: at 10 $\mu$m the linear value is $2.74\times10^{-4}$, the log-space value $1.05\times10^{-4}$ and the $\lambda^{-4}$ continuation of the 6.2 $\mu$m node $0.95\times10^{-4}$ (per nm, unit `l5100`). Against GRAHSP's own disc the tengri spectrum is lower by 0.002 dex below 1 $\mu$m, 0.04 dex below 3 $\mu$m and 0.42 dex at 10 $\mu$m, and the bolometric power above the Lyman limit per unit `l5100` is 1.4 % lower at $(8, 0, 0.03)$.

(app-agn-backends)=

## Backend System and Presets

Each node in the emission tree is served by a *backend*, a pure JAX callable implementing the physics for that component. Backends are registered in a global dictionary and selected at model construction time. This design separates the *architecture* (the tree topology, covering fractions, energy conservation) from the *physics* (which specific disc/torus/NLR model is used), allowing users to swap components without changing the pipeline.

Table {ref}`2 <tab-agn-backends>` lists the available backends at each node. Each backend is a standalone function with a standardized interface: it accepts a wavelength grid, physical parameters, and returns $L_\nu$ in $L_\odot\,{\rm Hz}^{-1}$.

(tab-agn-backends)=

| Node | Backend | Params | Source | Notes |
|:---|:---|:--:|:---|:---|
| Disc | `powerlaw` | 3 | --- | $f_\nu \propto \nu^\alpha e^{-h\nu/kT_{\max}}$ |
|  | `broken_pl` | 2 | X-CIGALE | Schartmann+2005, optional $\delta_{\rm AGN}$ tilt |
|  | `multicolor` | 6 | --- | Shakura--Sunyaev with spin |
|  | `qsosed` | 3 | qsosed (Quera-Bofarull) | Simplified K&D 3-zone; geometry hardwired |
|  | `relagn` | 10 | RELAGN (Hagen and Done 2023) | Full K&D with GR corrections |
|  | `adaf` | 6 | --- | ADAF + truncated disc for LLAGN |
|  | `adaf_lopez2024` | 1 | CIGALE `skirtor2016` `disk_type = 2` (López et al. 2024) | ADAF-to-thin-disc blend; weight `agn_cigale_adaf_delta` in [0, 1] (0 = ADAF, default), not clipped |
|  | `qsogen` | 9 | Temple et al. (2021) | Empirical quasar SED with emission lines |
| Torus | `skirtor_grid` | 7 | Stalevski et al. (2016) | Full RT clumpy torus templates (default) |
|  | `cat3d_wind` | 3 | AGNfitter-rX | Clumpy disc + polar wind; subsumes polar dust |
|  | `simple` | 4 | --- | Single-$T$ toy model; deprecated |
| NLR | `analytic` | 3 | Groves et al. (2004) | Fixed line ratios, fast |
|  | `feltre` | 5 | Feltre et al. (2016) | CLOUDY grids; $\xi_d$; $\alpha_{\rm pl}$ on 4 tabulated nodes |
|  | `cue` | 7 | Li et al. (2025) | Neural emulator; continuous $\alpha_{\rm pl}$; free N/O, C/O |
| X-ray | `alpha_ox` | 2 | X-CIGALE | Just+2007 $\alpha_{\rm ox}$ bridge |
|  | `alpha_ox_aniso` | 2 | CIGALE v2022 | \+ viewing-angle anisotropy |
|  | `physical` | 0 | qsosed/RELAGN | Self-consistent K&D Zone 3 corona |
| Radio | `bell2003` | 2 | Bell (2003) | Constant $q_{\rm IR}=2.64$ |
|  | `delvecchio2021` | 4 | Delvecchio et al. (2021) | $q(M_\star,z)$; 2 extra free params |
|  | `mccheyne2022` | 4 | McCheyne et al. (2022) | $q(M_\star,z)$; alternative calibration |
|  | \+ free-free | +2 | Murphy et al. (2011) | Thermal bremsstrahlung ($T_e$, $\alpha_{\rm ff}$) |
|  | \+ AGN simple power law | +2 | --- | Radio-loudness $R$ + $\alpha_{\rm jet}$ |
|  | \+ AGN double power law | +4 | AGNfitter-rX | \+ turnover $\nu_t$; spectral curvature |

: Available backends at each AGN emission-tree node. "Params" gives the number of free parameters beyond the shared engine parameters ($M_{\rm BH}$, $\dot{m}$, $a_\star$, $\cos i$).

#### Presets.

Table {ref}`3 <tab-agn-presets>` lists pre-registered configurations that reproduce the model choices of several existing codes. Each preset selects a specific backend at every tree node; users can also override individual backends within a preset to create hybrid configurations.

(tab-agn-presets)=

| Preset | Disc | Torus |
|:---|:---|:---|
| `simple` | power-law | simple (single-temperature) |
| `standard` | multi-color (Shakura-Sunyaev) | two-temperature |
| `multicolor_agn` | multi-color + spin | two-temperature |
| `kubota_done_full` | K&D 3-zone disc | two-temperature |
| `skirtor` | power-law | SKIRTOR clumpy torus |
| `adaf` | ADAF + truncated disc | simple |
| `unified_nlr_blr` | K&D 3-zone + NLR/BLR | two-temperature + polar dust |

: AGN emission presets. Each row selects a backend at every emission-tree node.

#### Additional presets.

The backend architecture supports additional preset configurations that reproduce the model choices of X-CIGALE (Yang et al. 2022), BEAGLE-AGN (Vidal-Garcı́a et al. 2024), AGNfitter-rX (Martı́nez-Ramı́rez et al. 2024), and full self-consistent disc--corona--NLR chains with RELAGN (Hagen and Done 2023).

#### Comparison with existing codes.

Table {ref}`4 <tab-agn-comparison>` compares tengri's unified AGN framework with existing SED-fitting codes.

(tab-agn-comparison)=

| Capability | tengri | X-CIGALE | BEAGLE-AGN | AGNfitter-rX | Synthesizer |
|:---|:--:|:--:|:--:|:--:|:--:|
| Physical disc (K&D 3-zone) | $\checkmark$ | $\times$ | $\times$ | $\times$ | $\times$ |
| Self-consistent disc$\to$corona | $\checkmark$ | $\times$ | $\times$ | $\times$ | $\times$ |
| **Disc$\to$NLR line ratios** | $\checkmark$ | $\times$ | $\times$ | $\times$ | $\times$ |
| **Free N/O, C/O in NLR** | $\checkmark$ | $\times$ | $\times$ | $\times$ | $\times$ |
| Polar dust + energy conservation | $\checkmark$ | $\checkmark$ | $\times$ | $\sim$ | $\times$ |
| X-ray anisotropy | $\checkmark$ | $\checkmark$ | $\times$ | $\times$ | $\times$ |
| CAT3D-Wind torus (polar wind) | $\checkmark$ | $\times$ | $\times$ | $\checkmark$ | $\times$ |
| Double power-law radio | $\checkmark$ | $\times$ | $\times$ | $\checkmark$ | $\times$ |
| Emission-tree decomposition | $\checkmark$ | $\times$ | $\times$ | $\times$ | $\checkmark$ |
| **Fully differentiable (JAX)** | $\checkmark$ | $\times$ | $\times$ | $\times$ | $\sim$ |
| **Gradient-based inference** | $\checkmark$ | $\times$ | $\times$ | $\times$ | $\times$ |
| HII + NLR simultaneous fitting | $\checkmark$ | $\times$ | $\checkmark$ | $\times$ | $\times$ |
| **Unified preset system** | $\checkmark$ | $\times$ | $\times$ | $\times$ | $\times$ |
| Multiple NLR backends | $\checkmark$ | $\times$ | $\times$ | $\times$ | $\times$ |

: Comparison of AGN modeling capabilities across SED-fitting codes. $\checkmark$ = built-in, $\sim$ = partial or external, $\times$ = not available. Boldface marks capabilities novel to tengri.

(app-agn-nebular)=

## AGN-Ionized Nebular Emission

Hard ionizing photons from the AGN accretion disc photoionize gas in the narrow-line region (NLR), producing forbidden and recombination lines whose ratios carry information about the ionizing spectrum shape, gas metallicity, and density. Traditional SED-fitting codes either ignore AGN nebular emission entirely (e.g. CIGALE) or use pre-computed CLOUDY grids at a fixed set of power-law slopes and fixed nitrogen abundance (e.g. BEAGLE-AGN; Vidal-Garcı́a et al. (2024)). tengri provides three interchangeable NLR backends with different trade-offs, and introduces a novel self-consistent link between the disc model and the predicted NLR line ratios.

#### Backend 1: Analytic (Groves et al. 2004).

Fixed emission-line ratios from Groves et al. (2004) are applied with Gaussian profiles of width FWHM $= 500$ km s$^{-1}$ (or free), scaled by $f_{\rm cov}^{\rm NLR} L_{\rm acc}$. This is fast ($\sim\!1\,\mu$s) but cannot capture how line ratios change with AGN luminosity or gas conditions.

#### Backend 2: Feltre et al. (2016) CLOUDY grids.

Full photoionization grids from Feltre et al. (2016) are interpolated in five dimensions ($\alpha_{\rm pl}$, $\log U$, $\log n_{\rm H}$, $\log Z/Z_\odot$, $\xi_d$), all five with the same $C^2$-continuous triweight kernel, so every axis carries a gradient and is fittable. This gives CLOUDY results including the dust-to-metal ratio $\xi_d$. The EUV slope and $\xi_d$ are tabulated on four and three nodes respectively ($\alpha_{\rm pl} \in
\{-2.0, -1.7, -1.4, -1.2\}$, $\xi_d \in \{0.1, 0.3, 0.5\}$), so they are coarsely sampled rather than restricted, and nitrogen tracks oxygen at fixed solar N/O. The Cue backend (Backend 3) is recommended for a finely resolved ionizing spectrum and free abundance ratios.

#### Backend 3: Cue emulator (Li et al. 2025).

The Li et al. (2025) neural-network emulator accepts a *continuous* ionizing spectrum parameterization (4 slopes + 3 log luminosity ratios across four EUV segments) together with gas parameters including free N/O and C/O. All operations are differentiable. Accuracy is $\sim\!5\%$ in log line luminosities relative to CLOUDY, but the Cue training set does not include $\xi_d$.

#### Chain 2 pipeline: Disc $\to$ Cue $\to$ NLR.

When a physical disc backend is used with the Cue NLR backend, tengri constructs the self-consistent chain:

1.  The disc EUV output (below 912 Å) is characterized by a power-law slope $\alpha_{\rm pl}$ (with $f_\nu \propto
      \nu^{\alpha_{\rm pl}}$). For a single power law, all four Cue segment slopes equal $-\alpha_{\rm pl}$ in wavelength space ($f_\nu \propto \lambda^{-\alpha_{\rm pl}}$), and the three log-luminosity ratios follow from the segment-integrated fluxes.

2.  The 7 ionizing-spectrum parameters are passed to the Cue emulator together with the NLR gas parameters ($\log U$, $\log n_{\rm H}$, $\log Z/Z_\odot$, $\log \mathrm{N/O}$, $\log \mathrm{C/O}$).

3.  The ionizing photon rate $Q_{H,\rm AGN}$ is computed from $L_{\rm acc}$ and $\alpha_{\rm pl}$.

4.  Line luminosities are scaled by the NLR covering fraction $f_{\rm cov}^{\rm NLR}$.

As the accretion rate $\dot{m}$ varies, the EUV spectrum hardens, $Q_{H,\rm AGN}$ increases, and the predicted BPT-diagram position shifts physically, an effect that fixed-$\alpha_{\rm pl}$ approaches cannot capture.

#### Total nebular emission.

The galaxy's total nebular emission is the independent sum of stellar H 2-region emission and AGN NLR emission: $$L_\nu^{\rm neb} =
  (1 - f_{\rm esc})\,Q_{H,\star}\,\ell_\nu^{\rm Cue}(\boldsymbol{\theta}_{\rm HII})
  \;+\;
  f_{\rm cov}^{\rm NLR}\,Q_{H,\rm AGN}\,\ell_\nu^{\rm Cue}(\boldsymbol{\theta}_{\rm NLR}),

$$ (eq-total-nebular)
 where $\ell_\nu^{\rm Cue}$ denotes the Cue-predicted luminosity per ionizing photon, and $\boldsymbol{\theta}_{\rm HII}$ and $\boldsymbol{\theta}_{\rm NLR}$ are the (independent) gas parameter vectors for H 2 regions and the NLR respectively. No mixing parameter is introduced; the two components are summed directly.

#### Comparison with BEAGLE-AGN.

Table {ref}`5 <tab-nlr-comparison>` summarizes the key differences between tengri's AGN nebular treatment and that of BEAGLE-AGN (Vidal-Garcı́a et al. 2024).

(tab-nlr-comparison)=

| Feature | tengri(Cue backend) | BEAGLE-AGN |
|:---|:--:|:--:|
| Ionizing spectrum | Continuous $\alpha_{\rm pl}$ | 4 discrete values |
| N/O abundance | Free parameter | Fixed (solar) |
| C/O abundance | Free parameter | Fixed (solar) |
| Disc$\to$NLR coupling | Self-consistent (Chain 2) | External $\alpha_{\rm pl}$ |
| Dust-to-metal $\xi_d$ | Not modeled | Free parameter |
| Differentiable | Yes (JAX) | No |
| Gradient-based sampling | Yes | No |
| NLR backend choices | 3 (analytic/Feltre/Cue) | 1 (Feltre) |

: Comparison of AGN nebular emission approaches.

(app-blr)=

## Broad Line Region

The BLR consists of dense gas clouds ($n_{\rm H} \sim 10^{9}$--$10^{11}\,{\rm cm}^{-3}$) orbiting at $r \sim 0.01$--$0.1$ pc, producing broad permitted emission lines with $\mathrm{FWHM} \sim 1000$--$10{,}000$ km s$^{-1}$. The tengri BLR model generates broad Gaussian profiles at the wavelengths of nine major permitted lines (Ly$\alpha$, N 5 $\lambda 1240$, Si 4+O 4\] $\lambda 1400$, C 4 $\lambda 1549$, C 3\] $\lambda 1909$, Mg 2 $\lambda 2800$, H$\gamma$, H$\beta$, H$\alpha$), with relative strengths calibrated on the SDSS composite quasar spectrum (Vanden Berk et al. 2001). The line luminosities are normalized by a covering fraction $f_{\rm cov}^{\rm BLR} \sim 0.1$ and a radiative efficiency $\eta_{\rm BLR} \approx 0.08$ (the fraction of intercepted continuum re-emitted as broad lines): $$L_{\rm BLR} = \eta_{\rm BLR}\, f_{\rm cov}^{\rm BLR}\, L_{\rm disc}.$$

An optional Fe ii pseudo-continuum adds a blend of broad emission features in the UV (2200--3000 Å) and optical (4400--5400 Å) bands, modeled as a sum of Gaussians at the principal Fe ii multiplet wavelengths following Tsuzuki et al. (2006) and Kovačević et al. (2010). The Fe ii strength is parameterized by the Fe ii/H$\beta$ ratio (Boroson and Green 1992).

The BLR lies inside the torus and is visible only for Type 1 sightlines ($i < 90^\circ - \theta_{\rm torus}$), enforced by the hard step mask (Equation {eq}`eq-agn-mask`).

(app-polar-dust)=

## Polar Dust

Following Yang et al. (2020), optically thin polar dust along Type 1 sightlines is modeled as SMC extinction (Pei 1992) with color excess $E(B{-}V)$, applied through the hard Type-1/2 step at the boundary: $$M(\cos i) = \begin{cases} 1 & \cos i > \sin\theta_{\rm torus} \\ 0 & \text{otherwise} \end{cases},
\quad i_{\rm crit} = 90^\circ - \theta_{\rm torus},

$$ (eq-polar-mask)
 with zero gradient in the inclination through the mask. A sightline exactly on the edge is obscured. CIGALE uses the same step. The torus screen of the central engine and the generic tori's visibility mask (`agn_oa_deg`, for the gray Type-1/2 tori) use the same step about the same boundary, so the polar Type 1 weight and the screen's Type 2 weight sum to one at every inclination. For Type 2 orientations ($M \approx 0$), polar dust has no effect on the line-of-sight disc; for Type 1 ($M \approx 1$), the disc is attenuated by $A_\lambda = E(B{-}V)\,R_V^{\rm SMC}\,k(\lambda)$ with $R_V^{\rm SMC} = 2.93$. The `law` argument of `tengri.components.agn.polar_dust.polar_dust_extinction` accepts `smc` (Pei 1992, the default), `calzetti` (Calzetti et al. 2000), `gaskell` (Gaskell et al. 2004) or `bongiorno` ($k = 1.39\,\lambda_{\mu\rm m}^{-1.2}$ above 100 nm, Bongiorno et al. 2012, and below it CIGALE's tabulated SMC-mixture shape matched at 100 nm, i.e. CIGALE's `extinction_law = 0`) and raises on any other name; the `calzetti` curve is zero beyond 3.1 $\mu$m, where its polynomial would turn negative.

`agn_inc_deg` is the viewing angle from the polar axis in degrees (0 = face-on, 90 = edge-on) and is the one inclination of every torus. The torus has one public opening angle, `agn_oa_deg`: the half-opening angle of the torus from the equatorial plane in degrees (the SKIRTOR and CIGALE `oa`). Its default is per torus: 40 for SKIRTOR and the NK08 AGNfitter tori, 30 for Fritz and the gray Type-1/2 tori. For the gray Type-1/2 tori (cat3d_wind, cat3d_wind_lowfwd, simple, two_temperature) the angle only moves the hard Type 1/2 edge between sightlines, so its gradient is zero there. `all_params: FREE` therefore leaves it pinned at the torus default (30 deg) and emits one `WildcardPartialFreeWarning`; an explicit prior is accepted, and the build emits `DeadGradientParameterWarning`, because a gradient-based sampler cannot move the edge. Exceptions: the `schartmann2005_skirtor_atten` disc and polar dust (`atten: {'type': 'polar_dust'}`) still follow `agn_oa_deg`; their covering fraction changes with the angle, moving fluxes up to 12% per 10 deg. The disc that reads the SKIRTOR library (`schartmann2005_skirtor_atten`) follows an `agn_oa_deg` you set, and stays at its own 40 when you set none (`Fixed(DEFAULT)` sets none: each block then takes its own default); the angle must then also lie in the library's 10–80. The polar cone follows it: for SKIRTOR the cone is the torus's own $\texttt{agn\_oa\_deg}$ (so $i_{\rm crit} = 90^\circ - \texttt{agn\_oa\_deg}$); for the Fritz et al. (2006) library the library's half-angle of the dust-free polar cone is $\theta_c = 90^\circ - \texttt{agn\_oa\_deg}$ (so $i_{\rm crit} = \theta_c$ with $\theta_c \in \{20, 40, 60\}$ on the grid, $\texttt{agn\_oa\_deg} \in \{70, 50, 30\}$; the full opening angle is $180^\circ - 2\theta_c$). The runner converts the one name into the internal name of the selected torus; the per-torus spellings (agn_oa_skirtor, agn_oa_nenkova, agn_fritz_oa, agn_theta_torus and their short forms) raise an error that gives the conversion. The Fritz library's viewing elevation $\psi = 90^\circ - i$ follows from the inclination, and so does the inclination axis of the AGNfitter-rX SKIRTOR reductions (`skirtor_agnfitter`, `skirtor_agnfitter_1p`, `skirtor_agnfitter_2p`), tabulated from 0° (face-on) to 90° (edge-on) and read at $i = \texttt{agn\_inc\_deg}$. The six AGNfitter-rX library tori (`skirtor_agnfitter`, `skirtor_agnfitter_1p`, `skirtor_agnfitter_2p`, `nenkova_agnfitter`, `nenkova_agnfitter_2p`, `nenkova_agnfitter_3p`) take no gray Type-1/2 visibility mask, because their libraries already carry the sightline. As in AGNfitter-rX, the disc behind them is obscured only by its own reddening `agn_ebv_disc` (the EBVbbb analog), which a build leaves free on Uniform(0, 1) unless you set it. `agn_polar_oa`, when set above zero, overrides the torus's angle for the cone alone. The cone's share of the face-on disc is $g(\Phi) = 7/18 - \sin^2\Phi/6 - 2\sin^3\Phi/9$ for SKIRTOR ($\Phi$ the torus half-opening angle) and the share of the disc luminosity is $1 - \cos\theta_c$ for Fritz ($\theta_c$ the cone half-angle). With `agn_norm='cigale_joint'` and the SKIRTOR torus the polar graybody is part of the AGN dust budget, so the disc and the torus are both divided by $1 + l_{\rm ext}/L_{\rm dust}$.

The Synthesizer line regions do not follow `agn_inc_deg`. Their grids have an inclination axis, but the blocks read it at a fixed value ($\cos i = 0.2$ for `synthesizer`, $0.5$ for `synthesizer_spectra`), so the shape of the line spectrum is the same at every viewing angle. Only the brightness of `blr='synthesizer'` changes with the viewing angle, because it is scaled by the disc light seen at 5100 Å and can be hidden by the torus.

The absorbed luminosity is reemitted as a modified blackbody: $$L_\nu^{\rm polar} \propto \left[1 - \exp\!\left(-\!\left(\frac{\lambda_0}{\lambda}\right)^{\!\beta}\right)\right] B_\nu(T),

$$ (eq-polar-reemit)
 with default parameters $T = 100$ K, $\beta = 1.6$, and $\lambda_0 = 200\,\mu$m. Energy conservation is enforced by normalizing such that $\int L_\nu^{\rm polar}\,d\nu = \int L_\nu^{\rm abs}\,d\nu$.

When the CAT3D-Wind torus model (Hönig and Kishimoto 2017) is selected, polar dust is automatically disabled because the wind component of CAT3D already accounts for polar-direction reprocessing.

## References

Antonucci, Robert. 1993. "Unified models for active galactic nuclei and quasars." 31 (January): 473--521. <https://doi.org/10.1146/annurev.aa.31.090193.002353>.

Baldwin, J. A., M. M. Phillips, and R. Terlevich. 1981. "Classification parameters for the emission-line spectra of extragalactic objects." 93 (February): 5--19. <https://doi.org/10.1086/130766>.

Bell, E. F. 2003. "Estimating Star Formation Rates from Infrared and Radio Luminosities: The Origin of the Radio-Infrared Correlation." 586 (April): 794--813. <https://doi.org/10.1086/367829>.

Beloborodov, Andrei M. 1999. "On the Number of Active Galactic Nuclei at High Accretion Rates." 510: L123--26. <https://doi.org/10.1086/311810>.

Boroson, Todd A., and Richard F. Green. 1992. "The Emission-Line Properties of Low-Redshift Quasi-stellar Objects." 80 (May): 109. <https://doi.org/10.1086/191661>.

Delvecchio, I., E. Daddi, M. T. Sargent, et al. 2021. "The infrared-radio correlation of star-forming galaxies is strongly $M_{\star}$-dependent but nearly redshift-invariant since $z \sim 4$." 647 (March): A123. <https://doi.org/10.1051/0004-6361/202039647>.

Feltre, A., S. Charlot, and J. Gutkin. 2016. "Nuclear activity versus star formation: emission-line diagnostics at ultraviolet and optical wavelengths." 456 (3): 3354--74. <https://doi.org/10.1093/mnras/stv2794>.

Groves, Brent, Michael Dopita, and Ralph Sutherland. 2004. "Dusty, radiation pressure dominated photoionization: The solution to the narrow line region problem." In *The Interplay Among Black Holes, Stars and ISM in Galactic Nuclei*, edited by Thaisa Storchi-Bergmann, Luis C. Ho, and Henrique R. Schmitt, vol. 222. IAU Symposium. <https://doi.org/10.1017/S1743921304002224>.

Hagen, Scott, and Chris Done. 2023. "RELAGN: a relativistic multi-component AGN spectral model." 525: 3455--67. <https://doi.org/10.1093/mnras/stad2499>.

Hönig, Sebastian F., and Makoto Kishimoto. 2017. "Dusty Winds in Active Galactic Nuclei: Reconciling Observations with Models." 838: L20. <https://doi.org/10.3847/2041-8213/aa6838>.

Kovačević, Jelena, Luka Č. Popović, and Milan S. Dimitrijević. 2010. "Analysis of Optical Fe II Emission in a Sample of Active Galactic Nucleus Spectra." 189: 15--36. <https://doi.org/10.1088/0067-0049/189/1/15>.

Kubota, Aya, and Chris Done. 2018. "A physical model of the broad-band continuum of AGN and its implications for the UV/X relation and optical variability." 480 (1): 1247--62. <https://doi.org/10.1093/mnras/sty1890>.

Kubota, Aya, and Chris Done. 2019. "A physical interpretation of the optical-UV variability in changing-look AGN." 489: 524--33. <https://doi.org/10.1093/mnras/stz2140>.

Li, Yijia, Joel Leja, Benjamin D. Johnson, Sandro Tacchella, Rebecca Davies, Sirio Belli, Minjung Park, and Razieh Emami. 2025. "Cue: A Fast and Flexible Photoionization Emulator for Modeling Nebular Emission Powered By Almost Any Ionizing Source." <https://arxiv.org/abs/2405.04598>.

Lovell, Christopher C., William J. Roper, Aswin P. Vijayan, Scott Hagen, and Stephen M. Wilkins. 2025. "Synthesizer: a flexible code for generating synthetic astrophysical observations." *arXiv e-Prints*. <https://arxiv.org/abs/2508.03888>.

Mahadevan, Rohan. 1997. "Scaling Laws for Advection-dominated Flows: Applications to Low-Luminosity Galactic Nuclei." 477: 585--601. <https://doi.org/10.1086/303727>.

Martı́nez-Ramı́rez, Gabriela C., Gabriela Calistro Rivera, Elisabeta Lusso, and Francesco Shankar. 2024. "AGNfitter-rx: modelling AGN and galaxy SEDs from radio to X-rays." 535: 2961--85. <https://doi.org/10.1093/mnras/stae2437>.

McCheyne, I., S. Oliver, M. Sargent, et al. 2022. "The LOFAR Two-metre Sky Survey Deep fields. The mass dependence of the far-infrared radio correlation at 150 MHz using deblended Herschel fluxes." 662 (June): A100. <https://doi.org/10.1051/0004-6361/202141307>.

Murphy, E. J., J. J. Condon, E. Schinnerer, et al. 2011. "Calibrating Extinction-free Star Formation Rate Diagnostics with 33 GHz Free-free Emission in NGC 6946." 737 (2): 67. <https://doi.org/10.1088/0004-637X/737/2/67>.

Narayan, Ramesh, and Insu Yi. 1994. "Advection-dominated Accretion: A Self-similar Solution." 428: L13. <https://doi.org/10.1086/187381>.

Pei, Yichuan C. 1992. "Interstellar Dust from the Milky Way to the Magellanic Clouds." 395 (August): 130. <https://doi.org/10.1086/171637>.

Stalevski, Marko, Claudio Ricci, Yoshihiro Ueda, Paulina Lira, Jacopo Fritz, and Maarten Baes. 2016. "The dust covering factor in active galactic nuclei." 458: 2288--302. <https://doi.org/10.1093/mnras/stw444>.

Temple, Matthew J., Paul C. Hewett, and Manda Banerji. 2021. "Modelling type 1 quasar colours in the era of Rubin and Euclid." 508: 737--54. <https://doi.org/10.1093/mnras/stab2586>.

Tsuzuki, Yuka, Kimiaki Kawara, Yuzuru Yoshii, Shinki Oyabu, Toshihiko Tanabé, and Yoshiki Matsuoka. 2006. "Fe II Emission in 14 Low-Redshift Quasars. I. Observations." 650: 57--79. <https://doi.org/10.1086/506376>.

Urry, C. Megan, and Paolo Padovani. 1995. "Unified Schemes for Radio-Loud Active Galactic Nuclei." 107: 803. <https://doi.org/10.1086/133630>.

Vanden Berk, Daniel E., Gordon T. Richards, Amanda Bauer, et al. 2001. "Composite Quasar Spectra from the Sloan Digital Sky Survey." 122: 549--64. <https://doi.org/10.1086/321167>.

Vidal-Garcı́a, A., A. Plat, E. Curtis-Lake, et al. 2024. "BEAGLE-AGN I: Simultaneous constraints on the properties of gas in star-forming and AGN narrow-line regions." 527: 7217--42. <https://doi.org/10.1093/mnras/stad3578>.

Yang, Guang, Médéric Boquien, W. N. Brandt, et al. 2022. "Fitting AGN/galaxy X-ray-to-radio SEDs with CIGALE and improvement of the code." 927: 192. <https://doi.org/10.3847/1538-4357/ac4971>.

Yang, Guang, Médéric Boquien, Véronique Buat, et al. 2020. "X-CIGALE: fitting AGN/galaxy SEDs from X-ray to infrared." 491: 740--57. <https://doi.org/10.1093/mnras/stz3001>.
