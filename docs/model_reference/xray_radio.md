(app-multiwavelength)=

# Multi-wavelength Extensions

X-ray and radio emission each have contributions from both the AGN and the host galaxy's stellar populations. The galaxy components (X-ray binaries, star-forming synchrotron) are independent of AGN activity.

(app-xray-module)=

## X-ray Emission

### AGN Corona

#### The $\alpha_{\rm ox}$ bridge.

For empirical disc backends that do not model a corona explicitly, the X-ray luminosity is anchored to the disc UV output via the Just et al. (2007) relation: $$\alpha_{\rm ox} = -0.137\,\log L_{\nu}(2500\,\text{\AA}) + 2.638,

$$ (eq-alpha-ox)
 where $L_\nu(2500\,\text{\AA})$ is in $\mathrm{erg\,s^{-1}\,Hz^{-1}}$. The definition $\alpha_{\rm ox} \equiv 0.384\,\log(L_{2\,\rm keV}/L_{2500})$ then gives the 2 keV monochromatic luminosity. An additive offset $\Delta\alpha_{\rm ox}$ (prior $|\Delta\alpha_{\rm ox}| < 0.2$) absorbs scatter around the mean relation.

#### Controls of the `yang20` module.

The `xray={'type': 'yang20'}` block follows the Yang et al. (2020) X-ray module of CIGALE. These keys are AGN-side, so the model needs an `agn` block.

- **Absolute $\alpha_{\rm ox}$.** `alpha_ox` sets the slope directly. The offset is $\Delta\alpha_{\rm ox} = \alpha_{\rm ox} - \alpha_{\rm ox}^{\rm Just07}(L_{2500})$, so the 2 keV anchor equals $\alpha_{\rm ox}$. Give `alpha_ox` or `delta_alpha_ox`, not both. Without either the offset is zero.
- **Anisotropy coefficients.** `xray_a1` (default 0.5, prior Uniform(0, 1)) and `xray_a2` (default 0.0, prior Uniform(-0.5, 0.5)) are the coefficients of Equation {eq}`eq-xray-aniso`. `xray_a1 = 0, xray_a2 = 0` is isotropic.
- **Soft rejection.** CIGALE rejects a model whose $\alpha_{\rm ox}$ lies more than `max_dev_alpha_ox` from the Just et al. relation. tengri instead places a Gaussian prior of width `max_dev_alpha_ox` on $\Delta\alpha_{\rm ox}$, so the model is penalized rather than rejected.

The per-term X-ray luminosities are reported as derived keys in $\log_{10}$ [dex re erg s$^{-1}$]: `log_l_x_hmxb_2_10` and `log_l_x_lmxb_2_10` (2--10 keV binaries), `log_l_x_hotgas_0p5_2` (hot gas, 0.5--2 keV), `log_l_x_agn_2_10` (corona, 2--10 keV), `log_l_x_agn_total` (unabsorbed corona, 0.25--1240 keV), and `log_lnu_2kev_30deg` (intrinsic 2 keV $L_\nu$ at $\cos i = 30^\circ$ in $\log_{10}$ [dex re erg s$^{-1}$ Hz$^{-1}$]). Terms that are exactly zero report $-\infty$. The 2 keV anchor is undefined under the `lopez24` corona, so `log_lnu_2kev_30deg` reports $-\infty$ there.

#### X-ray spectral shape.

The corona spectrum is a power law with exponential cutoff: $$L_\nu \propto E^{1 - \Gamma}\,\exp\!\left(-\frac{E}{E_{\rm cut}}\right),

$$ (eq-xray-powerlaw)
 with photon index $\Gamma = 1.8$ and cutoff energy $E_{\rm cut} = 300$ keV as defaults (free when fitting X-ray data).

#### X-ray anisotropy.

Following Yang et al. (2022), the observed X-ray luminosity depends on viewing angle: $$L_X(\theta) = L_X(0)\,\bigl[a_1\cos\theta + a_2\cos^2\!\theta + (1 - a_1 - a_2)\bigr],

$$ (eq-xray-aniso)
 with default coefficients $a_1 = 0.5$, $a_2 = 0$. This gives a factor of about 2 suppression for edge-on (Type 2) sightlines relative to face-on.

#### Physical corona mode.

When a physical disc backend (qsosed or RELAGN) is selected, the corona photon index follows from the Beloborodov (1999) Comptonization relation: $$\Gamma_{\rm hot} = \frac{7}{3}\left(\frac{L_{\rm diss}}{L_{\rm seed}}\right)^{\!-0.1}\!,

$$ (eq-beloborodov)
 where $L_{\rm diss}$ is the power dissipated in the corona and $L_{\rm seed}$ is the seed photon luminosity intercepted from the disc. $L_X$ and $\Gamma$ then come from the same accretion physics as the disc SED, and the $\alpha_{\rm ox}$ bridge is not used.

### Galaxy X-ray Binaries

X-ray binary (XRB) emission from the host galaxy arises from accretion onto compact remnants in binary systems. Two populations contribute. High-mass X-ray binaries (HMXBs) scale with star-formation rate, because their massive donors are short-lived ($\lesssim 30\,$Myr). Low-mass X-ray binaries (LMXBs) scale with stellar mass, because their low-mass donors evolve on Gyr timescales. The total XRB luminosity (Grimm et al. 2003; Gilfanov 2004) is $$L_X^{\rm XRB} = 2.6 \times 10^{39}\,\frac{\mathrm{SFR}}{M_\odot\,\mathrm{yr}^{-1}}
  \;+\; 8.3 \times 10^{28}\,\frac{M_\star}{M_\odot}
  \quad [\mathrm{erg\,s^{-1}}],

$$ (eq-xrb)
 with logarithmic offsets $\delta_{\rm HMXB}$ and $\delta_{\rm LMXB}$ (in dex) that absorb population-level scatter (Fragos et al. 2013).

(app-radio-module)=

## Radio Emission

The radio module decomposes the total luminosity into three contributions: $$L_\nu^{\rm radio} = L_\nu^{\rm synch} + L_\nu^{\rm ff} + L_\nu^{\rm AGN},

$$ (eq-radio-total)
 where $L_\nu^{\rm synch}$ is the star-forming synchrotron component (anchored to the far-infrared radio correlation, FIRRC), $L_\nu^{\rm ff}$ is the thermal free-free emission from HII regions, and $L_\nu^{\rm AGN}$ is the AGN jet component. Each term can be inspected with `radio_components()`.

### Star-Forming Synchrotron and FIRRC Modes

Synchrotron radiation from supernova remnants and cosmic-ray electrons is the dominant radio continuum at $\lesssim 10\,$GHz. Its normalization is set by the FIR--radio correlation: $$q_{\rm IR} = \log\!\left(\frac{L_{\rm IR}}{3.75 \times 10^{12}\,{\rm Hz}\cdot L_{\nu}(1.4\,{\rm GHz})}\right).

$$ (eq-fir-radio)
 The spectral shape is a power law $L_\nu \propto \nu^{-\alpha_{\rm SF}}$ (default $\alpha_{\rm SF} = 0.8$). The FIRRC calibration is chosen with `sfr_mode`:

- `bell2003` (Bell 2003): constant $q_{\rm IR} = 2.64$ for the total 1.4 GHz luminosity.

- `bell2003_split`: the same total, split 90% / 10% into a non-thermal ($\alpha = 0.75$) and a thermal ($\alpha = 0.1$) power law. It takes no separate free-free term.

- `delvecchio2021` (Delvecchio et al. 2021): $q_{\rm IR} = q_0(1+z)^{z_s} - m_s(\log M_\star - 10)$ at 1.4 GHz, with $q_0 = 2.646$, $m_s = 0.148$, $z_s = -0.023$.

- `mccheyne2022` (McCheyne et al. 2022, Sect. 5.2): $q_{\rm TIR} = q_0(1+z)^{z_s} + m_s(\log M_\star - 10.45)$ at 150 MHz, with $q_0 = 1.98 \pm 0.02$, $z_s = 0.02 \pm 0.04$, $m_s = -0.22 \pm 0.03$. The synchrotron index is $\alpha = 0.60$ (their Table 3).

For the mass and redshift modes, $q_{\rm IR}$ calibrates the total luminosity at the mode's reference frequency, $L^{\rm tot}_{\nu_{\rm ref}} = L_{\rm IR}/(3.75\times10^{12}\,{\rm Hz}\cdot10^{q_{\rm IR}})$, as for `bell2003`. The synchrotron term is the total minus the Murphy et al. (2011) free-free term. The mass and luminosity trend is already in $q_{\rm IR}$, so no Bell $n(L)$ factor is applied. The three FIRRC parameters ($q_0$, $m_s$, $z_s$) are free parameters in the mass and redshift modes, which allows hierarchical inference over galaxy populations.

#### Calibrated domain of the mass and redshift relations.

Each relation is an empirical linear fit, valid only over its calibration sample. Outside it the mass and redshift arguments are held at the nearest edge, so the relation is constant beyond the edge and its gradient there is zero.

- `delvecchio2021`: $0.1 < z < 4.5$ and $10^8 < M_\star/M_\odot < 10^{12}$.
- `mccheyne2022`: $M_\star > 10^{10.45}\,M_\odot$ and $z < 0.4$. No upper mass bound is stated.

A declared prior that reaches outside these ranges triggers a warning that names the range. The build refuses a declared box only when its worst corner makes the synchrotron term negative.

#### Normalization relative to CIGALE.

CIGALE's `radio` module normalizes the synchrotron at 21 cm ($\nu = 1.42758\,$GHz) with $q_{\rm IR} = 2.58$. tengri anchors at 1.4 GHz, the frequency at which Bell (2003) defines $q_{\rm IR}$, with default $q_{\rm IR} = 2.64$. At equal $L_{\rm IR}$ and $\alpha_{\rm SF}$ the tengri luminosity is the CIGALE one times $10^{\,q_{\rm CIGALE} - q_{\rm IR}}\,(1.4/1.42758)^{\alpha_{\rm SF}}$, which is 0.857 at the defaults. Setting `radio_q_ir = 2.58` gives 0.985 at $\alpha_{\rm SF} = 0.8$. To normalize at 21 cm instead, use `radio={'sf': {'type': 'bell2003', 'nu_ref': '21cm', 'freefree': False}}`; the key applies to `bell2003` only.

#### Synchrotron suppression at low SFR.

At low star-formation rates, cosmic-ray electrons lose energy through inverse Compton scattering off the CMB and infrared radiation before producing significant synchrotron emission (Price and Duric 1992; Bell 2003). Bell (2003) parameterizes this with a luminosity-dependent non-thermal fraction: $$n = \begin{cases}
0.9 & L > L_\star, \\
0.9\,(L/L_\star)^{0.3} & L \leq L_\star,
\end{cases}

$$ (eq-synch-suppression)
 where $L_\star$ corresponds to $M_V = -21$ and $L_\nu = L_\nu^{\rm thermal} + n\,L_\nu^{\rm non\text{-}thermal}$. The correction matters for dwarf galaxies with $\mathrm{SFR} \lesssim 0.1\,M_\odot\,{\rm yr}^{-1}$. The `bell2003` mode applies it; the `delvecchio2021` and `mccheyne2022` modes do not, because their $q_{\rm IR}(M_\star, z)$ already carries the mass and luminosity dependence.

### Thermal Free-Free Emission

Thermal bremsstrahlung from HII regions contributes at the 5--15% level at GHz frequencies and dominates above $\sim$30 GHz. It traces the SFR on $\lesssim 10\,$Myr timescales. Following Murphy et al. (2011): $$\begin{aligned}

L_\nu^{\rm ff} = {} &
  \frac{1}{4.6\times10^{-28}}
  \left(\frac{T_e}{10^4\,{\rm K}}\right)^{\!0.45} \nonumber \\
  & \times \left(\frac{\nu}{{\rm GHz}}\right)^{\!\alpha_{\rm ff}}
  \,{\rm SFR},
  \qquad {\rm SFR} = 3.88\times10^{-44}\,L_{\rm IR}\ [{\rm erg\,s^{-1}}],
\end{aligned}

$$ (eq-radio-freefree)
 where the SFR [$M_\odot\,{\rm yr}^{-1}$] is derived from $L_{\rm IR}$ (Murphy et al. 2011, Eq. 4) and $L_\nu^{\rm ff}$ is in erg s$^{-1}$ Hz$^{-1}$. At 1.4 GHz and $T_e = 10^4\,$K this gives $2.10 \times 10^{27}$ erg s$^{-1}$ Hz$^{-1}$ per ${\rm M_\odot\,yr^{-1}}$. The free-free index $\alpha_{\rm ff} \approx -0.1$ is nearly flat, in contrast to the synchrotron slope $\alpha_{\rm SF} \approx -0.8$. $T_e$ (default $10^4\,$K) and $\alpha_{\rm ff}$ are free parameters.

#### Free-free inclusion.

The free-free term is switched on or off by the nebular and SSP components, so the same thermal emission is not counted twice:

- **Off** when the nebular backend already carries a free-free continuum (`cue` or `cloudy_grid`). Those backends extend their continuum beyond 1 cm as optically thin free-free with slope $\nu^{-0.1}$.
- **On from the SSP grid edge upward** when the SSP includes nebular emission. The SSP flux already carries the thermal continuum up to its last wavelength.
- **On over its whole range** (from 1 mm) otherwise, for example a bare-stellar SSP.

To override the default, set `freefree: True` or `freefree: False` in the `radio.sf` block:

```python
radio={
    "sf": {"type": "bell2003", "freefree": False},
    "agn": {"type": "powerlaw"},
}
```

`bell2003_split` always has `freefree: False`, and passing `freefree: True` with it raises an error.

#### What `radio_q_ir` calibrates.

`radio_q_ir` is the calibration of Bell (2003): the ratio of the 8--1000 $\mu$m luminosity to the **total** 1.4 GHz radio luminosity, about 10% of which is thermal. The $L_{\rm IR}$ used is the absorbed dust power $L_{\rm absorbed}\,\eta$.

- **`freefree` omitted (default).** $q_{\rm IR}$ is the total. The synchrotron term is $(1 - f_{\rm th})$ of the calibration value, with $f_{\rm th}$ the free-free share at 1.4 GHz from Murphy et al. (2011) (0.1335 at $q_{\rm IR} = 2.64$, $T_e = 10^4\,$K). Without a nebular backend the 1.4 GHz total equals the calibration. With Cue it is 1.7% below for a constant SFH and 7.3% below for a delayed-$\tau = 1$ Gyr galaxy at 5 Gyr, because the nebular free-free share follows the ionizing photon rate.
- **`freefree: False`.** $q_{\rm IR}$ calibrates the non-thermal term alone, as in CIGALE. The synchrotron term carries the whole calibration value and no thermal term is added here. A nebular free-free continuum still adds to it.
- **`freefree: True`.** As the default, with the thermal term even beside a nebular backend that carries free-free, giving two thermal terms.

For the default spelling the synchrotron term turns negative when $q_{\rm IR}$ exceeds $q_\ast = -\log_{10}[3.75\times10^{12}\,(3.88\times10^{-44}/4.6\times10^{-28})(T_e/10^4\,{\rm K})^{0.45}\,1.4^{\alpha_{\rm ff}}]$, which is 3.5145 at $10^4\,$K and 3.379 at $2\times10^4\,$K. `SEDModel.build` raises if the `radio_q_ir` prior reaches that limit.

#### Infrared window for $L_{\rm IR}$: `ir_window`.

Each q-based model defaults to the 8--1000 $\mu$m window of its own paper. The `ir_window` key selects the rest-frame window of the dust-emission SED integrated to form $L_{\rm IR}$, for the q-based modes and for the free-free term:

- **`'tir'`** (default for q-based models): $L_{\rm IR} = \int_{8\,\mu{\rm m}}^{1000\,\mu{\rm m}} L_\nu\,d\nu$ of the re-emitted dust SED.
- **`'total'`**: the dust power as the dust components publish it (`L_ir`). This is CIGALE's convention.
- **`'fir'`**: the integral over 42.5--122.5 $\mu$m, the nominal IRAS far-infrared band of Helou et al. (1985).

For the default delayed-$\tau$ galaxy, the 8--1000 $\mu$m band holds 0.944 of the dust power for the Draine et al. (2014) model and 0.958 for Casey (2012). So `'tir'` lowers the radio flux by 0.025 and 0.019 dex relative to `'total'`. An explicit `ir_window` needs a `dust_emission` block. The derived property `q_ir` always reports the ratio of the total dust power to the 1.4 GHz luminosity, whatever window was used.

### AGN Radio Jets

For radio-quiet AGN, a power law $L_\nu \propto \nu^{-\alpha_{\rm AGN}}$ ($\alpha_{\rm AGN} = 0.7$) is sufficient. It is normalized through the radio loudness $R = L_\nu(5\,{\rm GHz})/L_\nu(4400\,\text{\AA})$, stored as `radio_loudness` $= \log_{10}R$. $L_\nu(4400\,\text{\AA})$ is the intrinsic accretion-disc luminosity that a composable AGN publishes at its 30° reference inclination. Other AGN models publish no disc luminosity, and the radio block then uses $L_{\rm bol}/(5.15\,\nu_B)$, a bolometric correction of 5.15 at 4400 Å (Hopkins et al. 2007).

The power law is multiplied by $\exp(-\nu/\nu_{\rm cut})$, with `radio_log_nu_cut` $= \log_{10}(\nu_{\rm cut}/{\rm Hz}) = 13$ by default (the synchrotron-aging cutoff of AGNfitter-rx). Setting `radio_log_nu_cut = 40` removes it. The cutoff lowers the jet by 0.3%, 1% and 3% at 30, 100 and 300 GHz, and by 0.05% at 5 GHz.

CIGALE defines the loudness on the 2500 Å anchor with no cutoff. To use it, set `radio={'agn': {'type': 'powerlaw', 'loudness_ref': '2500_30deg'}}`, which requires a composable AGN. `radio_loudness` remains $\log_{10}R$ for either anchor.

For radio-loud AGN with spectral curvature, the double power law of AGNfitter-rx (Martínez-Ramírez et al. 2024) captures the optically thick/thin transition: $$L_\nu = L_{5{\rm GHz}} \left(\frac{\nu}{\nu_t}\right)^{\!\alpha_1}\!
  \left[1 - \exp\!\left(-\!\left(\frac{\nu_t}{\nu}\right)^{\!\alpha_1-\alpha_2}\right)\right]
  \exp\!\left(-\frac{\nu}{\nu_{\rm cut}}\right),

$$ (eq-dpl-radio)
 where $\alpha_1$ is the steep (optically thin) slope (default $-0.75$), $\alpha_2$ is the flat (optically thick) slope (default $-0.1$), $\nu_t = 10^{\log\nu_t}$ is the transition frequency, and $\nu_{\rm cut} = 10^{13}\,$Hz is the synchrotron-aging cutoff, set by `radio_log_nu_cut`.

## References

Bell, E. F. 2003. "Estimating Star Formation Rates from Infrared and Radio Luminosities: The Origin of the Radio-Infrared Correlation." 586 (April): 794--813. <https://doi.org/10.1086/367829>.

Beloborodov, Andrei M. 1999. "Plasma Ejection from Magnetic Flares and the X-Ray Spectrum of Cygnus X-1." 510: L123--26. <https://doi.org/10.1086/311810>.

Casey, Caitlin M. 2012. "Far-infrared Spectral Energy Distribution Fitting for Galaxies Near and Far." *Monthly Notices of the Royal Astronomical Society* 425 (4): 3094--103. <https://doi.org/10.1111/j.1365-2966.2012.21455.x>.

Delvecchio, I., E. Daddi, M. T. Sargent, et al. 2021. "The infrared-radio correlation of star-forming galaxies is strongly $M_{\star}$-dependent but nearly redshift-invariant since $z \sim 4$." 647 (March): A123. <https://doi.org/10.1051/0004-6361/202039647>.

Draine, B. T., G. Aniano, O. Krause, et al. 2014. "Andromeda's Dust." *The Astrophysical Journal* 780: 172. <https://doi.org/10.1088/0004-637X/780/2/172>.

Fragos, T., B. D. Lehmer, S. Naoz, A. Zezas, and A. Basu-Zych. 2013. "Energy Feedback from X-Ray Binaries in the Early Universe." 776: L31. <https://doi.org/10.1088/2041-8205/776/2/L31>.

Helou, G., B. T. Soifer, and M. Rowan-Robinson. 1985. "Thermal Infrared and Nonthermal Radio: Remarkable Correlation in Disks of Galaxies." *The Astrophysical Journal* 298: L7. <https://doi.org/10.1086/184556>.

Gilfanov, M. 2004. "Low-mass X-ray binaries as a stellar mass indicator for the host galaxy." 349: 146--68. <https://doi.org/10.1111/j.1365-2966.2004.07473.x>.

Grimm, H.-J., M. Gilfanov, and R. Sunyaev. 2003. "High-mass X-ray binaries as a star formation rate indicator in distant galaxies." 339: 793--809. <https://doi.org/10.1046/j.1365-8711.2003.06224.x>.

Hopkins, Philip F., Gordon T. Richards, and Lars Hernquist. 2007. "An Observational Determination of the Bolometric Quasar Luminosity Function." *The Astrophysical Journal* 654: 731--53. <https://doi.org/10.1086/509629>.

Just, Darren W., W. N. Brandt, Ohad Shemmer, et al. 2007. "The X-Ray Properties of the Most Luminous Quasars from the Sloan Digital Sky Survey." 665: 1004--22. <https://doi.org/10.1086/519990>.

Martínez-Ramírez, Gabriela C., Gabriela Calistro Rivera, Elisabeta Lusso, and Francesco Shankar. 2024. "AGNFITTER-RX: Modeling the radio-to-X-ray spectral energy distributions of AGNs." *Astronomy & Astrophysics* 688: A46. <https://doi.org/10.1051/0004-6361/202449329>.

McCheyne, I., S. Oliver, M. Sargent, et al. 2022. "The LOFAR Two-metre Sky Survey Deep fields. The mass dependence of the far-infrared radio correlation at 150 MHz using deblended Herschel fluxes." 662 (June): A100. <https://doi.org/10.1051/0004-6361/202141307>.

Murphy, E. J., J. J. Condon, E. Schinnerer, et al. 2011. "Calibrating Extinction-free Star Formation Rate Diagnostics with 33 GHz Free-free Emission in NGC 6946." 737 (2): 67. <https://doi.org/10.1088/0004-637X/737/2/67>.

Price, Richard, and Nebojsa Duric. 1992. "New Results on the Radio--Far-Infrared Relation for Galaxies." *The Astrophysical Journal* 401: 81. <https://doi.org/10.1086/172040>.

Yang, Guang, Médéric Boquien, Véronique Buat, et al. 2020. "X-CIGALE: fitting AGN/galaxy SEDs from X-ray to infrared." 491: 740--57. <https://doi.org/10.1093/mnras/stz3001>.

Yang, Guang, Médéric Boquien, W. N. Brandt, et al. 2022. "Fitting AGN/galaxy X-ray-to-radio SEDs with CIGALE and improvement of the code." 927: 192. <https://doi.org/10.3847/1538-4357/ac4971>.
