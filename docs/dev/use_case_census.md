# Literature Census — 36 SED-fitting Use Cases

*Based on issue #3556: 36 use cases from 112 papers mapped onto #3535 axes and origin/main (4d5a435a0).*

| ID | Use case | Typical data | Inferred | Model needs | Papers | Tengri today |
|---|---|---|---|---|---|---|
| **U1** | z>9 dropouts, UV LF | NIRCam broad + medium, HST limits | z, M_UV, β, M*, SFRD | joint z; IGM; interloper injection tests; completeness | Harikane+23, Bouwens+23, Morales+23 | **joint z works**; injection–recovery N6; completeness → **#3553** |
| **U2** | EELGs from medium-band excess | NIRCam medium bands | EW([OIII]+Hβ), ξ_ion, logU | photometric EW, nebular | Llerena+24 | **photometric EW absent → #3144** |
| **U3** | ξ_ion and f_esc from prism spectra | NIRSpec prism + phot | ξ_ion, f_esc, logU, Z | f_esc as nebular scaling; picket-fence and density-bounded geometry; per-galaxy Bayes factor | Papovich+25, Giovinazzo+25, Komarova+25 | **clear-channel `neb_fesc` exists** (prior Fixed(0.0)); **geometries absent → #3551**; **Bayes factor → #3552** |
| **U4** | Nebular-continuum-dominated galaxies, Balmer jump | prism | nebular fraction, T_e | free T_e in the nebular continuum | Katz+24, Welch+24 | **T_e absent → #3551** |
| **U5** | Z_gas, N/O, C/O with the SED | gratings + prism | Z_gas vs Z_*, N/O, C/O, logU | decoupled Z_gas, abundance patterns, line limits | Umeda+26, Welch+24, Tacchella+22 | **works (CB19/Gutkin)** |
| **U6** | Little red dots | prism + NIRCam + MIRI + FIR limits | AGN vs stars, dense gas, M_BH | dense-gas absorber, separate AGN attenuation, model comparison | Ronayne+25, Wang+24a, Inayoshi & Maiolino 25 | **absorber absent (#3535 S7)** |
| **U7** | Balmer breaks and "too massive" candidates | prism + phot | M*, SFH, f_AGN | runs with alternative priors (max/min stellar) | Wang+24b, Xiao+23 | **prior-variant runner absent → #3552** |
| **U8** | Massive quiescent z 3–5 | merged gratings + phot | t_form, z_quench, τ_10–90, Z_*, σ_* | multi-grating, GP noise (SHO), Chebyshev, σ_* | Leung+26, Nanayakkara+24, Carnall+23 | **σ_v available as observation parameter**; **Chebyshev calibration via `cal_coeffs`**; **GP noise exists (`exp_squared`, `matern32`); no SHO kernel**; **timescales available** |
| **U9** | Quiescent selection, number densities | NIRCam + HST | P(sSFR<thr), UVJ | posterior selection probability, UVJ on the posterior | Stevenson+25, Weaver+23 | **UVJ #3535 Q9**; **P(quiescent) → #3144** |
| **U10** | Quenching timescales z~1 | LEGA-C R~3500 + phot | τ_q, z_form | SFH-derived timescales | Nersesian+25, Pacifici+16 | **→ #3144** |
| **U11** | IMF and element abundances in ETGs | MUSE, SDSS stacks, MOSFIRE | IMF slopes, [X/Fe] for up to 19 elements | element response functions, continuous IMF | den Brok+24, Pernet+24, Kriek+16 | **single α/Fe only → #3555**; **IMF #2664, #3535 S5** |
| **U12** | Redshift-dependent IMF at high z | NIRCam | M* under a varying IMF | IMF that depends on z | Woodrum+23 | **absent → #3555** |
| **U13** | Attenuation curves at high z | prism (+phot) | slope S, bump B, A_V and their relations | Li08 c1–c4, Drude bump, CF00 split, curve posteriors | Markov+23, +24, +25 | **Li08 exists**; **S, B outputs → #3144**; **relations via M9** |
| **U14** | Nebular vs stellar reddening | gratings/IFU + phot | f = E(B−V)_*/E(B−V)_neb | ratio as parameter or prior | Tsujita+25, Karthikeyan+26, Komarova+25, Sattari+26 | **absent (only τ_bc/τ_diff/μ) → #3550** |
| **U15** | Local attenuation demographics, IRX–β | GALEX+SDSS+WISE (+Herschel) | δ, B, A_FUV, IRX | L_IR as data, inclination, coupled slope and bump | Salim+16, +18, Kriek & Conroy 13, Burgarella+05 | **slope + bump exist**; **L_IR constraint → #3552**; **inclination #990** |
| **U16** | β slopes | HST/NIRCam phot | β(M_UV, z) | window and estimator choice; decouple selection from measurement | Bouwens+14, Morales+23, Cook+25 | **fixed Calzetti94 windows → #3144** |
| **U17** | Dusty / optically dark / SMGs | NIRCam + MIRI + Herschel + SCUBA-2 + ALMA/NOEMA | M*, L_IR, M_dust, T, β_d, M_gas | energy balance, MBB, CMB, limits | Xiao+23, McKay+25, Li+26, Nicandro Rosenthal+26 | **works**; **M_dust #3535 Q3**; **confusion O14** |
| **U18** | Dust at z>4 from ALMA | ALMA B7 + upper limits | IRX–β, A_FUV | free dust emission, not a fixed template | Burgarella+22, +25 | **works** |
| **U19** | Radio SFR, q_IR, radio excess | VLA, MeerKAT, LOFAR | q_IR, radio SFR, radio-AGN fraction | synchrotron + free-free, q_IR(z), R_O | Gentile+25, Saponara+25, Barchiesi+25 | **works**; **R_O output → #3144** |
| **U20** | Radio SED turnover | uGMRT + VLA + LOFAR | thermal fraction, ν_t, α_nth | free-free absorption, thermal fraction | Bait+25 | **absent → #3551** |
| **U21** | X-ray–SFR, XRBs | eROSITA, Chandra | L_X(SFR, M*) | Fragos13 XRB, hot gas | Riccio+23, Yang+20, +22 | **works** |
| **U22** | Type-2 / X-ray AGN X-ray to radio | Chandra + COSMOS + Herschel + VLA | f_AGN, N_H, L_2–10, torus | SKIRTOR, polar dust, α_ox | Barchiesi+25, Cunha+25, Yang+20 | **works** |
| **U23** | Type-1 hosts, BH masses | NIRSpec + imaging | M_BH, host M*, Eddington ratio | multi-Gaussian BLR with selection criteria; image+SED decomposition | Harikane+23b, Maiolino+24a, +24b, Yu+24 | **single BLR Gaussian → #3555**; **image decomposition is next phase** |
| **U24** | Changing-look AGN hosts from spectra | SDSS spectra | SFH, t50, M_surv | line masks, jitter, outlier fraction | Verrico+25 | **jitter/outliers #3535 O20/N1** |
| **U25** | Transient hosts | aperture-matched UV–NIR, few bands | M*, sSFR, z | physical z prior bounded by an afterglow limit; mass–radius term | Peterson+24, Nugent+23 | **catalog works**; **z prior and extra term → #3552** |
| **U26** | Lensed galaxies | NIRCam + prism | delensed M*, SFR | μ per object from lens maps, in the likelihood | Hsiao+23, Giménez-Arteaga+24, Yu+26, Wang+23 | **absent (#3535 S12)** |
| **U27** | Resolved / pixel / IFU | PSF-matched maps, IFU | Σ_M*, Σ_SFR, ξ_ion maps | spatial fitting | Lofaro+24, Lee+25, de la Vega+25, Komarova+25 | **next phase (#3535 O18)** |
| **U28** | Local galaxies and low-z catalogs | GALEX…SPIRE, SDSS/DESI | M*, SFR, M_dust, f_AGN | input distance (not z), per-band floors, MW E(B−V) | Salim+16, Li+23, Lofaro+24, Siudek+24, Hahn+23 | **floors exist**; **distance absent → #3554**; **MW O19** |
| **U29** | Dwarfs and low mass | GALEX + SDSS + WISE, IMACS | M*, M/L, dust | SMC law, nonparametric SFH | de los Reyes+24, Sattari+26, Shi+25 | **works** |
| **U30** | Survey catalog releases | 10⁴–10⁶ objects | percentiles, posteriors, z PDFs, flags, colors | throughput, run store, zero-points, validation | Wang+23 (UNCOVER), Shuntov+25, Siudek+24, Euclid Q1, Duan+26 | **#3144, #3535 U9, #986** |
| **U31** | Population inference: SMF, SFMS | COSMOS, 3D-HST, DESI BGS | SMF, SFMS, f_q | completeness, V_max, Eddington bias, density model without a selection cut | Weaver+23, Leja+22, Alsing+24, Hahn+23 | **absent → #3553** |
| **U32** | amortized SBI | JADES, A2744, mocks | per-galaxy posteriors in seconds | NPE engine, missing bands | Wang+23 (SBI++), Harvey+25, Feder+26 | **absent → #3553**; **#1312** |
| **U33** | Code and prior comparisons | CANDELS, GAMA, z 9–11 | the spread across priors and codes | prior-variant runs, flag for prior-dominated parameters, exponential A_V prior | Pacifici+23, Leja+19, Tacchella+22, de la Vega+25 | **info gain exists**; **runner and Exponential prior absent → #3552** |
| **U34** | SPHEREx / UVEX / HWO bands | 102 SPHEREx channels, UV sets | z, SED, β | filter definitions | Feder+26, Cook+25, Lee+25 | **GALEX/UVOT exist; SPHEREx, UVEX absent → #3554** |
| **U35** | Cosmic SFH and Z evolution from per-galaxy histories (ProSpect) | GAMA/DEVILS FUV–FIR, 10⁴–10⁵ objects | per-galaxy SFH + Z(t), cosmic SFRD and metal density, MZR(z) | Z(t) mapped to mass build-up, summed histories with errors | Robotham+20, Bellstedt+20, +21, Thorne+21, +22a, +22b | **closed-box Z exists**; **linear-in-mass Z → #3555**; **summed SFRD → #3553** |
| **U36** | SPS systematics in masses | any | spread in M*, age from SPS ingredients | TP-AGB/BHB/blue-straggler nuisances, or BMA over SPS grids | Conroy+09, +10, Johnson+21, Lee+25 | **discrete grids only → #3555** |

## Patterns across the field

- **Inference.** Prospector (FSPS/MIST/MILES, 7-bin continuity, dynesty) and BAGPIPES (BC03 or BPASS, MultiNest/nautilus) dominate per-object JWST work. CIGALE and LePhare grids dominate catalogs and X-ray-to-radio fits. Emulators (parrot, speculator) and SBI (SBI++, Synference) are how the Prospector-style model reaches 10⁴–10⁶ objects.

- **What the conclusions rest on** is often a prior or a fixed choice: the SFH prior (Leja+19: 0.8 dex in SFR100), the A_V prior (Pacifici+23, de la Vega+25), fixed logU, a fixed FIR template (Burgarella+22/25), or z fixed at a point estimate before the mass fit (COSMOS2025, Euclid Q1). Papers report this as a caveat. In tengri these should be posterior quantities or explicit prior runs.

- **Likelihood extras in actual use:** per-band floors (5% UNCOVER; 0.01–0.05 mag GSWLC; 10–20% Stripe 82), a noise-scale factor (0.5–5 or 0.1–10), Chebyshev/polynomial calibration up to order 15, SHO GP noise, an outlier fraction, line-flux scaling, LSF scale (1–6.6), and censored X-ray/radio/FIR limits. Of these, tengri lacks an SHO kernel (GP noise offers `exp_squared` and `matern32` only), a free jitter term and an outlier-mixture fraction; Student-t tails (`noise_dof`) are its robust option (M4).

- **Outputs papers actually publish:** SFR over 10/30/50/100 Myr, t25/t50/t75/t90, τ_q, z_quench, burstiness ratios (SFR10/SFR90), surviving vs formed mass, β with a stated window, Balmer break with stated windows, UVJ/NUVrJ, photometric EWs, IRX, A_FUV, attenuation slope S and bump B, L_IR, M_dust, R_O, L_X, 16/50/84 percentiles plus full posteriors, and flags.

## Paper list (verified against arXiv API)

The following papers were verified via the arXiv API and are cited in the census. Follow-up issues are linked where the census identified a gap.

| arXiv | Year | First author | Related follow-up |
|---|---|---|---|
| astro-ph/0504434 | 2005 | Burgarella | #3550 (dust/attenuation) |
| astro-ph/0603217 | 2006 | Ilbert | — |
| 0809.4261 | 2008 | Conroy | — |
| 0809.2101 | 2008 | Ilbert | — |
| 0911.3151 | 2009 | Conroy | — |
| 0905.1692 | 2009 | Kriek | — |
| 1306.2950 | 2013 | Bouwens | #3144 (β slopes, IRX) |
| 1301.7095 | 2013 | Conroy | #3552 (priors) |
| 1308.1099 | 2013 | Kriek | #3550 (attenuation) |
| 1606.05280 | 2016 | Bouwens | #3144 (β slopes) |
| 1611.08305 | 2016 | Byler | #3551 (nebular continuum) |
| 1612.02001 | 2016 | Kriek | — |
| 1609.09073 | 2016 | Leja | #3553 (population inference) |
| 1609.03572 | 2016 | Pacifici | #3552 (priors) |
| 1610.00712 | 2016 | Salim | #3552 (L_IR), #990 (inclination) |
| 1712.04452 | 2017 | Carnall | #3144 (UVJ), #3552 (priors) |
| 1811.03094 | 2018 | Boquien | — |
| 1801.10185 | 2018 | Conroy | #3555 (abundances) |
| 1811.03637 | 2018 | Leja | #3553 (population inference) |
| 1804.05850 | 2018 | Salim | #3552 (slope+bump), #990 (inclination) |
| 1903.11082 | 2019 | Carnall | #3144 (UVJ) |
| 2005.11917 | 2020 | Bellstedt | #3553 (SMF, SFRD) |
| 2012.01426 | 2020 | Johnson | #3555 (IMF) |
| 2002.06980 | 2020 | Robotham | #3553 (ProSpect), #2664 (IMF) |
| 2001.03181 | 2020 | Salim | #3550 (attenuation laws) |
| 2011.13605 | 2020 | Thorne | #3553 (metallicity evolution) |
| 2001.08263 | 2020 | Yang | #3552 (AGN), #2082 (IGM) |
| 2102.11514 | 2021 | Bellstedt | #3553 (MZR) |
| 2110.04314 | 2021 | Leja | #3553 (population census) |
| 2111.05351 | 2021 | Tacchella | #3555 (high-z metals) |
| 2112.06366 | 2021 | Thorne | #3535 (AGN identification) |
| 2110.13923 | 2021 | Weaver | #3144 (COSMOS2020) |
| 2211.02607 | 2022 | Bouwens | #3144 (UV LF), #3553 (completeness) |
| 2203.02059 | 2022 | Burgarella | #3552 (FIR template) |
| 2208.00986 | 2022 | Carnall | #3144 (quiescent), #3552 (priors) |
| 2208.01612 | 2022 | Harikane | #3555 (high-z), #3144 (z~9-16) |
| 2212.01915 | 2022 | Pacifici | #3552 (prior comparison) |
| 2210.13696 | 2022 | Thorne | #3553 (metallicity evolution) |
| 2212.02512 | 2022 | Weaver | #3144 (COSMOS2020 SMF) |
| 2201.03718 | 2022 | Yang | #3552 (AGN fitting) |
| 2301.11413 | 2023 | Carnall | #3144 (quiescent z=4.658) |
| 2306.06318 | 2023 | Hahn | #3553 (PROVABGS SMF) |
| 2303.11946 | 2023 | Harikane | #3555 (broad-line AGN) |
| 2305.03042 | 2023 | Hsiao | #3535 (lensed galaxy) |
| 2307.13461 | 2023 | Li | #3144 (attenuation demographics) |
| 2306.02470 | 2023 | Looser | #3553 (SBI) |
| 2305.12492 | 2023 | Maiolino | #3555 (BH masses), #3144 (AGN) |
| 2308.01230 | 2023 | Maiolino | #3555 (BH masses) |
| 2304.11178 | 2023 | Markov | #3144 (attenuation evolution) |
| 2311.04294 | 2023 | Morales | #3144 (z~9-16 colors) |
| 2310.12202 | 2023 | Nugent | — |
| 2309.03578 | 2023 | Riccio | #3552 (X-ray SFR) |
| 2304.05281 | 2023 | Wang (SBI++) | #3553 (SBI), #1312 (SBI) |
| 2310.01276 | 2023 | Wang (UNCOVER) | #3144 (catalog), #986 (catalog) |
| 2302.08486 | 2023 | Wang | #3555 (IMF(z)), #3144 (RUBIES) |
| 2310.18464 | 2023 | Woodrum | #3555 (IMF dependence) |
| 2309.02492 | 2023 | Xiao | #3552 (rapid growth) |
| 2402.00935 | 2024 | Alsing | #3553 (population inference) |
| 2404.03939 | 2024 | Brok | #3555 (IMF slopes) |
| 2402.17875 | 2024 | Giménez-Arteaga | #3535 (lensed galaxy) |
| 2409.07805 | 2024 | Inayoshi | #3551 (dense gas) |
| 2408.03189 | 2024 | Katz | #3551 (nebular continuum) |
| 2403.05362 | 2024 | Llerena | #3144 (extreme EMLGs) |
| 2403.18156 | 2024 | Lofaro | — |
| 2402.05996 | 2024 | Markov | #3144 (attenuation evolution) |
| 2412.12060 | 2024 | Miranda | #3551 (nebular continuum) |
| 2410.02076 | 2024 | Nanayakkara | #3144 (quenching) |
| 2403.13885 | 2024 | Peterson | — |
| 2409.03959 | 2024 | Reyes | — |
| 2409.19066 | 2024 | Siudek | #3144 (DESI catalog) |
| 2405.01473 | 2024 | Wang (RUBIES) | #3555 (IMF z), #3144 (properties) |
| 2403.02304 | 2024 | Wang (RUBIES) | #3555 (broad-line) |
| 2405.06631 | 2024 | Welch | #3551 (abundances) |
| 2410.05857 | 2024 | Yu | #3535 (lensed) |
| 2503.17327 | 2025 | Bait | — |
| 2511.19602 | 2025 | Barchiesi | #3144 (AGN-galaxy) |
| 2504.13118 | 2025 | Burgarella | — |
| 2503.15306 | 2025 | Euclid Collaboration | #3554 (SPHEREx/UVEX) |
| 2510.02054 | 2025 | Cook | #3554 (UVEX bands) |
| 2503.03547 | 2025 | Cunha | #3555 (Type II Quasars) |
| 2503.00112 | 2025 | Gentile | #3144 (radio contribution) |
| 2507.01096 | 2025 | Giovinazzo | #3551 (ionizing photons) |
| 2511.10640 | 2025 | Harvey | #3553 (SBI) |
| 2511.10743 | 2025 | Komarova | #3553 (spatially resolved) |
| 2502.01978 | 2025 | Lee | #3554 (SPHEREx) |
| 2504.12378 | 2025 | Markov | #3144 (attenuation trends) |
| 2512.13778 | 2025 | Markov | #3551 (lensed dust) |
| 2503.00102 | 2025 | McKay | — |
| 2512.10383 | 2025 | Nersesian | #3144 (LEGA-C quenching) |
| 2505.08870 | 2025 | Papovich | #3551 (ionizing photons) |
| 2509.12035 | 2025 | Ramaiya | — |
| 2508.20177 | 2025 | Ronayne | #3551 (little red dots) |
| 2506.22382 | 2025 | Saponara | #3144 (radio) |
| 2502.08466 | 2025 | Shi | — |
| 2506.03243 | 2025 | Shuntov | #3144 (COSMOS2025) |
| 2509.06913 | 2025 | Stevenson | #3144 (massive quiescent) |
| 2510.18248 | 2025 | Tsujita | #3144 (attenuation) |
| 2501.06297 | 2025 | Vega | — |
| 2506.19162 | 2025 | Verrico | #3535 (changing-look) |
| 2606.07750 | 2026 | Euclid Collaboration | #3554 (AGN impact) |
| 2605.21599 | 2026 | Duan | #3555 (JADES catalog) |
| 2603.24668 | 2026 | Feder | — |
| 2603.11338 | 2026 | Karthikeyan | #3144 (nebular-stellar reddening) |
| 2602.05934 | 2026 | Leung | #3555 (quiescent ages) |
| 2604.13408 | 2026 | Li | #3555 (dust morphologies) |
| 2603.29652 | 2026 | Mazzolari | #3555 (z>6 AGN) |
| 2602.22384 | 2026 | McNulty | #3144 (3D-Herschel) |
| 2601.20862 | 2026 | Rosenthal | #3551 (molecular gas) |
| 2602.22035 | 2026 | Sattari | — |
| 2602.05411 | 2026 | Song | — |
| 2607.15515 | 2026 | Umeda | #3555 (gas-phase metallicity) |
| 2606.23869 | 2026 | Yu | #3535 (lensed ultra-faint) |
