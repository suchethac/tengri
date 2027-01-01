# Citing tengri

If tengri appears in a publication, cite the methods paper (in preparation) and the upstream codes providing physics, grids, and samplers. `tengri.print_components_bibtex(result)` prints BibTeX for every model, SSP, and inference backend that ran in your fit, keeping the acknowledgement in sync with the components you used. (`tengri.cite_all()` with no argument returns every citation registered in tengri, regardless of your fit.)

## The tengri methods papers

```bibtex
@ARTICLE{Cooray_2026,
  author  = {{Cooray}, Suchetha},
  title   = {{tengri}: Differentiable SED fitting with Information-Field-Theory
             star formation history priors. I. Framework and mock recovery},
  journal = {in preparation},
  year    = {2026}
}
```

Three papers are planned, and the citation keys are stable now even though
the metadata is not:

- **Paper I**: Cooray (2026), framework and mock recovery. Registry key
  `tengri`, BibTeX key `Cooray_2026`.
- **Paper II**: Cooray (2026), stochastic SFHs with IFT correlated-field
  priors and hierarchical population inference through geoVI. Registry key
  `tengri_paper2`, BibTeX key `Cooray_2026a`.
- **Paper III**: Cooray (2026), application to deep JWST surveys.
  Registry key `tengri_paper3`, BibTeX key `Cooray_2026b`.

 See
[CITATION.bib](https://github.com/suchethac/tengri/blob/main/CITATION.bib)
for the entries as shipped, or call `tengri.paper_citation()`.

## Acknowledgements

Tengri is built on a long stack of open-source astronomy and Bayesian inference projects. We are grateful to the authors and maintainers of each one: their work shapes what tengri can do, and tengri brings it together in one place.

Everything below is registered in
[`src/tengri/citations/references.bib`](https://github.com/suchethac/tengri/blob/main/src/tengri/citations/references.bib),
the single source of truth. `tengri.cite("dsps")` returns the same record this page quotes, and a CI guard fails the build when an entry in that file has no acknowledgement here. Papers are grouped by the role they play in
the forward model, and listed oldest first within each group.

### Framework and inference

- [JAX](https://github.com/jax-ml/jax): autodiff, JIT, and XLA compilation.
  Bradbury et al. (2018).
- [optax](https://github.com/google-deepmind/optax): gradient-based
  optimizers behind the MAP routes.
- [NIFTy](https://github.com/NIFTy-PPL/NIFTy): original NIFTy signal-inference
  library, foundation for the correlated-field SFH prior. Selig et al. (2013),
  [arXiv:1301.4499](https://arxiv.org/abs/1301.4499).
- Information Field Theory: the theoretical foundation for tengri's
  correlated-field SFH priors. Enßlin (2019),
  [arXiv:1804.03350](https://arxiv.org/abs/1804.03350).
- Bayesian Model Averaging. Hoeting et al. (1999),
  [doi:10.1214/ss/1009212519](https://doi.org/10.1214/ss/1009212519).
- Elliptical Slice Sampling: MCMC for Gaussian-prior models. Murray, Adams
  & MacKay (2010), [arXiv:1001.0175](https://arxiv.org/abs/1001.0175).
- Adaptive tempering schedule for sequential Monte Carlo. Del Moral, Doucet &
  Jasra (2012),
  [doi:10.1007/s11222-011-9271-y](https://doi.org/10.1007/s11222-011-9271-y).
- Importance-sampling evidence estimation. Perrakis, Ntzoufras &
  Tsionas (2014), [arXiv:1311.0674](https://arxiv.org/abs/1311.0674).
- Generalized Pareto fit by profile likelihood, used for the Pareto-smoothed
  importance-sampling tail. Zhang and Stephens (2009),
  [doi:10.1198/tech.2009.08017](https://doi.org/10.1198/tech.2009.08017).
- Saddle-free Newton steps, which move past saddle points using the Hessian's
  negative curvature. Dauphin et al. (2014),
  [arXiv:1406.2572](https://arxiv.org/abs/1406.2572).
- Pareto-smoothed importance sampling: stabilizes the importance weights and
  checks their reliability with the Pareto k diagnostic. Vehtari et al. (2024),
  [arXiv:1507.02646](https://arxiv.org/abs/1507.02646).
- Predictive model comparison by WAIC and Pareto-smoothed leave-one-out
  cross-validation, with the paired standard error of an elpd difference.
  Vehtari et al. (2017),
  [doi:10.1007/s11222-016-9696-4](https://doi.org/10.1007/s11222-016-9696-4).
- The Barker proposal: gradient-based MCMC robust to a step size that is
  wrong for one direction's scale. Livingstone & Zanella (2022),
  [arXiv:1908.11812](https://arxiv.org/abs/1908.11812).
- Optimal scaling of Langevin diffusions: the 0.574 acceptance rate the
  Barker and MALA backends tune to. Roberts & Rosenthal (1998),
  [doi:10.1111/1467-9868.00123](https://doi.org/10.1111/1467-9868.00123).
- Student-t noise as a Gaussian scale mixture, whose reweighted least squares finds the
  mode of the heavy-tailed marginal over nuisance coefficients. Lange et al. (1989),
  [doi:10.1080/01621459.1989.10478852](https://doi.org/10.1080/01621459.1989.10478852).
- Pathfinder: fast approximate-posterior sampler. Zhang et al. (2022),
  *Journal of Machine Learning Research* **23**(306), 1–49.
- [NIFTy.re](https://github.com/NIFTy-PPL/NIFTy): information field theory,
  geoVI and MGVI. Edenhofer et al. (2024),
  [arXiv:2402.16683](https://arxiv.org/abs/2402.16683).
- [BlackJAX](https://github.com/blackjax-devs/blackjax): NUTS, HMC, MCLMC
  and friends. Cabezas et al. (2024),
  [arXiv:2402.10797](https://arxiv.org/abs/2402.10797).
- Ray Tracing Sampler: noise-robust MCMC for high-dimensional fits.
  Behroozi (2025), [arXiv:2510.25824](https://arxiv.org/abs/2510.25824).
- Nested Slice Sampling: vectorized nested sampling for Bayesian evidence.
  Yallup, Kroupa & Handley (2026),
  [arXiv:2601.23252](https://arxiv.org/abs/2601.23252).
- Nested sampling: evidence and its uncertainty sqrt(H / n_eff),
  with n_eff = n_live for single-point deletion.
  Skilling (2006), [doi:10.1214/06-BA127](https://doi.org/10.1214/06-BA127).
- General framework for the parametrization of hierarchical models. Papaspiliopoulos et al. (2007),
  [doi:10.1214/088342307000000014](https://doi.org/10.1214/088342307000000014).
- Monotone piecewise cubic interpolation. Fritsch & Carlson (1980),
  [doi:10.1137/0717021](https://doi.org/10.1137/0717021).
- Geometric variational inference. Frank et al. (2021),
  [doi:10.3390/e23070853](https://doi.org/10.3390/e23070853).
- Outlier-robust Student-t likelihood. Hogg et al. (2010),
  [doi:10.48550/arxiv.1008.4686](https://doi.org/10.48550/arxiv.1008.4686).
- Optimal extraction of optical fiber spectra. Bolton & Schlegel (2010),
  [doi:10.1086/651008](https://doi.org/10.1086/651008).

### Stellar populations, isochrones, and spectral libraries

- Starburst99: ionizing-spectrum synthesis. Leitherer et al. (1999),
  [arXiv:astro-ph/9902334](https://arxiv.org/abs/astro-ph/9902334).
- BaSeL: theoretical stellar spectral library. Westera et al. (2002),
  [arXiv:astro-ph/0110559](https://arxiv.org/abs/astro-ph/0110559).
- BC03: stellar population synthesis, used as a grid generator. Bruzual
  & Charlot (2003),
  [arXiv:astro-ph/0309134](https://arxiv.org/abs/astro-ph/0309134).
- STELIB: empirical stellar spectral library. Le Borgne et al. (2003),
  [arXiv:astro-ph/0302334](https://arxiv.org/abs/astro-ph/0302334).
- BaSTI: stellar evolution isochrones. Pietrinferni et al. (2004),
  [arXiv:astro-ph/0405193](https://arxiv.org/abs/astro-ph/0405193).
- Padova: stellar evolution isochrones. Marigo et al. (2008),
  [arXiv:0711.4922](https://arxiv.org/abs/0711.4922).
- [FSPS](https://github.com/cconroy20/fsps): flexible stellar population
  synthesis, used as a grid generator. Conroy, Gunn & White (2009),
  [arXiv:0809.4261](https://arxiv.org/abs/0809.4261); and the reference
  implementation, Conroy & Gunn (2010),
  [arXiv:0911.3151](https://arxiv.org/abs/0911.3151). Its stellar remnants
  follow Renzini & Ciotti (1993), [doi:10.1086/187068](https://doi.org/10.1086/187068).
- Carbon-star spectral library extending the FSPS TP-AGB stars redward of
  K. Aringer et al. (2009),
  [arXiv:0905.4415](https://arxiv.org/abs/0905.4415).
- MILES: empirical stellar spectral library. Falcón-Barroso et al. (2011),
  [arXiv:1107.2303](https://arxiv.org/abs/1107.2303).
- PARSEC: stellar evolution isochrones. Bressan et al. (2012),
  [arXiv:1208.4498](https://arxiv.org/abs/1208.4498).
- [python-fsps](https://github.com/dfm/python-fsps): the Python interface
  generating the SSP grids. Foreman-Mackey et al. (2014),
  [doi:10.5281/zenodo.12157](https://doi.org/10.5281/zenodo.12157).
- Circumstellar AGB dust-shell SEDs in FSPS (`add_agb_dust_model`).
  Villaume et al. (2015),
  [arXiv:1504.00900](https://arxiv.org/abs/1504.00900).
- PARSEC massive-star tracks (the metallicity limit of the PARSEC SSP grids). Chen et al. (2015),
  [arXiv:1506.01681](https://arxiv.org/abs/1506.01681).
- MIST: stellar isochrones. Choi et al. (2016),
  [arXiv:1604.08592](https://arxiv.org/abs/1604.08592); isochrone
  construction method, Dotter (2016),
  [arXiv:1601.05144](https://arxiv.org/abs/1601.05144).
- BPASS: binary stellar population and spectral synthesis. Eldridge,
  Stanway et al. (2017), [arXiv:1710.02154](https://arxiv.org/abs/1710.02154).
- [DSPS](https://github.com/ArgonneCPAC/dsps): differentiable stellar
  population synthesis, the engine tengri evaluates SSPs with. Hearin et al.
  (2023), [arXiv:2112.06830](https://arxiv.org/abs/2112.06830).
- ProGeny: stellar population spectra generator. Robotham & Bellstedt
  (2025), [arXiv:2410.17697](https://arxiv.org/abs/2410.17697).
- APOGEE Milky Way disk metallicity distribution functions: the measured
  MDF widths sourcing the `met_logzsol_scatter` prior interval. Hayden et
  al. (2015), [arXiv:1503.02110](https://arxiv.org/abs/1503.02110).
- Solar metallicity reference. Asplund et al. (2009),
  [doi:10.1146/annurev.astro.46.060407.145222](https://doi.org/10.1146/annurev.astro.46.060407.145222).

### Cosmology

- Massive-neutrino energy-density fitting formula (eq. 26), used in
  `CosmoParams`' radiation-inclusive E(z) so `PLANCK18` matches
  `astropy.cosmology.Planck18`'s luminosity distance and age(z). Komatsu
  et al. (2011), [arXiv:1001.4538](https://arxiv.org/abs/1001.4538).

### Initial mass functions

- Salpeter (1955), [doi:10.1086/145971](https://doi.org/10.1086/145971).
- Kroupa (2001),
  [arXiv:astro-ph/0009005](https://arxiv.org/abs/astro-ph/0009005).
- Chabrier (2003),
  [arXiv:astro-ph/0304382](https://arxiv.org/abs/astro-ph/0304382).

### Star formation histories

- Dense Basis non-parametric SFH reconstruction. Iyer & Gawiser (2017),
  [arXiv:1702.04371](https://arxiv.org/abs/1702.04371).
- Prospector model description; source of the continuity SFH prior. Leja et
  al. (2017),
  [doi:10.3847/1538-4357/aa5ffe](https://doi.org/10.3847/1538-4357/aa5ffe).
- Non-parametric SFH priors: Dirichlet, continuity, and bursty continuity.
  Leja et al. (2019), [arXiv:1811.03637](https://arxiv.org/abs/1811.03637).
- Redshift-dependent nonparametric SFH bin edges (the Prospector-beta scheme,
  `make_agebins_from_zred`). Wang et al. (2023),
  [arXiv:2302.08486](https://arxiv.org/abs/2302.08486).
- Stochastic SFH power-spectral-density model for main-sequence scatter.
  Caplar & Tacchella (2019),
  [arXiv:1901.07556](https://arxiv.org/abs/1901.07556).
- Forensic SED reconstruction of cosmic star formation and metallicity
  history, by galaxy type. Bellstedt et al. (2020),
  [doi:10.1093/mnras/staa2620](https://doi.org/10.1093/mnras/staa2620).
- PSD-governed SFH variability in cosmological simulations. Iyer et al.
  (2020), [arXiv:2007.07916](https://arxiv.org/abs/2007.07916).
- Current-episode star formation (constant rate over the last Delta t, spliced
  over a smooth history; `recent`, `recent_ssfr`). Chevallard & Charlot (2016),
  [doi:10.1093/mnras/stw1756](https://doi.org/10.1093/mnras/stw1756).
- Average star formation histories of galaxies in dark matter halos. Behroozi et al. (2013),
  [doi:10.1088/0004-637x/770/1/57](https://doi.org/10.1088/0004-637x/770/1/57).
- Star formation in the Milky Way and nearby galaxies. Kennicutt & Evans (2012),
  [doi:10.1146/annurev-astro-081811-125610](https://doi.org/10.1146/annurev-astro-081811-125610).
- Redshift-independent efficiency model for star formation and stellar masses in dark matter halos. Tacchella et al. (2018),
  [doi:10.3847/1538-4357/aae8e0](https://doi.org/10.3847/1538-4357/aae8e0).
- Quenching massive galaxies at $z\sim0.8$. Tacchella et al. (2022),
  [doi:10.3847/1538-4357/ac449b](https://doi.org/10.3847/1538-4357/ac449b).
- Archetypal star-formation history and analytical models. Ciesla et al. (2017),
  [doi:10.1051/0004-6361/201731036](https://doi.org/10.1051/0004-6361/201731036).
- Star-formation variability from molecular clouds and gas inflow. Tacchella et al. (2020),
  [doi:10.1093/mnras/staa1838](https://doi.org/10.1093/mnras/staa1838).
- Nonparametric star formation history reconstruction with Gaussian processes. Iyer et al. (2019),
  [doi:10.3847/1538-4357/ab2052](https://doi.org/10.3847/1538-4357/ab2052).
- Star formation history modeling. Buat et al. (2008),
  [doi:10.1051/0004-6361:20078263](https://doi.org/10.1051/0004-6361:20078263).
- Post-starburst nonparametric star formation history. Suess et al. (2019),
  [doi:10.3847/1538-4357/ab1bda](https://doi.org/10.3847/1538-4357/ab1bda).

### Nebular emission

- MAPPINGS III: radiative shock and nebular models. Allen et al. (2008),
  [arXiv:0805.0204](https://arxiv.org/abs/0805.0204).
- MAPPINGS V radiative shock and precursor grids with a gas-metallicity axis
  (`shock={'type': 'flury2025'}`). Flury et al. (2025),
  [arXiv:2412.06763](https://arxiv.org/abs/2412.06763).
- [CLOUDY](https://gitlab.nublado.org/cloudy/cloudy): the photoionization
  code behind the nebular grids. Ferland et al. (2017),
  [arXiv:1705.10877](https://arxiv.org/abs/1705.10877).
- FSPS nebular emission grids baked into the with-nebular SSP files. Byler
  et al. (2017), [arXiv:1611.08305](https://arxiv.org/abs/1611.08305).
- Density-bounded H II regions and Lyman-continuum escape in the emission-line
  spectra of metal-poor galaxies, the context of the Gutkin+2016 backend. Plat
  et al. (2019), [arXiv:1909.07386](https://arxiv.org/abs/1909.07386).
- [Cue](https://github.com/yi-jia-li/cue): neural emulator for nebular
  emission lines. Li et al. (2025),
  [arXiv:2405.04598](https://arxiv.org/abs/2405.04598).
- Galactic H-alpha background implies pervasive diffuse ionized gas (DIG
  mixing motivation). Reynolds (1984),
  [doi:10.1086/162190](https://doi.org/10.1086/162190).
- [Synthesizer](https://github.com/synthesizer-project/synthesizer): synthetic observables package, source of the Cloudy AGN NLR/BLR grids and much nebular and SSP machinery. Lovell et al. (2025),
  [doi:10.33232/001c.145766](https://doi.org/10.33232/001c.145766); and the
  software paper, Roper et al. (2026),
  [doi:10.21105/joss.09436](https://doi.org/10.21105/joss.09436).
- H\alpha emission in local galaxies: star formation, time variability, and the diffuse ionized gas. Tacchella et al. (2022),
  [doi:10.1093/mnras/stac818](https://doi.org/10.1093/mnras/stac818).
- Effects of preionization in radiative shocks. Sutherland & Dopita (2017),
  [doi:10.3847/1538-4365/aa6541](https://doi.org/10.3847/1538-4365/aa6541).
- MAPPINGS V ionization models. Flury (2024),
  [doi:10.5281/zenodo.14140949](https://doi.org/10.5281/zenodo.14140949).
- Hydrogen and helium recombination. Ferland (1980),
  [doi:10.1086/130718](https://doi.org/10.1086/130718).
- Recombination line intensities and coefficients. Storey & Hummer (1995),
  [doi:10.1093/mnras/272.1.41](https://doi.org/10.1093/mnras/272.1.41).
- Warm ionized medium behind the diffuse ionized gas fractions. Haffner et al. (2009),
  [doi:10.1103/revmodphys.81.969](https://doi.org/10.1103/revmodphys.81.969).
- CLOUDY comparison for optical and IR emission lines in star-forming galaxies. Martínez-Paredes et al. (2023),
  [doi:10.1093/mnras/stad2447](https://doi.org/10.1093/mnras/stad2447).
- Recombination coefficients for metal-poor nebular emission. Inoue (2011),
  [doi:10.1111/j.1365-2966.2011.18906.x](https://doi.org/10.1111/j.1365-2966.2011.18906.x).
- Source of shock model line emission mappings. Alarie & Morisset (2019),
  [doi:10.22201/ia.01851101p.2019.55.02.21](https://doi.org/10.22201/ia.01851101p.2019.55.02.21).
- Analyzes hydrogen emission-line and recombination coefficients. Luridiana et al. (2015),
  [doi:10.1051/0004-6361/201323152](https://doi.org/10.1051/0004-6361/201323152).

### Molecular hydrogen

- H2-H2 collision rates. Wan et al. (2018),
  [doi:10.3847/1538-4357/aaccf8](https://doi.org/10.3847/1538-4357/aaccf8); or
  Flower & Roueff (1998),
  [doi:10.1088/0953-4075/31/13/012](https://doi.org/10.1088/0953-4075/31/13/012), and
  Flower & Roueff (1999),
  [doi:10.1088/0953-4075/32/14/310](https://doi.org/10.1088/0953-4075/32/14/310).
- H2-He collision rates. Flower et al. (1998),
  [doi:10.1088/0953-4075/31/5/017](https://doi.org/10.1088/0953-4075/31/5/017).
- H2-H collision rates. Lique (2015),
  [doi:10.1093/mnras/stv1683](https://doi.org/10.1093/mnras/stv1683).
- H2 level energies. Dabrowski (1984),
  [doi:10.1139/p84-210](https://doi.org/10.1139/p84-210).
- H2 Einstein A values. Wolniewicz et al. (1998),
  [doi:10.1086/313091](https://doi.org/10.1086/313091).
- H2 rotational line model. Togi & Smith (2016),
  [doi:10.3847/0004-637x/830/1/18](https://doi.org/10.3847/0004-637x/830/1/18).
- H2 rotational line observations. Neufeld et al. (2009),
  [doi:10.1088/0004-637x/706/1/170](https://doi.org/10.1088/0004-637x/706/1/170).

### Dust attenuation

- Milky-Way extinction curve (CCM). Cardelli et al. (1989),
  [doi:10.1086/167900](https://doi.org/10.1086/167900).
- Starburst attenuation law. Calzetti et al. (2000),
  [arXiv:astro-ph/9911459](https://arxiv.org/abs/astro-ph/9911459).
- Two-component birth-cloud plus ISM attenuation. Charlot & Fall (2000),
  [arXiv:astro-ph/0003128](https://arxiv.org/abs/astro-ph/0003128).
- Optical-depth-dependent diffuse-ISM attenuation curve, the `chevallard13` law. Chevallard et al. (2013),
  "Insights into the content and spatial distribution of dust from the integrated spectral properties of galaxies",
  MNRAS 432, 2061, [doi:10.1093/mnras/stt523](https://doi.org/10.1093/mnras/stt523).
- Clumpy-medium radiative transfer attenuation. Witt & Gordon (2000),
  [arXiv:astro-ph/9907342](https://arxiv.org/abs/astro-ph/9907342).
- FM90 ultraviolet extinction parameterization (c1, c2, c3, c4, x0, gamma) used by
  gordon03_smcbar. Fitzpatrick & Massa (1990),
  [doi:10.1086/191413](https://doi.org/10.1086/191413).
- Milky Way foreground extinction law (spline anchors and R_V dependence). Fitzpatrick (1999),
  [doi:10.1086/316293](https://doi.org/10.1086/316293).
- SMC, LMC, and MW extinction curves. Gordon et al. (2003),
  [arXiv:astro-ph/0305257](https://arxiv.org/abs/astro-ph/0305257).
- THEMIS Effective Attenuation (TEA) curve, tengri's `tea` law (Eq. 3). Faucher &
  Blanton (2024), [doi:10.3847/1538-4357/ad9334](https://doi.org/10.3847/1538-4357/ad9334).
- SMC Bar and LMC extinction curves. Pei (1992),
  [doi:10.1086/171637](https://doi.org/10.1086/171637).
- Milky Way extinction curve from the far ultraviolet to the mid-infrared, tengri's `gordon23` law (R(V) = 3.1). Gordon et al. (2023),
  [doi:10.3847/1538-4357/accb59](https://doi.org/10.3847/1538-4357/accb59).
- Four-coefficient analytical extinction curve, tengri's `li08` law. Li et
  al. (2008), [arXiv:0808.4115](https://arxiv.org/abs/0808.4115).
- Modified Calzetti with variable UV slope and bump, the CIGALE form. Noll
  et al. (2009), [arXiv:0909.5439](https://arxiv.org/abs/0909.5439).
- Variable UV-slope and UV-bump attenuation law. Kriek & Conroy (2013),
  [arXiv:1308.1099](https://arxiv.org/abs/1308.1099).
- High-redshift attenuation curve from MOSDEF. Reddy et al. (2015),
  [arXiv:1504.02782](https://arxiv.org/abs/1504.02782).
- Modified-Calzetti attenuation with variable slope, the DSPS default.
  Salim et al. (2018), [arXiv:1804.05850](https://arxiv.org/abs/1804.05850).
- CCM89 attenuation with a scalable 2175 A bump, tengri's `conroy2010` law.
  Conroy, Schiminovich & Blanton (2010),
  [arXiv:1003.2202](https://arxiv.org/abs/1003.2202),
  [doi:10.1088/0004-637X/718/1/184](https://doi.org/10.1088/0004-637X/718/1/184).
- Redshift-dependent median attenuation curves from MUFASA radiative
  transfer, tengri's `narayanan_z` law. Narayanan et al. (2018),
  [arXiv:1805.06905](https://arxiv.org/abs/1805.06905).
- Gas-to-dust mass ratios in local galaxies. Rémy-Ruyer et al. (2014),
  [doi:10.1051/0004-6361/201322803](https://doi.org/10.1051/0004-6361/201322803).
- Extinction in inhomogeneous clouds. Natta & Panagia (1984),
  [doi:10.1086/162681](https://doi.org/10.1086/162681).
- Dust absorption and ultraviolet luminosity density calibration. Meurer et al. (1999),
  [doi:10.1086/307523](https://doi.org/10.1086/307523).
- Dust grain-size distributions and extinction. Weingartner & Draine (2001),
  [doi:10.1086/318651](https://doi.org/10.1086/318651).
- Global far-ultraviolet properties of star-forming galaxies. Leitherer et al. (2002),
  [doi:10.1086/342486](https://doi.org/10.1086/342486).
- Bursty stellar populations and obscured active galactic nuclei in galaxy bulges. Wild et al. (2007),
  [doi:10.1111/j.1365-2966.2007.12256.x](https://doi.org/10.1111/j.1365-2966.2007.12256.x).
- Impact of assumed star-dust geometry on attenuation curve measurements. Lower et al. (2022),
  [doi:10.3847/1538-4357/ac6959](https://doi.org/10.3847/1538-4357/ac6959).
- Applies the Calzetti starburst attenuation curve. Calzetti et al. (1994),
  [doi:10.1086/174346](https://doi.org/10.1086/174346).
- Models extinction through irregular clumpy media. Hobson & Padman (1993),
  [doi:10.1093/mnras/264.1.161](https://doi.org/10.1093/mnras/264.1.161).
- Interstellar dust grain attenuation properties. Draine (2003),
  [doi:10.1146/annurev.astro.41.011802.094840](https://doi.org/10.1146/annurev.astro.41.011802.094840).
- Three-component DustEm grain model (DBP90). Désert et al. (1990),
  [1990A&A...237..215D](https://ui.adsabs.harvard.edu/abs/1990A%26A...237..215D).
- Dust grain model consistent with extinction, emission, and abundance
  constraints (BARE-GR-S). Zubko et al. (2004),
  [doi:10.1086/382351](https://doi.org/10.1086/382351).
- Dust SED from the ultraviolet to the millimeter with DustEM (C11).
  Compiègne et al. (2011),
  [doi:10.1051/0004-6361/201015292](https://doi.org/10.1051/0004-6361/201015292).
- Hidden reservoir of Fe/FeS in interstellar silicates, the silicate update
  behind the J13 curve. Köhler et al. (2014),
  [doi:10.1051/0004-6361/201423985](https://doi.org/10.1051/0004-6361/201423985).
- THEMIS 2.0 grain model, self-consistent across extinction, emission and
  polarization. Ysard et al. (2024),
  [doi:10.1051/0004-6361/202348391](https://doi.org/10.1051/0004-6361/202348391).

### Dust emission

- Optically-thin modified-blackbody dust emission. Hildebrand (1983).
- Luminosity-dependent IR SED templates. Chary & Elbaz (2001),
  [doi:10.1086/321609](https://doi.org/10.1086/321609).
- IR SED template family indexed by IR luminosity. Dale & Helou (2002),
  [doi:10.1086/341632](https://doi.org/10.1086/341632).
- Silicate-graphite-PAH dust emission. Draine & Li (2007),
  [arXiv:astro-ph/0608003](https://arxiv.org/abs/astro-ph/0608003).
- PAH emission feature spectra as Drude profiles. Smith et al. (2007),
  [arXiv:astro-ph/0610913](https://arxiv.org/abs/astro-ph/0610913).
- Thermal continuum emission from dust grains. Draine (2011),
  *Physics of the Interstellar and Intergalactic Medium*, Ch. 22.
- Modified-blackbody plus power-law FIR SED model. Casey (2012),
  [arXiv:1206.1595](https://arxiv.org/abs/1206.1595).
- CMB-heating and CMB-contrast corrections for high-redshift dust. da Cunha
  et al. (2013), [arXiv:1302.0844](https://arxiv.org/abs/1302.0844).
- THEMIS: amorphous-hydrocarbon dust foundation. Jones et al. (2013),
  [arXiv:1411.6293](https://arxiv.org/abs/1411.6293); and the global dust
  modeling framework, Jones et al. (2017),
  [arXiv:1703.00775](https://arxiv.org/abs/1703.00775).
- Two-parameter IR, submillimeter, and radio SED templates. Dale et al.
  (2014), [arXiv:1402.1495](https://arxiv.org/abs/1402.1495).
- Updated Draine & Li templates calibrated on Andromeda. Draine et al.
  (2014), [arXiv:1306.2304](https://arxiv.org/abs/1306.2304).
- Tabulated dust-continuum and PAH template library (T_dust, PAH mass
  fraction). Schreiber et al. (2018),
  [arXiv:1710.10276](https://arxiv.org/abs/1710.10276),
  [doi:10.1051/0004-6361/201731506](https://doi.org/10.1051/0004-6361/201731506).
- BOSA dust SED templates parameterized by total IR luminosity and specific
  SFR. Boquien & Salim (2021),
  [doi:10.1051/0004-6361/202140810](https://doi.org/10.1051/0004-6361/202140810).
- Warm plus cold two-temperature energy-balance dust split. Kokorev et al.
  (2021).
- PAHspec emission grid over grain size distribution, ionization, and
  starlight intensity. Draine et al. (2021),
  [doi:10.3847/1538-4357/abff51](https://doi.org/10.3847/1538-4357/abff51).
- Astrodust plus PAH unified grain model. Hensley & Draine (2023),
  [arXiv:2208.12365](https://arxiv.org/abs/2208.12365).
- Energy-balance model linking the ultraviolet, optical and infrared emission of galaxies. da Cunha et al. (2008),
  [doi:10.1111/j.1365-2966.2008.13535.x](https://doi.org/10.1111/j.1365-2966.2008.13535.x).
- Dust grain optical properties and SMC abundances for polar dust opacity. Li & Draine (2001),
  [doi:10.1086/323147](https://doi.org/10.1086/323147).
- Astrodust dust emission model data. Hensley (2022),
  [doi:10.7910/dvn/3b6e6s](https://doi.org/10.7910/dvn/3b6e6s).

### AGN

- Standard thin accretion disc, multicolor blackbody. Shakura & Sunyaev
  (1973).
- Balmer continuum and 3000 Å bump. Grandi (1982).
- Empirical optical Fe II template from I Zw 1-like QSOs. Boroson & Green
  (1992), [doi:10.1086/191679](https://doi.org/10.1086/191679).
- ADAF scaling laws for low-luminosity AGN. Mahadevan (1997),
  [doi:10.1086/303727](https://doi.org/10.1086/303727).
- SDSS composite quasar spectrum, the BLR template reference. Vanden Berk
  et al. (2001),
  [arXiv:astro-ph/0105231](https://arxiv.org/abs/astro-ph/0105231).
- KYCONV relativistic convolution kernel for accretion disks. Dovciak et al.
  (2004), [arXiv:astro-ph/0403541](https://arxiv.org/abs/astro-ph/0403541).
- Optical Fe II empirical template from I Zw 1. Véron-Cetty, Joly & Véron
  (2004),
  [doi:10.1051/0004-6361:20035714](https://doi.org/10.1051/0004-6361:20035714).
- UV Fe II emission template from I Zw 1. Bruhweiler & Verner (2008),
  [doi:10.1086/525557](https://doi.org/10.1086/525557).
- CLUMPY: clumpy-medium AGN torus model. Nenkova et al. (2008),
  [arXiv:0806.0511](https://arxiv.org/abs/0806.0511).
- [SKIRTOR](https://sites.google.com/site/skirtorus/): 3D AGN torus
  radiative transfer, clumpy two-phase medium. Stalevski et al. (2012),
  [arXiv:1109.1286](https://arxiv.org/abs/1109.1286); and the dust covering
  factor treatment, Stalevski et al. (2016),
  [arXiv:1602.06954](https://arxiv.org/abs/1602.06954).
- Template torus with BLR and NLR lines. Mor & Netzer (2012),
  [doi:10.1111/j.1365-2966.2011.20060.x](https://doi.org/10.1111/j.1365-2966.2011.20060.x).
- Thin and slim accretion-disc bolometric relation. Netzer & Trakhtenbrot
  (2014), [arXiv:1311.4215](https://arxiv.org/abs/1311.4215).
- AGNSED: accretion disc with warm and hot Comptonization. Kubota & Done
  (2018), [arXiv:1804.00171](https://arxiv.org/abs/1804.00171).
- Mid-IR--X-ray luminosity correlation behind the AGNfitter-rX informative
  AGN priors (`agn_priors.py`). Stern (2015),
  [arXiv:1506.00162](https://arxiv.org/abs/1506.00162).
- QSOgen: composite-quasar SED for BLR emission. Temple, Hewett & Banerji
  (2021),
  [doi:10.1093/mnras/stab2586](https://doi.org/10.1093/mnras/stab2586).
- RELAGN relativistic accretion disc with general-relativistic ray tracing.
  Hagen & Done (2023), [arXiv:2304.01253](https://arxiv.org/abs/2304.01253).
- GRAHSP: composable AGN and host SED model. Buchner et al. (2024),
  [arXiv:2405.19297](https://arxiv.org/abs/2405.19297).
- AGN accretion-mode disc blend and X-ray corona for low-luminosity AGN
  (CIGALE ``skirtor2016`` / ``lopez24``). López (2024),
  [arXiv:2404.16938](https://arxiv.org/abs/2404.16938),
  [doi:10.1051/0004-6361/202450510](https://doi.org/10.1051/0004-6361/202450510).
- CAT3D-Wind clumpy-disc-plus-polar-wind torus model. Hönig & Kishimoto
  (2017), [doi:10.3847/2041-8213/aa6838](https://doi.org/10.3847/2041-8213/aa6838).
- Type-1 quasar SED template. Richards et al. (2006),
  [doi:10.1086/506525](https://doi.org/10.1086/506525).
- Smooth torus SED model. Silva, Maiolino & Granato (2004),
  [doi:10.1111/j.1365-2966.2004.08380.x](https://doi.org/10.1111/j.1365-2966.2004.08380.x).
- Physical model of dust tori in active galactic nuclei. Schartmann et al. (2005),
  [doi:10.1051/0004-6361:20042363](https://doi.org/10.1051/0004-6361:20042363).
- Rotating black holes: frames, energy extraction, and scalar synchrotron radiation. Bardeen et al. (1972),
  [doi:10.1086/151796](https://doi.org/10.1086/151796).
- Empirical ultraviolet template for iron emission in quasars. Vestergaard & Wilkes (2001),
  [doi:10.1086/320357](https://doi.org/10.1086/320357).
- Nuclear reddening curve for active galactic nuclei. Gaskell et al. (2004),
  [doi:10.1086/423885](https://doi.org/10.1086/423885).
- Massive thin accretion disc spectra calculations. Laor & Netzer (1989),
  [doi:10.1093/mnras/238.3.897](https://doi.org/10.1093/mnras/238.3.897).
- Graphite and silicate optical properties behind the SMC-bar polar-dust opacity. Draine & Lee (1984),
  [doi:10.1086/162480](https://doi.org/10.1086/162480).
- Mean spectral energy distributions and bolometric corrections for luminous quasars. Krawczyk et al. (2013),
  [doi:10.1088/0067-0049/206/1/4](https://doi.org/10.1088/0067-0049/206/1/4).
- AGN emission-line ionization sequence; Table 3 column a42. Richardson et al. (2014),
  [doi:10.1093/mnras/stt2056](https://doi.org/10.1093/mnras/stt2056).
- Intrinsic disc emission and the soft X-ray excess in active galactic nuclei. Done et al. (2012),
  [doi:10.1111/j.1365-2966.2011.19779.x](https://doi.org/10.1111/j.1365-2966.2011.19779.x).
- Mid-infrared to X-ray luminosity relation behind the alpha_IRX corona normalization. Gandhi et al. (2009),
  [doi:10.1051/0004-6361/200811368](https://doi.org/10.1051/0004-6361/200811368).
- Optical Fe II emission template for the broad-line region model. Kovačević et al. (2010),
  [doi:10.1088/0067-0049/189/1/15](https://doi.org/10.1088/0067-0049/189/1/15).
- Ultraviolet Fe II template decomposition. Tsuzuki et al. (2006),
  [doi:10.1086/506376](https://doi.org/10.1086/506376).
- Provides AGN narrow-line emission diagnostics. Feltre et al. (2016),
  [doi:10.1093/mnras/stv2794](https://doi.org/10.1093/mnras/stv2794).
- Models optical and ultraviolet emission lines from disc winds. Slone & Netzer (2012),
  [doi:10.1111/j.1365-2966.2012.21699.x](https://doi.org/10.1111/j.1365-2966.2012.21699.x).
- Informs prior distributions for AGN parameters. Calistro Rivera et al. (2016),
  [doi:10.3847/1538-4357/833/1/98](https://doi.org/10.3847/1538-4357/833/1/98).
- Agn disc x-ray spectrum model. Beloborodov (1999),
  [doi:10.1086/311810](https://doi.org/10.1086/311810).
- Agn torus infrared emission model. Fritz et al. (2006),
  [doi:10.1111/j.1365-2966.2006.09866.x](https://doi.org/10.1111/j.1365-2966.2006.09866.x).

### Radio and X-ray

- Radio synchrotron and free-free continuum from star formation. Condon
  (1992),
  [doi:10.1146/annurev.aa.30.090192.003043](https://doi.org/10.1146/annurev.aa.30.090192.003043).
- IR-radio correlation and SFR calibration. Bell (2003),
  [arXiv:astro-ph/0212121](https://arxiv.org/abs/astro-ph/0212121).
- Far-infrared band (42.5-122.5 um) definition of the IR-radio ratio q, the
  ``ir_window='fir'`` option. Helou (1985),
  [doi:10.1086/184556](https://doi.org/10.1086/184556).
- Mass- and redshift-dependent IR-radio correlation at 1.4 GHz,
  ``delvecchio2021``. Delvecchio et al. (2021),
  [doi:10.1051/0004-6361/202039647](https://doi.org/10.1051/0004-6361/202039647).
- Joint redshift and stellar-mass IR-radio correlation at 150 MHz,
  ``mccheyne2022``. McCheyne et al. (2022),
  [doi:10.1051/0004-6361/202141307](https://doi.org/10.1051/0004-6361/202141307).
- Total-infrared SFR calibration cited for comparison in ``sfr_from_lir``'s
  docstring (tengri's own default calibration is Murphy et al. 2011).
  Kennicutt (1998),
  [doi:10.1146/annurev.astro.36.1.189](https://doi.org/10.1146/annurev.astro.36.1.189).
- Non-thermal (synchrotron) spectral index adopted by
  ``radio_sfr_bell2003_split``. Baan (2006),
  [doi:10.1051/0004-6361:20053936](https://doi.org/10.1051/0004-6361:20053936).
- Observational benchmark for the XRB scalings: redshift-dependent L_X-M*-SFR
  relation from the 6 Ms CDF-S. Lehmer et al. (2016),
  [arXiv:1604.06461](https://arxiv.org/abs/1604.06461).
- HMXB metallicity and LMXB age luminosity scalings (Eqs. 3 and 4). Fragos et al.
  (2013), [arXiv:1306.1405](https://arxiv.org/abs/1306.1405).
- X-ray AGN corona, the X-CIGALE alpha-ox relation. Yang et al. (2020),
  [doi:10.1093/mnras/stz3001](https://doi.org/10.1093/mnras/stz3001).
- X-ray AGN bolometric correction (5.15 at 3000 A, applied at 2500 A as an approximation)
  from the Richards et al. (2006) composite SED. Shen et al. (2008),
  [arXiv:0709.3098](https://arxiv.org/abs/0709.3098).
- High-mass X-ray binaries as a star formation rate indicator. Grimm et al. (2003),
  [doi:10.1046/j.1365-8711.2003.06224.x](https://doi.org/10.1046/j.1365-8711.2003.06224.x).
- X-ray properties of the most luminous quasars from the SDSS. Just et al. (2007),
  [doi:10.1086/519990](https://doi.org/10.1086/519990).
- Angle-dependent Compton reflection of X-rays and gamma-rays. Magdziarz & Zdziarski (1995),
  [doi:10.1093/mnras/273.3.837](https://doi.org/10.1093/mnras/273.3.837).
- Mid-infrared--X-ray correlation of local active galactic nuclei. Asmus et al. (2015),
  [doi:10.1093/mnras/stv1950](https://doi.org/10.1093/mnras/stv1950).
- Low-mass X-ray binaries as a stellar mass indicator. Gilfanov (2004),
  [doi:10.1111/j.1365-2966.2004.07473.x](https://doi.org/10.1111/j.1365-2966.2004.07473.x).
- X-ray emission from star-forming galaxies -- high-mass X-ray binaries. Mineo et al. (2012),
  [doi:10.1111/j.1365-2966.2011.19862.x](https://doi.org/10.1111/j.1365-2966.2011.19862.x).
- X-ray to optical-UV luminosity ratio of type 1 AGN. Lusso et al. (2010),
  [doi:10.1051/0004-6361/200913298](https://doi.org/10.1051/0004-6361/200913298).
- Bolometric quasar luminosity function. Hopkins et al. (2007),
  [doi:10.1086/509629](https://doi.org/10.1086/509629).
- 33 GHz free-free star formation rate calibration. Murphy et al. (2011),
  [doi:10.1088/0004-637x/737/2/67](https://doi.org/10.1088/0004-637x/737/2/67).
- Photoelectric absorption cross sections from Table 2 of the paper. Morrison & McCammon (1983),
  [doi:10.1086/161102](https://doi.org/10.1086/161102).
- CIGALE X-ray module for AGN and galaxy X-ray emission. Yang et al. (2022),
  [doi:10.3847/1538-4357/ac4971](https://doi.org/10.3847/1538-4357/ac4971).
- Provides an X-ray-selected AGN sample. Ricci et al. (2017),
  [doi:10.3847/1538-4365/aa96ad](https://doi.org/10.3847/1538-4365/aa96ad).
- Agn x-ray continuum spectral model. Zdziarski et al. (1996),
  [doi:10.1093/mnras/283.1.193](https://doi.org/10.1093/mnras/283.1.193).

### IGM and the Galactic foreground

- IGM attenuation, retained as the legacy law. Madau (1995),
  [doi:10.1086/175332](https://doi.org/10.1086/175332).
- IGM transmission as implemented by CIGALE. Meiksin (2006),
  [arXiv:astro-ph/0512435](https://arxiv.org/abs/astro-ph/0512435).
- Voigt-Hjerting approximation for damped Lyman-alpha profiles.
  Tepper-García (2006),
  [arXiv:astro-ph/0602124](https://arxiv.org/abs/astro-ph/0602124).
- IGM Lyman-series attenuation. Inoue et al. (2014),
  [arXiv:1402.0677](https://arxiv.org/abs/1402.0677).
- CGM damping-wing transmission, which removes a photometric-redshift bias
  at z > 7. Asada et al. (2025),
  [arXiv:2410.21543](https://arxiv.org/abs/2410.21543).
- 3D Galactic dust map used for Milky-Way extinction preprocessing.
  Edenhofer et al. (2024),
  [arXiv:2308.01295](https://arxiv.org/abs/2308.01295).
- Bayesian inference of the IGM neutral fraction using Lyα emission. Mason et al. (2018),
  [doi:10.3847/1538-4357/aab0a7](https://doi.org/10.3847/1538-4357/aab0a7).

### Photometry and spectral indices

- AB magnitude system and absolute spectrophotometric zero point. Oke &
  Gunn (1983), [doi:10.1086/160817](https://doi.org/10.1086/160817).
- Photon-counting AB magnitude definition, as used by the FSPS `getmags`
  routine. Fukugita et al. (1996),
  [doi:10.1086/117915](https://doi.org/10.1086/117915).
- Photon-counting bandpass AB flux and the K-correction formalism. Hogg et
  al. (2002),
  [arXiv:astro-ph/0210394](https://arxiv.org/abs/astro-ph/0210394).
- Photonic passbands and pivot wavelength. Bessell & Murphy (2012),
  [arXiv:1112.2698](https://arxiv.org/abs/1112.2698).
- Filter preintegration for differentiable photometry on GPUs. Zacharegkas
  et al. (2025), [arXiv:2506.19919](https://arxiv.org/abs/2506.19919).
- D4000 and Lick indices, and the BPT star-forming/AGN selection. Kauffmann
  et al. (2003),
  [arXiv:astro-ph/0205070](https://arxiv.org/abs/astro-ph/0205070).
- Line luminosity in K km/s pc^2, used to read CO measurements. Solomon & Vanden Bout (2005),
  [doi:10.1146/annurev.astro.43.051804.102221](https://doi.org/10.1146/annurev.astro.43.051804.102221).
- Narrow-band Dn4000 index definition. Balogh et al. (1999),
  [doi:10.1086/308056](https://doi.org/10.1086/308056).

### Comparison and reproduction

Tengri implements a superset of the union of the physics these codes
cover, so the reproduction studies configure the public dict API to mimic
each of them to the extent the models overlap. They are not ports, and
residual differences are expected.

- [BAGPIPES](https://github.com/ACCarnall/bagpipes): reference SED fitting
  framework. Carnall et al. (2018),
  [arXiv:1712.04452](https://arxiv.org/abs/1712.04452).
- [CIGALE](https://cigale.lam.fr/): reference panchromatic SED fitting
  code. Boquien et al. (2019),
  [arXiv:1811.03094](https://arxiv.org/abs/1811.03094). See
  [Reproduction → CIGALE](reproduction/cigale).
- [ProSpect](https://github.com/asgr/ProSpect): SED generator with complex
  star formation and metallicity histories. Robotham et al. (2020),
  [arXiv:2002.06980](https://arxiv.org/abs/2002.06980).
- [Prospector](https://github.com/bd-j/prospector): Bayesian SED inference
  on FSPS. Johnson et al. (2021),
  [arXiv:2012.01426](https://arxiv.org/abs/2012.01426). See
  [Reproduction → Prospector](reproduction/prospector).
- AGNfitter-rx: radio-to-X-ray AGN SED fitting. Martínez-Ramírez et al.
  (2024), [arXiv:2405.12111](https://arxiv.org/abs/2405.12111).
- Spectroscopic data processing pipeline for the Dark Energy Spectroscopic Instrument. Guy et al. (2023),
  [doi:10.3847/1538-3881/acb212](https://doi.org/10.3847/1538-3881/acb212).

## Inheriting credit automatically

```python
import tengri
fitter = ...
result = fitter.run("mcmc_nuts")
tengri.print_components_bibtex(result)   # BibTeX for every component that ran
```

`print_components_bibtex` walks the model and inference call graph and emits
BibTeX for everything that contributed (including the SSP grid), the easiest way to keep a paper's acknowledgements in sync with the fit. (For the table
form, use `tengri.cite_components(result)`.)
