# BEAGLE ↔ tengri

A component-by-component reproduction of BEAGLE 0.29.2 (Chevallard & Charlot 2016)
against tengri. BEAGLE is a binary fitter with its own templates, nebular grid and
attenuation curves. The comparison pushes the same physical inputs through both codes
and classifies each difference as a library bracket, a convention or a physics offset.

BEAGLE runs in its Docker image, on templates you obtain under your own license.
tengri's side uses public ingredients only and never reads a BEAGLE template file.
BEAGLE runs are cached outside the repository, so rendering the notebook reruns
nothing. The figures and printed numbers are the record.

## Prerequisites

1. **A registered BEAGLE user.** Register on the BEAGLE homepage (https://www.iap.fr/beagle/),
   as section 2.3 of the BEAGLE Terms of Use requires. The repository does not contain the templates.
2. **Docker**, with amd64 emulation on Apple silicon. The image is pinned to
   `beagletool/beagle:0.29.2`:

   ```bash
   docker pull --platform linux/amd64 beagletool/beagle:0.29.2
   ```

3. **A BEAGLE working directory.** Clone the public `BEAGLE-general` repository and point tengri at it:

   ```bash
   export BEAGLE_WORKDIR=~/beagle/BEAGLE-general
   ```

4. **The templates**, fetched with your own credentials into `~/beagle/files/templates`
   (the default `BEAGLE_TEMPLATES_DIR`):
   - `bc03/`
   - `cb_June16/mup100/`, with the `.ised` and `.4color` copies written by the shipped
     `cp_stellar_emission.sh` (run it with `BEAGLE_TEMPLATES` exported)
   - `ineb_June16/mup100/`: the list file `cb2016_n2_mup100_N015_O01_deplO70_C100_June16`,
     the line list `cb2016_Jan16_line_wavelengths_may2017.dat`, and the `.ised` and
     `.4color` copies. Inside `mup100/`, `ln -s n2/C100 ineb_C100_June16` is required.
   - `ineb_June16/mup100/n2/C100/`: 300 `.ineb` files of 12,119,336 bytes each. Check the
     sizes, because the server can truncate files silently.
   - `AGN_NLR/`: the three `nlr_xi*.fits` tables and `nlr_list.dat`. BEAGLE 0.29.2 reads a
     copy with renamed line columns. The driver writes that copy with
     `--prepare-agn-templates`.

   Keep your credentials in your shell session only. Do not write them into a file.
5. **Optional, for the Paper I comparison.** `export ART_SEDFITTING_DIR=...` names a local
   checkout of `camipacifici/art_sedfitting`, which holds the workshop summaries.

## Running

The notebook reads cached BEAGLE runs and never calls Docker. When a section is missing,
the notebook stops in Setup and prints the command that fills it:

```bash
python -m reproduction.beagle._drivers.beagle_run --status                         # list cached sections
python -m reproduction.beagle._drivers.beagle_run --run s3_fiducial --allow-docker # run one section
python -m reproduction.beagle._drivers.beagle_run --fit-capstone --allow-docker    # the four Paper I fits
```

The capstone fits the four Paper I galaxies (catalog IDs 79, 7837, 15775 and 1826)
with BEAGLE-like priors.

## What the notebook compares

- **Stellar population.** BEAGLE's bc03 SSP against tengri's BC03 nodes at log age 7, 8 and 9
  for Z = 0.02, as a library bracket. A window table sets BEAGLE's CB16 against its bc03.
- **Star formation history.** The delayed history, with SFR_10, SFR_100 and M_tot.
- **Integrated SED.** The no-dust fiducial at z = 1, with nebular emission off on both sides.
- **Attenuation.** The optical depth of BEAGLE's CF00, CCWW13, Calzetti (1994) and
  Milky Way, LMC and SMC curves, against tengri's power-law, chevallard13, calzetti,
  cardelli, lmc and smc curves. The CCWW13 full variant is not run because its
  radiative-transfer tables are not distributed with the public package.
- **Attenuation applied.** CF00 at τ_V = 0.3, 1 and 2 on the same history.
- **Nebular emission.** The 48 gutkin16 mock objects, compared with tengri's gutkin16,
  cue and cloudy backends.
- **AGN narrow-line region.** The Feltre block against the raw Feltre tables.
- **IGM.** Filter ratios with the Inoue (2014) transmission at z = 1, 3 and 6.
- **Parameter translation.** BEAGLE keywords against tengri's keys, with units and shifts.
- **Capstone.** The four Paper I galaxies fitted with BEAGLE-like priors, compared with
  tengri's BEAGLE-mode prediction. With `ART_SEDFITTING_DIR` set, the Paper I fits are also
  compared with the workshop summaries, as fit-to-fit results under different configurations.

## Where the codes differ

- **Stellar library.** BEAGLE's bc03 set is the MILES-based `bc2003_hr_xmiless` family of
  Bruzual & Charlot (2003). tengri's shipped grid is the STELIB `bc03_pdva` release. With the
  same star formation history, mass and age, the two agree to better than 1 % in bands
  sampling the rest-frame ultraviolet. Over rest 0.38–39 µm, BEAGLE is fainter by a median
  2.3 %, with band offsets between −4.2 % and +0.7 %, where the empirical libraries differ.
- **Calzetti curve.** BEAGLE's `Calzetti` is Calzetti et al. (1994). tengri's `calzetti` is
  Calzetti et al. (2000), so the two curves differ by construction.
- **CCWW13 full.** Its radiative-transfer tables are not distributed with the public package,
  so there is no tengri counterpart in the attenuation comparison.
- **Milky Way, LMC and SMC curves.** BEAGLE reads these from one shipped table. tengri's
  `cardelli` is the Cardelli et al. (1989) law, and its `lmc` and `smc` are the Pei (1992)
  sums. The Magellanic Cloud curves differ by construction.
- **Nebular emission.** BEAGLE's nebular grid is Gutkin et al. (2016). tengri's Cue emulator
  is a different model, so the comparison is made against tengri's gutkin16 backend, with the
  cue and cloudy backends shown as a sweep.
- **Solar metallicity and luminosity.** BEAGLE uses Z⊙ = 0.01524 and tengri uses 0.0142. The
  shift `LOG10_ZSUN_SHIFT` moves BEAGLE's log Z/Z⊙ onto tengri's scale. BEAGLE uses
  L⊙ = 3.826 × 10³³ erg/s and tengri uses 3.828 × 10³³ erg/s.
- **Mass.** BEAGLE's `M_tot` is the formed mass, which matches tengri's formed `stellar_mass`.
  BEAGLE's `M_star` is the surviving mass, which tengri names `stellar_mass_surviving`.
- **Specific SFR.** BEAGLE's sSFR is defined against M_tot, so a comparison of sSFR needs that
  normalization on both sides.
- **Noise floor.** BEAGLE's σ² floor is 0.02. tengri's calibration term is `noise_frac_cal`.
- **Formation epoch.** BEAGLE's `formation_redshift` and tengri's `age_gyr` name the start of
  the history through different keys.
- **Prior ranges.** BEAGLE's τ prior reaches 31.6 Gyr and tengri's reaches 20 Gyr. BEAGLE's
  sSFR prior reaches −7 at the pole, and tengri stops at −7.3.
- **Air and vacuum.** BEAGLE writes wavelengths at or above 2000 Å in air. The driver converts
  them to vacuum. tengri is vacuum throughout.
- **Cosmology.** Both codes use Planck18 (H0 = 67.66, Ωm = 0.30966, ΩΛ = 0.69034). tengri's
  radiation terms move the luminosity distance by less than 10⁻⁴.
- **Ionization parameter.** tengri's `logU_S` is referred to the source. BEAGLE's `logU` is
  referred to the inner face of the nebula.

## Terms of Use boundary

Section 6.2 of the BEAGLE Terms of Use bars using BEAGLE's models together with external
software that offers similar functionality. tengri therefore never reads a BEAGLE template,
and BEAGLE's models run only inside its Docker image. This page uses BEAGLE's outputs as a
reference and nothing else. The public nebular tables from Gutkin et al. (2016) and the
CANDELS workshop photometry from Pacifici et al. (2023) are published paper products, and
tengri reads those.

## Citing

Section 2.2 of the BEAGLE Terms of Use asks for the citations below. Entries 1 and 2 apply to every
result on this page. The others apply when the page shows a result that depends on the named physics.

1. Chevallard J., Charlot S., 2016, MNRAS 462, 1415, doi:10.1093/mnras/stw1756, arXiv:1603.03037.
   Cite for every BEAGLE result.
2. Bruzual G., Charlot S., 2003, MNRAS 344, 1000, doi:10.1046/j.1365-8711.2003.06897.x; the June 2016
   update (Charlot & Bruzual, in preparation) as distributed with BEAGLE. Cite for every BEAGLE result.
3. Gutkin J., Charlot S., Bruzual G., 2016, MNRAS 462, 1757, doi:10.1093/mnras/stw1716,
   arXiv:1607.06086. Cite when nebular emission from the gutkin16 models is shown (§8, §15).
4. Calzetti D., Kinney A. L., Storchi-Bergmann T., 1994, ApJ 429, 582, doi:10.1086/174346; Calzetti D. et al.,
   2000, ApJ 533, 682, doi:10.1086/308692. Cite Calzetti et al. (1994) when BEAGLE's `Calzetti` curve is
   shown, and Calzetti et al. (2000) when tengri's `calzetti` curve is shown (§4, §5).
5. Charlot S., Fall S. M., 2000, ApJ 539, 718, doi:10.1086/309250. Cite when BEAGLE's CF00 attenuation is
   shown (§4, §5, §15).
6. Chevallard J., Charlot S., Wandelt B., Wild V., 2013, MNRAS 432, 2061, doi:10.1093/mnras/stt523. Cite
   when BEAGLE's CCWW13 attenuation is shown, together with entry 5 (§4).

Also cited:

7. Pei Y. C., 1992, ApJ 395, 130, doi:10.1086/171637.
8. Inoue A. K., Shimizu I., Iwata I., Tanaka M., 2014, MNRAS 442, 1805, doi:10.1093/mnras/stu936.
9. Feltre A., Charlot S., Gutkin J., 2016, MNRAS 456, 3354, doi:10.1093/mnras/stv2794.
10. Vidal-García A. et al., 2024, MNRAS 527, 7217, doi:10.1093/mnras/stad3252.
11. Plat A. et al., 2019, MNRAS 490, 978, doi:10.1093/mnras/stz2616.
12. Pacifici C. et al., 2023, ApJ 944, 141, doi:10.3847/1538-4357/acacff; repository camipacifici/art_sedfitting (MIT).
13. Planck Collaboration, 2016, A&A 594, A13, doi:10.1051/0004-6361/201525830.
14. Ferland G. J. et al., 2017, RMxAA 53, 385, arXiv:1705.10877.
15. Osterbrock D. E., Ferland G. J., 2006, Astrophysics of Gaseous Nebulae and Active Galactic Nuclei, 2nd ed.

## Validator

```bash
BEAGLE_WORKDIR=~/beagle/BEAGLE-general JAX_PLATFORMS=cpu PYTHONPATH=$PWD/src:$PWD \
    .venv/bin/python reproduction/beagle/validate_matched_physics.py [--tol 0.02]
```

The validator needs the cache and the SSP grid, and it starts no container. For the s3 fiducial it gates
the bands whose rest-frame pivot, the observed pivot divided by 1 + z, lies below 3500 Å: those bands
share theoretical atmospheres, so an offset there is a physics difference. It exits 1 when one of them
deviates by more than `--tol` (default 0.02). Redward bands are printed with a library-bracket class and
summarized as an optical-NIR offset without failing. `--strict` gates every band at `--tol`, for runs with
matched libraries. The s5 table is printed and does not set the exit status. It exits 2 when a
prerequisite is missing. The validator reads `data/bc03_pdva_stelib_chabrier.h5`; fetch it with
`tengri.download_ssp('bc03_pdva_stelib_chabrier')`.
