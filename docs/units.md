# Units and conventions

Every array in tengri is a plain JAX array in a fixed, documented unit. Conversions are pure functions in `tengri.units`. This page lists the unit each quantity uses, the conventions for metallicity and time, and the conversion helpers you will use most often.

## The conventions, in one table

| Quantity | Unit | Where it shows up |
|---|---|---|
| Wavelength | Å, vacuum | `wave_obs`, `wave_rest`, line catalogs |
| Spectral flux density `F_ν` | erg s⁻¹ cm⁻² Hz⁻¹ | observed photometry and spectroscopy |
| Spectral luminosity `L_ν` | erg s⁻¹ Hz⁻¹ | output of every SED component |
| Bolometric luminosity | erg s⁻¹ (preferred) or `L_sun` | AGN `agn_log_lbol = log10(L_bol/L_sun)` |
| Time and age | yr internally; Myr or Gyr in the API | SFH age grids, PSD timescales |
| SFR | M☉ yr⁻¹ | SFH outputs, `predict_sfh` |
| Stellar mass | M☉ | mass normalizations |
| Metallicity (SSP grid) | `log10(Z)`, absolute | grid axis |
| Metallicity (user API) | `log10(Z/Z_sun)` | `met_logzsol` |
| Magnitudes | AB system | photometry helpers default to AB |
| Distance modulus | mag | `distance_modulus_from_dl` |
| Redshift | dimensionless | `redshift` parameter |

Every wavelength in tengri is a **vacuum** wavelength, including emission lines (`H_alpha = 6564.61 Å`; "Hα 6563" is an air label). A wavelength published in air is converted once, when it is read in, with `tengri.units`:

```python
from tengri.units import air_to_vac, vac_to_air
wave_air = vac_to_air(6564.61)  # 6562.80 Å
wave_vac = air_to_vac(wave_air)  # 6564.61 Å
```

The conversion is the IAU standard (Morton 2000, ApJS 130, 403, Eq. 8, with the Ciddor 1996 refractive index). Wavelengths below 2000 Å vacuum are returned unchanged. Filter transmission curves are used as published, since their sources do not state whether the wavelengths are air or vacuum. The resulting relative shift is 2.7e-4, which is negligible for broadband photometry.

## Where unit boundaries are

The unit is fixed in each layer, and conversions happen at three points:

1. **`Parameters` to the forward model.** User-facing names such as `psd_tau_myr`, `agn_log_lbol`, and `met_logzsol` are translated to internal units (years, erg/s, `log10(Z)` absolute). You only ever see the friendly unit.
2. **Forward model to observation.** `SEDModel.predict_*` returns flux in the unit the `Observation` declares, `F_ν` in cgs by default.
3. **Observation to your analysis.** Use the helpers below to convert `F_ν` to Jy, AB magnitudes, or maggies for plotting and comparison with catalogs.

If you use `astropy.units` in your own code, convert your inputs to plain arrays in tengri's units before the fit, and tag the outputs after.

## Stating the wavelength unit

Every public entry that takes a raw wavelength array has one keyword, `wave_unit=`. Accepted values are `"AA"` or `"angstrom"` (the default), `"nm"`, `"um"`, and `"micron"`. Matching is case-insensitive, and an unknown name raises `ValueError` listing the accepted names. The entries are `register_filter`, `register_filter_from_file`, `load_filter_from_dsps_transmission_curve`, `load_filter_from_dsps_file`, `Spectroscopy(...)`, and the `Spectroscopy.nirspec_prism`, `Spectroscopy.nirspec_g140m`, `Spectroscopy.constant_r`, and `Spectroscopy.desi_like` factories. `Spectroscopy.from_fits` is not among them: its `wave_unit_aa` is read from the file header.

After conversion, the Å range is checked:

- **Refused** when the whole range lies below 0.01 Å or above 1e9 Å (10 cm). The message names the object, the measured range, the likely unit, and the fix.
- **Warned** when the array is in Å and the whole range lies between 100 and 1340 Å, the extreme-UV gap where no bandpass exists. Such a range is most likely nanometers. Stating `wave_unit="nm"` removes the warning.

A μm-looking optical curve (0.3 to 1.0) is not refused, because it can be a real NuSTAR band in Å. State `wave_unit="um"` for it.

## Timescale parameters

Timescale parameters carry their unit in the name: `*_myr`, `*_gyr`, and `*_yr`. Each fixed value and each prior bound is checked against a plausible range for its suffix when `Parameters` is built:

- `*_myr`: 1e-3 to 2e4
- `*_gyr`: 1e-6 to 20
- `*_yr`: 1 to 2e10

An out-of-range value raises `ParameterError`, naming the parameter, the value, and the unit. An exact zero always passes, because it is the declared "ongoing" value of the cessation lookbacks (`sfh_const_end_gyr = 0` means star formation continues to the epoch of observation). Log-scale names such as `sfh_burst_log_tpeak_myr` are not checked.

## Conversion helpers

All are in `tengri.units` and work under `jit`, `grad`, and `vmap`:

```python
from tengri import units

# Spectral flux density (each has its inverse)
units.fnu_to_jy(fnu)              # erg/s/cm²/Hz -> Jansky
units.jy_to_fnu(jy)
units.fnu_to_ujy(fnu)             # ... -> microjansky
units.ujy_to_fnu(ujy)
units.fnu_to_njy(fnu)             # ... -> nanojansky
units.njy_to_fnu(njy)
units.fnu_to_maggies(fnu)         # ... -> SDSS maggies
units.maggies_to_fnu(maggies)
units.fnu_to_flambda(fnu, wave)   # F_ν -> F_λ (erg/s/cm²/Å)
units.flambda_to_fnu(flambda, wave)

# AB magnitudes
units.fnu_to_ab_mag(fnu)
units.ab_mag_to_fnu(mag_ab)
units.lnu_to_absolute_ab_mag(lnu)
units.absolute_ab_mag_to_lnu(mag_abs)

# L_ν and F_ν at a given luminosity distance
units.lnu_to_fnu(lnu, d_lum_mpc, redshift)
units.fnu_to_lnu(fnu, d_lum_mpc, redshift)

# L_ν and L_λ
units.lnu_to_llambda(lnu, wave)
units.llambda_to_lnu(llambda, wave)

# Absolute, apparent, and surface brightness
units.absolute_to_apparent(M_abs, dm)
units.apparent_to_absolute(m_app, dm)
units.distance_modulus_from_dl_mpc(d_lum_mpc)
units.distance_modulus_from_dl(d_lum_cm)
units.cosmological_dimming(dm, redshift)   # dimming-corrected distance modulus
units.mag_to_surface_brightness(mag, area_arcsec2)
units.surface_brightness_to_mag(mu, area_arcsec2)

# Wavelength media
units.air_to_vacuum(wave_air)
units.vacuum_to_air(wave_vac)

# Energy
units.lsun_to_erg_per_s(lsun)
units.erg_per_s_to_lsun(ergs)

# Optical depth and attenuation
units.tau_to_attenuation(tau)     # = exp(-tau)
units.attenuation_to_tau(att)
```

The full list, about 35 helpers, is `tengri.units.__all__`.

### Vega magnitudes

`ab_to_vega` and `vega_to_ab` take a float offset, not a band name: `mag_Vega = mag_AB − offset`. The offsets are in a dict:

```python
from tengri import units

units.ab_to_vega(20.0, units.AB_VEGA_OFFSETS["V"])   # -> 19.98
units.vega_to_ab(19.98, units.AB_VEGA_OFFSETS["V"])  # -> 20.0
```

The keys are Johnson/Bessel and SDSS **short** band names, not filter-registry ids:

```python
list(units.AB_VEGA_OFFSETS)
# ['U', 'B', 'V', 'R', 'I', 'J', 'H', 'K', 'u', 'g', 'r', 'i', 'z']
```

Use `AB_VEGA_OFFSETS["r"]`, not `AB_VEGA_OFFSETS["sdss_r"]`. A registry id raises `KeyError`. The values are from Blanton & Roweis 2007, AJ, 133, 734 (Tables 3 and 5).

## Common gotchas

- **`agn_log_lbol`** is always `log10(L_bol / L_sun)`. The AGN component converts to erg/s internally, so do not multiply by 3.828e33 yourself.
- **PSD timescale** is `psd_tau_myr` in the API and `psd_tau_yr` internally. The conversion is handled for you.
- **Metallicity offset.** `met_logzsol` is `log10(Z/Z☉)`. The SSP grid uses `log10(Z)`. The translation adds `LOG10_ZSUN = -1.848`, defined in `tengri.utils.physics_constants`. Use the constant `LOG10_ZSUN` rather than typing the number.
- **Emission lines** are vacuum throughout (`H_alpha = 6564.61 Å`, not the air value 6562.8 Å).
- **SED components return `erg/s/Hz`.** If you implement a component, return that unit.
- **Photometry** returns one `F_ν` value per filter band, in cgs, as a bandpass average. The weighting is described below.

## Photometric filter convention

This is how tengri turns an SED into a broadband flux.

### The formula

The bandpass-averaged flux density through filter `b` is

```
            ∫ F_ν(λ) T_b(λ) w(λ) dλ
⟨F_ν⟩_b  =  ───────────────────────
              ∫ T_b(λ) w(λ) dλ
```

where `T_b(λ)` is the filter transmission and `w(λ)` is the bandpass weight set by the convention. For observed-frame photometry the SED is redshifted (`λ_obs = (1+z) λ_rest`), and the result is scaled by `(1+z) / (4π d_L²)` to go from rest-frame `L_ν` to observed `F_ν`. The AB magnitude is `m_AB = −2.5 log₁₀(⟨F_ν⟩ / 3631 Jy)`.

### The two conventions

| Convention | `w(λ)` | Detector model | Matches |
|---|---|---|---|
| **`bessell`** (default) | `1/λ` | photon-counting | DSPS, FSPS, sedpy, Prospector, Synthesizer, BAGPIPES |
| **`energy`** | `1/λ²` | energy, flat in frequency | CIGALE (energy-type filters) |

- **`bessell`** is the photon-counting AB convention, the correct mean for photon-counting detectors such as optical and NIR CCDs. It is the default, and it matches tengri's SSP engine (DSPS).
- **`energy`** is the flat-in-frequency mean. Use it to reproduce CIGALE for its energy-type bands (2MASS, WISE, SPIRE). CIGALE's photon-type filters (SDSS, JWST) follow `bessell`.

The two agree exactly for a flat-`F_ν` source and differ by 5 to 40 mmag for real SEDs. Choose the convention the catalog's fluxes were synthesized with: optical and NIR broadband usually uses `bessell`, and CIGALE-reduced products use `energy`.

### Choosing

```python
import tengri
tengri.list_filter_conventions()
# bessell  Photon-counting, weight 1/lambda (default; DSPS/FSPS/sedpy/Prospector/Synthesizer/BAGPIPES).
# energy   Energy-counting, weight 1/lambda^2 / flat-in-frequency (CIGALE, energy-type filters).
```

The convention is set on the observation, as `Photometry(..., convention=...)`. It applies to every component, on both the exact and the precomputed paths.

### References

- Oke, J. B. 1974, ApJS 27, 21 (AB system).
- Hogg, Baldry, Blanton & Eisenstein 2002, "The K correction", arXiv:astro-ph/0210394, Eq. 5 (photon-counting AB).
- Fukugita et al. 1996, AJ 111, 1748, Eq. 7 (FSPS's cited form).
- Bessell & Murphy 2012, PASP 124, 140 (photonic passbands, pivot λ).
- Hearin et al. 2023, "DSPS", arXiv:2112.06830 (`w = 1/λ`, `T_Q` = photon transmission probability).
- Boquien et al. 2019, A&A 622, A103 (CIGALE energy convention).
- Brown et al. 2016, AJ 152, 102 (interpreting broadband flux; photon vs energy).
