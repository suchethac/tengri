# Reproducing CIGALE's physics with tengri

This folder reproduces the physics modules of CIGALE
(Boquien et al. 2019, A&A 622, A103) using tengri, component by
component.

## Files

- **`01_cigale.py`** — the notebook (jupytext percent format).
- **`_drivers/`** — code-side glue:
  - `units.py` — CIGALE (W/nm on nm) ↔ tengri (erg/s/Hz on Å). Its speed
    of light is tengri's `C_AA`, the one value used on both sides of every
    comparison here.
  - `cigale_driver.py` — instantiate `pcigale.sed_modules` and read
    out SEDs, attenuation curves, SFH curves.
  - `cigale_ssp_to_dsps.py` — repackaging of CIGALE's BC03 Chabrier and
    Salpeter templates into the DSPS HDF5 layout tengri reads.
  - `consistency_audit.py` — wavelength-resolved CIGALE vs tengri
    ratio statistics for every section, runnable on its own.
- **`_drivers/data/bc03_from_cigale.h5`** — the shared SSP file. Both
  codes consume this; §1's residual is the float32 round-trip of the
  repackaging (median 2e-8), and the write and read sides share one
  speed of light so nothing coarser sits under it.
- **`_figs/`** — generated figures.

## Prerequisites

The stored page was rendered with pcigale 2025.1.

```bash
# pcigale is not on PyPI under any name; it builds its template database at
# install time, which is why the clone is ~2.8 GB and the build is not quick.
git clone https://gitlab.lam.fr/cigale/cigale.git && cd cigale
# CIGALE 2025.1 predates numpy 2, which removed np.trapz in favor of the
# identically-signed np.trapezoid. 58 call sites, no other numpy-2 breakage:
grep -rl 'np\.trapz' --include='*.py' . | xargs sed -i '' 's/np\.trapz\b/np.trapezoid/g'
pip install --no-build-isolation .
cd .. && pip install jupytext jupyter

python -m reproduction.cigale._drivers.cigale_ssp_to_dsps   # writes the shared SSP grid
```

The last line is not optional. `_drivers/data/bc03_from_cigale.h5` is 415 MB and
excluded by `.gitignore`'s `*.h5`, so a fresh checkout does not have it and the
notebook stops at its second cell with `SystemExit`. Under `nbclient` that reads
as a *clean* stop, not an error: an automated run reports zero failures, writes
a notebook with 5 of its 18 figures and none of its §-lines, and exits 0. Check
that the run took minutes rather than seconds.

Tengri itself should already be available on `PYTHONPATH`.

## Running

```bash
jupytext --to ipynb 01_cigale.py
jupyter nbconvert --to html --execute 01_cigale.ipynb
```

Expected runtime: 10–15 minutes on a CPU. First-time JAX compilation
for the Cue nebular emulator and the AGN blocks dominates; subsequent
runs use the persistent cache and finish in well under a minute.

## Regenerating the BC03 templates

```bash
python -m reproduction.cigale._drivers.cigale_ssp_to_dsps            # Chabrier
python -m reproduction.cigale._drivers.cigale_ssp_to_dsps --imf salp  # Salpeter
```

It reads all six metallicities from the installed pcigale's
`data/bc03/Z=*_imf={chab,salp}.pickle` and writes
`_drivers/data/bc03_from_cigale.h5` (Chabrier, float32) or
`_drivers/data/bc03_salpeter_from_cigale.h5` (Salpeter, float64, with an
`imf="salpeter"` attribute). Re-run it after any change to the unit conversion.

CIGALE's Maraston (2005) module (`m2005`) is not repackaged here. Use the
`m05_rhb_kroupa.h5` and `m05_rhb_salpeter.h5` grids from the ssp-spectra
collection instead, A. Benson's HDF5 repackaging of the Maraston (2005) models
(Zenodo, doi:10.5281/zenodo.6338464, CC BY 4.0), which load directly in DSPS
and tengri.

The output HDF5 has the DSPS-compatible shape:

| key | shape | meaning |
|---|---|---|
| `ssp_lg_age_gyr` | `(n_age,)` | `log10(age / Gyr)` |
| `ssp_lgmet` | `(n_met,)` | `log10(Z)` (absolute, not solar) |
| `ssp_wave` | `(n_wave,)` | rest-frame wavelength [Å] |
| `ssp_flux` | `(n_met, n_age, n_wave)` | L_ν [L☉/Hz] at unit stellar mass |
| `ssp_mass_remaining` | `(n_met, n_age)` | surviving stellar mass fraction |

Both `pcigale.sed_modules.bc03` and `tengri.load_ssp_data()` consume the
same templates with no per-side modifications: pcigale reads the pickles
directly, tengri the HDF5 this script writes from them.

## What the notebook covers

§1 SSP · §2 SFH · §3 stellar SED · §4 dust attenuation curves ·
§5 attenuated stellar SED · §6 dust IR + energy balance ·
§7 panchromatic · §8 nebular · §9 AGN · §10 X-ray · §11 radio ·
§12 IGM.

Six sections sweep a physics block across several parameter values
instead of one point: §2c (`delayed_bq`, `periodic`, `buat08` SFHs),
§3b (τ × age grid), §5b (`dustatt_modified_starburst` and
`dustatt_2powerlaws` knobs), §6c (`dl2007`, `dl2014`, `casey2012`,
`schreiber2016`, `dale2014` IR templates), §8b (Cue logU × Z_gas ×
f_esc), and §9e (SKIRTOR τ/oa/i and Fritz 2006 torus grids).
