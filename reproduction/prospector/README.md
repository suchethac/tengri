# Reproducing Prospector's physics with tengri

This folder places Prospector (Johnson, Leja, Conroy & Speagle 2021, ApJS 254, 22)
next to tengri component by component. Same parameters, same units, same SSP grid;
one figure per physics block.

Prospector's forward model is FSPS (Conroy, Gunn & White 2009), called through
`python-fsps`, with dust-attenuation curves from `sedpy`. The left panel of every
figure is that engine, run live. The right panel is tengri. Both read the same FSPS
MIST + MILES Chabrier templates, so a §1 residual below floating-point precision is
interpolation alone.

## Files

- **`01_prospector.py`**: the notebook, jupytext percent format.
- **`_figs/`**: generated figures.
- **`_drivers/data/`**: the downloaded SSP grid. It is git-ignored.

## Prerequisites

```bash
git clone https://github.com/cconroy20/fsps.git && git -C fsps checkout a431c59
export SPS_HOME=$PWD/fsps
FFLAGS="-DMILES=1 -DC3K_LR=0 -DC3K_HR=0 -DMIST=1" \
  pip install --no-binary fsps --no-deps 'fsps==0.4.7'
codesign --force -s - "$(python -c 'import fsps,glob,os;print(glob.glob(os.path.join(os.path.dirname(fsps.__file__),"_fsps*.so"))[0])')"   # Apple Silicon only
pip install astro-prospector sedpy jupytext jupyter
```

Four settings matter, and each fails silently if wrong. The notebook prints a header
that confirms them: `libraries ['mist', 'miles', 'DL07']`, `nwave 5994`, `nz 12`.

- **FFLAGS.** The spectral library is fixed when the Fortran is compiled, and
  `src/sps_vars.f90` guards with `#ifndef`. Passing `-DMILES` alone leaves `C3K_LR` defined
  too, which gives a binary carrying both libraries. Pass all four flags. tengri's grid is
  MIST + MILES, and the driver refuses a non-MILES build.
- **python-fsps 0.4.7.** python-fsps bundles its own copy of the FSPS Fortran and uses
  `SPS_HOME` for data only, so the code and the data must be from the same era. Newer
  python-fsps releases fail on the older MIST data with a Fortran end-of-file error.
- **FSPS at `a431c59`.** Later FSPS commits remove a metallicity, so the §1 residual no
  longer returns to 1e-9.
- **Codesign, on Apple Silicon.** An unsigned, locally built `_fsps*.so` is killed on import
  with a code-signature error. The kill looks like an out-of-memory kill, so check the
  crash report before blaming memory.

Without `SPS_HOME` the notebook stops at Setup with a message. The notebook needs an FSPS
build with MIST isochrones and the MILES spectral library. `sp.libraries` reports the
combination your build uses.

## The SSP grid

The notebook calls

```python
tengri.download_ssp("fsps_mist_miles_chabrier", dest="_drivers/data")
```

which fetches the ready-made HDF5 grid from the public catalog. `tengri.list_known_ssps()`
lists the available isochrone × library × IMF combinations. The grid is bare-stellar, with
no baked-in nebular emission, which is what the Cue nebular emulator in §8 requires. If your
FSPS build uses a different isochrone or library, change the catalog name in the "Common SSP
grid" cell so both sides use identical inputs.

## Running

```bash
jupytext --to ipynb 01_prospector.py
PYTHONPATH=$PWD/../..:$PWD/../../src SPS_HOME=/path/to/fsps \
  jupyter nbconvert --to html --execute 01_prospector.ipynb \
  --ExecutePreprocessor.timeout=1800
```

Expected runtime is a few minutes on a CPU. Building the FSPS `StellarPopulation` (about
30 s) and the first JAX compilation dominate the first run.

## What the notebook covers

§1 SSPs · §2 delayed-τ SFH · §3 stellar SED · §4 dust attenuation curves
(Calzetti, Charlot & Fall, Kriek & Conroy) · §5 attenuation applied · §6 dust IR and energy
balance (Draine & Li 2007) · §7 panchromatic · §8 nebular (FSPS Byler et al. 2017 vs tengri's
Cue emulator) · §9 AGN (Nenkova et al. 2008 torus) · §12 IGM (Madau 1995).

X-ray and radio are skipped because Prospector has no counterpart. The section numbers
keep the gap (§10 X-ray, §11 radio) so they line up with the CIGALE sequence. Sections
§2, §3, §4, §5, §6, §8, §9 and §12 each include a sweep over the FSPS parameter
combinations (SFH forms, `logzsol`, FSPS dust types, DL07 grid, nebular `gas_logu` ×
`gas_logz`, `agn_tau`, and redshift).

## What the comparison found

The shared SSP grid, the closed-form SFH shape, the attenuation curves, the dust-IR energy
balance and the Madau IGM reproduce FSPS to floating-point precision or to a fraction of a
percent. The nebular block is the exception. FSPS's Byler et al. (2017) Cloudy grid and
tengri's Cue emulator use different photoionization inputs, so the Hα ratio is reported and
not forced to agree.

Two default conventions differ, and both can be switched:

- **Lyman continuum in dust heating.** tengri's energy balance excludes the Lyman continuum,
  so its 30–1000 µm far-IR sits 0.4 % below FSPS at the star-forming fiducial. Set
  `dust_attenuation={'lyc_in_energy_balance': True}` to follow the FSPS convention.
- **IGM.** tengri defaults the IGM on (Inoue et al. 2014), where Prospector defaults it off.
  When matching band fluxes at z ≳ 1, use `igm={'type': 'none'}`, or `'madau'` with FSPS's
  flag set.
