# Reproducing CIGALE's physics with tengri

This folder reproduces the physics modules of CIGALE
(Boquien et al. 2019, A&A 622, A103) using tengri, component by component.
Both codes read the same BC03 Chabrier stellar templates, so differences in the
comparison come from the physics and not from the inputs.

## Files

- **`01_cigale.py`**: the notebook (jupytext percent format).
- **`_drivers/data/bc03_from_cigale.h5`** is the shared stellar population file, built from
  CIGALE's own templates (see below).
- **`_figs/`**: generated figures.

## Prerequisites

CIGALE is not on PyPI. Install it from its repository. Its build creates a template
database, so the clone is about 2.8 GB and the build takes a while:

```bash
git clone https://gitlab.lam.fr/cigale/cigale.git && cd cigale
# CIGALE 2025.1 predates NumPy 2, which removed np.trapz in favor of np.trapezoid.
perl -pi -e 's/np\.trapz\b/np.trapezoid/g' $(grep -rl 'np\.trapz' --include='*.py' .)
pip install --no-build-isolation .
cd .. && pip install jupytext jupyter
```

Then build the shared stellar population file. The notebook needs it:

```bash
python -m reproduction.cigale._drivers.cigale_ssp_to_dsps
```

The file is 415 MB and is git-ignored, so a fresh checkout does not have it. Without it
the notebook stops at its second cell with `SystemExit`. A run that finishes in seconds
has not completed, so check that the run took minutes.

tengri should already be importable.

## Running

```bash
jupytext --to ipynb 01_cigale.py
jupyter nbconvert --to html --execute 01_cigale.ipynb
```

Expected runtime is 10 to 15 minutes on a CPU. The first run compiles the JAX kernels for
the Cue nebular emulator and the AGN blocks. Later runs reuse the persistent cache and
finish in well under a minute.

## What the notebook covers

§1 SSP · §2 SFH · §3 stellar SED · §4 dust attenuation curves ·
§5 attenuated stellar SED · §6 dust IR and energy balance ·
§7 panchromatic · §8 nebular · §9 AGN · §10 X-ray · §11 radio · §12 IGM.

Several sections sweep a physics block across parameter values instead of one point:
§2c (delayed, periodic and Buat 2008 SFHs), §3b (τ × age), §5b (modified starburst and
two-power-law dust), §6c (DL07, DL14, Casey 2012, Schreiber 2016 and Dale 2014 IR templates),
§8b (Cue logU × Z_gas × f_esc), and §9e (SKIRTOR and Fritz 2006 torus grids).

CIGALE's Maraston (2005) module is not repackaged here. For Maraston models, use the
`m05_rhb_kroupa.h5` and `m05_rhb_salpeter.h5` grids from the ssp-spectra collection
(Zenodo, doi:10.5281/zenodo.6338464, CC BY 4.0), which load directly in tengri.
