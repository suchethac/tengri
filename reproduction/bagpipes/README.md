# Reproducing BAGPIPES's physics with tengri

This folder places BAGPIPES (Carnall et al. 2018, MNRAS 480, 4379) next to tengri
block by block on shared inputs: the same BC03+MILES Kroupa SSP grid, one stellar
metallicity, one fiducial delayed-τ history with Calzetti dust and Draine & Li (2007)
infrared emission. The notebook prints every number it quotes. Its Summary table
classes each remaining difference as numerical, a convention, a reference-code
property, or open.

## Files

- **`01_bagpipes.py`**: the notebook, jupytext percent format.
- **`_figs/`**: generated figures, `bagpipes_NN_<what>.png` in notebook order.
- **`_drivers/data/bc03_miles_from_bagpipes.h5`**: the shared SSP file. It is built by
  the command below and is not tracked.

## Prerequisites

```bash
pip install bagpipes jupytext jupyter
```

Only `bagpipes.model_galaxy` is used, for forward modeling. The optional `pymultinest`
dependency is not needed. tengri must be importable.

### BAGPIPES 1.3.5 with NumPy 2

- `star_formation_history.py` line 51 raises `TypeError: only 0-dimensional arrays can be
  converted to Python scalars`. Change `self.hubble_time = utils.age_at_z[utils.z_array == 0.]`
  to `self.hubble_time = float(np.squeeze(utils.age_at_z[utils.z_array == 0.]))`.
- `np.trapz` was removed. The driver aliases it to `np.trapezoid` at import.

## Building the SSP grid

```bash
python -m reproduction.bagpipes._drivers.bagpipes_ssp_to_dsps
```

This repackages BAGPIPES's `bc03_miles_stellar_grids.fits` into the HDF5 layout that
`load_ssp_data` reads. The keys are `ssp_lg_age_gyr`, `ssp_lgmet` (absolute log10 Z),
`ssp_wave`, `ssp_flux` (L_ν per unit stellar mass, in BAGPIPES's L☉) and
`ssp_mass_remaining`.

## Running

```bash
jupytext --to ipynb 01_bagpipes.py
jupyter nbconvert --to html --execute 01_bagpipes.ipynb
```

The run takes about fifteen minutes on a CPU.

## What the notebook covers

Setup (shared SSP grid, single metallicity, BAGPIPES sampling, translation table) ·
§1 SSP templates · §2 star formation histories · §3 non-parametric continuity ·
§4 composite stellar SED · §5 metallicity · §6 attenuation curves ·
§7 attenuated SED and the `eta` mapping · §8 dust emission and energy balance ·
§9 nebular emission · §10 line widths · §11 IGM transmission · §12 photometry ·
§13 panchromatic head-to-head · Summary.

BAGPIPES has no AGN, X-ray or radio components. See `reproduction/cigale/` for those.

## What the comparison found

The Summary table in the notebook is the reference for the numbers. In brief:

- The shared SSP templates agree to float32 round-off, and the closed-form star formation
  histories (delayed-τ, constant, double power law, lognormal) match in the band ladders.
- The optical composite SED agrees to a few percent in its worst band. Part of that residual
  comes from BAGPIPES integrating the history on its 0.1-dex age grid.
- BAGPIPES's Calzetti curve uses a slope of 2.695 where Calzetti et al. (2000) give 2.659.
  The ratio of the two curves, A(λ)/A_V at A_V = 1, is 0.9924 at 1500 Å and 0.9949 at 3000 Å.
- The IGM transmission matches BAGPIPES's Inoue et al. (2014) generator to the printed
  precision.
- Low-ionization forbidden lines ([O II], [N II], [S II]) sit below BAGPIPES in the nebular
  comparison, while the recombination lines and [O III] agree. The worst infrared band is
  WISE W3 in every case, and that difference is open.
