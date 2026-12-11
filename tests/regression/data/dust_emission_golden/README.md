# Dust Emission Golden Baseline

Captured dust emission SEDs at commit ccb1b6eda, before migration to
SEDModelComponent subclasses.

## Captured Templates (11)

- `bosa`
- `casey2012`
- `dale2014`
- `dale2014_cigale`
- `draine_li2007`
- `draine_li2014`
- `graybody`
- `modified_blackbody`
- `pah_drude`
- `schreiber2018`
- `themis`

## Skipped Templates (0)



## Input Parameters

See `params.json` for exact wavelength grid, L_ir, and per-template parameters.

## Generation

```bash
python scripts/baseline_dust_emission_golden.py
```

All outputs use 64-bit JAX arrays (jax_enable_x64=True).

## Re-frozen 2026-09-05 (CMB contrast fix)

`casey2012.npy`, `modified_blackbody.npy` and `schreiber2016.npy` changed at
one node only, the grid's first (1000 A): the old contrast factor clipped
the blue end to an exact zero there, and the fix returns the physical value
(at most 7.6e-7 of the peak). Every other node agrees to 1.4e-14.

## Regenerated 2026-09-05 (evaluation-grid normalization)

Template models now resample to the evaluation grid first and normalize
there, with `integrate_lnu_over_nu` as the shared trapezoid in frequency,
so `integral(sed_dust_ir) / L_ir` is 1 to eight digits on every grid. On
this 512-point grid the previous files were off by: bosa 4.0%, dale2014
3.1%, dale2014_cigale 2.9%, draine_li2014 3.1%, themis 12.9%. The frozen
component goldens `astrodust.npy` (0.99%) and `draine2021_pah_ir.npy`
(0.74%) were re-frozen with the same call path as
`tests/regression/test_dust_goldens_852.py`. `graybody.npy` and
`schreiber2018.npy` are new.

## Regenerated 2026-10-01 (#2596)

`graybody.npy` — the closure no longer carries the optically-thin `(nu/nu_ref)^beta` factor on top of the general-opacity term; every other node of every other template unchanged.

## Regenerated 2026-10-04 (#2708)

`casey2012.npy` — emission is zero below 1 um and the shape is normalized on the evaluation grid after that mask. Nodes at 1 um and longer are scaled by one constant, 1.0002297314, relative to the previous file; the node below 1 um (1000 A) is zero. Every other template unchanged.

## Removed 2026-10-06 (schreiber2016 is the tabulated library)

`schreiber2016.npy` captured the analytic modified-blackbody plus Drude stand-in, which no longer exists: `schreiber2016` is the tabulated Schreiber et al. (2018) library, whose expected values are mixed in the tests from the template arrays instead of frozen from the model's own output.

## Regenerated 2026-10-11 (schreiber2018, guarded)

`schreiber2018.npy` is re-frozen from the current component and is read by
`TestSchreiber2018GridPort` in `test_dust_emission_grid_components.py`. The dust
normalization is the evaluation-grid integral (owner ruling 2026-10-11), so the
change from the previous file is the template data alone:
`data/schreiber2018_templates.h5` changed after this golden was frozen (#2291,
2026-09-12). Against the previous file the new values differ by at most
6.0e-4 of the peak (up to 1.35 % at individual nodes), and the node-by-node
ratio is not a constant (0.987 to 1.014), so no normalization constant is
involved.

## Re-frozen 2026-10-21 (#2806 T_CMB0 2.7255 K, was 2.725)

`casey2012.npy`, `graybody.npy` and `modified_blackbody.npy` are re-frozen at
z = 0 only, for #2806 T_CMB0 2.7255 K (was 2.725): the one CMB temperature now
shared by the dust CMB formulas and cosmology. At z = 0 the CMB enters only
through the contrast factor, so the z = 0 luminosity boost is exactly 1 and
the change is the T_CMB0 change alone. Verified by holding T_CMB0 at 2.725 K,
which reproduces the previous files to the bit. Against the previous files the
largest node-by-node relative change is 2.5e-6 (casey2012, graybody) and
3.1e-6 (modified_blackbody), 1.5e-8 of the peak at most; no node moved between
zero and non-zero. The other eight golden files are unchanged.

## Re-frozen 2026-12-11 (#3613)

`draine2021_pah_ir.npy` is re-frozen with the same call path as `tests/regression/test_dust_goldens_852.py` (`_draine_port_sed`, x64). 2026-12-11: Draine 2021 PAH templates resampled log-log (power law between nodes) instead of linear; values at 3-20 µm move by up to 2.5%, 20-1000 µm by < 5e-5; L_IR unchanged (#3613). The other files are unchanged.

## Re-frozen 2026-12-11 (#3773)

`astrodust.npy`: the float32 template cube flushed values below the float32 normal range even with x64 on; output now equals a float64 evaluation of the h5 arrays (the peak moves 2.046e31 -> 1.892e31, 7.5%). Re-captured with the same call path as `tests/regression/test_dust_goldens_852.py` (`_astrodust_port_sed`, x64).

Re-frozen 2026-12-11 (#3759): the float32 template cube flushed small nu*P_nu*lambda/c values to 0 even with x64 on, so the L_IR normalization integral missed them and the emission was about 6.2% high; values now match a float64 evaluation of the cube to 5e-7.

Re-frozen 2026-12-11 (#3795): resample_template promotes wavelengths and flux to float64 before the logs; the PAH SED moves by up to 1.17e-5 relative, now 2.1e-7 from a float64 reference (was 1.16e-5).
