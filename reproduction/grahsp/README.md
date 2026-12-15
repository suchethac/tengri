# GRAHSP ↔ tengri

A component-by-component comparison of tengri's GRAHSP AGN blocks with upstream GRAHSP's
own spectra. The reference is Buchner et al. 2024, A&A 692, A161 (arXiv:2405.19297,
doi:10.1051/0004-6361/202449372).

## What this notebook compares

The reference holds 38 parameter sets. The page uses six of them: the fiducial, two
Balmer-continuum sets (`abc_0_p3`, `abc_1_p0`), two torus-width sets (`coolwidth_0_p35`,
`coolwidth_0_p55`), and the type-2 set. The Netzer and MN12 comparisons use the fiducial
parameters. The attenuation comparison uses two E(B-V) sets (`ebv_0_p1`, `ebv_agn_0_p2`).

| Component | tengri block | Upstream spectrum in the reference |
|---|---|---|
| Big blue bump (smooth bending power law) | `grahsp_sbpl` | yes (fiducial and sets above) |
| Broad and narrow emission lines | `grahsp` (blr, nlr) | yes: integrals and centroids; widths for single-line windows |
| FeII forest | `grahsp` (feii) | yes: integral over 200–800 nm |
| Log-Gaussian torus and Si feature | `grahsp` (torus) | yes (torus-width sets and fiducial) |
| Balmer continuum | `grahsp` (blr) | yes (the two `abc` sets) |
| Netzer disc | `grahsp_netzer` | yes, fiducial; compared by the source table's header label |
| MN12 template torus | `grahsp_mn12` | yes, fiducial, absolute units |
| Attenuation (biattenuation) | `grahsp_biatten` | yes (two E(B-V) sets) |
| Type-2 composite | `grahsp` (nlr only) | yes (type-2 set) |

The Netzer disc table has 16 columns. Upstream's importer assigns them to (log M, spin, mdot)
in its own order, so only 2 of its 16 labels match the table header. The disc that upstream
labels (8, 0, 0.3) is the header column `m80_a0_mdot003`, which is (8, 0, 0.03). The page
compares tengri's (8, 0, 0.03) node with that spectrum.

Upstream renders each emission line at nine nodes and interpolates linearly, so its line
widths are about 22 % larger than the Gaussian it states. The page reports this and does not
correct tengri to match it.

## Prerequisites

None beyond the repository. The reference file `data/grahsp_upstream_reference.h5` is
committed. The stellar grid `fsps_mist_miles_chabrier` is downloaded on the first render.
Upstream GRAHSP is not needed to render this page.

## Running

```bash
jupytext --to ipynb 01_grahsp.py
PYTHONHASHSEED=0 jupyter nbconvert --to notebook --execute --inplace 01_grahsp.ipynb
```

Figures are written to `_figs/grahsp_*.png`.

## Scope

tengri is evaluated only through the public API: `SEDModel.build` with the composable
`agn={...}` grammar, then `model.predict`. The comparison is made on the model's own
wavelength grid, and upstream is interpolated linearly in wavelength onto that grid.

## References

- Buchner, J., Starck, H., Salvato, M., et al. 2024, A&A 692, A161, "Genuine Retrieval of the AGN
  Host Stellar Population (GRAHSP)", arXiv:2405.19297.
- Grandi, S. A. 1982, ApJ 255, 25, "The 3000 Å bump in quasars", doi:10.1086/159799.
