# H2 cross-check fixtures

`neufeld2026_h2_population_subset.csv`: non-LTE populations of the 8 lowest para- and
ortho-H2 levels from Neufeld (2026, arXiv:2607.03816), H2 colliders only, Flower & Roueff
rates.

- Source: `h2_population_grids.fits`, Zenodo doi:10.5281/zenodo.20663618, license CC BY 4.0
  (attribution: Neufeld 2026).
- SHA-256 of the source file: `a6fb8376297f2dbe07650f7939a58135fe384441b4a9b2ad5dfe54b784a9eec5`.
- Subset, fixed before any comparison was made: log10 T = 2.0 to 3.3 in 0.1 dex steps,
  log10 n(H2) = 2 to 8 in 1 dex steps, all 8 levels of each isomer (1568 rows, 64 kB).
- Regenerate with `python scripts/make_neufeld2026_h2_fixture.py <fits> <csv>`; the script
  refuses a source file with another SHA-256.
- Used by `tests/crossval/test_h2_neufeld2026.py`.
