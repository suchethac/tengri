Added
- **`Data` can mark bands and pixels as not measured.** `presence=` (per band) and `spectrum_presence=` (per pixel) take `1` for measured and `0` for absent. An absent entry adds nothing to the likelihood, so it may hold NaN or a zero error. Before, a galaxy with one missing band needed its own `Observation`. (#3547)

Fixed
- **A NaN in a catalog band marked absent no longer reaches the fit.** `CatalogFitter` accepted such a galaxy with `mcmc_nuts` or `mcmc_hmc` and could return a NaN stellar mass without an error. A catalog read with `missing="mask"` was not affected. (#3547)
