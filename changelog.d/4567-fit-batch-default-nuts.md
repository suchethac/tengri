Changed
- **`SEDModel.fit_batch`, `SEDModel.fit_population` and `PopulationFitter.run` now run NUTS (`mcmc_nuts`) by default (#4567).** They defaulted to variational inference while every other fit entry point ran NUTS. A default call is slower than before; pass `method="vi"` for the old behavior. `Catalog.fit` keeps `"map"`.
