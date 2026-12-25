Changed
- **`ForwardModel.fit`, `Fitter.run` and `CatalogFitter.run` share one default method, NUTS (`mcmc_nuts`) (#4567).** Three entry points keep their own defaults: `Catalog.fit` runs `"map"`, `SEDModel.fit_population` runs `"vi"` and `PopulationFitter.run` runs `"vi_nonlinear_fast"`.
