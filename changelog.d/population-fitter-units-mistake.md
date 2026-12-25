Fixed
- `PopulationFitter.run` raises `ParameterError` when a galaxy's fluxes and errors are both in the wrong unit, as `Fitter.run` and `CatalogFitter.run` do.
