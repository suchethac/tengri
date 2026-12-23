Breaking
- **`mcmc_nuts_fast` is retired: `mcmc_nuts` is the one NUTS name and the default method (#3547 D1).** Asking for `"mcmc_nuts_fast"` (or the sampler `"nuts_fast"`) raises `ParameterError` naming `mcmc_nuts`; the dense metric stays the `dense_mass_matrix` option. The settings of a default fit, and what changes for a fit that already named `method="mcmc_nuts"`, are in the #3871 entry.
