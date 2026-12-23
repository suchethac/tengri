Fixed
- **The memory-footprint test asks for the dense metric it describes (#4306).** `test_the_memory_footprint_warning_names_the_computed_footprint` ran `mcmc_nuts_fast`, which was always dense. Renamed to `mcmc_nuts`, a population fit uses a diagonal metric, which has no footprint to estimate, so no warning fired and the test failed. It now passes `dense_mass_matrix=True`. Test only.
