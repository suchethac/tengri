Fixed
- **`Posterior.summary_table()` prints the ESS and an R-hat column for every sampler.** The ESS column read a per-parameter `ess_bulk` dict that nothing wrote, so every row showed `,` and no convergence number appeared. It now takes ESS from `effective_sample_size()` and adds `rhat()`; a value that does not exist for a parameter prints `-`.
