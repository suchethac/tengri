Breaking
- The number of galaxies evaluated together is `chunk_size` everywhere: `Catalog.fit` and `PopulationFitter.run` took it as `forward_chunk_size`. `Catalog.simulate` and `Catalog.predict` already used `chunk_size`. The old spelling raises `TypeError`. `Catalog.fit(method="hmc_is", chunk_size=...)` now means galaxies too, so it no longer reaches that sampler's draws-per-batch setting of the same name; it warns that the value is ignored. (#3547)
- `fit_interim` no longer takes the argument: it fits one galaxy at a time, and its sampler refused the value. (#3547)
