Removed
- **`fit_batch_map_vmap` is gone from `tengri.forward.convenience`.** It was never exported and nothing called it. Fit a photometric catalog with `Catalog.fit(method="map")`, which handles every data type and fits one galaxy at a time; the removed helper ran a chunk of photometry-only galaxies in one compiled program (#3547).
