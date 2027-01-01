Breaking
- **`load_ssp()` and `download_ssp()` need the name of an SSP grid.** A call without one used `mist_c3k_hr_chabrier_wNE` silently; it now raises a `ParameterError` that lists a few grids. To keep the earlier results, write `tengri.load_ssp("mist_c3k_hr_chabrier_wNE")`. Predictions for code that already names its grid do not change. (#4720)
