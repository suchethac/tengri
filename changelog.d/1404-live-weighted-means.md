Fixed
- `luminosity_weighted_age_gyr` returned 0.0 Gyr, and `luminosity_weighted_metallicity` and `mass_weighted_metallicity` returned +1.85 dex, for a galaxy with no light or no star formation to weight by. They now return NaN, as `mass_weighted_age_gyr` already did. Values with weight are unchanged to round-off (#1404).
