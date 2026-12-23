Changed
- `pred.obs_sed()` now reuses the Prediction's cached forward state (#3618): the redshift, IGM/DLA and Milky-Way post-processing moved into `SEDModel._obs_sed_from_rest`, so `rest_sed()` followed by any number of `obs_sed()` calls costs one forward pass instead of one per call, with bit-identical numbers.
