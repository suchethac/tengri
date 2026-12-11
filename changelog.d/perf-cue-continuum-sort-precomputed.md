Changed
- **The Cue continuum no longer sorts its wavelength grid on every call (perf).** The sort index is computed once at weights load and carried with the weights as `cont_sort_idx`, like `batched_sort_idx`; the grid is fixed, so the continuum output is unchanged.
