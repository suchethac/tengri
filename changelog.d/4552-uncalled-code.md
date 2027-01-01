Breaking

- Code that nothing in the package called is removed (#4552). Predicted values do not change.
  - `predict_lines_jit` and `predict_continuum_jit` in `tengri.components.nebular.cue`: call `predict_all_lines` and `predict_continuum` with the same arguments, inside `jax.jit` if the call should be compiled.
  - The module `tengri.forward.precompute.grid`: import `preintegrate_grid` from `tengri.utils.grid_interp`.
  - `tengri.forward.preintegrate_ssp_filter_grid`, its module `tengri.forward.filter_preintegrate`, and `tengri.forward.precompute.PreintegratedResult` have no replacement.
