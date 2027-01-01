Removed

- Code that nothing in the package called (#4552): `tengri.forward.preintegrate_ssp_filter_grid` and its module `tengri.forward.filter_preintegrate`, `tengri.forward.precompute.PreintegratedResult`, the module `tengri.forward.precompute.grid` (import `preintegrate_grid` from `tengri.utils.grid_interp`), and `predict_lines_jit` and `predict_continuum_jit` in `tengri.components.nebular.cue`. Predicted values do not change.
