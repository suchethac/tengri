Breaking
- Old names that still worked beside their replacement are removed. The default predictions
  do not change. An old name raises and names the new one, in
  `SEDModel.build`, `from_dict`/`from_json`, `predict` and `Posterior.load` alike; a
  removed function or attribute raises `AttributeError` or `ImportError`. (#3547)

  | Removed | Write instead |
  |---|---|
  | parameter `sfh_alpha` | `sfh_dpl_alpha` |
  | parameter `sfh_beta` | `sfh_dpl_beta` |
  | parameter `sfh_tau_peak_gyr` | `sfh_dpl_tau_gyr` |
  | parameter `psd_sigma` (flat) | `sfh_field_psd_sigma` |
  | parameter `psd_tau_myr` (flat) | `sfh_field_psd_tau_myr` |
  | parameter `agn_polar_temperature` | `agn_polar_T` |
  | parameter `agn_fracAGN` | `agn_ir_frac` |
  | parameter `agn_frac_agn` | `agn_torus_frac` |
  | parameter `agn_frac` | `agn_lum_ratio` |
  | parameter `dust_tdust` | `dust_T` |
  | parameter `dust_fpah` | `dust_f_pah` |
  | SFH type `double_powerlaw` | `dpl` |
  | dust emission type `dl07_tabulated` | `draine_li2007` |
  | `agn={'lines': ...}` | `agn={'nlr': ..., 'blr': ...}` |
  | `agn_incl_skirtor=` of the SKIRTOR AGNfitter tori [deg] | `agn_cos_inc=` (its cosine) |
  | `agn_torus_frac=` of the SKIRTOR functions | `frac_agn=` |
  | `n_slope=` of the power-law dust curve | `dust_slope=` |
  | `SEDModel.build(csp_integration=...)` (had no effect) | `sfh={'age_kernel': ...}` |
  | assigning `SEDModel.filter_waves`, `filter_trans` | `Observation(photometry=...)` |
  | `Posterior.derived` | `Posterior.properties` |
  | `InferenceContext.loss_fn` | `InferenceContext.neg_log_posterior_fn` |
  | `tengri.inference.jit_engine.persistent()`, `lean()` | `CompileCache(mode="persistent")`, `CompileCache(mode="lean")` |
  | `get_model_cache()`, `clear_model_cache()`, `get_structural_kernel_cache()`, `clear_structural_kernel_cache()` | the methods of `ModelCacheOwner` |
  | `tengri.components.xray.xray.xray_agn_corona_bolometric` | `xray_agn_corona_from_disc` (takes the disc's 2500 Å luminosity, so the arguments differ) |
  | `tengri.observation.filters.list_filters` | `tengri.observation.filters.list_filter_aliases` |
  | `tbabs_transmission` | `wabs_transmission` |
  | environment variable `TENGRI_DATA` | `TENGRI_DATA_DIR` |
  | `tutorial("fast_vs_exact")` | `tutorial("approx_vs_exact")` |
  | `FitResult.provenance` | `FitResult.record` |
  | `SEDModel(precompute=...)`, `SEDModel(strategy=...)` | no replacement: neither changed the model |

  The short keys `psd_sigma` and `psd_tau_myr` inside `sfh={'field': {...}}` are unchanged,
  and so is the function `double_powerlaw`. `CompileCache(mode=...)`, accepted before without any effect,
  now sets the compile policy that a fit uses. A posterior file saved with an old parameter
  name is refused by `Posterior.load`, which names the old and the new name.
