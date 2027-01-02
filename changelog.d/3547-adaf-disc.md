Breaking
- The function `adaf_disc` is removed. Call `tengri.components.agn.adaf.adaf_spectrum` with the same keywords. `adaf_disc` also accepted `agn_log_ledd`, `agn_r_tr` and `agn_cos_inc` and ignored them; drop them from the call. Predictions do not change. (#3547)
- The AGN function `composable` refuses a removed parameter name, such as `agn_fracAGN`, and names the one to write. It used to ignore it. (#3547)
- The standalone GRAHSP component no longer accepts the linear `agn_grahsp_l5100`. Pass `agn_grahsp_log_l5100 = log10(agn_grahsp_l5100)`. The deprecation warning announced this removal for v1.0; it happens before v0.1.0. (#3547)
