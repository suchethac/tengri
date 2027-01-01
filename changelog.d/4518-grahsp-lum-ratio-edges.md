Fixed
- AGN gradients at the end of a range: with `norm='conserving'` the gradient was NaN at `agn_lum_ratio = 0`, and it was half or a quarter of its value for `agn_grahsp_fcov` at 0 and `agn_grahsp_netzer_spin` at 0 and 0.998. Each is now the full slope; fluxes do not change. (#4518)
