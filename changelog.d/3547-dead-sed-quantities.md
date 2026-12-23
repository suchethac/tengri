Removed
- **Two uncalled functions in `utils.sed_quantities` are deleted (Refs #3547).** `compute_ionizing_efficiency` duplicated `compute_xi_ion_from_log_qh` and accepted either νL_ν or L_ν, which differ by about 15 dex. `compute_l_radio_1p4ghz_from_sfr` used the Bell (2003) coefficient in W/Hz but was documented as Murphy et al. (2011) in erg/s/Hz. No prediction changes.
