Changed
- the composable AGN runner (`compose_l_nu`, `composable_agn_l_nu`) takes `sed_unit_log10` and returns its SED and sub-block SEDs as `L_nu / 10**sed_unit_log10`; the scalars L_2500/L_4400 and every log10 entry stay physical. The unit is on in float32 and 0.0 in float64 (#1388).
