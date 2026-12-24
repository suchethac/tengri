Changed
- the GRAHSP AGN component publishes its SED as `L_nu / 10**sed_unit_log10` when the chain carries a float32 SED unit; the published log10 powers stay physical. The unit is on in float32 and 0.0 in float64 (#1388).
