Changed
- the GRAHSP AGN component publishes its SED as `L_nu / 10**sed_unit_log10` when the chain carries a float32 SED unit; the published log10 powers stay physical. Inert until the component declares `supports_sed_unit` (#1388 stage 3, step 3).
