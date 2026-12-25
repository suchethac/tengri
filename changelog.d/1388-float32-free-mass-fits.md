Fixed

- In float32, a fit with a free stellar mass (`profile_mass=False`) could start with a NaN gradient when the model was far brighter than faint data, because `residual / sigma**2` in erg/s/cm²/Hz passed the float32 maximum. The fit now scores fluxes in units of 2^-100 erg/s/cm²/Hz in float32. Float64 fits and all returned fluxes are unchanged (#1388).
