Fixed

- `dust_attenuation={'type': 'wg00'}` had no effect in photometry or spectra computed from `approx=WavePrecomp()` / `SpectrumPrecomp()` tables, and photometry fits use those tables by default, so a fit returned the prior for `dust_tau_v`. A build with either table is now refused for this dust type, and a fit with `approx="auto"` uses the exact path. Repeat any fit that used this dust type. A table projection also raises when a dust component ran without publishing a table, instead of returning unreddened light (#4470)
