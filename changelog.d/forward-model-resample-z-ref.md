Fixed
- **`Posterior.spectra()` works again for a fit made through `ForwardModel` (#3701).** It raised `AttributeError: 'ForwardModel' object has no attribute '_resample_z_ref'`.
