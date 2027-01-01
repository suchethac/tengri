Fixed
- For a joint photometry and spectrum model built with `WavePrecomp`, `ForwardModel.predict_observables` returns the table-based photometry and spectrum that a fit of the model uses. It returned the full-resolution projection before, which differs by up to about 5e-5 in the photometry and 3e-5 in the spectrum for the model tested (#4590).
