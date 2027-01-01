Removed
- `SEDModel.predict_hbeta` is removed; use `model.predict(params).lines.hbeta` (#3547)
- `SEDModel.predict_derived` is removed; use `model.predict(params).properties` (#3547)
- `SEDModel.predict_emission_lines` is removed; use `model.predict(params).lines` (#3547)
- `SEDModel.predict_photometry_components` is removed; use `SEDModel.predict_photometry(params)` (#3547)
- `SEDModel.predict_spectrum_components` is removed; use `SEDModel.predict_spectrum(params, wave_obs=...)` (#3547)
