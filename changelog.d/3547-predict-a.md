Removed
- **`SEDModel.predict_rest_sed` is deleted; use `pred = model.predict(params)` then `pred.rest_sed()` and `pred.wave_rest` (#3547).**
- **`SEDModel.predict_obs_sed` is deleted; use `pred = model.predict(params)` then `pred.obs_sed()` and `pred.wave_obs` (#3547).**
- **`SEDModel.predict_magnitudes` is deleted; use `model.predict(params).magnitudes()` (#3547).**
- **`SEDModel.predict_luminosity` is deleted; use `model.predict(params).rest_sed() / L_SUN` with `L_SUN` from `tengri.utils.physics_constants` (#3547).**
