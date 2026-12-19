Added
- **`NoiseModel(scale="model" | "observed")` chooses the flux the calibration floor multiplies.** `"model"` is the default, so no existing number moves. `"observed"` floors detected bands by the measured flux (the CIGALE `additionalerror` convention) and leaves upper and lower limits on their measurement uncertainty.
