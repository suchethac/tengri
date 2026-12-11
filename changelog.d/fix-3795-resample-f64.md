Fixed
- **`resample_template` evaluates in float64, so float32 nodes no longer shift the resampled SED by about 1e-6 (#3795).** Node wavelengths, query wavelengths and flux are promoted before the logs and the result is cast back to the input dtype (change from #3782).
