Fixed
- **Template resampling no longer depends on the float32 rounding of template wavelengths.** `resample_template` evaluates its log-log interpolant in float64, so astrodust dust emission agrees across JAX versions to about 1e-13 instead of 1e-6 to 1e-5. The astrodust golden was re-frozen.
