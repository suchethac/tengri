Fixed
- **Template-based dust and AGN emission no longer shift at the 1e-6 to 1e-5 level with floating-point rounding of the template wavelengths.** `resample_template` now evaluates its log-log interpolant in float64, so astrodust and PAH emission agree across JAX versions to about 1e-13. The affected goldens were re-frozen.
