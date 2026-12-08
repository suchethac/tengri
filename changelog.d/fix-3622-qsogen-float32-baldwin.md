Fixed
- **QSOgen emission-line blend follows the true L_bol in float32 (#3622).** The float32 runner evaluates blocks at the reference luminosity and carries the true value as `agn_log_lbol_shape`; the Baldwin-effect blend now reads it, so float32 and float64 line spectra agree.
