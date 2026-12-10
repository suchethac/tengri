Changed
- Internal parameter names in `params` (e.g. `tau_bc`, `log_z_abs`) now raise `UnknownParameterError` instead of being silently ignored; the Fisher and saliency diagnostics default to the public names (`dust_tau_bc`, `dust_tau_diff`, `met_logzsol`) (#3619)
