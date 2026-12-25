Fixed
- **`sigma_v_kms`, `lsf_scale` and `line_flux_scaling` survive `parse_groups(**parameters_to_groups(spec))`.** A fixed or free value came back as the default (0 km/s, 1 and 1) with no message. All three are now ordinary top-level keys of `SEDModel.build` and `parse_groups`, with the same range checks (#3547).
