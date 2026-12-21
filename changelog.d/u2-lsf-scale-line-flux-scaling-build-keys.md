Added
- `SEDModel.build` accepts `lsf_scale=` and `line_flux_scaling=`, merged onto the spec as `sigma_v_kms` is (a value, `Fixed(...)` or a prior). Both stay `Fixed(1.0)` when omitted, so existing models are unchanged. Documented in `docs/model_configuration.md` and the `build` docstring.
