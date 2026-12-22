Fixed
- **Loading a catalog with multiple candidate redshift columns (e.g. `z_spec` and `z_phot`) and no explicit `redshift_col` now raises `ParameterError` instead of silently picking the first match (#3610).**
