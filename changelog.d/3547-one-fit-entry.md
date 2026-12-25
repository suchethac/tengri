Changed
- `ForwardModel.fit` now takes `photometry=`, `spectrum=` (both for a joint fit), `data_type=` and `init="map"`, the options that lived on `forward.convenience.fit_model`. `fit_model` now raises `ConfigError` naming `ForwardModel.fit`.
