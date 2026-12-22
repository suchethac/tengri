Fixed
- **`model.predict(params).obs_sed()` works again for models with an AGN.** Since the viewing angle became `agn_inc_deg` it raised `UnknownParameterError` for the internal name `agn_cos_inc` (#4274).
