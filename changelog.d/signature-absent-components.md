Changed
- A model's `compile_signature()` no longer carries parameters of components the model does not contain, and the Cue settings `cue_lyc_max_age_yr` and `cue_balmer_series_n_max` are set only on Cue specs. Adding or changing a parameter of one component no longer invalidates the compiled programs of every other model. Signatures change once with this release. (#4244, #3667)
