Fixed
- A default fit (`approx="auto"`) of a Cue model with a free redshift no longer stops with `PrecomputeRefusal`. Photometry fits with dust and line fits without dust were affected; both now use the exact nebular path, as other fits with a free redshift already did (#4505).
