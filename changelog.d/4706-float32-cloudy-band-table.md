Fixed
- **Float32 photometry with a CLOUDY grid under `WavePrecomp` is right again (#4706).** The nebular band values were not divided by 2**100 like the rest of the float32 SED, so the photometry came out about 1e29 times too bright with no error. Float64 results, exact mode and other nebular backends were not affected.
