Changed
- **The nebular shape-drift probe compiles its kernel once (#3526).** `probe_ionizing_shape_drift` built a fresh `jax.jit` for each of its two histories, so the same probe was traced and compiled twice per model. One kernel now serves both.
