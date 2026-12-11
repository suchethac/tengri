Fixed
- **`Fitter(approx="auto")` on a Cue model no longer raises `UnexpectedTracerError` while attaching `FeaturePrecomp`.** The nebular shape-drift probe ran its first forward inside `jax.jit` on a model whose component chain was not built yet, so the chain was cached with traced values and the probe's second call failed. The chain is now built before the probe is traced.
