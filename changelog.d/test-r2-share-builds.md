Changed
- **Contract tests build each shared model once.** The Cue photometry pair, fit-kwarg, free-shape gap and compile-signature contract files reuse module-scoped models and a cached bare-stellar SSP instead of rebuilding them per test; one duplicate engine-reuse test is removed (its assertion is covered by the memory-mode signature test).
