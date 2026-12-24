Fixed
- **The GRAHSP AGN model builds in float32 after a float64 model in the same process.** One conversion constant kept the precision it was first used in, so the later model failed to compile (`Cannot lower jaxpr with verifier errors`). Runs that use a single precision throughout were not affected.
