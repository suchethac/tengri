Breaking
- `prior_predictive(seed=N)` is now `prior_predictive(key=jax.random.PRNGKey(N))`, as everywhere else. The default draw is unchanged (#3547).
- `Fitter.run("mcmc_hmc", chain_method=...)` is now `chain_parallel=`, with the values NUTS takes: `"vmap"` (HMC's default), `"sequential"`, `"pmap"` (was `"parallel"`) and `"auto"`. `"pmap"` raises when there are fewer devices than chains; it used to fall back to `"vmap"` with a warning (#3547).
- `predict_properties(params, names=...)` is now `predict_properties(params, properties=...)`, as in `Catalog.fit` (#3547).
