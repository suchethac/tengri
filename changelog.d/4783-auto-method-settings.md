Changed
- **`Fitter.run("auto")` and `run("mcmc")` use the packaged settings of the sampler they pick** (`#4783`). With up to 20 free parameters that is NUTS with 4 chains, 1000 warmup steps and 2000 samples, as `run("mcmc_nuts")` already did; before, it was 1 chain, 300 and 1000. These fits take longer and their R-hat compares separate chains. Options you pass still win.
