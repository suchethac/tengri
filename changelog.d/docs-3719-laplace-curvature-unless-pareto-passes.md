Changed
- **The Laplace method is documented as a point estimate with approximate widths.** Its widths need `pareto_k` under its threshold and a sufficient importance effective sample size; for credible intervals use a sampler (`mcmc_hmc`, `mcmc_nuts`). The method selection guide, the README and the `laplace` registry note now state this.
