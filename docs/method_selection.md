# Choosing an inference method

`forward.fit(..., method="...")` dispatches to one of 24 backends. They are not interchangeable: some are exact samplers, some are fast approximations, and a few are experimental. The authoritative, always-current list is a function call:

```python
import tengri
tengri.list_inference_methods()          # table: name, tier, short_doc, requires
tengri.describe("mcmc_nuts")             # full notes for one method
```

The table below is a decision aid. When it disagrees with `list_inference_methods()`, trust the function.

## Decision table

| Situation | Method | Why |
|-----------|--------|-----|
| Quick point estimate, or initialization | `map` | L-BFGS by default. Adam, AdamW, and SGD remain available via `optimizer=`. Use it to warm-start a sampler via `init_from=`. |
| Fast point estimate with approximate widths | `laplace` | Gaussian around the MAP from the Hessian, importance-reweighted. Its widths are usable only when both `pareto_k` is under its threshold and the importance effective sample size is sufficient. On the photometry models tested, Laplace widths did not reliably pass these checks. Use a sampler for credible intervals. |
| Auto-dispatch (beginner) | `mcmc` | Selects NUTS for low-D and raytrace for high-D. |
| Exact posterior, low-D (D ≤ 6) photometry | `mcmc_nuts` | No-U-Turn Sampler. The gold standard for small parametric models. |
| D ≈ 7–8, or NUTS warmup too slow | `mcmc_hmc` | Fixed-length HMC with a bounded compile graph. The defaults are 1000 warmup steps, 20 leapfrog steps, and 2000 draws. Do not lower the warmup for science. |
| Nonparametric SFH (`continuity`, `dirichlet`; D ≈ 9) | `mcmc_hmc` with `n_leapfrog_steps=150` | Lengthen the trajectory. Short trajectories are biased as well as noisy, and the bias falls as the trajectory lengthens. For a free `redshift`, pass an explicit `sfh={'bin_edges_gyr': ...}` built from a point-estimate redshift. Avoid `mcmc_nuts` with a dense mass matrix in this setting; it diverges far more often than the diagonal option. |
| High-D (D ≳ 20), e.g. stochastic-field SFH | `mcmc_raytrace` or `vi` | Ray tracing is ensemble sampling with one gradient per step. `vi` (NIFTy geoVI) captures non-Gaussian geometry but is memory-heavy, about 20 GB at D = 6 to 7. |
| Model comparison, calibrated reference | `nss` with `preset="fast"` | Nested sampling. Calibrated evidence with uncertainty about √(H/n_live). Use it to cross-validate models within a family. |
| Model comparison, fast approximation | `laplace` | Point estimate plus curvature. Valid when `newton_decrement` is at or below `stationarity_tol` and no eigenvalues were clipped. Cross-check per model family. |
| Model comparison, recommended workhorse | `hmc_is` | HMC posterior chain with importance-sampled evidence. Posterior samples and log Z in one run. Check `diagnostics["ess"]`: about 100 or more gives σ_logZ ≲ 0.1 nats, and values below about 50 are not trustworthy. |

## Tiers

`tengri.list_inference_methods()` tags each backend:

- **primary**: validated on the standard DPL and dense-basis mocks (`map`, `laplace`, `mcmc`, `mcmc_nuts`, `mcmc_nuts_fast`, `mcmc_hmc`, `mcmc_raytrace`, `nss`, `vi`, `vi_nonlinear_fast`).
- **experimental**: present, but not recommended for science. Several carry explicit `[POOR MIXING]` or `[UNSTABLE]` flags in their `short_doc`. Call `tengri.describe("<name>")` to read the validation notes before using one.

## Memory and the one-fit-per-process rule

NUTS and VI warmup can use far more memory than the forward model, especially with `dense_mass_matrix=True` on `dense_basis` SFHs at D ≈ 8. Run **one** NUTS or VI fit per Python process. On D ≥ 8, use `dense_mass_matrix=False` or `mcmc_hmc`. The fitting tutorials ([quickstart](spine/00_quickstart), [06](spine/06_fitting_spectroscopy), [07](spine/07_joint_photo_spec)) follow these rules. See also [Known limitations](known_limitations.md).

## Speed: build with a precompute table

For photometry-only models, build with `approx=WavePrecomp()`. It precomputes the SSP × filter integrals, so each forward pass is a table lookup. That is what makes a full NUTS run finish in seconds rather than minutes, roughly five times faster per warm call than the exact path. Free redshift is handled through an interpolation table. Every entry in `tengri.recipes` uses it.

For spectroscopy, the default `approx="auto"` uses the spectrum table only when it gives the same result as the exact path. The conditions are in [Known limitations](known_limitations.md#approximations). An explicit `approx=SpectrumPrecomp()` uses the table wherever it can serve the pixels, and warns when a dust-law step or an IGM edge makes the table differ from the exact path. See [Joint photometry and spectroscopy](spine/07_joint_photo_spec).
