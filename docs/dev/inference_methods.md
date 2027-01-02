# Inference Methods in tengri

A comprehensive reference for every inference method available in tengri: mathematical
foundations, implementation details, performance characteristics, and usage patterns.

This document consolidates and expands:
- `docs/variational_inference.md` (intuitive overview, sample modes, schedules)
- `docs/geovi_jit.md` (mathematical theory, JIT engine, NIFTy equivalence)
- `docs/hierarchical_block_gibbs.md` (block Gibbs structure for hierarchical models)

---

## Table of Contents

1. [Overview](#1-overview)
2. [Mathematical Foundations](#2-mathematical-foundations)
3. [geoVI: Geometric Variational Inference](#3-geovi-geometric-variational-inference)
4. [The Five Sample Modes](#4-the-five-sample-modes)
5. [The Optimal Resample+Update Schedule](#5-the-optimal-resampleupdate-schedule)
6. [Method Hierarchy](#6-method-hierarchy)
7. [Compilation and Caching](#7-compilation-and-caching)
8. [Performance Benchmarks](#8-performance-benchmarks)
9. [Posterior Sampling](#9-posterior-sampling)
10. [Bayesian Evidence and Model Comparison](#10-bayesian-evidence-and-model-comparison)
11. [Block Gibbs for Hierarchical Models](#11-block-gibbs-for-hierarchical-models)
12. [Convergence Diagnostics](#12-convergence-diagnostics)
13. [Quick Reference](#13-quick-reference)
14. [References](#14-references)
15. [Profiling the Mass](#15-profiling-the-mass)
16. [CPU Chain Parallelism](#16-cpu-chain-parallelism)

---

## 1. Overview

### The Problem

You have a galaxy. You have photometry (or a spectrum). You want to know the physical
properties: dust, metallicity, star formation history. There are many combinations of
parameters that could produce similar-looking data --- that is the **posterior**.

tengri provides five families of inference methods to explore this posterior:

| Family | Canonical method | Former names (removed) | Posterior type | Best for |
|--------|-----------------|----------------------|---------------|----------|
| **MAP** | `map` | — | Point estimate | Initialization, quick look |
| **Variational (linear)** | `vi_linear` | `vi_linear_fast` (no logging); `mgvi`, `native_mgvi`, `fast_mgvi`, `nifty_mgvi` removed | Approximate Gaussian | Very high D (>10^5), speed |
| **Variational (nonlinear)** | `vi` | `vi_nonlinear_fast` (no logging); `native_geovi`, `geovi`, `fast_geovi`, `native_evi`, `evi`, `nifty_geovi` removed | Non-Gaussian VI | Most problems |
| **Hybrid** | `vi` → `.refine("mcmc_nuts")` | `geovi_nuts`, `mgvi_nuts` removed | VI optimization + MCMC samples | Best of both worlds |
| **MCMC (high-D)** | `mcmc_raytrace` | `raytrace` removed | Exact posterior | Validation, high-D |
| **MCMC (low-D)** | `mcmc_nuts` | `mcmc_nuts` (photometry recipe); `nuts` removed | Exact posterior | Gold standard, D ≤ 30 |

NIFTy is the computational library implementing geoVI; the `vi` method uses its fast path by default.

### When to Use What

| Problem | D | Recommended | Fallback |
|---------|--:|-------------|----------|
| Photometry, parametric SFH (the default) | 7-12 | `mcmc_nuts` (4 chains x 1000 warmup + 100 burn-in + 2000 draws, mass profiled, dense metric) | `mcmc_nuts` |
| Smooth SFH, few bands | ~7 | `vi` (15 iter) | `mcmc_raytrace` |
| Stochastic SFH, photometry | ~137 | `vi` (15 iter) | `vi_linear` (20 iter) |
| Stochastic SFH, spectrum | ~200 | `vi_linear` (20 iter) | `vi` (25 iter) |
| Hierarchical, 10 galaxies | ~1,400 | `vi_linear` (25 iter) | `vi` |
| Catalog, 100+ galaxies | ~7/gal | `vi` via `Catalog(...).fit()` | `vi_linear` |
| Validation (low-D) | <20 | `mcmc_nuts` | `mcmc_raytrace` |
| Validation (high-D) | >20 | `mcmc_raytrace` | `vi` + `.refine("mcmc_nuts")` |

The default budget does not guarantee convergence: check `result.rhat()` and
`result.effective_sample_size()` before quoting intervals. The bar used below is R-hat < 1.01,
minimum ESS > 400 and divergences <= 1% (#3871).

A plain `fit()` with nothing overridden passes this bar on 10 of 12 seeds of one `dpl` mock (12
photometry bands, GALEX to WISE, signal-to-noise 30; lowest min ESS 644). In one of the other two,
one of the four chains stayed in a corner of the prior for the whole run (R-hat 10.5); in the other,
R-hat is 1.10 and 1.9% of the draws diverged. Both fits warn. The 100 burn-in steps discard each
chain's way in from its starting point (#4692): the lowest E-BFMI of the twelve fits is 0.86. With
`n_burnin=0` it is below 0.3 in 11 of 12 fits, down to 0.03, and 7 of 12 pass the bar. Burn-in does
not free a stuck chain.
No other history was measured with `fit()` at this budget. `tsnorm` was measured without burn-in: 6
of 30 seeds of one mock galaxy miss the bar.

The previous default, 4 chains x (500 + 1000), was measured on more histories. A plain `fit()` at
that budget, on a 12-band photometry mock (GALEX to WISE, signal-to-noise 30), passed:

| SFH | Seeds passing | Lowest min ESS | Seeds |
|-----|--------------:|---------------:|-------|
| Double power law | 2 of 4 | 165 | one mock galaxy, four chain seeds |
| `delayed` | 1 of 4 | 157 | a new mock galaxy per seed |
| `declining_exp` | 0 of 4 | 145 | a new mock galaxy per seed |

The 4 x (500 + 1000) budget was chosen on two other double-power-law photometry fits whose chains
started from a full `run("map")` (`init_from=`), which a plain `fit()` does not do. There it passed
three seeds of three on both: minimum ESS 941, 1200 and 1400 on five SDSS bands, and 902, 996 and
518 on 12 bands from the UV to the mid-infrared.

### Usage

All methods are accessed through `Fitter.run()`:

```python
from tengri import SEDModel, Parameters, Fitter, Catalog

model = SEDModel(spec, ssp)
fitter = Fitter(model, data, noise)

# Simple: the default is mcmc_nuts -- four NUTS chains, 1000 warmup steps,
# 100 burn-in steps, 2000 draws, on the mass-profiled posterior with a dense
# metric. Export
# TENGRI_HOST_DEVICES=4 before importing tengri to pmap the chains.
result = fitter.run()
result = fitter.run("vi", n_iterations=15)     # geoVI, the previous default

# With initialization from MAP
result_map = fitter.run("map", n_steps=1500)
result = fitter.run("vi", init_from=result_map)

# Batch fitting (CatalogFitter.run() default method: mcmc_nuts, one galaxy at a time)
results = Catalog(fwd, table, flux_unit="cgs_fnu").fit(key=key)

# Access results
print(result.params)            # posterior mean (physical space)
print(result.samples)           # dict of arrays, shape (n_samples, ...)
print(result.diagnostics)       # chi2_dof, n_iterations, etc.
```

---

## 2. Mathematical Foundations

### 2.1 Standardized Coordinates

All inference in tengri operates in **standardized latent coordinates** where every
parameter has prior xi ~ N(0, I). Physical parameters with bounded priors (e.g.,
Uniform(lo, hi)) are mapped to unbounded space via the Gaussian CDF (probit):

```
u = to_unbounded(x, lo, hi)    # physical -> unbounded
x = to_bounded(u, lo, hi)      # unbounded -> physical
```

This Gaussian-CDF standardization (rather than logistic sigmoid) ensures that an N(0,1)
latent yields a genuinely uniform prior on the bounded interval, avoiding the midpoint-peaked
prior that a sigmoid would introduce.

The GP latent vector `psd_xi` is already standardized (prior N(0, I)) and needs no
transform.

### 2.2 The Information Hamiltonian

The posterior in standardized coordinates is characterized by the information Hamiltonian:

```
H(xi | d) = 0.5 * chi2(d, f(xi)) + 0.5 * xi^T xi
```

where:
- `f(xi)` is the full forward model pipeline (SPS + dust + IGM + photometry/spectroscopy)
- `chi2(d, f(xi)) = (d - f(xi))^T N^{-1} (d - f(xi))` is the chi-squared
- `N = diag(sigma^2)` is the noise covariance
- `0.5 * xi^T xi` is the standard normal prior contribution

The first term pulls toward data-fitting solutions; the second regularizes toward the
prior. The posterior mode minimizes H.

### 2.3 The Posterior Metric (Fisher Information)

The Gauss-Newton approximation to the Hessian of H gives the posterior metric:

```
M(xi) = J^T N^{-1} J + I
```

where `J = df/dxi` is the Jacobian of the forward model. This is the Fisher information
metric plus the identity (prior contribution).

The metric defines the local curvature of the posterior:
- **Large eigenvalues** = tightly constrained directions (data-dominated)
- **Eigenvalues near 1** = unconstrained directions (prior-dominated)

In tengri, `J` is computed via JAX automatic differentiation (`jax.jvp` for forward-mode,
`jax.vjp` for reverse-mode). The metric-vector product `M(xi) @ v` never materializes
the full Jacobian:

```python
def metric_vec(xi, v):
    """M(xi) @ v = (J/sigma)^T (J/sigma) v + v."""
    _, Jv = jax.jvp(signal_response, (xi,), (v,))       # forward: J @ v
    _, vjp_fn = jax.vjp(signal_response, xi)
    return vjp_fn(whiten(whiten(Jv, noise), noise))[0] + v   # reverse: J^T @ (N^{-1} J v) + v
```

Note the spelling: **whitened twice, never `noise_inv * Jv`**. Algebraically the
same, but `N^{-1} = 1/sigma^2` is ~1e59 at a real flux uncertainty — outside
float32 entirely — so the direct form returned `inf`, or `NaN` wherever `Jv` was
exactly zero, and geoVI drew NaN posterior samples while reporting a perfectly
healthy energy (#1588). `whiten` lives in `tengri.utils.scale` and carries an
`optimization_barrier`, without which XLA re-associates the two divisions back
into the overflowing product under `jit`.

This implicit matrix-vector product is the foundation of all VI methods.

### 2.4 Variable Noise Extension

When a noise model is active (calibration uncertainty, Student-t likelihood), the
Hamiltonian includes a log-determinant term and the metric becomes:

```
M(xi) = J_full^T H_noise J_full + I
```

where `J_full` includes derivatives of both the signal and noise model, and `H_noise`
is the Hessian of the noise-model likelihood. The `variable_noise_metric_vec` function
handles this generalization.

### 2.5 The Same Metric for HMC (`precondition=True`)

The metric above is what makes the VI methods work: geoVI and MGVI re-evaluate it at the
current position on every iteration, so the geometry they see is always locally white.
NIFTy does the same thing (`nifty8/re/evi.py`), and standardization exists precisely so
the prior's contribution is exactly `I` and only `J^T N^{-1} J` has to be computed.

A Hamiltonian sampler cannot do that. Its mass matrix is estimated once during warmup
and then frozen, so it gets no benefit from the standardized prior when the likelihood
curvature varies. On the correlated-field posterior the gap is wide — measured at
n_grid=16 with emission lines (D=25):

```
cond(grad^2 H) at the MAP        1.1e5      (eigenvalues 0.81 ... 9.0e4)
```

No diagonal mass matrix covers that, and a dense one estimated from warmup draws is both
noisy and memory-hungry.

`precondition` (**opt-in — default off**; pass `True` to enable) supplies the metric
analytically instead. It is a **linear change of variables**, not a mass matrix:

```
G = -grad^2 log p   at the initial point, eigenvalue MAGNITUDES floored at 1.0
G_alpha = V diag(lambda^alpha) V^T        spectrum capped at MAX_METRIC_CONDITION
G_alpha = L L^T,  A = L^{-T}              so  A A^T = G^{-alpha}

sample  H(A zeta)   instead of   H(xi),   then map draws back with   xi = A zeta
```

`alpha` is the **whitening strength** — `precondition=True` uses
`DEFAULT_WHITENING_STRENGTH` (0.5), `precondition=1.0` is full whitening, and any float
in `[0, 1]` is accepted. §2.5.1 is why the default is not 1.

The magnitude (`max(|lambda|, 1.0)`, saddle-free Newton) matters at a non-stationary
expansion point: a steeply *negative* direction is treated as steep, not flat — a
signed floor left one unconverged-MAP fit mis-scaled by 51x. At a true stationary
point all eigenvalues are positive and the two are identical.

Because the map is linear its Jacobian is constant, so the posterior is unchanged — only
the geometry the integrator sees. The eigenvalue floor of 1.0 is the prior's exact
contribution: the Gauss-Newton likelihood term is positive semi-definite, so anything
below 1 is residual curvature (the term Gauss-Newton drops).

The metric is formally position-dependent, so a single one built at the MAP is an
approximation. Measured, it holds across the region a chain actually visits:

| point | preconditioned cond |
|---|---|
| at the MAP | 1.23 |
| timescale latents at +2 sd | 2.62 (raw cond there: 1.2e4) |
| random 1-sd jitter | 2.05 |

#### 2.5.1 Why the default strength is 0.5, not 1

Full whitening has no floor under it. Measured on single-galaxy photometry fits, it
ranged from **0.10x to 5.76x ESS/s across seeds of the same model** — a 58x spread, above
1 in exactly half of usable pairs, with the sign flipping *within* one configuration
across seeds. The post-warmup step size explains the outcome at **r = +0.92** (log-log),
and 7 of 9 fits had preconditioning *lower* it.

The mechanism is exact rather than statistical. Write the true precision as `H` and the
metric actually used as `G = H^gamma`, where `gamma = 1` means a perfect metric. For any
`A` with `A A^T = G^{-alpha}`, the eigenvalues of the whitened precision `A^T H A` are the
generalized eigenvalues of the pencil `(H, G^alpha)` — they do not depend on which root
was chosen — so

```
cond_whitened = cond(H) ** |1 - alpha*gamma|
```

Preconditioning is therefore worse than doing nothing exactly when `gamma > 2/alpha`:

| `gamma` | `alpha = 1` (full) | `alpha = 0.5` (default) |
|---|---|---|
| 1 (perfect metric) | **1.0** | `cond^0.5` |
| 2 | `cond` — *identical to no preconditioning* | **1.0** |
| 3 | `cond^2` — *worse than the original problem* | `cond^0.5` |

There is no plateau: past `gamma = 2` full whitening amplifies as `cond^(gamma-1)`,
unbounded. And `gamma != 1` is the **normal** case, not a pathological one — a
single-point Hessian at the MAP is a *modal* curvature estimate, and wherever the
posterior is non-Gaussian that is not the curvature of the bulk.

Halving the exponent doubles the tolerated misspecification (`gamma <= 4`) and costs only
a `cond^0.5` residual when the metric happens to be exact. Ill-conditioning here runs
`1e5`–`3e8`, so `cond^0.5` is still a 300x–17000x improvement on the raw problem.

`MAX_METRIC_CONDITION` (1e8) is a backstop, not the mechanism: the smallest eigenvalues
are the least reliably estimated and the most damaging when wrong.

**`gamma` is measurable, and it sits just under the cliff.** Whiten fully, then evaluate
the curvature one posterior standard deviation away in the whitened frame; were the metric
exact that would be `I`. Inverting the law gives `gamma ~ 1 + log(S)/log(cond)`. Measured
(median over 6 jitter directions, one seed per configuration):

| config | D | cond @ MAP | whitened @ 1 sd | `gamma` | optimal `alpha` = 1/`gamma` |
|---|---|---|---|---|---|
| `d7` | 7 | 7.8e4 | 8.9e3 | 1.81 | 0.55 |
| `d8dust` | 8 | 7.9e4 | 4.6e3 | 1.75 | 0.57 |
| `d8met` | 8 | 8.0e4 | 5.1e3 | 1.76 | 0.57 |

This is the quantitative account of the sign instability. At `gamma ~ 1.8` full whitening
leaves `cond^0.8` — barely better than doing nothing — and any seed-to-seed variation in
the effective `gamma` crosses 2, where the sign flips to amplification. Full whitening was
not unlucky; it was parked on a knife edge. At `alpha = 0.5` the exponent is `|1 - 0.9|`
= 0.1, well inside the safe region.

It also argues **against** per-problem auto-tuning: `gamma` is stable at 1.75–1.81 across
every configuration measured, so a tuner would return ~0.56 every time. The fixed default
is the right shape of fix, not a simplification.

**Practical notes.**

- Pass `init_from` a MAP result so the metric is built where the chain will be.
- Cost is not a constraint below the cap: the dense Hessian is **flat at ~2 s** from
  D=25 to D=521 (`jax.hessian` is `jacfwd(jacrev)`, which vectorizes rather than taking
  D sequential backward passes), and `eigh` + Cholesky is 0.11 s / 2.2 MB at D=521.
  Only the `O(D^3)` factorization grows — hence the 1024 cap. "Easy low-dimensional"
  posteriors turned out not to exist here: the simplest configuration measured
  (double-power-law + photometry, D=7) already had raw cond 8.5e4.
- **Why it is opt-in.** Not because of [#1397](https://github.com/suchethac/tengri/issues/1397),
  despite that being the original stated reason here. Those notebook failures were
  caused by a **sub-band node gradient underflowing to NaN** inside the model;
  preconditioning was the first thing to notice, not the cause, and with the root fix
  `notebooks/07` returns to its pre-preconditioning R-hat. The reason that survives is
  measured on the *fixed* code: on `recipes.mock_recovery_minimal()` (D=7), 4 seeds of
  4 converge without preconditioning (R-hat 0.997-1.007) and none converge with it at
  full strength (1.055-2.689), at 4x to 25x worse ESS/s. The whitening strength
  ([#1442](https://github.com/suchethac/tengri/issues/1442)) bounds that damage but does
  not overturn the conclusion — see the sweep below.
- **The conditioning win is not a demonstrated sampling win — at any strength.** Three
  arms, one frozen source (`b17b319d8`), 3 configs x 3 seeds x {off, `alpha=1`,
  `alpha=0.5`}, 27 fits, 0 failures. Restricted to the 8 cells where **off itself
  converged**:

  | arm | broke convergence | aggregate ESS/s vs off* |
  |---|---|---|
  | `alpha = 1` (full) | **5 of 8** | **0.57x** |
  | `alpha = 0.5` (default) | **2 of 8**, both marginal (1.063, 1.064) | **0.79x** |

  \* an unusable fit scores 0 rather than being dropped. **Gating on convergence and then
  taking a median is survivorship bias**: full whitening's gated median is 1.05x, computed
  over only the 3 cells where it did not break the fit. The gate is right for comparing
  sampling efficiency and wrong for deciding whether to enable something.

  Partial whitening is strictly better on both axes, and repairs the catastrophic cases —
  `d8dust` seed 3 went from R-hat **1.437** at a 0.04x step size (full) to R-hat **1.004**
  at 1.13x (half). But **neither arm beats `off`**, which converged in 8 of 9 cells and
  had the best aggregate throughput. Even at the measured-optimal strength the geometry
  win does not become a sampling win: NUTS's warmup adaptation is already doing that work,
  and a frozen metric partly competes with it. This is why the feature is opt-in.
- The `D=8` degradation is **dimensional, not metallicity-specific**: a second `D=8` cell
  varying the dust slope instead (`d8dust`) agreed with free metallicity (`d8met`).
- **Never benchmark this on one seed.** The pre-fix numbers in the history of this
  document (1.87x at D=7, 0.84x at D=8) came from single-arm medians on a source tree
  that still carried the sub-band gradient bug
  ([#1420](https://github.com/suchethac/tengri/issues/1420)) and from too few seeds to see
  the spread. Gate on *both* arms converging before computing any ratio, and print the
  excluded pairs — an exclusion is often the most informative row.
- **Where it is most likely to pay.** All three HMC backends force `use_dense = False`
  above D=30, so above that threshold the competitor is a *diagonal* mass matrix, which
  cannot represent rotation at all. Below D=30 the competitor is an empirical dense
  covariance from warmup — a far stronger baseline, and where the 0.84x was measured.
- Which backends accept the flag is a **declared registry capability**
  (`register_backend(..., accepts_precondition=True)`), not a list maintained by hand.
  Today that is the Hamiltonian family; gradient-free and self-tuning kernels
  (`mcmc_raytrace`, `mcmc_ess`, `mcmc_mclmc`) do not declare it, because whitening the
  integrator's metric is meaningless for them. Passing `precondition=True` to a backend
  that has not declared it raises at dispatch and names the ones that have.

---

## 3. geoVI: Geometric Variational Inference

### 3.1 Why Not Just a Gaussian?

The posterior in SED fitting is often **banana-shaped** due to the age-dust-metallicity
degeneracy. A Gaussian centered on the mode (which is what MGVI provides) misses the
curved tails:

```
Original space:          Gaussian approximation:
   ___                        .  .
  /   \                     .      .
 /     \                   .   *    .
|  mode |                  .      .
 \     /                    .  .
  \___/
  (banana)                 (misses tails)
```

### 3.2 The geoVI Coordinate Transform

geoVI (Frank et al. 2021) constructs a nonlinear coordinate transformation g that
**straightens the banana**:

```
g(x; m) = (x - m) + J^T(m) N^{-1} (f(x) - f(m))
```

In the transformed coordinates y = g(x), the posterior is approximately Gaussian even
when f is highly nonlinear. The key insight: g incorporates the nonlinearity of the
forward model into the coordinate system itself.

```
Original space:        geoVI space:
   ___                    |
  /   \                   |
 /     \       g(x)       |
|  mode |   -------->     * mode
 \     /                  |
  \___/                   |
  (banana)              (straight)
```

In the straightened space, a Gaussian IS a good approximation. The "curving" step inverts
g to map samples from the straight space back to the banana.

### 3.3 How geoVI Differs from MGVI

**MGVI** (Metric Gaussian Variational Inference, Knollmuller & Ensslin 2019) approximates
the posterior as N(m, M^{-1}). It draws samples via:

```
r = M^{-1} (J^T sqrt(N^{-1}) eta_lh + eta_pr)
```

where `eta_lh ~ N(0, I)` in data-space and `eta_pr ~ N(0, I)` in parameter-space. The
CG solver computes the M^{-1} inversion. These are **linear** samples: straight-line
displacements from the expansion point m.

**geoVI** takes each linear sample and applies the nonlinear curving to follow the
posterior geometry. The result is a sample that lives on the banana, not just near it.

| Aspect | MGVI | geoVI |
|--------|------|-------|
| Sample geometry | Straight lines from m | Curved paths following posterior |
| Posterior shape | Gaussian (symmetric) | Non-Gaussian (captures skewness) |
| Cost per sample | 1 CG solve | 1 CG solve + ~3 Newton iterations |
| Best for | High-D, nearly Gaussian | Nonlinear degeneracies |

### 3.4 The Nonlinear Curving Step

To get a geoVI sample, we need g^{-1}: given a metric sample ms (with covariance M),
find x such that g(x) = ms. This is solved via Newton-CG minimization:

```
minimize_x  phi(x) = 0.5 * ||ms - g(x)||^2
```

The gradient and Hessian of phi are:

```
grad_phi(x) = -(r + L^T(x) L(m) r)      where r = ms - g(x)
hess_phi(x, v) = L^T(m) L(x) v + v + L^T(x) L(m) (L^T(m) L(x) v + v)
```

where `L(x) = sqrt(N^{-1}) J(x)` (right sqrt metric) and `L^T(x) = J^T(x) sqrt(N^{-1})`
(left sqrt metric).

Starting from `x0 = m + r_linear` (the MGVI sample), Newton-CG converges in ~3
iterations because:
1. The linear sample is already close to the solution
2. g is a first-order approximation, so higher-order corrections are small
3. The Hessian of the curving objective is well-conditioned

The curving uses NIFTy's `sampnorm` for gradient convergence:

```python
def sampnorm(natgrad):
    fpp = right_sqrt_metric_flat(m, natgrad)
    return sqrt(dot(natgrad, natgrad) + dot(fpp, fpp))
```

---

## 4. The Five Sample Modes

Each KL iteration in the optimize_kl loop has two stages:
1. **Draw or update samples** (the "scouts")
2. **Minimize KL** with samples held fixed (Newton-CG on the expansion point m)

The sample mode controls stage 1. The scout analogy helps build intuition.

### 4.1 The Scout Analogy

Imagine mapping a mountain landscape in fog. You drop a pin on the map (your current
best guess = expansion point **m**), then send scouts in different directions. Each scout
reports the terrain slope (= KL gradient), and you move the pin based on their reports
(= Newton step).

The quality of your map depends on:
- **Where** the scouts go (sample quality)
- **How** you move the pin (optimization quality)

### 4.2 Mode Reference Table

| Mode | Fresh keys? | Linear draw? | Curve? | Stability | Quality |
|------|:-----------:|:------------:|:------:|:---------:|:-------:|
| `linear_resample` | Yes | Yes | No | Noisy | Low |
| `linear_sample` | No | Yes | No | Stable | Low |
| `nonlinear_resample` | Yes | Yes | Yes | Some noise | High |
| `nonlinear_sample` | No | Yes | Yes | Stable | High |
| `nonlinear_update` | --- | No | Re-curve | Most stable | High* |

*Degrades over many iterations without periodic resample.

### 4.3 linear_resample

**What it does**: Draw fresh random samples from the MGVI approximation N(m, M^{-1}).
New random keys every iteration.

**Scout analogy**: Send brand-new scouts in random directions each round. They walk in
straight lines from the pin.

**When to use**: `fitter.run("vi_linear")`. Fast, good for very high-D problems
where the posterior is nearly Gaussian. Also used for the "cheap" first phase of EVI.

**Implementation**: CG solve of `M @ r = J^T sqrt(N^{-1}) eta_lh + eta_pr` with fresh
`eta_lh, eta_pr ~ N(0, I)`.

### 4.4 linear_sample

**What it does**: Redraw samples from the MGVI approximation, but reuse the same PRNG
keys as the previous iteration. The randomness is the same, but the CG solve uses the
updated expansion point m.

**Scout analogy**: Same scouts, same random directions, but the pin has moved so their
CG paths change slightly.

**When to use**: When you want deterministic MGVI refinement without resampling noise.
Rarely used directly; `nonlinear_update` is usually preferred for geoVI.

### 4.5 nonlinear_resample

**What it does**: Draw fresh MGVI samples (new random keys), then apply geoVI nonlinear
curving to each. This is the standard geoVI sample mode.

**Scout analogy**: Fresh scouts that follow the curvature of the landscape. They walk
along the banana instead of in straight lines.

**Implementation**:
1. Draw linear residuals via CG (same as `linear_resample`)
2. For each residual r and its mirror -r, solve `phi(x) = 0.5 * ||ms - g(x)||^2`
   via Newton-CG to get the curved residual
3. Return 2*n_samples curved residuals (n positive + n mirror)

**When to use**: First iteration of geoVI (establish initial samples), and periodic
refresh iterations (prevent staleness). This is the "most correct" geoVI mode but
also the most expensive and noisiest.

### 4.6 nonlinear_sample

**What it does**: Reuse the same PRNG keys as the previous iteration, but redraw linear
samples and re-curve them. The randomness is fixed, but CG and curving use the updated
expansion point.

**Scout analogy**: Same scouts, re-curved paths at the new pin location.

**When to use**: Deterministic geoVI refinement. Less noise than `nonlinear_resample`,
but more expensive than `nonlinear_update` because it re-solves the full CG.

### 4.7 nonlinear_update

**What it does**: Take the existing curved residuals from the previous iteration and
re-adjust them at the new expansion point m. Does NOT draw new random numbers or re-solve
the CG. Only re-runs the Newton-CG curving step with the previous curved position as
the starting point.

**Scout analogy**: Same scouts, same base randomness, but their curved paths get
adjusted to the new pin location. Cheapest option because the previous curved position
is a good starting point.

**Why it is fast**:
1. No new random numbers (deterministic)
2. The previous curved position is a warm start for the Newton solve
3. Only ~3 Newton iterations needed (often fewer, since the adjustment is small)

**When to use**: The workhorse of converged geoVI. Use between periodic resample
refreshes. Best convergence stability of any mode.

**The staleness problem**: If you use `nonlinear_update` for too many iterations
without resampling, the base randomness becomes stale: the pin has moved far from
where the scouts were originally drawn, and the re-curved adjustments accumulate
error. This manifests as slow drift in the KL value.

---

## 5. The Optimal Resample+Update Schedule

### 5.1 Why Pure Resample Oscillates

Using `nonlinear_resample` every iteration introduces fresh randomness at each step.
While this prevents staleness, the stochastic noise in the KL gradient causes the
expansion point to oscillate rather than converge smoothly. The KL value bounces
around rather than decreasing monotonically.

### 5.2 Why Pure Update Goes Stale

Using `nonlinear_update` every iteration (after an initial resample) gives beautiful
smooth convergence for the first ~5-8 iterations. But then the samples become stale:
they were drawn at an expansion point that is now far away, and the re-curving
adjustment cannot fully compensate. The KL value plateaus or slowly drifts.

### 5.3 The Solution: Periodic Refresh

The optimal strategy combines both: deterministic refinement (update) for stability,
with periodic fresh samples (resample) to prevent staleness.

When you call `fitter.run("vi")`, this is what happens internally:

```
Iteration  1:  nonlinear_resample   <-- fresh curved scouts (establish)
Iteration  2:  nonlinear_update     <-- re-adjust at new pin (refine)
Iteration  3:  nonlinear_update     <-- refine
Iteration  4:  nonlinear_update     <-- refine
Iteration  5:  nonlinear_update     <-- refine
Iteration  6:  nonlinear_resample   <-- FRESH scouts (prevent staleness)
Iteration  7:  nonlinear_update     <-- refine
Iteration  8:  nonlinear_update     <-- refine
Iteration  9:  nonlinear_update     <-- refine
Iteration 10:  nonlinear_update     <-- refine
Iteration 11:  nonlinear_resample   <-- FRESH scouts (prevent staleness)
...
```

Fresh scouts every 5 iterations. Deterministic refinement in between. This gives:
- **Stable convergence** (no oscillation from noisy samples)
- **No staleness** (periodic refresh prevents drift)
- **Good posterior quality** (nonlinear curving captures banana shapes)

The refresh interval of 5 is the default (`_RESAMPLE_EVERY = 5` in `fitter.py`). It can
is fixed at 5 inside `backends/vi/nifty.py`; it is not a user parameter.

---

## 6. Method Hierarchy

tengri provides the same mathematical algorithms through multiple backends that trade
off between diagnostic richness and raw speed.

### Internal Dispatch

| Runner function | Method name | Former names (removed) |
|----------------|---------------|----------------------|
| `run_nifty_vi` | `vi` (nonlinear sampling), `vi_linear` (linear sampling) | `geovi`, `vi_nifty`, `nifty_geovi`, `mgvi`, `evi`, `vi_nifty_linear`, `nifty_mgvi` |
| `run_nifty_fast_vi` | `vi_nonlinear_fast` (nonlinear), `vi_linear_fast` (linear) | `fast_geovi`, `fast_mgvi`, `vi_nifty_fast`, `vi_nifty_fast_linear` |
| `run_native_vi` | `native_vi_nonlinear`, `native_vi_linear` | `native_geovi`, `native_mgvi`, `native_evi` |
| `run_map` | `map` | — |
| `run_nuts` | `mcmc_nuts`, `mcmc_nuts` | `nuts` |
| `run_raytrace` | `mcmc_raytrace` | `raytrace` |
| `run_nss` | `nss` | `evidence` |

**Removed names**: `fit_catalog`, `Fitter.fit_batch` → `Catalog(...).fit()`.
Hybrid `geovi_nuts`/`mgvi_nuts` replaced by chaining: `result.refine("mcmc_nuts")`.

### 6.1 vi (Default)

Uses NIFTy's `optimize_kl` for geoVI. The former names (`geovi`, `vi_nifty`) were removed; calling them raises `ParameterError`.

```python
result = fitter.run("vi", n_iterations=15)
```

**Backend**: Pure JAX, fully XLA-compiled. The entire optimization loop runs inside
`jax.lax.while_loop` with zero Python overhead.

**What it does**: JIT-compiled geoVI with the "geovi" sample mode: resample at
iteration 0 and every 5th iteration, nonlinear_update between (via `jax.lax.cond`).

**Posterior samples**: Draws **nonlinear** (geoVI-curved) posterior samples. This
captures non-Gaussian shapes that linear CG samples miss.

**Speed**: ~0.03s/galaxy AFTER one-time ~56s compilation. Best for all use cases,
especially catalog fitting via `Catalog(fwd, table, flux_unit="cgs_fnu").fit(key=key)`.

**Key differences from NIFTy backends**:
- CG solver uses energy-based convergence with periodic reset (every 20 iterations),
  vs NIFTy's gradient-norm convergence with custom reset strategy
- Newton-CG termination uses energy decrease < 1e-3 after miniter=3, vs NIFTy's xtol
  with `sampnorm` gradient norm
- No `sampnorm`: uses standard L1 gradient norm instead
- Compiles the ENTIRE outer loop into one XLA program (no intermediate Python)
- Supports automatic early stopping when relative KL change < `kl_rtol`

**Expected numerical differences vs NIFTy**:
- Converged expansion point m: agreement within ~1e-3
- Hamiltonian at convergence: agreement within ~0.1
- Posterior standard deviations: agreement within ~10-20% (sampling noise)
- Posterior means: agreement within ~0.5 sigma

**Multi-seed support**: Supports `n_seeds` for running from multiple random starting
points. The best result (lowest Hamiltonian) is returned. Seeds that disagree by >10%
in Hamiltonian trigger a multimodality warning.

### 6.2 vi_linear

Former names `native_mgvi` / `native_evi` were removed; calling them raises `ParameterError`.

```python
result = fitter.run("vi_linear", n_iterations=15)
```

Same JIT-compiled backend as `vi` but uses linear resampling throughout. Faster per
iteration; use when geoVI nonlinear resampling is too expensive or for very large N.

### 6.3 vi_nonlinear_fast

Former names `nifty_geovi` / `fast_geovi` / `geovi` were removed; calling them raises `ParameterError`.

```python
result = fitter.run("vi_nonlinear_fast", n_iterations=15)
```

**Backend**: NIFTy's `OptimizeVI.update` in a tight Python loop.

**What it does**: Calls NIFTy's exact CG, Newton-CG, line search, and sampnorm
implementations. Strips logging, pickling, stdout capture, and callbacks for ~35%
speedup over the full `jft.optimize_kl`.

**Math**: Identical to NIFTy. Same CG convergence criteria, same `sampnorm`, same
line search with steepest-descent reset.

**Sample schedule**: Uses the optimal resample+update schedule (Section 5.3). The
`sample_mode` is resolved as a callable `f(i) -> str` that returns `"nonlinear_resample"`
at iteration 0 and every 5 iterations, `"nonlinear_update"` otherwise.

**Posterior samples**: By default draws **nonlinear** (geoVI-curved) posterior samples
via the JIT engine. This captures non-Gaussian shapes that linear CG samples miss.

**Speed**: ~12s/galaxy for smooth SFH (D~7), ~30s for stochastic SFH (D~137).

### 6.4 vi_linear_fast

Former names `nifty_mgvi` / `fast_mgvi` / `mgvi` were removed; calling them raises `ParameterError`.

```python
result = fitter.run("vi_linear_fast", n_iterations=15)
```

Same as `vi_nonlinear_fast` but uses `linear_resample` every iteration. Faster per iteration
(no Newton-CG curving), but the Gaussian approximation misses nonlinear degeneracies.

Posterior samples are linear CG draws (Gaussian).

### 6.5 vi (Expansion-point schedule)

The `vi` method automatically uses an expansion-point schedule: runs linear resampling
for the first half of iterations, then switches to nonlinear geoVI for the second half.

Rationale: early iterations explore far from the optimum, where nonlinear curving adds
cost but little benefit. Once the expansion point is roughly converged, the nonlinear
correction becomes valuable.

The transition point is controlled by `VIConfig.evi_linear_fraction` (default 0.5).

### 6.6 vi (full logging)

```python
result = fitter.run("vi", n_iterations=15)
```

**Backend**: Full `jft.optimize_kl` with all NIFTy diagnostics, logging, and minisanity
checks enabled.

**When to use**: Debugging, validating against reference NIFTy behavior, or when you
need detailed per-iteration diagnostics that the fast backend strips.

**Speed**: ~18s/galaxy (roughly 35% slower than the fast backend due to Python overhead).

### 6.7 VI → MCMC chaining

```python
result = fitter.run("vi", n_iterations=10)
result_exact = result.refine("mcmc_nuts", n_posterior_samples=500)
```

**What it does**: Runs `vi` optimization to find the posterior mode and approximate
covariance, then draws posterior samples via BlackJAX NUTS starting from the converged
position.

**When to use**: When you want exact (MCMC) posterior samples but need a good starting
point. The VI phase provides initialization and mass matrix for NUTS, dramatically
reducing warmup time.

**Posterior samples**: Independent MCMC samples via NUTS. Not restricted to the Gaussian
or geoVI-curved approximation.

### 6.8 mcmc_raytrace

Former name `raytrace` was removed; use `mcmc_raytrace`.

```python
result = fitter.run("mcmc_raytrace", n_burnin=100, n_steps=500, n_leapfrog_steps=10)
```

**Ray Tracing Sampler** (Behroozi 2025). Propagates light rays through a medium where
the refractive index `n(x) = L(x)^{1/(D-1)}`, using Snell's law to bend rays toward
high-likelihood regions. An exact MCMC sampler that is particularly resilient to
stochastic gradients.

**Key parameters**:
- `step_size`: Integration step size. Default `0.03 * sqrt(D)` for D<=10, `0.01` for D>10.
  For stochastic SFH models (D~137), there is a sharp viability cliff at step_size~0.06
  where acceptance drops from ~98% to 0%. Use `step_size=0.05, n_leapfrog_steps=50,
  n_steps=2000`.
- `n_leapfrog_steps`: Leapfrog integration steps per trajectory.
- `refresh_rate`: Partial momentum refresh. 0 = pure ray tracing.

**Convergence diagnostics**:
- Acceptance rate: 30-70% ideal; >90% means barely moving
- ESS (bulk): >100 per parameter, >400 total (Vehtari et al. 2021)

### 6.9 mcmc_nuts

Former name `nuts` was removed; use `mcmc_nuts`.

```python
result = fitter.run("mcmc_nuts", n_warmup=500, n_samples=1000)
```

**NUTS** (No-U-Turn Sampler) via BlackJAX. The gold standard for low-dimensional
validation. Uses window adaptation to tune step size and mass matrix during warmup.

**Phases**:
1. **Warmup** (adaptation): tunes step size and mass matrix
2. **Burn-in** (optional): additional post-warmup steps, discarded
3. **Sampling**: posterior samples collected

**Warning**: NUTS is computationally expensive for stochastic SFH models (D~137). A
warning is issued when `spec.stochastic` is True.

**Convergence diagnostics**:
- Acceptance rate: ~80% target
- Divergences: 0 ideal; >5% = serious problem
- ESS (bulk): >100 per parameter

### 6.10 map

```python
result = fitter.run("map", n_steps=500)
```

**MAP** (Maximum A Posteriori) point estimate via quasi-Newton optimization or gradient
descent. No posterior samples.

**Optimizers**: `"lbfgs"` (default, alias `"lbfgs_scipy"`) is quasi-Newton and reaches a
converged optimum reliably where a fixed-step gradient-descent budget may not. Two
implementations share the name because scipy is not JAX-traceable and so cannot be
vmapped: `n_restarts=1` (the default) runs scipy's L-BFGS-B with a Wolfe line search and
zero JAX compilation for the optimizer itself; `n_restarts>1` runs
`jax.scipy.optimize.minimize(method="BFGS")` for every restart inside one `jax.vmap`, so
the restarts execute as a single compiled kernel. Neither needs an optional dependency.
`"adam"`, `"adamw"`, `"sgd"`, or any pre-built optax optimizer remain available —
first-order, vmappable at any `n_restarts`, but converge less reliably to a true optimum
(measured on a D=8, 14-band mock: 8 restarts × 800 Adam steps reached a negative log
posterior of 6.33, not converged, against 6.0008 for a single L-BFGS-B start in
under a second; a Hessian at the Adam point can carry a negative eigenvalue, i.e. not
even a local minimum).

**Features**:
- `n_steps` is `maxiter` for the quasi-Newton solvers; for optax it is the (early-stoppable)
  gradient-step budget. `learning_rate`, `early_stopping`, `patience`, `rtol` apply to optax
  only. `tol` is the quasi-Newton gradient-norm convergence tolerance.
- Returns `loss_history` for convergence diagnostics — the full per-step trace for optax,
  a single final value for the quasi-Newton solvers (no per-iteration trace is available
  without a Python callback, which neither the scipy nor the vmapped JAX path supports).

**Use case**: Initialization for MCMC or VI methods. A quick MAP run provides a good
starting point that dramatically improves convergence:

```python
result_map = fitter.run("map", n_steps=1000)
result = fitter.run("vi", init_from=result_map, n_iterations=10)
```

---

## 7. Compilation and Caching

### 7.1 When JAX Recompiles

JAX traces and compiles a function the first time it is called with a new combination
of **static arguments**. In tengri, the following are static:

| Argument | Effect |
|----------|--------|
| `sample_mode` (str) | Separate XLA program per mode |
| `n_iterations` (int) | Recompiles if changed |
| `n_samples` (int) | Recompiles if changed |

This means:
- `fitter.run("vi", n_iterations=15, n_samples=3)` compiles once
- Calling again with the same settings is instant
- Calling with `n_iterations=20` triggers recompilation

### 7.2 XLA Persistent Cache

tengri enables the XLA persistent compilation cache at import time:

```
~/.cache/tengri_jax_cache
```

Compiled XLA programs are stored on disk and survive Python restarts. The first
invocation in a new session may still take a few seconds to deserialize from cache,
but this is much faster than recompilation.

### 7.3 Ahead-of-Time Compilation via fitter.compile()

For catalog fitting or interactive notebooks, you can pre-compile all needed modes:

```python
fitter = Fitter(model, data, noise)

# Compile default modes (MGVI + geoVI update): ~3s
fitter.compile()

# Compile all modes including full geoVI: ~60s
fitter.compile(
    modes=("linear_resample", "nonlinear_update", "nonlinear_resample"),
    n_iterations=15,
    n_samples=3,
    n_posterior_samples=200,
)

# Now all runs are instant
result = fitter.run("vi")  # no compilation delay
```

`fitter.compile()` pre-compiles:
- The optimization loop for each specified `sample_mode`
- The MGVI optimizer (old path)
- The posterior sample draw function

### 7.4 Compilation Costs by Mode

| What compiles | Time | Notes |
|---------------|------|-------|
| JIT engine init (`_build_jit_engine`) | ~2s | Builds all closures and NIFTy objects |
| `linear_resample` optimization | ~0.03s | Simple CG path |
| `nonlinear_update` optimization | ~3s | Includes curving Newton-CG |
| `nonlinear_resample` optimization | ~56s | Full geoVI with CG + curving |
| Posterior draw (200 samples) | ~1s | CG-based residual drawing |
| `"geovi"` mode (lax.cond) | ~56s | Traces both resample and update branches |

The `"geovi"` sample mode (used by `vi`, the default) uses `jax.lax.cond`
to dynamically choose between resample and update. This traces both branches, incurring
the full 56s cost. The fast/NIFTy backends avoid this by dispatching in Python.

### 7.5 MCMC Compilation Architecture and Design Philosophy

#### Why `lax.scan` (not a Python for-loop)

```python
# BAD: Python for-loop — unrolls the entire graph at trace time
for k in keys:
    state, info = kernel(k, state, ld, step_size, inv_mass_matrix, max_doublings)
    positions.append(state.position)

# GOOD: lax.scan — compiles the loop body once, executes N times
_, (positions, divergent) = jax.lax.scan(_step, state, chain_keys)
```

`jax.lax.scan` compiles the loop body (`_step`) exactly once into an XLA `while` primitive.
The resulting XLA program is compact and runs at hardware speed. A Python for-loop at trace
time produces a giant unrolled graph: compile time and memory scale linearly with N, and
the BlackJAX NUTS tree-builder (`lax.while_loop`) gets compiled N times — once per
iteration. For 1000 samples this is catastrophically slow.

#### Why `data_args` is a traced tensor (not closed over)

The log-posterior is structured as:

```python
def log_posterior_flat_2arg(position, data_args):
    return logdensity_2arg(unravel_fn(position), data_args)
```

`data_args` flows into the JIT-compiled program as a **traced** argument — it is part
of the input values, not burned into the XLA bytecode. This means:

- Switching to a new galaxy with the same model shape **never** triggers recompilation.
- The compiled XLA program is galaxy-agnostic: only the model structure (parameter count,
  filter count, SFH grid size) matters.
- Benchmark evidence: `A1_new_gal mcmc_nuts = 0.08s` — a new galaxy runs at cached speed.

#### Why the log density is a static argument

```python
@functools.partial(jax.jit, static_argnums=(0, 1, 6, 8, 9))
def run_chain(program, adaptation, init_flat, warmup_key, init_key, chain_keys,
              ld2, data_args, n_warmup, cfg): ...
```

JAX uses **function identity** (Python object `id`) as part of the XLA cache key for
static arguments. The two-argument log density `ld2`, the program, the adaptation and the
family config `cfg` are static. This means:

1. The XLA program is model-specific: two different models with the same D get separate
   compiled programs (correct behavior).
2. The same model reuses the same compiled program: no recompilation when `data_args` change.
3. The kernels are cached per family and per proposal (`functools.cache`), so the kernel
   object, and therefore the compiled program, keeps its identity across calls.

#### One runner for every MCMC family

`backends/mcmc/chain_program.py` holds the one adapted-chain runner. A sampler family is a
frozen `ChainProgram` (`NUTS`, `HMC`, `DYNAMIC_HMC`, `GHMC`, `FIRST_ORDER`). A warmup strategy
is an `Adaptation` (`WINDOW_NUTS`, `PATHFINDER_NUTS`, `WINDOW_HMC(n_leapfrog, diag)`,
`WINDOW_GHMC`, `MEADS`, `DUAL_AVERAGING`). Each family's statics are a frozen config
(`NUTSConfig`, `NUTSSamplerConfig`, `HMCConfig`, `GHMCConfig`, `FirstOrderConfig`). Three
module-level jitted entries cover every path:

| Entry | Does | Used by |
|-------|------|---------|
| `adapt_chain` | warmup only; returns `(params, warmup_divergent, warmup_n_grad)` | warm-cache runs, `compile()` |
| `sample_chain` | sampling only, with fixed `params` | every warm-cache chain |
| `run_chain` | warmup then sampling in one program | cold runs, the flat seam, catalog lanes |

The runner never splits keys. `warmup_key`, `init_key` and `chain_keys` are used as given, so
each family's PRNG order is set by the caller's key choreography. A cold run traces warmup and
sampling as one program, so the NUTS tree builder (`lax.while_loop`) is emitted once and both
phases see the same kernel.

Registry entries (`inference/_registration.py`) carry the family's `chain_program`, the
run-path adaptation rule (`BackendEntry.adaptation_for(kwargs)`), and a compile plan for
`fitter.compile()`. Each compile plan reads its runner's own dense-mass default, so
`compile()` warms the same dense or diagonal program that `run()` executes.

`fitter.compile()` and every catalog lane (`CatalogFitter.run()`) resolve their program
through the registry rather than by family name. The hierarchical flat
seam runs every chain family of `sampling/families.py` through `run_chain`.

**Compile exception (GHMC).** `compile()` warms GHMC with the window pairing that the
hierarchical lane runs (`WINDOW_GHMC`, diagonal mass). `run()` samples GHMC with MEADS, whose
warming needs a chain count that `compile()` does not take. A GHMC `compile()` therefore warms
a different program from the one `run()` executes. The other families' `compile()` warms the
program that `run()` executes.

#### XLA persistent disk cache

XLA compiled programs are serialized to `~/.cache/tengri_jax_cache` on first run. On
subsequent Python interpreter restarts, JAX deserializes the cached bytecode rather than
recompiling. This means:

- **First run** (cold, no disk cache): ~23s for NUTS D=7 (down from ~69s with 3 JITs).
- **Second run** (disk cache hit): <1s deserialization.
- The cache survives across Python restarts as long as JAX version and function identity
  (`ld2`) are stable.

#### Pre-warming with `fitter.compile()`

```python
# Pre-warm the MCMC XLA cache before interactive notebook use:
fitter.compile(
    mcmc_methods=["nuts"],   # or ["hmc", "dynamic_hmc", "ghmc"]
    n_warmup=300,
    n_burnin=100,
    n_mcmc_samples=100,
)
# Now restart Python — first NUTS call deserializes in <1s.
result = fitter.run("mcmc_nuts", n_warmup=300, n_burnin=100, n_samples=1000)
```

**Cache key contract**: The XLA program is keyed on `ld2` identity,
`n_warmup`, `n_burnin`, `n_mcmc_samples` (chain length = n_burnin + n_samples), `use_dense`,
and `max_doublings`. Use the same values in `compile()` as in `run()` to guarantee a hit.

#### Expected performance impact

| Scenario | Before | After |
|----------|--------|-------|
| Cold NUTS D=7, no XLA cache | ~69s (3 kernel compiles) | ~23s (1 compile) |
| Warm NUTS (cached adaptation) | 2 JIT calls | 1 JIT call |
| Fresh kernel restart, XLA cache populated | ~69s | <1s (deserialize) |
| After `fitter.compile(mcmc_methods=["nuts"])` | cold on first use | instant on first use |
| New galaxy, same model | 0.08s (traced data_args) | 0.08s (unchanged) |

---

## 8. Performance Benchmarks

All benchmarks on MacBook Pro M-series, CPU (`JAX_PLATFORMS=cpu`).

### 8.1 Forward Model

| Operation | Smooth (D=7) | Stochastic (D=137) |
|-----------|-------------|-------------------|
| Forward model | 140 us | 356 us |
| Gradient | 56 us | 63 us |

### 8.2 Inference Methods

| Method | D=7 (smooth) | D=137 (stochastic) | Notes |
|--------|-------------|-------------------|-------|
| `map` (1000 steps) | ~3s | ~5s | Default optimizer at time of measurement (Adam); default is now `"lbfgs"`, typically faster (see 6.10) |
| `vi_nifty` (10 iter) | ~12s | ~30s | NIFTy exact math |
| `vi_nifty` full logging (10 iter) | ~18s | ~45s | Full NIFTy with logging |
| `vi` (10 iter) | 56s compile + 0.3s run | 56s compile + 0.8s run | First call only |
| `vi_linear` (10 iter, 2000 samp) | 11s | 14s | JIT-compiled |
| `mcmc_raytrace` (500 steps) | ~10s | ~120s | Depends on step_size |
| `mcmc_nuts` (500+1000) | ~30s | ~300s+ | Expensive for high-D |

### 8.3 Catalog Fitting Estimates

For fitting N galaxies sequentially with the native JIT backend:

| N galaxies | Compile (one-time) | Per-galaxy run | Total |
|-----------|-------------------|---------------|-------|
| 1 | 56s | 0.03s | 56s |
| 10 | 56s | 0.03s | 56.3s |
| 100 | 56s | 0.03s | 59s |
| 1,000 | 56s | 0.03s | 86s |
| 10,000 | 56s | 0.03s | 356s (~6 min) |

The native backend amortizes the compilation cost across galaxies. For 100+ galaxies,
the per-galaxy cost dominates and the effective throughput is ~30ms/galaxy.

### 8.4 Posterior Sampling Speed

| Method | Speed | Notes |
|--------|-------|-------|
| JIT CG (linear) | ~0.2ms/sample | Default for MGVI |
| JIT geoVI (nonlinear) | ~5ms/sample | Default for geoVI |
| NIFTy draw_linear_residual | ~540ms/sample | Slow Python-loop CG |
| BlackJAX NUTS | ~2ms/sample | After warmup |

---

## 9. Posterior Sampling

After the optimization phase converges, posterior samples are drawn from the approximate
posterior. The choice of sampling method determines posterior quality.

### 9.1 Linear CG Draws (MGVI)

The default for MGVI methods. Draws samples from N(m, M^{-1}) by solving:

```
M @ residual = J^T sqrt(N^{-1}) eta_lh + eta_pr
```

where `eta_lh, eta_pr ~ N(0, I)`. The sample is `m + residual`.

**Pros**: Fast (~0.2ms/sample), exact for Gaussian posteriors.
**Cons**: Misses non-Gaussian features (banana shapes, skewness, multimodality).

### 9.2 Nonlinear geoVI-Curved Draws

The default for geoVI methods (`posterior_method="nonlinear"`). Draws linear residuals
via CG, then applies the geoVI coordinate curving to each:

1. Draw linear residual r via CG
2. Compute metric sample ms = draw_metric_sample(m, key)
3. Solve `phi(x) = 0.5 * ||ms - g(x)||^2` for x (Newton-CG, ~3 iterations)
4. Return x - m as the curved residual

**Pros**: Captures non-Gaussian posterior shapes. Respects the age-dust-metallicity
banana. Typically 10-50x better coverage of the true posterior tails.
**Cons**: Slower (~5ms/sample). Still limited to the geoVI approximation (cannot
discover disconnected modes).

### 9.3 NUTS Posterior Samples

Available after any VI fit as `result.refine("mcmc_nuts")`. It runs BlackJAX NUTS
with 200 warmup steps starting from the converged position.

**Pros**: Exact MCMC samples, not limited by any VI approximation. Can discover features
that geoVI misses.
**Cons**: Slower warmup (~2s), sequential sampling. Expensive for high-D.

### 9.4 Why Nonlinear Matters

For a concrete example: in the dust_tau_bc vs met_logzsol plane, the true posterior is
a curved banana due to the age-dust-metallicity degeneracy. With 200 samples:

- **Linear CG**: Samples form an ellipse. The 95% credible region misses the curved
  tails, underestimating uncertainty by 20-30%.
- **Nonlinear geoVI**: Samples follow the banana. The 95% credible region matches
  the NUTS ground truth within sampling noise.

This is why `geovi` defaults to `posterior_method="nonlinear"`.

---

## 10. Bayesian Evidence and Model Comparison

### 10.1 Why Evidence? Occam's Razor for Model Selection

The marginal likelihood (evidence) Z quantifies how well a model explains the data
averaged over its prior. Two models with identical fits to a dataset will have
different evidence if one has a narrower prior (Occam factor). The Bayes factor
B = Z₁/Z₂ tells you how much the data favor model 1 over model 2:

- **B > 150** — decisive evidence for model 1
- **B > 20** — strong evidence
- **B > 3** — moderate evidence
- **1/3 < B < 3** — inconclusive

Chi-squared cannot capture this: two models can have identical χ² but very different evidence
if they make predictions of different breadth.

### 10.2 Three Routes to Evidence in tengri

#### 10.2.1 Nested Sampling (`method="nss"`)

**Integral:** Z = ∫ L(θ) π(θ) dθ where the integral is accumulated via likelihood-threshold
nested sampling, directly approximating the evidence.

**In standardized ξ space:**
```
log Z = (1/N_live) Σᵢ log wᵢ  (weighted live-point approximation)
```

**Error bar:** σ_logZ ≈ √(H / n_live), where H is information content. Calibrated
reference-grade estimate.

**Parameters:** `preset="fast"` (n_live=100, num_delete=20, log_evidence_tol=-2.0, σ_logZ ~0.3–0.5 nat)
or `preset="accurate"` (n_live=500, num_delete=50, log_evidence_tol=-3.0, σ_logZ ~0.1–0.2 nat).

**Posterior draws:** `n_posterior_samples` defaults to `None`, which resamples `ceil(ESS)` draws, where ESS is the Kish effective sample size of the normalized dead-point weights (`diagnostics["ess"]`). An explicit integer is used exactly. A weight ESS below 10 emits a warning with its value and is not padded.

#### 10.2.2 Laplace Approximation (`method="laplace"`)

**Gaussian approximation at the MAP:**
```
log Z_Laplace = -H(θ*) − ½ log det H(θ*)
```

where H(θ*) is the Hamiltonian (information) at the maximum, and H the Hessian.
Computed entirely in standardized ξ-space. No explicit 2π term appears: tengri's
loss carries the standardized prior *unnormalized* (½ Σξ², without −(D/2) log 2π),
which exactly cancels the (2π)^{D/2} factor from the Gaussian integral. Keeping
both terms would inflate log Z by 0.92 nats per free parameter and bias model
comparison toward higher-dimensional models.

**No error bar** — systematic uncertainty is unquantified. Validity requires:
- `diagnostics['newton_decrement']` ≤ stationarity_tol (converged MAP)
- `diagnostics['n_clipped_eigenvalues']` == 0 (well-defined Hessian)
- Posterior visually approximately Gaussian (no banana/multimodality)

**Wall time:** ~5–9 s cold, ~1–2 s warm. **Fastest route.**

**Expected agreement with NSS:** Within ~1.5 nats on smooth, unimodal posteriors
(measured ~1–1.5 nats on the D=8 DPL integration model — genuine Gaussian-approximation
error, since SED posteriors are mildly curved in ξ-space). Laplace breaks on
prior-boundary pileup (posterior mass clustering at uniform-prior edges).

**Newton polish:** Before the Gaussian is built, the optimizer's endpoint is polished with up to `newton_steps` (default 20; it stops at the first round that raises nothing) damped saddle-free Newton steps on the exact Hessian of the shared log-density, the same flat log-density the samplers use. A step is kept only if it raises the log-density. The covariance comes from that exact Hessian; the inverse-Hessian estimate that L-BFGS builds along the way is never used for the covariance.

**Importance check:** `fitter.run("laplace", importance_draws=4000)` draws from a Student-t proposal centered on the mode with the Laplace covariance and reweights the draws with Pareto-smoothed importance weights (Vehtari et al. 2024). `pareto_k` is the shape estimate of the weight tail. Below the threshold min(1 - 1/log10 n, 0.7), the Gaussian is adequate and the reweighted draws and importance-sampling evidence are usable. Above it, the Gaussian is not reliable and `ImportanceSamplingUnreliableWarning` is emitted; use `mcmc_nuts` or `nss` instead.

#### 10.2.3 Importance Sampling (`method="hmc_is"`)

**Principle:** Sample posterior with HMC, then reweight by likelihood/prior ratio under a
fitted proposal q(ξ):

```
log Ẑ = log ( (1/N) Σᵢ L(ξᵢ) π(ξᵢ) / q(ξᵢ) )       ξᵢ ~ q
ESS = (Σᵢ wᵢ)² / Σᵢ wᵢ²                        (effective sample size)
log σ_logZ ≈ std(wᵢ) / (mean(wᵢ) √N)           (delta method)
```

**Proposal:** Student-t distribution fitted in ξ-space with inflation factor for
robustness. df=5.0 (heavy tails) by default.

**Diagnostics:** ESS and max_weight_frac. The backend warns below ESS 500 or above
max_weight_frac 0.1; on real SED posteriors (curved in ξ-space) ESS/N ~ 10⁻³ is
typical, and ESS ~ 100–200 still gives σ_logZ ≈ 0.1 nats — ample for BMA weights.
Distrust the estimate below ESS ~ 50; then raise n_is_draws or proposal_inflation,
or fall back to `method="nss"`.

Note the prior in tengri's `log_prior_fn` is the *unnormalized* ½ Σξ²; the backend
restores the −(D/2) log 2π normalization internally so log Ẑ is taken against the
true N(0, I) prior.

**Wall time:** ~6 s cold, ~4 s warm at D=5 (5-band photometry; benchmarked 2026-08-18).
**Delivers posterior samples + evidence in one run.**

**Catalog scale:** warm steady-state per-fit times (same model, new galaxy data) measured
at D=5: laplace ~0.3 s, nss preset="fast" ~2.6 s, hmc_is ~3.7 s. Rebuilding the model at a
new redshift adds only a few seconds (persistent JIT cache; no full recompile). A
372-galaxy × 4-config BMA pass is therefore ~7 min (laplace) to ~1.5 CPU-h (hmc_is);
expect ~2–4× slower for D=8–10 / 17-band configurations. For batched catalog inference
see `tengri.inference.catalog.Catalog` (natively batches `mcmc_hmc`/`mcmc_nuts` with
runtime redshift).

**Expected agreement with NSS:** Within error bar. parity tests show |hmc_is − nss|
≤ max(1.0 nats, 3·σ_logZ_combined).

### 10.3 Evidence is Parametrization-Invariant

All three estimators operate in standardized ξ~N(0,I) space. When transforming back to
physical parameters θ, the Jacobian of the reparametrization cancels exactly between the prior and likelihood:

```
Z_ξ = ∫ L(ξ) π(ξ) dξ

θ = transform(ξ)  ⟹  dθ = J dξ

Z_θ = ∫ L(transform(ξ)) π(transform(ξ)) |J| dξ/|J|
    = ∫ L(ξ) π(ξ) dξ = Z_ξ
```

So evidence reported in ξ-space is the true marginal likelihood, no matter the original
parametrization.

### 10.4 Public API: `bma_weights` and `bma_resample`

#### 10.4.1 Combining Multiple Models

Given posteriors from fitting M different model configurations:

```python
from tengri import bma_weights, bma_resample

posteriors = {
    'model_a': fitter_a.run("hmc_is"),
    'model_b': fitter_b.run("laplace"),
    'model_c': fitter_c.run("nss", preset="fast"),
}

# Compute per-model weights (softmax of log evidences)
weights = bma_weights(posteriors)  # → {'model_a': 0.65, 'model_b': 0.25, 'model_c': 0.10}

# Pool posterior samples, weighted by evidence
combined_samples = bma_resample(posteriors, n_draws=1000, key=jax.random.PRNGKey(0))
```

#### 10.4.2 Weights Across Models, Evidence from Any Route

Weights are **always** computed as a softmax over the Posterior.log_evidence values:

```
wₘ = exp(logZ_m − max_k(logZ_k)) / Σₖ exp(logZ_k − max_k(logZ_k))
```

The per-model log_evidence can come from **any** of the three routes (`"nss"`, `"laplace"`,
`"hmc_is"`). The softmax assumes a flat model prior P(m) ∝ 1.

#### 10.4.3 Intersection Semantics for `bma_resample`

When models have different free parameters (e.g., one has dust, another doesn't),
`bma_resample` pools only the **intersection** of sample keys. Parameters present in all
models are returned; model-specific parameters are dropped. This allows comparing
structurally different models without inflating posterior intervals.

Example:

```python
# Model A: SFH + dust (samples keys: sfr, dust_tau)
# Model B: SFH only (sample keys: sfr)
# Model C: SFH + dust + AGN (sample keys: sfr, dust_tau, agn_logL)

combined = bma_resample([posteriors['A'], posteriors['B'], posteriors['C']], ...)
# Result contains only 'sfr' (the common key)
```

### 10.5 Tolerance Expectations and Failure Modes

| Method | Wall time | σ_logZ | Multimodal? | Boundary pileup? | Recommendation |
|--------|-----------|--------|-------------|------------------|---|
| NSS fast | ~60 s | ~0.3–0.5 nat | Handles | Handles | Calibrated reference |
| NSS accurate | ~240 s | ~0.1–0.2 nat | Handles | Handles | Gold standard (slow) |
| Laplace | ~5–9 s | Unquantified | **Breaks** | **Breaks** | Fast check, cross-validate |
| HMC+IS | ~30 s | ~0.5–1.0 nat | Handles | Handles | Recommended for BMA (samples + Z) |

---

## 11. Block Gibbs for Hierarchical Models

### 11.1 The Problem

Hierarchical inference jointly fits shared population parameters (PSD amplitude, PSD
timescale) and per-galaxy parameters (dust, metallicity, SFH). The total parameter
dimension scales as:

```
D_total = D_shared + N_gal * (D_phys + D_xi)
```

For 100 galaxies: D_total = 2 + 100 * (7 + 130) = 13,702 parameters.

Fitting all parameters jointly is inefficient because:
- The PSD parameters affect all galaxies (global coupling)
- Per-galaxy physical parameters have nonlinear degeneracies (need geoVI)
- Per-galaxy SFH fields are nearly Gaussian conditioned on physical params (MGVI suffices)

### 11.2 The Three-Block Structure

Block Gibbs cycling updates parameter blocks in rotation, holding others fixed:

#### Block 1: Shared PSD Parameters (highest priority)

- **Updated**: `psd_sigma_u`, `psd_tau_u` (2 parameters)
- **Frozen** (`constants`): all per-galaxy physical params + all per-galaxy xi
- **Sample mode**: `nonlinear_resample` (PSD response is nonlinear)
- **n_samples**: 6 (more samples for precise population constraint)
- **Why first**: PSD parameters set the prior for every galaxy's SFH. Getting them
  right first propagates correct information downstream.

#### Block 2: Per-Galaxy Physical Parameters (medium priority)

- **Updated**: all per-galaxy physical parameters across all galaxies (N_gal x ~7 params)
- **Frozen** (`constants`): `psd_sigma_u`, `psd_tau_u`, all per-galaxy SFH field parameters
- **Sample mode**: `nonlinear_resample` (age-dust degeneracy needs geoVI)
- **n_samples**: 3
- **Why second**: Physical params interpret each galaxy's data given the current SFH
  prior. Conditioned on PSD + xi, the per-galaxy physical problems are independent.

#### Block 3: Per-Galaxy SFH Fields (lowest priority)

- **Updated**: all per-galaxy SFH field parameters across all galaxies (N_gal x n_grid params)
- **Frozen** (`constants`): `psd_sigma_u`, `psd_tau_u`, all per-galaxy physical parameters
- **Sample mode**: `linear_resample` (MGVI --- GP response is nearly linear)
- **n_samples**: 2 (cheap, high-D)
- **Why last**: SFH fields are the "leaf" of the hierarchy. Nearly Gaussian conditioned
  on PSD + physical params.

### 11.3 Parameter Layout

The hierarchical flat array has this layout:

```
[psd_sigma_u, psd_tau_u, gal0_phys..., gal0_xi..., gal1_phys..., gal1_xi..., ...]
 <--- shared --->  <-------------- per-galaxy (N_gal repeats) ------------------>
```

### 11.4 Constants

Frozen parameters have their gradient zeroed during KL minimization, and their residuals are kept:

| Mechanism | Gradient | Residual | Speed | Uncertainty propagation |
|-----------|----------|----------|-------|------------------------|
| `constants` | Zeroed | Kept (sampled) | Normal | Yes (uncertainty of frozen params propagates) |

**Use `constants`** for parameters whose uncertainty matters for the block being updated.
Example: when updating per-galaxy physical params, the shared PSD params are frozen as
`constants` so their uncertainty propagates into the per-galaxy posteriors.

### 11.5 Resample+Update Within Blocks

Each block follows the same resample+update pattern as individual geoVI:

```
Outer cycle 0: nonlinear_resample for blocks 1+2, linear_resample for block 3
Outer cycles 1-4: nonlinear_update for blocks 1+2, linear_sample for block 3
Outer cycle 5: resample again (prevent staleness)
```

### 11.6 Usage

This section describes the block-wise algorithm. The public entry point that once ran it, `HierarchicalFitter`, has been removed, and it has no current replacement that runs end to end. `PopulationSEDModel` with `ForwardModel.build(population=...)` builds, but its forward-time path is a stub (issue #211), so `Fitter(forward).run(...)` raises. The direct constructor `PopulationFitter(model_factory, galaxies, ...)` is still exported, and it emits a `DeprecationWarning` and is slated for removal in tengri v1.0 (`src/tengri/inference/hierarchical.py`).

### 11.7 Expected Performance (Hierarchical)

For N=100 galaxies, D_total = 13,702:

| Block | Dimension | Per-iteration cost |
|-------|-----------|-------------------|
| Block 1 (shared PSD) | 2 | ~0.01ms |
| Block 2 (physical) | 700 | ~0.5ms |
| Block 3 (SFH xi) | 13,000 | ~2ms (MGVI, no curving) |
| **Total per outer cycle** | | **~2.5ms** |

25 outer iterations x 3 blocks = 75 total steps: ~190ms.
Compile time: ~60s (one-time, cached to XLA disk cache).

---

## 12. Convergence Diagnostics

### 12.1 Chi-squared per Degree of Freedom

The most basic diagnostic. After fitting:

```python
result = fitter.run("vi", n_iterations=15)
print(result.diagnostics["chi2_dof"])
```

| chi2/dof | Interpretation |
|----------|---------------|
| ~1.0 | Good fit (residuals consistent with noise) |
| <0.5 | Overfitting or overestimated noise |
| 2-5 | Mediocre fit, may need more iterations |
| >5 | Poor fit: model mismatch or bad initialization |

The fitter automatically warns if chi2/dof > 5.0.

### 12.2 Parameters at Bounds

The fitter checks if any parameter's posterior median is within 2% of its prior bounds.
If so, a diagnostic warning is issued:

```
Parameters near bounds: dust_tau_bc, met_logzsol. Consider widening the prior.
```

This often indicates that the data prefers values outside the prior range.

### 12.3 Posterior Predictive Check

Generate model predictions from posterior samples and verify they bracket the data:

```python
result = fitter.run("vi", n_iterations=15)

for i in range(10):
    sample = {k: v[i] for k, v in result.samples.items()}
    pred = model.predict_photometry(sample)
    # pred should bracket the data within noise
```

### 12.4 Ray Tracing Diagnostics

| Diagnostic | Threshold | Meaning |
|-----------|-----------|---------|
| Acceptance rate | 30-70% | Fraction of proposals accepted |
| Acceptance > 90% | Bad | Chain barely moving (step_size too small) |
| Acceptance < 10% | Bad | Chain stuck (step_size too large) |
| ESS (bulk) | >100/param, >400 total | Effective sample size |

### 12.5 NUTS Diagnostics

| Diagnostic | Threshold | Meaning |
|-----------|-----------|---------|
| Divergences | 0 ideal, >5% serious | Tree hit pathological curvature |
| Acceptance rate | ~80% target | Tuned by adaptation |
| ESS (bulk) | >100/param | Effective sample size |

### 12.6 Known Difficult Parameters

`dust_tau_bc`, `dust_tau_diff`, and `met_logzsol` consistently have low ESS across
all methods due to the age-dust-metallicity degeneracy. This is a physical limitation
of SED fitting, not a sampler bug. The posterior in these parameters is highly
correlated and banana-shaped.

### 12.7 geoVI/MGVI Diagnostics

For variational methods, check:
- **KL convergence**: the Hamiltonian should decrease monotonically and plateau
- **Multi-seed agreement**: `n_seeds > 1` in the native backend; seeds that disagree
  in Hamiltonian by >10% suggest multimodality
- **Comparison to MCMC**: for validation, run `raytrace` or `nuts` and compare posteriors

For geoVI/MGVI: check KL convergence across iterations and compare to RT posteriors
when possible. Use `convergence_check()` or `convergence_table()` from
`notebooks/_plot_style.py` for standardized diagnostics (Vehtari et al. 2021;
Stan/ArviZ/BlackJAX thresholds).

---

## 13. Quick Reference

### Method Selection Cheat Sheet

```
Need a point estimate?          --> fitter.run("map")
Need speed, D < 50?             --> fitter.run("vi")
Need speed, D > 1000?           --> fitter.run("vi_linear")
Need accuracy, D < 20?          --> fitter.run("mcmc_nuts")
Need accuracy, D > 20?          --> fitter.run("mcmc_raytrace")
Need speed + accuracy?          --> fitter.run("vi")   (nonlinear draws)
Need exact samples + speed?     --> fitter.run("vi").refine("mcmc_nuts")
Catalog of 100+ galaxies?       --> Catalog(fwd, table, flux_unit="cgs_fnu").fit(key=key)
Hierarchical (shared PSD)?      --> hfitter.run("vi")
NIFTy-exact math needed?        --> fitter.run("vi")          (NIFTy tight loop)
Debugging NIFTy behavior?       --> fitter.run("vi")    (full logging)
```

### VIConfig Defaults (Philipp Frank's Recommendations)

```python
VIConfig(
    n_samples=3,                  # 3 samples x 2 (mirror) = 6 effective
    n_iterations=10,              # KL iterations
    draw_linear_kwargs={
        "cg_name": "SL",
        "cg_kwargs": {"absdelta": 1e-4, "maxiter": 30},
    },
    nonlinearly_update_kwargs={
        "minimize_kwargs": {
            "name": "SN", "xtol": 1e-3,
            "cg_kwargs": {"name": None}, "maxiter": 3,
        },
    },
    kl_kwargs={
        "minimize_kwargs": {
            "name": "M", "absdelta": 1e-3,
            "cg_kwargs": {"name": "MCG"}, "maxiter": 10,
        },
    },
)
```

### Common Gotchas

- `n_samples > 12` triggers a warning: high sample counts reduce stochastic
  regularization and cause Newton-CG overshooting. Use 3-6.
- `n_iterations > 100` with `kl_rtol=0` triggers a warning: risk of divergence.
- Never create `SEDModel`/`Parameters` inside a JAX gradient tape.
- The native backend compiles the entire loop atomically --- no intermediate diagnostics.
- Ray Tracing step_size has a sharp cliff at ~0.06 for D~137.

---

## 14. References

- Frank, P., Leike, R., Ensslin, T.A. (2021). "Geometric Variational Inference."
  Entropy 23(7):853. arXiv:2105.10470
- Knollmuller, J., Ensslin, T.A. (2019). "Metric Gaussian Variational Inference."
  arXiv:1901.11033
- Edenhofer, G. et al. (2024). "Re-envisioning Numerical Information Field Theory
  (NIFTy.re)." arXiv:2402.16683
- Behroozi, P. (2025). "Ray Tracing Sampler." Apache 2.0 license.
- Vehtari, A. et al. (2021). "Rank-normalization, folding, and localization."
  Bayesian Analysis 16(2):667-718. (ESS/Rhat diagnostics)

---

## 15. Profiling the Mass

`Fitter(..., profile_mass=...)` / `ForwardModel.fit(..., profile_mass=...)` analytically
marginalizes the total-stellar-mass amplitude (the free parameter named
`*_log_total_mass`) instead of sampling it, so every backend runs on the remaining
`D - 1` parameters and the mass is drawn from its exact conditional posterior
afterward. Implementation: `tengri.inference.mass_profile`.

### The math

Every channel tengri fits is linear in `M = 10**log_total_mass`: photometric fluxes and
spectral pixels both satisfy `f_i(theta, M) = M * f_i(theta)` for a data point `i`, with
`f_i(theta)` the model prediction per unit mass at the other `D - 1` parameters. Under a
Gaussian likelihood this makes chi-squared an exact quadratic in `M`, summed over the
FULL data vector `d = (photometry, spectrum)` (photometry alone, spectroscopy alone, or
their concatenation for `data_type="joint"`, photometry-then-spectrum -- the order
`tests/regression/bug/test_bug_1366_joint_data_record.py` pins):

```
chi2(M) = chi2_min + A * (M - M*)^2
A     = sum_i f_i(theta)^2 / sigma_i^2
M*    = (1/A) * sum_i d_i * f_i(theta) / sigma_i^2
chi2_min = sum_i d_i^2 / sigma_i^2 - A * M*^2
```

with `d_i` the observed flux and `sigma_i` its 1-sigma uncertainty. Marginalizing `M`
under its own prior `p(ell)` (`ell = log10(M)`, the mass parameter's declared prior
density) is the standard closed-form result for a linear amplitude in a Gaussian
likelihood (Sivia & Skilling 2006, Sec. 3.2):

```
log p(d | theta) = -1/2 chi2_min + log integral( exp(-1/2 A (M(ell) - M*)^2) p(ell) dell )
```

evaluated by a fixed-size (48-node) trapezoid quadrature in `ell`, over a window
`+/- 8 sigma_ell` around `ell* = log10(M*)` (clamped to the prior's own support), with
`sigma_ell = 1 / (sqrt(A) * M* * ln(10))`. No forward-model evaluation happens inside
the integral, only evaluations of the already-known exact quadratic. The sampled
log-posterior is `log p(d | theta) + log p(theta)`, the standardized N(0, I) prior on
the surviving `D - 1` xi's; the mass's own N(0, 1) prior term does not appear, because
the integral above already accounts for it.

Once inference on `theta` is done, the mass is reinserted: an exact conditional draw
`p(log10(M) | theta, d)` per posterior sample (inverse-CDF on the same quadrature grid)
for sample-based backends, or the conditional mode `ell* = log10(M*)` for `method="map"`.
The returned mass is in physical coordinates (log10(M)), merged directly into the
posterior samples alongside the other free parameters. The reinsertion is one
`jax.jit` program, cached on the model per engine key and taking the draws, keys,
data, noise and presence mask as traced arguments: it costs the forward model once
per draw (0.4 s for 1200 draws on a 14-band model) and is reused across galaxies.
It was an eager `jax.vmap` until 2026-09-12, dispatching every draw's prediction
op-by-op and re-tracing per fit -- 1.2 s warm, 5.5 s the first time in a process,
and a `(n_draws, n_pixels)` memory spike on spectroscopy models
(`bench/reports/2026-09-12_library_path_parity.md` Finding 3).

### Guards

`profile_mass` requires, checked at `Fitter` construction
(`src/tengri/inference/mass_profile.py:_check_guards`):

- the parameter spec exposes `_distributions` (a plain `Parameters` instance, not a subclass
  or wrapper that lacks this interface);
- no dtype restriction: `laplace` and the other Hessian consumers take the same path in
  float32 and float64 (`tengri.inference.curvature.derivatives`). Profiling is **available in
  float32 on every backend in `PROFILE_MASS_BACKENDS`**, `laplace` and every gradient-only
  sampler: `mcmc_nuts`, `mcmc_hmc`, `mcmc_mclmc`, `mcmc_barker`, `mcmc_mala`, `mcmc_smc` and
  the rest. The float32 Laplace agreement with float64 is measured in
  `tests/regression/precision/test_float32_laplace_and_forward_dtype.py`.
  - The quadratic itself is *built* for float32 rather than hindered by it. `_profile_stats`
    whitens by the per-entry errors before squaring (`snr_pred = whiten(pred, noise)`), so
    no erg/s-scale intermediate is ever formed: raw `sum f**2` on a photometry vector would
    be ~1e-58 against float32's smallest normal of 1.2e-38, while the whitened sum is an
    ordinary S/N-scale number. The same property is what lets a measured line block
    (fluxes ~1e-16) concatenate onto photometry (~1e-29) without new numerical work — two
    channels thirteen orders of magnitude apart arrive commensurate;
- exactly one free parameter named `*_log_total_mass`;
- at least two free parameters total (so profiling would not leave zero others to sample);
- the mass parameter is not pinned via `params_override` (cannot be both profiled and pinned);
- the mass prior has bounded support (checked via `_mass_prior_bounds`);
- `data_type` one of `"photometry"`, `"spectroscopy"`, or `"joint"` (any concatenation
  of these fitter data types, scored via `loss_functions._build_prediction`);
- no emission-line channel whose *amplitudes* are nuisance parameters -- either already
  marginalized (`LineTreatment(mode="marginalized")`) or free (`mode="fitted"`). A **measured**
  line-flux channel is admitted (#2360): its prediction is proportional to `M` by the same
  structure photometry is, since the nebular grid tabulates luminosity per ionizing photon
  and multiplies by `Q_H` afterwards with `neb_logU` an independent grid axis, so
  `L_line = Q_H * l(met, logU, logZ_gas)`. The block concatenates onto the photometry
  vector because `A` and `B` are additive across independent Gaussian blocks. Each of the
  three cases refuses (or engages) under its own name, so a refusal says which fired;
- a measured line-flux channel is still refused when it carries **censored** limits
  (`LineFluxData.is_upper_limit` / `is_lower_limit`), which score as
  `ln Phi((F_lim - F_model)/sigma)` rather than a chi-square -- note the censored-data
  entry below reads `fitter.data_mask` and covers the photometry/spectroscopy vector only,
  so it cannot see this -- or when a **user-supplied likelihood** owns the data, which the
  profiler cannot inspect to confirm the block is scored as a plain Gaussian;
- no line-ratio or spectral-index channel;
- no calibration marginalization (another block of linear parameters marginalized separately,
  not this module's math);
- Gaussian likelihood only (`noise_dof == 0`, not Student-t);
- no variable-noise model (`noise_frac_cal` not configured);
- no censored data (upper/lower limits);
- the full data vector numerically linear in `M` (probe: two masses one dex apart, at the
  **worst of nine parameter sets** -- the prior median with stochastic field latents at zero,
  plus eight prior draws with the latents drawn, seed 2359; requires
  `max|ratio(+1 dex) - 10| < max(1e-2, 1e4 * eps(dtype))`). The single prior-median point and
  the roundoff-tight `1e-8` threshold this bullet used to describe were both replaced in
  #2370: the prior median is the *smoothest* history the prior allows and so the cheapest
  place for a coarse age kernel, measuring 7.527e-10 against 2.879e-06 for the worst of nine
  on one fixture -- a factor of 3,800. A deviation of order 1
  indicates a mass-independent additive component (e.g. an unmasked AGN continuum on
  either channel). Until #2683 a deviation within a few orders of the tolerance more often
  came from the coarse-grid histogram age kernel (`age_kernel="dsps"`, forced by
  `field=True`), which cost up to roughly 1e-3 of mass-linearity at the sharpest SFH shapes.
  Both kernel names now select one cloud-in-cell integration whose normalized weights are
  scaled by the formed mass, so the age integral is proportional to round-off (measured
  1.3e-13 on the minimal recipe and 7.1e-13 on a `dpl` field history, for either name).

#### The probe answers three questions, not two (2026-09-17)

`_linearity_max_deviation` returns `kind in {"proportional", "affine", "nonlinear"}`.
The middle value is not a nicety: for an affine prediction
`d = M f(theta) + g(theta)` with `g` independent of the mass, `chi2(M)` is **still
exactly quadratic** -- the same algebra with `d -> d - g` -- so such a model is
marginalizable as soon as the offset is known, whereas a nonlinear one never is. A
two-way proportional-or-not check cannot separate them and labels affine as whichever
end it happened to test for.

The classification costs one further forward evaluation, taken **only on the refusal
branch**: the proportionality probe already produced two masses, two points determine an
affine model exactly, so `_classify_nonproportional` solves `f` and `g` from that pair
and asks whether they predict a third mass to the same roundoff-scaled tolerance. The
`"proportional"` fast path -- every SFH that renormalizes to the mass, and so eight of
the nine shipped recipes -- therefore costs exactly what it did before this existed.

Measured on 2026-09-17: the composable-AGN photometry fixture is **affine** (8.421e+00),
and `dense_basis` is **nonlinear** (1.002e+00). That difference is the point. The AGN
case is #2347's, and an affine verdict says the offset could in principle be removed;
`dense_basis` puts the mass into the SFH *shape* (`_build_quantile_points` builds its GP
knots from `sfr_inst*age/M`), and no offset subtraction can fix that.

The refusal message is phrased from the measurement rather than from a guess. It used to
assert that an order-1 deviation "indicates a mass-independent additive component such as
an AGN continuum" **on every model**, which is wrong exactly where it matters: a
`dense_basis` photometry fit carrying no AGN block at all refuses at order 1, and the
message sent the reader looking for a contaminant that is not there. It now names the
measured kind, and names an additive component only when the chain actually holds one
(walked through `model.populations[0].sed` -- `ForwardModel` does not delegate
`_build_component_chain`, so reading it off `fitter.model` finds nothing and would report
"no additive component" for every model).

**Only `dense_basis` leaks.** Audited on 2026-09-17 across every registered SFH carrying
a `log_total_mass`: the 20 that build measure 9e-15 to 1.3e-14 -- the roundoff floor --
because `mean_sfh._renormalize_to_mass` divides the dimensionless shape by its own
integral before scaling, making proportionality structural rather than incidental. Four
(`db`, `dbp`, `gaussian_burst`, `top_hat`) are refused as not yet validated against the
DSPS forward path and could not be measured. So the amplitude assumption holds for every
analytic SFH in the registry, and `dense_basis` is the single exception.

#### What engaging on a measured line channel changes

Two consequences of admitting the line-flux channel (#2360), both expected
behavior and both measured, recorded here so they are not rediscovered as bugs.

**Channel coupling makes the objective sensitive to the line block.** The
profiled quadratic fits one amplitude `a_star = B/A` across the concatenated
photometry and line vectors, so a perturbation confined to the line entries
moves the residuals of every entry. An error in the `FeaturePrecomp` line LUT
is therefore visible in the profiled objective and nearly invisible in the
unprofiled one: a LUT with 4.8e-05 to 1.0e-03 relative line errors moved the
first by 4.3e-05 and the second by 4.7e-08. The LUT now applies the dust screen
inside each window (#2677) and agrees with the exact line fluxes on the wNE
grid to better than 1e-9, but a LUT-versus-exact comparison must still say
which objective it is measuring through.

**Marginalizing the mass removes discrimination that came from the amplitude.**
Comparing two galaxies' log-posteriors at one fixed theta, the between-galaxy
difference on the two-galaxy contract fixture is -300,335 / +75,646 with the
mass fixed and +1,229.7 / +131.4 with it marginalized -- a factor of ~250, and
the sign no longer flips when the strong Halpha is swapped between them. That
is correct: the fixed-mass difference was dominated by the galaxies' amplitude
mismatch, and what survives marginalization is the shape comparison. Line
fluxes still carry real weight in the profiled objective (swapping Halpha moves
it by ~9x here), they simply no longer determine the ordering on their own.
**Catalogs.** The sequential engine has always profiled: `_run_sequential` builds a real
per-galaxy `Fitter` with no `profile_mass` argument, so `"auto"` applies, and it calls
`.run()`, so `finalize_profile_mass` fires. The **vmapped** engines used to pin
`profile_mass=False` (#2254), because their shared dummy fitter's `.run()` is never called
and the mass would have stayed at its placeholder for every galaxy.

The vmapped MCMC engine profiles too. The reinsertion is called per galaxy in the
posterior-assembly loop via `mass_profile.reinsert_profiled_mass` (the shared body
`finalize_profile_mass` defers to), with that galaxy's own
channels passed explicitly -- necessary because the shared dummy
fitter carries **galaxy 0's** data, and reinserting from it would hand every galaxy galaxy 0's
mass. `_reinsert_mass_fn` already takes data/noise/presence as *traced* arguments and is
cached on the model, so all `n_gal` calls reuse one compiled program. The call sits *before*
`_attach_summaries`, since derived properties are computed from the samples and a placeholder
mass would propagate into every one of them.

Reading eligibility off a galaxy-0-shaped dummy is sound here for a reason worth stating:
every guard that could differ between galaxies is either catalog-uniform (`data_type`, the
model, the parameter spec, the linearity probe) or already forces the sequential engine --
`line_censor` is restricted to `SEQUENTIAL` in the capability table, so censored data cannot
reach the vmapped path at all. `_get_dummy_fitter` caches profiled and unprofiled fitters
separately, since they sample `D-1` and `D` parameters and compile to different programs.

Additionally, at `Fitter.run()` (lines 467–483 of
`src/tengri/inference/mass_profile.py:resolve_profile_mass_for_method`):

- the inference method is one of `PROFILE_MASS_BACKENDS` (backends that build their objective
  from the `Fitter`'s loss and thus can see the profiled marginal): `map`, `laplace`,
  `mcmc`, `mcmc_nuts`, `mcmc_nuts`, `mcmc_hmc`, `mcmc_dynamic_hmc`, `mcmc_ghmc`,
  `mcmc_chees`, `mcmc_mclmc`, `mcmc_adjusted_mclmc`, `mcmc_barker`, `mcmc_mala`,
  `mcmc_hmc_lowrank`, `mcmc_smc`, `hmc_is`, `nss`, `mcmc_raytrace`, `mcmc_ess`,
  `pathfinder`, `vi_fullrank`, `vi_meanfield`. Under `profile_mass=True`, an unsupported
  method raises `ValueError`; under `"auto"`, profiling is silently disabled with a
  logged reason.

  **The last six were added on 2026-09-17** after auditing every registered backend against
  that seam one at a time. Each had been absent, so profiling was disabled before it ran --
  silently, because an omission from an allowlist is indistinguishable from a deliberate
  exclusion. `nss` is the case worth remembering: `build_profiled_loglikelihood_fn` exists
  *for* nested sampling and says so in its own docstring, but with `"nss"` missing from the
  set that override was unreachable, so every NSS evidence run scored its live points at the
  mass placeholder -- precisely the failure the docstring warns about. `vi_fullrank` and
  `vi_meanfield` are the BlackJAX Gaussian VI backends (`backends/vi/gaussian.py`, which
  calls `_get_flat_logdensity`) and are *not* covered by the NIFTy/native-VI exclusion below.
  The set is now pinned by `tests/inference/test_profile_mass_backend_coverage.py` as a
  **partition** -- registry == allowlist | excluded-with-reason -- so a newly registered
  backend fails that test until someone classifies it. A membership list would have stayed
  green through all six omissions.

  Still excluded, and correctly: `vi`, `vi_nonlinear`, `vi_nonlinear_fast`, `vi_linear`,
  `vi_linear_fast` (NIFTy geoVI/MGVI) and `native_vi_linear` / `native_vi_nonlinear`, all of
  which build their objective from the model and its spec directly rather than from the
  `Fitter`'s loss, and so under profiling would fit with the mass frozen at its placeholder
  (measured 2026-09-12, ctl-dpl seed 7, geoVI: mass 10.24 against the NUTS reference 11.96,
  age 0.5 Gyr against 5.2).

`profile_mass="auto"` (the default on `Fitter` and `ForwardModel.fit`) engages
profiling only when every guard passes, falling back to ordinary sampling with one
`logging.INFO` line naming the reason otherwise. `profile_mass=True` raises
`ValueError` naming the first failed guard instead of falling back; `profile_mass=False`
disables it unconditionally. The resolved choice and reason are always recorded in
`Posterior.diagnostics["profile_mass_resolved"]` / `["profile_mass_reason"]`.

### Measured effect

On a D=8, 14-band photometry mock (`ctl-dpl`): the Hessian condition number at the MAP
drops from 3.7e4 to 1.2e3, and the worst wall-clock time over six seeds of a NUTS fit
(MAP + adaptation + sampling) drops from 227 s to 40 s. The removed mass/age
degeneracy is what a fixed-metric sampler otherwise has to spend most of its gradients
resolving; a galaxy whose chains previously froze (zero unique draws, `#1999`) samples
cleanly once the mass is profiled out.

The library path and the bench harness that chose the recipe pay the same per
gradient (0.60 vs 0.61 ms per warmup gradient, 0.64 ms per chain-gradient in
sampling, identical FLOPs for one gradient of the objective), and `run_nuts` now
reports `n_grad_adapt`, `n_grad_sample` and `n_grad_total` in `Posterior.diagnostics`
so a fit can be compared to a bench row in gradients rather than seconds -- the two
implementations reach different adaptation realizations from the same key, so a
single-seed wall ranks nothing. On a warm compile `forward.fit(data)` is the
harness's wall plus ~1.5 s of fixed cost (the `#1999` dense-step probe, the mass
reinsertion, an 8-restart MAP seed); in a fresh process it is ~8 s more, all tracing
of programs the persistent compile cache already holds
(`bench/reports/2026-09-12_library_path_parity.md`).

### References

- D. S. Sivia and J. Skilling, *Data Analysis: A Bayesian Tutorial*, 2nd ed., Oxford
  University Press (2006), Sec. 3.2 (marginalizing a linear amplitude out of a Gaussian
  likelihood).

---

## 16. CPU Chain Parallelism

### The problem `_vmap_chains` doesn't solve

`run_nuts`/`run_hmc`/`run_dynamic_hmc` with `n_chains > 1` dispatch through
`_vmap_chains` (`tengri.inference.backends.mcmc._shared`), which SIMD-batches the
chains onto a single device via `jax.vmap`. On CPU that batches `n_chains` chains
into lanes of one XLA program rather than running them concurrently, so wall time
scales close to linearly with `n_chains` even though the chains are statistically
independent and embarrassingly parallel.

### `chain_parallel`

`run_nuts` and `run_dynamic_hmc` accept `chain_parallel: {"auto", "vmap", "pmap", "sequential"}`
(default `"auto"`); `mcmc_hmc`'s existing `chain_method="parallel"` already covers
the same ground via the same underlying `_parallel_chains` (`jax.shard_map`) executor.

- `"vmap"`: the original single-device SIMD-batched behavior.
- `"pmap"`: maps `n_chains` chains one-per-device via `jax.shard_map`. Raises
  `ValueError` (naming `TENGRI_HOST_DEVICES`) if fewer than `n_chains` JAX devices
  are visible.
- `"auto"`: `"pmap"` when at least `n_chains` devices of the platform in use are
  visible and `n_chains > 1`; otherwise `"sequential"` on a CPU default backend and
  `"vmap"` on an accelerator.
- `"sequential"`: runs one chain at a time with `jax.lax.map` over the chain axis
  (`_sequential_map` in `_shared.py`). The single-chain program is compiled once and
  reused for every chain, so peak memory stays at one chain's worth. Its outputs
  have the same layout as `"vmap"`, and it is the CPU fallback when `"pmap"` lacks
  devices.

Warmup is always single-chain and is unaffected by this choice. Per-chain
adaptation (each chain tuning its own step size / mass matrix) was measured worse
-- per-chain metrics inflate split-R-hat -- and is deliberately not offered; only
the sampling phase's chain dispatch is parallelized this way. The resolved choice
(`"vmap"`, `"pmap"` or `"sequential"`, or `"n/a (n_chains=1)"` for a single chain) is recorded in
`posterior.diagnostics["chain_parallel"]`.

### Getting extra CPU devices: `TENGRI_HOST_DEVICES`

JAX exposes exactly one CPU "device" by default; `jax.shard_map` across chains needs
`n_chains` of them, which normally requires setting
`XLA_FLAGS=--xla_force_host_platform_device_count=N` **before JAX initializes its
backend** (the device count is fixed then and cannot change afterwards). A plain
`import jax` does not initialize it; the first JAX operation does, and so does
`import blackjax`. `import tengri` reads the `TENGRI_HOST_DEVICES=<n>` environment
variable at the top of `tengri/__init__.py` and appends the XLA flag for you if
`XLA_FLAGS` does not already request a host device count (an explicit `XLA_FLAGS`
wins). If the backend is already up when tengri is imported, the request cannot take
effect, and `import tengri` raises `TengriError` naming the fix (import tengri before
blackjax or any JAX operation, or set `XLA_FLAGS` before Python starts) instead of
running every chain on one device. With **no** request, tengri asks for
`min(4, cores)` host devices, and `TENGRI_HOST_DEVICES=1` opts out. The default
never raises: if the backend is already up, the request is dropped and one log line
says why, and multi-chain sampling falls back to `"sequential"` on CPU. A notebook
that touched JAX before `import tengri` therefore still imports cleanly:

```bash
TENGRI_HOST_DEVICES=4 python -c "import tengri, jax; print(jax.devices())"
# [CpuDevice(id=0), CpuDevice(id=1), CpuDevice(id=2), CpuDevice(id=3)]
```

**On a GPU** the default backend is the accelerator, so multi-chain sampling maps
over GPU devices: with one GPU, `chain_parallel="auto"` vmaps the chains on it, and
`TENGRI_HOST_DEVICES` (CPU devices) does not change that. To pmap chains over CPU
cores on a machine with a GPU, set `JAX_PLATFORMS=cpu` as well.

See also the JAX section of `CLAUDE.md` (next to `TENGRI_JAX_CACHE_DIR` and the
other JAX-related env vars).

### Measured effect

On `ctl-dpl` (D=8, 4 chains) with 4 forced host CPU devices
(`TENGRI_HOST_DEVICES=4`): the sampling phase drops from 19.5 s to 3.5 s versus
`chain_parallel="vmap"` on one device; the (always single-chain) warmup phase is
unchanged.

NUTS A/B, default budget, 4 chains, warm, measured 2026-12-19, in ms per
chain-gradient:

| Problem    | `"pmap"` (4 devices) | `"sequential"` | `"vmap"` |
|------------|----------------------|----------------|----------|
| quickstart | 0.084                | 0.31           | 0.50     |
| uv_to_mir  | 3.02                 | 2.91           | 4.2      |

Vmap is the slowest on CPU because each vmapped step waits for the deepest tree in
the batch. `"pmap"`, `"sequential"` and `"vmap"` draw the same per-chain samples on
the same key, up to float reduction order: `chain_parallel` changes *where* and *how*
the chains run, not the target distribution or per-chain RNG stream.
