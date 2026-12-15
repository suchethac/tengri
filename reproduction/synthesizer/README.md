# Reproducing Synthesizer's physics with tengri

This folder places Synthesizer (Lovell et al. 2025, OJA, doi:10.33232/001c.145766; Roper et al.
2026, JOSS, doi:10.21105/joss.09436; **cite both**) next to tengri component by component.
The same parameters and units are used throughout. The focus is the **Unified AGN** model (§9).
tengri and Synthesizer are independent codes, and this is a peer-to-peer comparison.

Synthesizer builds spectra by extracting from precomputed HDF5 grids and walking an
`EmissionModel` tree. The left panel of every figure is Synthesizer. The right panel is tengri.
For the stellar SSP (§1), both read the same templates: Synthesizer's test-grid `incident`
spectra, re-shaped into tengri's HDF5 layout. The §1 residual is therefore interpolation alone.
For the AGN line regions (§9c and §9d), tengri reads the same Synthesizer Cloudy AGN grids.

## Files

- **`01_synthesizer.py`**: the notebook, jupytext percent format.
- **`_figs/`**: generated figures.
- **`_drivers/data/`**: the repackaged stellar grid. It is built on first run and is git-ignored.

## Prerequisites

```bash
pip install cosmos-synthesizer jupytext jupyter
synthesizer-download --stellar-test-grids --agn-test-grids --dust-grid
```

The notebook runs on Synthesizer's **test** grids, so no production grids are needed. By default
the grids land in Synthesizer's application-support directory. To use another location, set
`export SYNTHESIZER_GRID_DIR=/path/to/grids`.

> **Grids.** The test grids have the same physics as the production grids at lower resolution.
> The AGN test grids sample each photoionization axis at two nodes. Both codes read the same
> file, so the coarseness does not appear as a disagreement. A production grid can be swapped in
> by pointing `SYNTHESIZER_GRID_DIR` at it.

## Running

```bash
jupytext --to ipynb 01_synthesizer.py
PYTHONPATH=$PWD/../..:$PWD/../../src SYNTHESIZER_GRID_DIR=/path/to/grids \
  jupyter nbconvert --to notebook --execute --inplace 01_synthesizer.ipynb \
  --ExecutePreprocessor.timeout=900
```

Expected runtime is a few minutes on a CPU. The §7 and §8 panels use tengri's Cue emulator,
which needs `data/cue_weights.npz`. The first JAX compilation dominates the first run.

## What the notebook covers

§1 SSPs · §2 delayed-τ SFH · §3 stellar SED · §4 attenuation curves (Calzetti, power law) ·
§5 attenuation applied · §6 dust IR and energy balance (Draine & Li 2007) · §7 panchromatic ·
§8 nebular (Synthesizer Cloudy grid vs tengri Cue) · **§9 AGN, the Unified AGN model** ·
§12 IGM (Inoue 2014, Madau 1995).

X-ray and radio are skipped because Synthesizer has no counterpart. The section numbers keep
the gap (§10 X-ray, §11 radio) so they line up with the CIGALE sequence. Sections §2b, §4b, §6b,
§8b, §9i and §12b extend the single-point comparisons into parameter sweeps.

### §9: the Unified AGN model

- **§9a disc.** Synthesizer's disc against tengri's `kubota_done` and `schartmann2005`.
- **§9b.** The disc incident, escaped, transmitted and observed spectra, which show the disc and
  line-region geometry.
- **§9c NLR and §9d BLR.** tengri reads the same Synthesizer Cloudy grids. Line positions match.
  The spectra differ in line representation: narrow Gaussians against grid bins.
- **§9e torus.** Synthesizer's blackbody torus against tengri's Nenkova and two-temperature models.
- **§9f.** The full `UnifiedAGN` spectrum and the hard inclination mask. The disc and BLR vanish
  once `inclination + θ_torus > 90°`, which is the Type 1 to Type 2 transition.

## Star formation histories

The notebook compares one SFH (§2). The rest of `synthesizer.parametric.SFH` maps onto tengri's
SFH registry as follows. `sfh={'type': '<name>'}` selects a row, and `tengri.list_sfh_models()`
is the live menu.

| Synthesizer | tengri | Convention notes |
|---|---|---|
| `Constant(min_age, max_age)` | `const` | `max_age` → `start_gyr`, `min_age` → `end_gyr`; both are lookback ages. |
| `Gaussian(peak_age, sigma)` | `norm` | Synthesizer `exp(-((t-peak)/σ)²)`, tengri `exp(-(t-peak)²/2w²)`: `w = σ/√2`. |
| `Exponential(tau>0)`, `DecliningExponential` | `declining_exp` | Same closed form. `Exponential(tau<0)` (rising) is tengri's `exp`. |
| `TruncatedExponential` | `declining_exp` | tengri has no truncation parameter. Bound the SFH age instead. |
| `DelayedExponential(tau)` | `delayed` | Same `t exp(-t/τ)`, evaluated on cosmic elapsed time. |
| `LogNormal` | `lnorm` | **Different functional forms.** tengri's `lnorm` is a Gaussian in log₁₀(lookback) with no 1/t Jacobian. |
| `DoublePowerLaw(peak_age, alpha, beta)` | `dpl` | **Different variable.** Synthesizer evaluates in lookback age and decreases monotonically. tengri follows BAGPIPES (Carnall et al. 2018) and evaluates `1/(x^α + x^-β)` in cosmic time, which peaks. |
| `DenseBasis` | `dense_basis` | `dense_basis_pure` drops the SFR-constraint points. The swap is automatic when a compositor is present. |
| `Continuity` | `continuity` | Same Leja et al. 2019 log-SFR-ratio parametrization. The smoothness prior is StudentT(0, 0.3, df=2). |
| `ContinuityFlex` | `continuity_flex` | |
| `Dirichlet` | `dirichlet` | Leja et al. 2017 stick-breaking. The auxiliary variables carry Beta(1,1). |
| `ContinuityPSB` | `psb_suess2022` | Suess et al. 2021, 2022: youngest bin, flexible zone, fixed old bins. |
| `CombinedSFH(sfhs, weights)` | `sfh={'type': ['a', 'b']}` | **Different normalization.** Synthesizer normalizes the sum to the `Stars` object's `initial_mass`. Each member of tengri's list carries its own `log_total_mass`, so there is no separate weights vector. |
| `Stochastic(kernel=DampedRandomWalk(σ, τ))` | `sfh={'type': ['<mean>', 'field'], 'psd_sigma': σ, 'psd_tau_myr': 1000·τ_Gyr}` | Same kernel. See below. |

### Stochastic SFH and the `field` compositor

Both codes draw log-SFR fluctuations about a mean SFH from a Gaussian process with a
damped-random-walk covariance (Iyer et al. 2024, arXiv:2208.05938). Synthesizer's kernel is
`C(Δt) = σ² exp(-|Δt|/τ)` in dex². tengri's is the same function in natural log. So
`psd_sigma` is Synthesizer's `sigma` in dex, and `psd_tau_myr` is its `tau` in Myr. No
conversion factor is needed.

Three differences remain. They are conventions, not disagreements.

- **Log-normal centering.** tengri applies `exp(x - K(0)/2)`, so the ensemble-mean linear SFR
  equals the mean SFH. Synthesizer applies no correction, so its ensemble-mean linear SFR sits
  `exp((σ ln10)²/2) - 1` above its base SFH: **+26.95 %** at σ = 0.3 dex, and +94.0 % at σ = 0.5
  dex. Synthesizer's convention preserves the mean log SFR instead. A normalization carried
  between the codes has to divide this out.
- **One realization against a fitted field.** Synthesizer draws one realization at construction
  from `random_seed` and freezes it. tengri carries the standardized latent `sfh_field_xi`, an
  N(0, I) vector with one entry per SFH grid node, as a parameter. The same construction serves
  mock generation (`spec.sample(key)`) and inference.
- **Kernel menu and grid.** Synthesizer's `main` offers only the DRW kernel. tengri's `field`
  defaults to the same DRW and also offers Matérn (`psd_matern`) and the extended regulator of
  Tacchella et al. 2020 (`psd_extended_regulator`). Synthesizer samples a uniform cosmic-time
  grid of 1000 points. tengri samples a log-spaced lookback grid of `n_grid` nodes (256 by
  default) from 1 Myr to about 13.8 Gyr. The process is stationary in physical time in both.

The gallery example `examples/sfh/plot_stochastic_sfh_tau_sweep.py` runs the same τ sweep as
Synthesizer's documentation, with one draw held fixed across three timescales.

## What the comparison found

The per-section scalars printed by the notebook are the quantitative record. The figures in
`_figs/` are the visual one.

- The shared SSP grid (§1) and the delayed-τ SFH (§2) reproduce Synthesizer to floating point
  or a fraction of a percent.
- The Draine & Li dust IR (§6), with all four knobs matched, agrees in shape at every band and in
  energy to 2.6 %. The offset comes from the energy-balance convention. Synthesizer balances on
  the reprocessed spectrum, and tengri balances on the incident stellar spectrum with the Lyman
  continuum excluded.
- The nebular block (§8) is the exception. Synthesizer's Cloudy grid and tengri's Cue emulator
  use different photoionization inputs, so the Hα ratio is reported and not forced to agree.
- Inoue 2014 IGM matches Synthesizer's to better than 1e-3 at z = 3, 5 and 7. Two convention
  differences exist. tengri's Madau implementation keeps 17 Lyman-series lines, and Synthesizer's
  keeps 4, so tengri absorbs more between Lyδ and the Lyman limit where transmission is already
  below 0.02. At z = 7, Synthesizer's Asada25 proximate-CGM damping wing is about 2.4
  times stronger, because it omits the Lyα oscillator strength.
- In §9, the disc, torus and inclination treatments are independent implementations, compared on
  shape and amplitude. The line regions share grids, so they match in line content.
