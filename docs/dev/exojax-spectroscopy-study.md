# What the spectroscopy path can take from ExoJAX

Design study of tengri's observation/spectroscopy path against
[ExoJAX](https://github.com/HajimeKawahara/exojax) (v2.6.1, commit
`82558a1f4`, 2026-09-17; about 35 000 lines under `src/exojax/`).
ExoJAX is differentiable spectral modeling of exoplanets, brown dwarfs
and M dwarfs in JAX (Kawahara et al. 2022, ApJS 258, 31;
Kawahara et al. 2025, ApJ 985, 263).

The physics (molecular opacities, atmospheric radiative transfer, cloud
microphysics) does not transfer to galaxies. The numerics for turning a
model spectrum into detector pixels do. This study records what ExoJAX
does there, what tengri does, and where the difference is worth acting
on. Paths below are `src/exojax/…` at the commit above and
`src/tengri/…` on this checkout.

This is write-up only: no library code changes accompany it.

Papers cited were verified against their DOI/arXiv records; the numeric
measurements quoted are from the triage session that wrote issue #2712
(CPU, float64, small synthetic spectra, tengri's `apply_lsf`,
`compute_spectrum` and `compute_spectrum_conserving`).

## Status on this checkout (step 0)

The issue is still open in substance. On current main:

- Item 1 (FFT LSF wraps around the spectrum ends) is fixed by #2832:
  `apply_lsf`, `_apply_lsf_constant_r`, `_apply_lsf_variable_r` and
  `velocity_broaden` all pad with a reflecting margin and crop before and
  after the FFT (`src/tengri/observation/spectrum.py`,
  `pad_pixels`, `_resolve_pad`, `_lsf_sigma_bound_kms`). Verified by
  run below.
- Item 2 (convolve before sampling) is closed by #2530: the
  default `resample="auto"` mode integrates over pixels when they are
  coarser than the model grid and point-samples otherwise.
- Items 3-6 remain open as reference material: two-point line deposit,
  exact per-pixel kernel oracle, float64 grids at set-up, and a
  forward-mode gradient option for low-dimensional fits.
- The side finding (`predict_spectrum_via_precomp` applies neither the
  LSF nor `sigma_v_kms`, guarded only by the R > 3000 fallback) is
  confirmed by reading and is being measured under #1688.

Quick verification on this checkout (CPU, float64): a log-uniform
3600-9800 Å grid, f ∝ λ², R = 100 (σ = 2.17 px) convolved with
`apply_lsf` agrees with a direct reflected-pad Gaussian convolution to
0.16 % at the first and last pixel and below 10⁻⁶ in the interior. The
un-padded form measured +174 % at the first pixel in the triage session,
so the padding is active.

## Scope

In scope: the observation/spectroscopy path — line-spread function,
resampling onto data pixels, line rendering, wavelength-grid handling,
precision, and gradients for spectroscopic fitting.

Out of scope: the physics ExoJAX wraps around that path (molecular
opacities, radiative transfer, clouds). Nothing here proposes ExoJAX as
a dependency.

## How the two codes produce an observed spectrum

| Step | ExoJAX | tengri |
|---|---|---|
| Model grid | Always evenly spaced in log wavenumber ("ESLOG"), built in float64 numpy at set-up (`exojax/utils/grids.py:120`) | SSP native grid or a union grid; not log-uniform in general (MILES is 0.9 Å linear over 3500-7500 Å, `src/tengri/components/nebular/_shared.py:189`) |
| Order | Convolve on the fine model grid, then sample onto detector pixels with the velocity shift inside the interpolation (`exojax/postproc/response.py:38`, `:84`, `:105`) | Resample onto the data pixels, then convolve on the pixel grid (`project_spectrum`, `src/tengri/observation/spectrum.py:783-806`) |
| Kernel | Real-space Gaussian on a fixed velocity array of half-width `vrmax`; a set-up check warns if `vrmax` < 5σ (`exojax/utils/grids.py:210`, `exojax/postproc/specop.py:277`) | Analytic Gaussian in Fourier space, untruncated (`src/tengri/observation/spectrum.py:187-230`) |
| Edges | Linear convolution; the output is trimmed by the kernel half-width | Circular FFT, no padding (item 1; fixed by #2832) |
| Variable resolution | Exact kernel per output pixel through `scan`: O(N_out × N_in) time, O(N_in) memory (`exojax/postproc/response.py:159`) | 16 bins, one full-length FFT each, raised-cosine blend (`src/tengri/observation/spectrum.py:234`); or a user-supplied banded resolution matrix |
| Pixel integration | Exact band average from a cumulative trapezoid (`exojax/postproc/response.py:121`); a precomputed sparse bin operator applied by `segment_sum` (`exojax/postproc/binning.py:120`, `:288`) | Cumulative-trapezoid difference at pixel edges (`src/tengri/observation/spectrum.py:877`), used when `Spectroscopy.resample = "auto"` (the default) finds pixels coarser than the model grid ( `src/tengri/observation/spectroscopy.py:227`) |
| Many lines | Line strengths deposited on the grid with two-point linear weights, then one FFT convolution per broadening value (`exojax/utils/indexing.py:43`, `exojax/opacity/_common/lsd.py:16`, `exojax/opacity/_common/profconv.py:127-144`) | Dense (n_wave × n_lines) profile matrix (`src/tengri/components/nebular/_shared.py:556-575`; `src/tengri/components/agn/_phys.py:401-406`) |
| Long spectra | Overlap-and-add FFT in blocks (`exojax/signal/ola.py:133`) | One FFT over the full pixel vector |
| Gradients | NUTS run in forward mode in 28 of the 46 `forward_mode_differentiation=` settings in the docs | Reverse mode; `jax.jvp` appears only in the VI metric |
| Precision | x64 expected; `check_jax64bit(allow_32bit)` raises unless a component opts in (`exojax/utils/jaxstatus.py:4`); grids always float64 | float32 is a supported target (#1206) |

## Lessons, in order of expected value

### 1. The FFT LSF wraps around the ends of the spectrum (fixed)

`_apply_lsf_constant_r`, `_apply_lsf_variable_r` and `velocity_broaden`
all multiply in Fourier space and invert at the input length, so the
blue end is convolved with the red end. The `apply_lsf` docstring said
so and advised padding; the code did not pad, and the edge pixels enter
the likelihood.

Measured on a log-uniform 3600-9800 Å grid of 4096 pixels with f ∝ λ²
(a factor 7.4 across the range), against a direct Gaussian convolution
renormalized at the edges:

| R | σ [pixels] | first pixel | last pixel | pixels off by > 1 % (blue + red) |
|---|---|---|---|---|
| 2000 | 0.87 | +174 % | −24 % | 3 + 2 |
| 1000 | 1.74 | +247 % | −33 % | 5 + 4 |
| 300 | 5.79 | +297 % | −40 % | 17 + 13 |
| 100 | 17.4 | +309 % | −42 % | 51 + 39 |

The interior agrees to 10⁻⁶ or better. The size scales with the contrast
between the two ends, so a flat spectrum hides it. Only the constant-R
path was measured; the other two have the same form in code.

ExoJAX's answer is a linear convolution with the output trimmed by the
kernel half-width. For tengri, #2832 pads by a few σ with edge values
(reflect) before the FFT and crops, which keeps the O(N log N) path.
`apply_lsf` takes an explicit `pad_pixels`; `None` derives it from a
bound on the kernel width (each component counts as the larger of 2000
km/s and its concrete value; a traced component counts as 2000 km/s), so
tracing does not change the padding.

Status: fixed on main by #2832; verified on this checkout (run in
section "Status on this checkout"). No open issue covers the wrap
itself anymore.

### 2. Convolve before sampling (closed)

With `resample="point"` or when `resample="auto"` selects point sampling (because the pixel is finer than the model grid), a line narrower than a data pixel is sampled before the LSF widens it, so its recovered flux depends on where it falls within the pixel. Line flux over a one-pixel sweep in redshift, relative to the true value, on a 20 km/s model grid with R = 1000:

| Data pixel | Line σ | point → LSF (`point`, or `auto` on fine pixels) | conserving → LSF | LSF → point (ExoJAX order) |
|---|---|---|---|---|
| 150 km/s (2 per FWHM) | 100 km/s | 0.998-1.003 | 0.999-1.001 | 0.999-1.001 |
| 150 km/s | 30 km/s | 0.22-1.95 | 0.999-1.001 | 0.999-1.001 |
| 300 km/s (1 per FWHM) | 100 km/s | 0.78-1.22 | 0.999-1.001 | 0.993-1.007 |
| 300 km/s | 30 km/s | 0.00-3.90 | 0.999-1.001 | 0.953-1.047 |

100 km/s is the default `neb_eline_sigma_kms`. #2530 already reports this
for the point mode and proposes the conserving mode as default; these
numbers agree with it. What ExoJAX adds is the other fix: the LSF is a
band limit, so applying it on the model grid first makes plain
interpolation accurate whenever the instrument is sampled at two pixels
per FWHM or better. That costs a convolution at model-grid length on a
grid that is not log-uniform in general, so it would go through the
binned path. Both fixes remove the phase dependence; the conserving mode
is the smaller change.

Status: closed by #2530. The `auto` mode (the default set by #2530) selects conserving only when pixels are coarser than the model grid and otherwise point-samples. No tengri change needed from this study.

### 3. Narrow lines: two-point deposit and one convolution (open)

**Deposit.** A line the model grid cannot represent is scattered into
its nearest pixel. That is flux-exact and piecewise constant in line
position, so its derivative with respect to redshift or line center is
zero inside a cell. ExoJAX splits each line between its two neighboring
grid points with linear weights (`getix`), which conserves flux and
centroid and is differentiable in position.

tengri's current renderer (`render_nebular_lines`,
`src/tengri/components/nebular/_shared.py:230`) integrates a Gaussian in
ln λ over each cell, so the line center enters through the normal-CDF
arguments and is differentiable in position; the sparse fast path
(`_FixedLineCells`, `_shared.py:149`) precomputes the nonzero cell
fractions for fixed kinematics. That is closer to ExoJAX's intent than
the nearest-pixel scatter described in the issue, but it is not a
two-point deposit on a fine model grid followed by one convolution.

**Cost.** tengri's own ablation puts the dense render at 38.0 M gradient
FLOPs for a (6185, 128) block, against 768 for the search and scatter
(`src/tengri/components/nebular/_shared.py:194-197`). ExoJAX replaces
the render with a deposit and a convolution: O(n_lines + N log N). On a
grid where the kernel width in pixels varies (a velocity width on a
linear-λ grid), it adds a second, coarse axis in width and does one FFT
per width bin, the same construction as tengri's 16-bin LSF. Not
measured here.

### 4. An exact variable-resolution kernel as the reference (open)

ExoJAX's `ipgauss_variable_sampling` builds the exact Gaussian for each
output pixel inside `scan`, at O(N_in) memory. tengri's 16-bin blend
states about 1 % accuracy in its docstring, and #1682 asks for the
Gaussian-versus-true-R bias on a real DESI spectrum. The per-pixel form
is the natural oracle for both, and a usable exact mode for short spectra
such as PRISM (about 400 pixels). No sound measurement of the 16-bin
blend's error was obtained.

### 5. Keep wavelength grids in float64 at set-up (open)

ExoJAX builds every grid as a float64 numpy array whatever the run
precision; its docs give `np.float32(2000.0396123) -
np.float32(2000.0396122) = 0.0` as the reason
(`exojax/documents/userguide/fp.rst:24`).

In tengri, `_is_log_uniform` accepts a grid if the spread of d ln λ is
within 10⁻⁶ of its mean (`src/tengri/observation/spectrum.py`,
`_LOG_UNIFORM_RTOL = 1e-6`). A log-uniform grid that has passed through
float32 fails that by two to three orders of magnitude:

| Grid | float64 | float32 |
|---|---|---|
| 4096 px, 3600-9800 Å | 1.5 × 10⁻¹¹ | 9.2 × 10⁻⁴ |
| 2000 px, 0.6-5.3 µm | 3.3 × 10⁻¹² | 2.0 × 10⁻⁴ |
| 20 000 px, 3600-9800 Å | 7.1 × 10⁻¹¹ | 4.5 × 10⁻³ |

Such a grid is sent to the 16-FFT path, and `velocity_broaden` refuses
it (`_require_log_uniform_grid`). To check for #1206: whether any path
hands `_is_log_uniform` a grid that has been through float32.

Related: `_apply_lsf_variable_r` hard-codes `dtype=jnp.float64` for its
pixel index (reported by the reader of the tengri path, not checked
under x64 off).

A second idea from the same policy: a per-component precision gate that
raises unless float32 is explicitly allowed, in place of degrading
silently.

### 6. A forward-mode gradient option for low-dimensional fits (open)

ExoJAX routinely runs NUTS with forward-mode differentiation. Forward
mode keeps no tape, so memory is flat in the depth of the model, and its
cost scales with the number of parameters. tengri's default photometric
fits are D = 7-12, and #1503 measures reverse-mode overhead at 3.4-4.8×
the forward pass. tengri has no forward-mode gradient path for the MCMC
backends:

```
git grep -i -E "jacfwd|forward_mode" src/tengri/inference
```

returns only `curvature.py` (a `jacfwd`-based Hessian) and
`preconditioning.py` (a `jacfwd` of the gradient vectorizes rather than
taking D sequential steps). Worth one measurement: a `vmap`-of-`jvp`
gradient against the reverse-mode gradient at D ≈ 10, in time and peak
memory.

### 7. Memory techniques, for when spectroscopy memory becomes the limit (reference)

No spectroscopy out-of-memory report exists in `bench/reports/`, so these
are reference, not a current need:

- overlap-and-add FFT in blocks (`exojax/signal/ola.py`), which bounds
  FFT buffers on long spectra;
- accumulating FFT products inside `scan`, one broadening value at a
  time, in place of one batched FFT
  (`exojax/opacity/_common/profconv.py:127-144`);
- `jax.checkpoint` with `dots_with_no_batch_dims_saveable` on a `scan`
  body to cut reverse-mode memory
  (`exojax/opacity/premodit/api.py:849`);
- an analytic device-memory estimate before a run
  (`exojax/utils/memuse.py:4`).

### 8. Smaller patterns

- `custom_jvp` with an analytic derivative where autodiff of the primal
  is singular: the rotation kernel
  (`exojax/postproc/spin_rotation.py:89`, `:124`) and the Voigt-Hjerting
  function (`exojax/opacity/lpf/lpf.py:131`, `:164`).
- Operators built once outside JIT as registered pytrees with static
  sizes, so a new spectrum does not retrace
  (`exojax/postproc/binning.py`); the bin operator subtracts a per-bin
  anchor before summing.
- Test tiers: unit tests that never download data, offline integration
  tests, end-to-end HMC; a fixture that restores the precision setting
  after each test.

## Not worth taking

- Correlated noise: ExoJAX uses a dense RBF covariance with
  `MultivariateNormal`. tengri already has `gp_noise_covariance` and
  open work on a structured solve (#508, #510).
- Photometry: a trapezoid mean with a 10²⁰ rescale. tengri's filter
  machinery is more complete.
- ExoJAX as a dependency: nothing here needs it.

## Side finding: predict_spectrum_via_precomp

`predict_spectrum_via_precomp`
(`src/tengri/observation/observation.py:2260-2416`) contains no LSF and
no σ_v step, and `apply_lsf` and `project_spectrum` have no callers on
the spectrum-LUT path; the design document says the broadening has to be
applied after the LUT (`docs/dev/spectrum-lut-design.md`, item 7). Found
by reading and grep, not by running. If confirmed it is a candidate
cause for #1688.

A case that looks like this end effect on the table path, reported in
the review of #3491 (not re-measured here; the numbers are the reviewer's):
`approx=SpectrumPrecomp()` with a free redshift and a fixed dispersion
(the pre-broadened table) against the exact path differs by 1.9e-2 at
the first pixel, median 2.6e-4 over the spectrum
(`smiles_bsti_kroupa_afe.h5`, [alpha/Fe] = 0 slab as a 3-D grid, delayed
SFH tau 1 Gyr, age 10 Gyr, log Z = -0.2, z = 0.021, sigma_v = 200
km/s, R = 2000, point resampling,
`wave_obs = linspace(4800, 5700, 450)`). It is confined to the blue end
of the observed range. Whether the cause is the wrap-around described
above or the table's own edge handling has not been established.
Measured against an independent brute-force reference, exact is off by
1.9e-2 / 1.4e-2 at the first / last pixel and the pre-broadened table by
under 3.1e-4 (#3500), so the 1.9e-2 is an error of the exact path:
point resampling convolves after sampling. A related contract gap with
resolution=None is #3501.

This context is reported, not re-verified on this checkout.

## Open work items

| Item | Question | Status on this checkout |
|---|---|---|
| 1 | pad-and-crop in the three FFT sites; a test on a spectrum with unequal ends against a direct convolution | Fixed by #2832; padding present in code, verified by run |
| 2 | note the convolve-first alternative on #2530 | Closed by #2530 |
| 3 | two-point deposit for unresolved lines; a gradient test in line position; measure the deposit-and-convolve path against the dense matrix | Open (reference) |
| 4 | per-pixel exact kernel as a test oracle for the 16-bin blend | Open (reference) |
| 5 | trace where wavelength grids lose float64 on the float32 path | Open (reference) |
| 6 | forward- versus reverse-mode gradient benchmark at D ≈ 10 | Open (reference) |
| Side finding | confirm/refute `predict_spectrum_via_precomp` LSF/σ_v gap and link to #1688 | Confirmed by reading; being measured |

## Related issues

- #2530 — the `auto` resampling mode, conserving on coarse pixels (item 2)
- #2565 — AGN lines convolved with the stellar kernel
- #2680, #2677 — line aliasing in `band_average`; window-LUT line fluxes off by 13 %
- #1682 — Gaussian LSF versus the true resolution on DESI (item 4)
- #1688, #1110 — `SpectrumPrecomp` posterior shift and speed-up (side finding)
- #1206, #1415, #1388 — float32 end to end (item 5)
- #1503 — reverse-mode overhead of the LUT gather (item 6)
- #508, #510 — GP noise covariance in the spectroscopy likelihood
- #1162 — coarse redshift pre-scan for free-z spectroscopic fits
- #3491, #3500, #3501 — table-path edge effect (side finding context)

## Verification of this study

Step 0 confirmed the issue is still open in substance on this checkout:

- Code read: padding (`pad_pixels`, `_resolve_pad`, `_lsf_sigma_bound_kms`)
  present in `apply_lsf`,
  `_apply_lsf_constant_r`, `_apply_lsf_variable_r` and `velocity_broaden`
  (`src/tengri/observation/spectrum.py`).
- Code read: `_LOG_UNIFORM_RTOL = 1e-6` and `_require_log_uniform_grid` in
  `src/tengri/observation/spectrum.py`; no `jacfwd`/`forward_mode` gradient path in
  `src/tengri/inference` beyond `curvature.py` and `preconditioning.py`.
- Code read: nebular line render integrates Gaussian cell fractions
  (`src/tengri/components/nebular/_shared.py:230`; `_FixedLineCells` at line 149).
- Run: `JAX_PLATFORMS=cpu .venv/bin/python` on a log-uniform 3600-9800 Å grid,
  f ∝ λ², R = 100 (σ = 2.17 px): `apply_lsf` agrees with a direct reflected-pad
  Gaussian convolution to 0.16 % at the first and last pixel and below 10⁻⁶ in the
  interior; output at /tmp/lsf_check.out.

Items 3-6 and the side finding were not re-run; their numbers are quoted from
issue #2712's triage session.