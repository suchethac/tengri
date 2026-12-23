# What the spectroscopy path can take from ExoJAX

Design study of tengri's observation/spectroscopy path against
[ExoJAX](https://github.com/HajimeKawahara/exojax) (v2.6.1, commit
`82558a1f4`, 2026-09-17; about 35 000 lines under `src/exojax/`).
ExoJAX is differentiable spectral modeling of exoplanets, brown dwarfs
and M dwarfs in JAX (Kawahara et al. 2022, ApJS 258, 31;
Kawahara et al. 2025, ApJ 985, 263). The numerics for turning a
model spectrum into detector pixels are studied here to identify potential
improvements for tengri, referencing issue #2712.

## Open work items

**3. Narrow lines: two-point deposit and one convolution (open)**

**Deposit.** ExoJAX splits each line between its two neighboring
grid points with linear weights (`exojax/utils/indexing.py`), which
conserves flux and centroid and is differentiable in position.
tengri's current renderer (`src/tengri/components/nebular/_shared.py:render_nebular_lines`)
integrates a Gaussian in ln $\lambda$ over each cell, so the line center
enters through the normal-CDF arguments and is differentiable in position.

**Cost.** Reported in #2712, not re-measured here: tengri's dense render
costs 38.0 M gradient FLOPs for a (6185, 128) block, against 768 for the
search and scatter (`src/tengri/components/nebular/_shared.py`).
ExoJAX replaces the render with a deposit and a convolution:
O(n_lines + N log N).

**5. Keep wavelength grids in float64 at set-up (open)**

ExoJAX builds every grid as a float64 numpy array (`exojax/utils/grids.py`).
In tengri, `_is_log_uniform` accepts a grid if the spread of d ln $\lambda$
is within 10⁻⁶ of its mean (`src/tengri/observation/spectrum.py:_is_log_uniform`).
Reported in #2712, not re-measured here: a log-uniform grid that has
passed through float32 fails that by two to three orders of magnitude.
Such a grid is sent to the 16-FFT path, and `velocity_broaden` refuses
it via `_require_log_uniform_grid` (`src/tengri/observation/spectrum.py:_require_log_uniform_grid`).
Additionally, `_apply_lsf_variable_r` hard-codes `dtype=jnp.float64` for its
pixel index (`src/tengri/observation/spectrum.py:_apply_lsf_variable_r`).

**6. A forward-mode gradient option for low-dimensional fits (open)**

ExoJAX routinely runs NUTS with forward-mode differentiation.
tengri's default photometric fits are D = 7-12. Reported in #2712, not
re-measured here: reverse-mode overhead is 3.4-4.8× the forward pass.
tengri has no forward-mode gradient path for the MCMC backends (verified
by searching `src/tengri/inference` for `jacfwd` or `forward_mode`, which
only appear in `src/tengri/inference/curvature.py` and
`src/tengri/inference/preconditioning.py`).
