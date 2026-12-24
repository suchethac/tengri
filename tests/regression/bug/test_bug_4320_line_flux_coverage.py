# SPDX-License-Identifier: BSD-3-Clause
"""Line fluxes and moments are NaN where the spectrum does not cover the line (#4320)."""

import jax
import jax.numpy as jnp
import pytest

from tengri.analysis.diagnostics.lines import compute_line_moments
from tengri.observation.line_measurement import (
    DESI_LINES,
    LineDef,
    measure_line_flux_jax,
    precompute_line_windows,
)
from tengri.utils.scale import log10_four_pi_dl2


@pytest.mark.regression_bug
def test_line_flux_coverage():
    # Halpha at z=0
    line = DESI_LINES[2]
    # Windows: blue (6505, 6535), red (6600, 6620), feature (6556, 6573)
    # Min: 6505, Max: 6620
    log10_4pi_dl2 = log10_four_pi_dl2(10.0)

    # Spectrum: flat continuum 1e28 + Gaussian line
    # We use a simple function to generate the spectrum on a grid
    def get_spectrum(wave):
        cont = jnp.full(wave.shape, 1e28)
        # Line: centroid 6564.61, sigma 1.0 A, amp 1e29
        line_flux = 1e29 * jnp.exp(-0.5 * ((wave - 6564.61) / 1.0) ** 2)
        return cont + line_flux

    # Case 1: Full coverage (4000-7000)
    wave_full = jnp.linspace(4000.0, 7000.0, 3001)
    sed_full = get_spectrum(wave_full)
    flux_full = measure_line_flux_jax(wave_full, sed_full, line, log10_4pi_dl2)
    assert jnp.isfinite(flux_full)
    assert flux_full > 0

    # Case 2: No coverage (3000-5000)
    wave_none = jnp.linspace(3000.0, 5000.0, 2001)
    sed_none = get_spectrum(wave_none)
    flux_none = measure_line_flux_jax(wave_none, sed_none, line, log10_4pi_dl2)
    assert jnp.isnan(flux_none)

    # Case 3: Blue side-band missing (6540-7000)
    # Blue window is (6505, 6535), so 6540 is too high.
    wave_no_blue = jnp.linspace(6540.0, 7000.0, 2601)
    sed_no_blue = get_spectrum(wave_no_blue)
    flux_no_blue = measure_line_flux_jax(wave_no_blue, sed_no_blue, line, log10_4pi_dl2)
    assert jnp.isnan(flux_no_blue)

    # Case 4: Feature cut (6600-7000)
    # Feature window is (6556, 6573)
    wave_no_feat = jnp.linspace(6600.0, 7000.0, 2001)
    sed_no_feat = get_spectrum(wave_no_feat)
    flux_no_feat = measure_line_flux_jax(wave_no_feat, sed_no_feat, line, log10_4pi_dl2)
    assert jnp.isnan(flux_no_feat)

    # Case 5: Grid starting exactly on lowest window edge (6505-7000)
    wave_edge = jnp.linspace(6505.0, 7000.0, 2996)
    sed_edge = get_spectrum(wave_edge)
    flux_edge = measure_line_flux_jax(wave_edge, sed_edge, line, log10_4pi_dl2)
    assert jnp.isfinite(flux_edge)

    # JIT check
    jit_measure = jax.jit(measure_line_flux_jax, static_argnums=(2,))
    assert jnp.isfinite(jit_measure(wave_full, sed_full, line, log10_4pi_dl2))
    assert jnp.isnan(jit_measure(wave_none, sed_none, line, log10_4pi_dl2))

    # Gradient check
    def grad_fn(sed):
        return measure_line_flux_jax(wave_full, sed, line, log10_4pi_dl2)

    grad_val = jax.grad(grad_fn)(sed_full)
    assert jnp.all(jnp.isfinite(grad_val))
    assert jnp.any(grad_val != 0)

    def grad_fn_none(sed):
        return measure_line_flux_jax(wave_none, sed, line, log10_4pi_dl2)

    grad_none = jax.grad(grad_fn_none)(sed_none)
    # grad-assert: finite-only — NaN output has zero gradient (from jnp.where)
    assert jnp.all(jnp.isfinite(grad_none))
    assert jnp.all(grad_none == 0)


@pytest.mark.regression_bug
def test_precompute_line_windows_coverage():
    # SSP grid: 3000-7000
    ssp_wave = jnp.linspace(3000.0, 7000.0, 4001)
    ssp_flux = jnp.ones((1, 1, 4001))

    # Halpha: (6505, 6535), (6600, 6620), (6556, 6573)
    line_ok = DESI_LINES[2]
    # Passes when covered
    precompute_line_windows(ssp_wave, ssp_flux, (line_ok,))

    # Line off grid: (2000, 2100)
    line_bad = LineDef("BadLine", 2050.0, ((2000.0, 2050.0), (2100.0, 2150.0)), (2050.0, 2060.0))
    with pytest.raises(ValueError, match="line 'BadLine' needs the window"):
        precompute_line_windows(ssp_wave, ssp_flux, (line_bad,))


@pytest.mark.regression_bug
def test_compute_line_moments_coverage():
    # Observed grid: 4000-5000
    wave_obs = jnp.linspace(4000.0, 5000.0, 1001)
    flux_res = jnp.zeros(1001)
    ivar = jnp.ones(1001)
    sigma_kms = 100.0

    # Line center at 4500 (on grid)
    v, s = compute_line_moments(wave_obs, flux_res, ivar, 4500.0, sigma_kms)
    assert jnp.isfinite(v)
    assert jnp.isfinite(s)

    # Line center at 6000 (off grid)
    v, s = compute_line_moments(wave_obs, flux_res, ivar, 6000.0, sigma_kms)
    assert jnp.isnan(v)
    assert jnp.isnan(s)
