# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for issue #4318: a break or EW index measured on a grid
that does not fully cover its windows must return NaN, not a normal-looking
number (HdA 38.76 A, Dn4000 0.0 or 1e59).

Windows are checked against [wave[0], wave[-1]] with edges inclusive; partly
covered windows are NaN too. Composites propagate component NaN; slope indices
are unchanged. The flux gradient stays finite in both cases.

https://github.com/suchethac/tengri/issues/4318
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.observation.spectral_indices import (
    STANDARD_INDICES,
    measure_index_jax,
    precompute_index_windows,
)
from tengri.utils.sed_quantities import compute_dn4000
from tests._jit_parity import assert_jit_matches_eager

pytestmark = pytest.mark.regression_bug

OFF_GRID = (5600.0, 10000.0)  # every break/EW window of the catalog lies below it
ON_GRID = (3000.0, 10000.0)  # covers every break/EW window of the catalog


def _break_ew_indices():
    """All atomic break/EW entries of the standard catalog (not a typed list)."""
    return [idx for idx in STANDARD_INDICES.values() if idx.index_type in ("break", "EW")]


def _windows(idx):
    """Every continuum and, for EW, the feature window of an index."""
    windows = list(idx.continuum)
    if idx.index_type == "EW":
        windows.append(idx.feature)
    return windows


def _covered_host(wave, idx):
    """Host-side mirror of the coverage rule: every window inside [wave[0], wave[-1]]."""
    lo, hi = float(wave[0]), float(wave[-1])
    return all(lo <= wlo and whi <= hi for wlo, whi in _windows(idx))


# ── (a) + (b): uncovered grid → NaN for every break/EW index whose windows miss it ──


def test_uncovered_set_is_expected_and_non_empty():
    """The NaN set on the 5600-10000 A grid is the window-derived set, non-empty."""
    wave = jnp.linspace(OFF_GRID[0], OFF_GRID[1], 400)
    flux = jnp.ones_like(wave)
    expected_nan = []
    for idx in _break_ew_indices():
        val = float(measure_index_jax(wave, flux, idx))
        if not _covered_host(wave, idx):
            assert jnp.isnan(val), f"{idx.name}: {val} is not NaN on an uncovered grid"
            expected_nan.append(idx.name)
        else:
            assert jnp.isfinite(val), f"{idx.name}: {val} is not finite though covered"
    assert expected_nan, "no index is uncovered on the 5600-10000 A grid"


def test_covered_grid_is_finite():
    """On 3000-10000 A every break/EW index is finite; flat f_nu gives Dn4000 = 1."""
    wave = jnp.linspace(ON_GRID[0], ON_GRID[1], 1000)
    flux = jnp.ones_like(wave)
    for idx in _break_ew_indices():
        assert jnp.isfinite(float(measure_index_jax(wave, flux, idx))), idx.name
    dn4000 = STANDARD_INDICES["Dn4000"]
    np.testing.assert_allclose(float(measure_index_jax(wave, flux, dn4000)), 1.0, rtol=1e-12)


# ── (c): partly covered vs edge-inclusive ──


def test_partly_covered_dn4000_is_nan():
    """A grid starting inside the Dn4000 blue window leaves it uncovered → NaN."""
    wave = jnp.linspace(3900.0, 10000.0, 500)
    flux = jnp.ones_like(wave)
    assert jnp.isnan(float(measure_index_jax(wave, flux, STANDARD_INDICES["Dn4000"])))


def test_edge_inclusive_dn4000_is_finite():
    """A grid starting exactly at the Dn4000 blue window's lower edge covers it."""
    blue_lo = STANDARD_INDICES["Dn4000"].continuum[0][0]
    wave = jnp.linspace(blue_lo, 10000.0, 500)
    flux = jnp.ones_like(wave)
    assert jnp.isfinite(float(measure_index_jax(wave, flux, STANDARD_INDICES["Dn4000"])))


# ── (d): same under jit ──


def test_jit_uncovered_is_nan():
    wave = jnp.linspace(OFF_GRID[0], OFF_GRID[1], 400)
    flux = jnp.ones_like(wave)
    idx = STANDARD_INDICES["HdA"]

    @jax.jit
    def measured(f):
        return measure_index_jax(wave, f, idx)

    assert jnp.isnan(float(measured(flux)))


def test_jit_covered_is_finite():
    wave = jnp.linspace(ON_GRID[0], ON_GRID[1], 400)
    flux = jnp.ones_like(wave)
    idx = STANDARD_INDICES["Dn4000"]

    def measured(f):
        return measure_index_jax(wave, f, idx)

    assert jnp.isfinite(float(assert_jit_matches_eager(measured, flux)))


# ── (e): flux gradient finite off-grid and finite + non-zero on-grid ──


def test_gradient_finite_off_grid():
    """Off-grid the value is NaN but d(value)/d(flux) is finite (zero)."""
    wave = jnp.linspace(OFF_GRID[0], OFF_GRID[1], 400)
    flux = jnp.ones_like(wave)
    idx = STANDARD_INDICES["HdA"]

    def loss(f):
        return measure_index_jax(wave, f, idx)

    grad = jax.grad(loss)(flux)
    # grad-assert: finite-only — the NaN branch is constant, so the gradient is exactly zero
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.isnan(float(loss(flux)))


def test_gradient_finite_and_nonzero_on_grid():
    """On-grid the gradient is finite and has at least one non-zero entry."""
    wave = jnp.linspace(ON_GRID[0], ON_GRID[1], 1000)
    flux = jnp.ones_like(wave)
    idx = STANDARD_INDICES["HdA"]

    def loss(f):
        return measure_index_jax(wave, f, idx)

    grad = jax.grad(loss)(flux)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.any(grad != 0.0), "gradient is identically zero on a covered grid"


# ── (f): agreement with compute_dn4000 on NaN-ness ──


def test_matches_compute_dn4000_nan_ness_off_grid():
    """compute_dn4000 is NaN on the 5600-10000 A grid, as measure_index_jax is."""
    wave = jnp.linspace(OFF_GRID[0], OFF_GRID[1], 400)
    sed = jnp.ones_like(wave)
    idx = STANDARD_INDICES["Dn4000"]
    got = float(measure_index_jax(wave, sed, idx))
    ref = float(compute_dn4000(sed, wave))
    assert jnp.isnan(got) and jnp.isnan(ref), f"{got} vs {ref}"


# ── (g): precompute raises for an uncovered window ──


def test_precompute_raises_for_uncovered_window():
    """precompute_index_windows raises ValueError naming the index and window."""
    wave = jnp.linspace(OFF_GRID[0], OFF_GRID[1], 50)
    ssp_flux = jnp.ones((2, 3, 50))
    with pytest.raises(ValueError, match="Dn4000"):
        precompute_index_windows(wave, ssp_flux, [STANDARD_INDICES["Dn4000"]])


def test_precompute_ok_when_windows_covered():
    wave = jnp.linspace(ON_GRID[0], ON_GRID[1], 100)
    ssp_flux = jnp.ones((2, 3, 100))
    pc = precompute_index_windows(wave, ssp_flux, [STANDARD_INDICES["Dn4000"]])
    assert pc.window_integrals.shape[-1] == 2
