# SPDX-License-Identifier: BSD-3-Clause
"""Regression tests for subcell nebular-line placement (#3694)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular._shared import _nu_quadrature_weights, render_nebular_lines

pytestmark = pytest.mark.regression_bug

C = 2.99792458e18


@pytest.mark.parametrize("d,lam0", [(0.9, 5000.0), (10.0, 1640.0), (48.7, 5000.0)])
@pytest.mark.parametrize("frac", [0.1, 0.25, 0.5])
def test_subcell_line_conserves_area_and_frequency_moment(d, lam0, frac):
    wave = np.arange(lam0 - 60 * d, lam0 + 60 * d, d, dtype=np.float64)
    lam = wave[60] + frac * d
    sigma = 100.0
    result = np.asarray(
        render_nebular_lines(jnp.asarray([lam]), jnp.asarray([1.0]), jnp.asarray(wave), sigma)
    )
    cell_nu = np.asarray(_nu_quadrature_weights(jnp.asarray(wave)))
    s = sigma / 299792.458
    assert np.isclose(np.sum(result * cell_nu), 1.0, atol=1e-6)
    assert np.isclose(np.trapezoid(result, wave) * C / lam**2, 1.0, atol=1e-4)
    centroid = np.sum(result * cell_nu * C / wave) / np.sum(result * cell_nu)
    assert np.isclose(centroid, C / lam * np.exp(s**2 / 2), rtol=1e-8)
    assert np.isclose(np.trapezoid(result * C / wave**2, wave), 1.0, atol=3e-4)


@pytest.mark.parametrize("d,lam0", [(0.9, 5000.0), (10.0, 1640.0), (48.7, 5000.0)])
@pytest.mark.parametrize("sigma", (0.0, 100.0, 300.0))
def test_float32_matches_float64(d, lam0, sigma):
    """A float32 render matches the float64 render to round-off (#3694)."""
    wave = np.arange(lam0 - 60 * d, lam0 + 60 * d, d)
    lam = wave[60] + 0.3 * d

    def render(dtype):
        with jax.enable_x64(dtype == np.float64):
            w = jnp.asarray(wave, dtype=dtype)
            line = jnp.asarray([lam], dtype=dtype)
            lum = jnp.asarray([1.0], dtype=dtype)
            return np.asarray(render_nebular_lines(line, lum, w, sigma))

    f32 = render(np.float32)
    f64 = render(np.float64)
    peak = np.max(np.abs(f64))
    assert np.max(np.abs(f32 - f64)) / peak < 1e-3
    cell_nu32 = np.asarray(_nu_quadrature_weights(jnp.asarray(wave, dtype=np.float32)))
    cell_nu64 = np.asarray(_nu_quadrature_weights(jnp.asarray(wave, dtype=np.float64)))
    assert abs(float(np.sum(f32 * cell_nu32)) - 1.0) < 1e-6
    c32 = _frequency_centroid(f32, cell_nu32, wave.astype(np.float32))
    c64 = _frequency_centroid(f64, cell_nu64, wave)
    assert abs(c32 - c64) <= 1e-6 * abs(c64)


def _frequency_centroid(sed: np.ndarray, cell_nu: np.ndarray, wave: np.ndarray) -> float:
    """share-weighted mean frequency: sum(L cell_nu C/lambda) / sum(L cell_nu)."""
    return float(np.sum(sed * cell_nu * C / wave) / np.sum(sed * cell_nu))


def test_width_gradient_is_continuous():
    d, lam0 = 48.7, 5000.0
    wave = np.arange(lam0 - 60 * d, lam0 + 60 * d, d, dtype=np.float64)
    lam = wave[60] + 0.3 * d
    weights = jnp.asarray(_nu_quadrature_weights(jnp.asarray(wave)))[50:70]

    def g(sig):
        return jnp.sum(
            render_nebular_lines(jnp.asarray([lam]), jnp.asarray([1.0]), jnp.asarray(wave), sig)[
                50:70
            ]
            * weights
            * jnp.arange(20)
        )

    grad = jax.grad(g)
    for sig0 in (0.5 * d / lam0 * 299792.458, 300.0, 30.0):
        a, b = (
            abs(float(grad(sig0 + 1e-3 * sig0) - grad(sig0))),
            abs(float(grad(sig0 + 1e-2 * sig0) - grad(sig0))),
        )
        assert np.isfinite(a) and a != 0
        assert np.isfinite(b) and b != 0
        assert a / b < 0.3


def test_center_gradient_is_continuous_at_cell_boundaries():
    d, lam0 = 48.7, 5000.0
    wave = np.arange(lam0 - 60 * d, lam0 + 60 * d, d, dtype=np.float64)
    weights = jnp.asarray(_nu_quadrature_weights(jnp.asarray(wave)))[50:70]

    def g2(c):
        return jnp.sum(
            render_nebular_lines(jnp.asarray([c]), jnp.asarray([1.0]), jnp.asarray(wave), 100.0)[
                50:70
            ]
            * weights
            * jnp.arange(20)
        )

    grad = jax.grad(g2)
    mid = 2 * wave[60] * wave[61] / (wave[60] + wave[61])
    for c0 in (mid, wave[60]):
        a, b = abs(float(grad(c0 + 1e-5) - grad(c0))), abs(float(grad(c0 + 1e-4) - grad(c0)))
        assert np.isfinite(a) and a != 0
        assert np.isfinite(b) and b != 0
        assert a / b < 0.3
