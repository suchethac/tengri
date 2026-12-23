# SPDX-License-Identifier: BSD-3-Clause
"""A spectral diagnostic without the flux or coverage it needs is NaN, not a number (#4353)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.analysis.diagnostics.spectral import dn4000, equivalent_width, irx, uv_slope_beta
from tengri.utils.break_windows import DN4000_BLUE_AA, DN4000_RED_AA
from tengri.utils.sed_quantities import (
    compute_balmer_break,
    compute_dn4000,
    compute_uv_slope_beta,
)

pytestmark = pytest.mark.contract

HALPHA_AA = 6564.61


def _power_law(lo, hi, amplitude=1e30):
    """F_nu proportional to lambda."""
    wave = jnp.linspace(lo, hi, 4001)
    return wave, amplitude * wave / 4000.0


DIAGNOSTICS = {
    "dn4000": dn4000,
    "uv_slope_beta": uv_slope_beta,
    "equivalent_width": lambda w, f: equivalent_width(w, f, HALPHA_AA),
    "compute_dn4000": lambda w, f: compute_dn4000(f, w),
    "compute_balmer_break": lambda w, f: compute_balmer_break(f, w),
    "compute_uv_slope_beta": lambda w, f: compute_uv_slope_beta(f, w),
}


@pytest.mark.parametrize("name", DIAGNOSTICS)
def test_zero_spectrum_is_nan(name):
    wave = jnp.linspace(1000.0, 9000.0, 4001)
    assert jnp.isnan(DIAGNOSTICS[name](wave, jnp.zeros_like(wave)))


@pytest.mark.parametrize("name", DIAGNOSTICS)
def test_uncovered_spectrum_is_nan(name):
    assert jnp.isnan(DIAGNOSTICS[name](*_power_law(7000.0, 9000.0)))


@pytest.mark.parametrize(
    ("name", "lo", "hi"),
    [
        ("dn4000", 3900.0, 9000.0),
        ("dn4000", 3000.0, 4050.0),
        ("equivalent_width", HALPHA_AA, 9000.0),
        ("equivalent_width", 3000.0, HALPHA_AA),
        ("equivalent_width", HALPHA_AA - 20.0, HALPHA_AA + 20.0),
    ],
)
def test_partly_covered_window_is_nan(name, lo, hi):
    assert jnp.isnan(DIAGNOSTICS[name](*_power_law(lo, hi)))


def test_uv_slope_with_a_nonpositive_pixel_is_nan():
    wave, flux = _power_law(1200.0, 2700.0)
    inside = int(jnp.argmin(jnp.abs(wave - 1450.0)))
    assert jnp.isnan(uv_slope_beta(wave, flux.at[inside].set(0.0)))
    outside = int(jnp.argmin(jnp.abs(wave - 2000.0)))
    assert jnp.isfinite(uv_slope_beta(wave, flux.at[outside].set(0.0)))


@pytest.mark.parametrize("amplitude", [1e30, 1.0, 1e-31])
def test_covered_spectrum_keeps_its_value(amplitude):
    """Closed forms for F_nu proportional to lambda: slope -1, band ratio of band centers."""
    wave, flux = _power_law(1000.0, 9000.0, amplitude)
    np.testing.assert_allclose(uv_slope_beta(wave, flux), -1.0, atol=1e-9)
    np.testing.assert_allclose(
        dn4000(wave, flux), sum(DN4000_RED_AA) / sum(DN4000_BLUE_AA), rtol=1e-9
    )
    # F_lambda ~ 1/lambda is smooth, so the width is a small fraction of the 40 A window.
    assert abs(float(equivalent_width(wave, flux, HALPHA_AA))) < 0.01


@pytest.mark.parametrize(("l_dust", "l_fuv"), [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0), (-1.0, 1.0)])
def test_irx_of_a_nonpositive_luminosity_is_nan(l_dust, l_fuv):
    assert jnp.isnan(irx(l_dust, l_fuv))


@pytest.mark.parametrize("name", DIAGNOSTICS)
def test_gradient_is_finite_on_a_covered_spectrum(name):
    wave, flux = _power_law(1000.0, 9000.0, 1.0)
    grad = jax.grad(lambda f: DIAGNOSTICS[name](wave, f))(flux)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.any(grad != 0.0)
