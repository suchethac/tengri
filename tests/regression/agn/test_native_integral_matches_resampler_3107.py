# SPDX-License-Identifier: BSD-3-Clause
"""Regression: the native frequency integral is the integral of the resampled template (#3107).

``native_bolometric_nu`` normalizes a template on its own nodes; the resampler then evaluates
the same template on the caller's grid. On a segment with a non-positive endpoint the resampler
interpolates linearly in flux against ln(wavelength), so the normalization must integrate that
interpolant there, not a chord in wavelength. A dense integral of the resampled template is
the reference.

Data-free; runs in CI.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.regression_bug

from tengri.components.agn._template_grid import native_bolometric_nu, native_bolometric_nu_np
from tengri.utils.grid_interp import resample_template
from tengri.utils.physics_constants import C_AA

_N_DENSE = 400_001
_RTOL = 1e-6


def _wave():
    """Coarse log grid (2 nodes per decade over six decades) on which a chord is far off."""
    return np.geomspace(100.0, 1.0e8, 13)


def _template(zero_index: int | None) -> np.ndarray:
    """Power-law template with an optional zero node (``None`` keeps every node positive)."""
    wave = _wave()
    lnu = 1.0e3 * (wave / wave[1]) ** -0.7
    lnu[0] = 1.0e3 * (wave[0] / wave[1]) ** -0.7
    if zero_index is not None:
        lnu[zero_index] = 0.0
    return lnu


def _dense_integral(template: np.ndarray, wave: np.ndarray) -> float:
    """Frequency integral of ``resample_template``'s output on a fine log grid."""
    lam = np.geomspace(wave[0], wave[-1], _N_DENSE)
    sed = np.asarray(resample_template(jnp.asarray(lam), jnp.asarray(wave), jnp.asarray(template)))
    integrand = sed * C_AA / lam**2
    return float(0.5 * np.sum((integrand[1:] + integrand[:-1]) * np.diff(lam)))


@pytest.mark.parametrize("zero_index", [0, 5], ids=["zero-first-node", "zero-interior-node"])
def test_native_integral_matches_resampled_template_with_zero_node(zero_index):
    wave = _wave()
    template = _template(zero_index)
    native = float(native_bolometric_nu(jnp.asarray(template), jnp.asarray(wave), floor=0.0))
    assert native == pytest.approx(_dense_integral(template, wave), rel=_RTOL)


def test_native_integral_matches_resampled_template_all_positive():
    wave = _wave()
    template = _template(None)
    native = float(native_bolometric_nu(jnp.asarray(template), jnp.asarray(wave), floor=0.0))
    assert native == pytest.approx(_dense_integral(template, wave), rel=_RTOL)


@pytest.mark.parametrize("zero_index", [0, 5], ids=["zero-first-node", "zero-interior-node"])
def test_numpy_twin_is_identical_with_zero_node(zero_index):
    wave = _wave()
    template = _template(zero_index)
    jax_value = float(native_bolometric_nu(jnp.asarray(template), jnp.asarray(wave), floor=0.0))
    assert native_bolometric_nu_np(template, wave, floor=0.0) == pytest.approx(
        jax_value, rel=1e-12
    )
