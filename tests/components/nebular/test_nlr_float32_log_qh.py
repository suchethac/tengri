# SPDX-License-Identifier: BSD-3-Clause
"""Feltre and Synthesizer NLR line luminosities stay finite in float32 at Q_H ~ 1e53 (#3626).

The line luminosity is ``ratio * 10**logHB * 10**log_qh * (1 - fesc) / L_sun``.
At ``log_qh = 53`` the ``10**log_qh`` factor alone is above the float32 maximum,
so the product overflows to ``inf`` and its gradient to NaN. The fix keeps the
sum in log10 and takes a single power at the end. The conservation law is
``L_line = (line / H_beta) * L_Hbeta * (1 - fesc)``, with ``L_Hbeta = Q_H``
scaled by its tabulated log10 ratio.

Every gradient assertion checks finite AND nonzero (check_gradient_assertions).
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tengri.components.nebular.agn_nebular import FeltreNLRBackend, SynthesizerNLRBackend

pytestmark = pytest.mark.regression_bug

LOG_QH = 53.0
REL_TOL = 1e-4
ABS_TOL = 1e-30
FESC_VALUES = [0.0, 0.5, 1.0]
FESC_GRADIENT = [0.0, 0.5]

_SYNTH_NLR = (
    Path(__file__).resolve().parents[3] / "data" / "synthesizer_grids" / "test_grid_agn-nlr.hdf5"
)


@pytest.fixture(scope="module")
def feltre_backend():
    return FeltreNLRBackend()


@pytest.fixture(scope="module")
def synthesizer_backend():
    if not _SYNTH_NLR.exists():
        pytest.skip(f"Synthesizer NLR test grid not found at {_SYNTH_NLR}")
    return SynthesizerNLRBackend(str(_SYNTH_NLR))


def _lines_f64(backend, fesc):
    _, lum = backend.predict_agn_nlr_lines(log_qh=LOG_QH, neb_fesc=fesc)
    return np.asarray(lum, dtype=np.float64)


def _lines_f32(backend, fesc):
    with jax.enable_x64(False):
        _, lum = backend.predict_agn_nlr_lines(log_qh=jnp.float32(LOG_QH), neb_fesc=fesc)
        return np.asarray(lum, dtype=np.float64)


def _grad_f32(backend, fesc):
    def total_line_lum(log_qh):
        _, lum = backend.predict_agn_nlr_lines(log_qh=log_qh, neb_fesc=fesc)
        return jnp.sum(lum)

    with jax.enable_x64(False):
        return float(jax.grad(total_line_lum)(jnp.float32(LOG_QH)))


@pytest.mark.parametrize("fesc", FESC_VALUES)
def test_feltre_nlr_lines_float32_finite_and_match_float64(feltre_backend, fesc):
    l32 = _lines_f32(feltre_backend, fesc)
    assert np.all(np.isfinite(l32)), f"float32 Feltre NLR lines non-finite: {l32}"
    assert_allclose(l32, _lines_f64(feltre_backend, fesc), rtol=REL_TOL, atol=ABS_TOL)


@pytest.mark.parametrize("fesc", FESC_GRADIENT)
def test_feltre_nlr_lines_gradient_wrt_log_qh_finite_and_nonzero(feltre_backend, fesc):
    g = _grad_f32(feltre_backend, fesc)
    assert np.isfinite(g), f"d(sum NLR lines)/d log_qh non-finite: {g}"
    assert g != 0.0, "d(sum NLR lines)/d log_qh is exactly zero"


@pytest.mark.parametrize("fesc", FESC_VALUES)
def test_synthesizer_nlr_lines_float32_finite_and_match_float64(synthesizer_backend, fesc):
    l32 = _lines_f32(synthesizer_backend, fesc)
    assert np.all(np.isfinite(l32)), f"float32 Synthesizer NLR lines non-finite: {l32}"
    assert_allclose(l32, _lines_f64(synthesizer_backend, fesc), rtol=REL_TOL, atol=ABS_TOL)


@pytest.mark.parametrize("fesc", FESC_GRADIENT)
def test_synthesizer_nlr_lines_gradient_wrt_log_qh_finite_and_nonzero(synthesizer_backend, fesc):
    g = _grad_f32(synthesizer_backend, fesc)
    assert np.isfinite(g), f"d(sum NLR lines)/d log_qh non-finite: {g}"
    assert g != 0.0, "d(sum NLR lines)/d log_qh is exactly zero"
