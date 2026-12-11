# SPDX-License-Identifier: BSD-3-Clause
"""Feltre and Synthesizer NLR line luminosities stay finite in float32 at Q_H ~ 1e53 (#3626).

The line luminosity is ``ratio * 10**logHB * 10**log_qh * (1 - fesc) / L_sun``.
At ``log_qh = 53`` the ``10**log_qh`` factor alone is above the float32 maximum,
so the product overflows to ``inf`` and its gradient to NaN. The backends return
the sum in log10 [log10(L_sun)] and never form the power; ``fesc = 1`` is
``-inf``, an exact zero. The conservation law is
``L_line = (line / H_beta) * L_Hbeta * (1 - fesc)``, with ``L_Hbeta = Q_H``
scaled by its tabulated log10 ratio.

Every gradient assertion checks finite AND nonzero (check_gradient_assertions).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tengri.components.nebular import agn_nebular
from tengri.components.nebular.agn_nebular import (
    FeltreNLRBackend,
    SynthesizerGridData,
    SynthesizerNLRBackend,
)

pytestmark = pytest.mark.regression_bug

LOG_QH = 53.0
REL_TOL = 1e-4
ABS_TOL = 1e-30
FESC_VALUES = [0.0, 0.5, 1.0]
FESC_GRADIENT = [0.0, 0.5]

N_NODES = 3
SYNTH_LOG_LINE_PER_QH = -46.0  # Hbeta-like L_line / Q_H, log10(L_sun s / photon) ~ -45.9


def _synthetic_synthesizer_grid() -> SynthesizerGridData:
    """Tiny in-memory Synthesizer grid in the loader's layout (no HDF5 file)."""
    shape = (N_NODES,) * 6
    idx = np.indices(shape).sum(axis=0)[..., None]
    n_lines = 3
    log_line = SYNTH_LOG_LINE_PER_QH + 0.5 * idx + 0.2 * np.arange(n_lines)

    def axis(lo, hi):
        return jnp.linspace(lo, hi, N_NODES)

    return SynthesizerGridData(
        mass_axis=axis(7.0, 9.0),
        eddington_axis=axis(-1.0, 0.0),
        cosine_axis=axis(0.0, 1.0),
        metallicity_axis=axis(-1.0, 1.0),
        logU_axis=axis(-3.0, 0.0),
        logn_axis=axis(2.0, 6.0),
        line_wavelengths_aa=jnp.array([4861.0, 5007.0, 6563.0]),
        log_line_per_qh=jnp.asarray(log_line),
        log_qh_specific=jnp.zeros(shape),
        log_line_per_lbol=jnp.zeros((*shape, n_lines)),
        line_ids={},
        spectra_wavelengths_aa=None,
        nebular_per_lbol=None,
    )


@pytest.fixture(scope="module")
def feltre_backend():
    return FeltreNLRBackend()


@pytest.fixture(scope="module")
def synthesizer_backend():
    # The loader is swapped for an in-memory grid so no data file is needed.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            agn_nebular, "_load_synthesizer_nlr_grid", lambda _path: _synthetic_synthesizer_grid()
        )
        return SynthesizerNLRBackend("in-memory-synthetic-grid")


def _lines_f64(backend, fesc):
    _, lum = backend.predict_agn_nlr_lines(log_qh=LOG_QH, neb_fesc=fesc)
    return np.asarray(lum, dtype=np.float64)


def _no_nan_or_plus_inf(x):
    return not (np.any(np.isnan(x)) or np.any(np.isposinf(x)))


def _lines_f32(backend, fesc):
    with jax.enable_x64(False):
        _, lum = backend.predict_agn_nlr_lines(log_qh=jnp.float32(LOG_QH), neb_fesc=fesc)
        return np.asarray(lum, dtype=np.float64)


def _grad_f32(backend, fesc):
    def total_line_lum(log_qh):
        _, lum = backend.predict_agn_nlr_lines(log_qh=log_qh, neb_fesc=fesc)
        return jnp.sum(lum)  # log10(L_sun): d/d log_qh = n_lines

    with jax.enable_x64(False):
        return float(jax.grad(total_line_lum)(jnp.float32(LOG_QH)))


@pytest.mark.parametrize("fesc", FESC_VALUES)
def test_feltre_nlr_lines_float32_finite_and_match_float64(feltre_backend, fesc):
    l32 = _lines_f32(feltre_backend, fesc)
    assert _no_nan_or_plus_inf(l32), f"float32 Feltre NLR lines not usable: {l32}"
    assert_allclose(l32, _lines_f64(feltre_backend, fesc), rtol=REL_TOL, atol=ABS_TOL)


@pytest.mark.parametrize("fesc", FESC_GRADIENT)
def test_feltre_nlr_lines_gradient_wrt_log_qh_finite_and_nonzero(feltre_backend, fesc):
    g = _grad_f32(feltre_backend, fesc)
    assert np.isfinite(g), f"d(sum NLR lines)/d log_qh non-finite: {g}"
    assert g != 0.0, "d(sum NLR lines)/d log_qh is exactly zero"


@pytest.mark.parametrize("fesc", FESC_VALUES)
def test_synthesizer_nlr_lines_float32_finite_and_match_float64(synthesizer_backend, fesc):
    l32 = _lines_f32(synthesizer_backend, fesc)
    assert _no_nan_or_plus_inf(l32), f"float32 Synthesizer NLR lines not usable: {l32}"
    assert_allclose(l32, _lines_f64(synthesizer_backend, fesc), rtol=REL_TOL, atol=ABS_TOL)


@pytest.mark.parametrize("fesc", FESC_GRADIENT)
def test_synthesizer_nlr_lines_gradient_wrt_log_qh_finite_and_nonzero(synthesizer_backend, fesc):
    g = _grad_f32(synthesizer_backend, fesc)
    assert np.isfinite(g), f"d(sum NLR lines)/d log_qh non-finite: {g}"
    assert g != 0.0, "d(sum NLR lines)/d log_qh is exactly zero"
