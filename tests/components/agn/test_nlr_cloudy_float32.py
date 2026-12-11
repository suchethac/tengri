# SPDX-License-Identifier: BSD-3-Clause
"""NLR/BLR line SEDs of a luminous AGN stay finite in float32 (#3626).

The backends return line luminosities as log10(L_sun). The adapters used to
multiply linear L_sun values by L_sun in erg/s, which overflows float32 above
~9e4 L_sun; a luminous AGN line is ~1e8 L_sun. The callers now combine in
log space (``utils/scale.py``), so float32 matches float64.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn import nlr_cloudy
from tengri.components.nebular.agn_nebular import (
    FeltreNLRBackend,
    SynthesizerBLRBackend,
    SynthesizerNLRBackend,
)
from tests.components.nebular.test_nlr_float32_log_qh import _synthetic_synthesizer_grid

pytestmark = pytest.mark.regression_bug

L_DISC = 46.0  # log10(erg/s): far past the linear float32 ceiling (1e38)
LOG_QH = 53.0  # luminous AGN: lines of ~1e7 L_sun
WAVE = np.linspace(4800.0, 6600.0, 400).astype(np.float32).astype(np.float64)  # exact in both


@pytest.fixture(scope="module")
def synthesizer_backend():
    from tengri.components.nebular import agn_nebular

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            agn_nebular, "_load_synthesizer_nlr_grid", lambda _path: _synthetic_synthesizer_grid()
        )
        return (
            SynthesizerNLRBackend("in-memory-synthetic-grid"),
            SynthesizerBLRBackend("in-memory-synthetic-grid"),
        )


@pytest.fixture(params=["feltre", "synthesizer_nlr", "synthesizer_blr"])
def case(request, monkeypatch, synthesizer_backend):
    if request.param == "feltre":
        monkeypatch.setattr(
            nlr_cloudy, "get_feltre_backend", lambda grid_path=None: FeltreNLRBackend()
        )
        return nlr_cloudy.compute_nlr_sed_feltre, {}
    if request.param == "synthesizer_nlr":
        monkeypatch.setattr(
            nlr_cloudy, "get_synthesizer_nlr_backend", lambda grid_path: synthesizer_backend[0]
        )
        return nlr_cloudy.compute_nlr_sed_synthesizer, {"grid_path": "x", "use_grid_qh": False}
    monkeypatch.setattr(
        nlr_cloudy, "get_synthesizer_blr_backend", lambda grid_path: synthesizer_backend[1]
    )
    return nlr_cloudy.compute_blr_sed_synthesizer, {"grid_path": "x", "use_grid_qh": False}


@pytest.mark.parametrize("backend_name", ["feltre", "synthesizer_nlr", "synthesizer_blr"])
def test_luminous_lines_lnu_float32_finite_and_matches_float64(backend_name, synthesizer_backend):
    """Lines above 1e5 L_sun convolve to a finite float32 L_nu that matches float64."""
    backend = {
        "feltre": FeltreNLRBackend(),
        "synthesizer_nlr": synthesizer_backend[0],
        "synthesizer_blr": synthesizer_backend[1],
    }[backend_name]

    def lnu(dtype):
        w, log_lum = backend.predict_agn_nlr_lines(log_qh=jnp.asarray(LOG_QH, dtype=dtype))
        assert float(jnp.max(log_lum)) > 5.0, "fixture lines must exceed 1e5 L_sun"
        wave = jnp.asarray(WAVE, dtype=dtype)
        return np.asarray(nlr_cloudy._lines_to_lnu(wave, w, log_lum, 500.0), dtype=np.float64)

    ref = lnu(jnp.float64)
    with jax.enable_x64(False):
        out = lnu(jnp.float32)
    assert np.all(np.isfinite(out)), "float32 L_nu is non-finite"
    np.testing.assert_allclose(out, ref, rtol=5e-4, atol=1e-6 * ref.max())


def test_float64_lnu_equals_linear_sum_of_lines(synthesizer_backend):
    """In float64 the log-space result is the plain ``sum(L_sun * L_i * profile_i)``."""
    from tengri.components.agn._phys import gaussian_line_profile
    from tengri.utils.physics_constants import L_SUN

    w, log_lum = synthesizer_backend[0].predict_agn_nlr_lines(log_qh=LOG_QH)
    wave = jnp.asarray(WAVE)
    expected = sum(
        10.0 ** log_lum[i] * L_SUN * gaussian_line_profile(wave, w[i], 500.0)
        for i in range(len(w))
    )
    got = nlr_cloudy._lines_to_lnu(wave, w, log_lum, 500.0)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_covering_fraction_zero_gives_zero_lnu(case):
    fn, kw = case
    if fn is nlr_cloudy.compute_nlr_sed_feltre:
        pytest.skip("Feltre scales Q_H, not the lines, by the covering fraction")
    out = np.asarray(fn(jnp.asarray(WAVE), L_DISC, covering_fraction=0.0, **kw))
    assert np.all(out == 0.0)
