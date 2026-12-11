# SPDX-License-Identifier: BSD-3-Clause
"""A 1e46 erg/s AGN NLR stays finite in float32 through the composable blocks (#3761).

The NLR adapters took the disc luminosity as a linear erg/s value, and Q_H was
formed from it before the log-space line backends ran. ``1e46`` is past float32's
3.4e38 ceiling, so the SED was ``inf``/``nan``. The disc luminosity now enters as
``log10(L_disc / (erg/s))`` and Q_H is formed in log space.

The float32 arm draws its inputs in float64 first and evaluates under
``jax.enable_x64(False)``; the tolerance is the Gaussian-profile wing limit (#3760).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn import nlr_cloudy
from tengri.components.agn.blocks import nlr as nlr_blocks
from tengri.components.nebular import agn_nebular
from tengri.components.nebular.agn_nebular import SynthesizerNLRBackend
from tengri.utils.physics_constants import L_SUN
from tests.components.nebular.test_nlr_float32_log_qh import _synthetic_synthesizer_grid

pytestmark = pytest.mark.regression_bug

LOG_L_DISC_ERG = 46.0  # a luminous quasar disc, [log10(erg/s)]
# L_lambda [erg/s/A] of a 1e46 erg/s AGN is itself past float32, so the block
# arm uses a disc whose linear luminosity (1e41) overflows but whose L_lambda does not.
BLOCK_LOG_L_DISC_ERG = 41.0
AGN_LOG_LBOL = BLOCK_LOG_L_DISC_ERG - float(np.log10(L_SUN))  # [log10(L_sun)]
WAVE = np.linspace(4800.0, 6600.0, 400).astype(np.float32).astype(np.float64)  # exact in both

_BLOCKS = {
    "feltre": nlr_blocks.nlr_feltre_block,
    "cue": nlr_blocks.nlr_cue_block,
    "synthesizer": nlr_blocks.nlr_synthesizer_block,
}


@pytest.fixture
def synthetic_synthesizer(monkeypatch):
    monkeypatch.setattr(
        agn_nebular, "_load_synthesizer_nlr_grid", lambda _path: _synthetic_synthesizer_grid()
    )
    backend = SynthesizerNLRBackend("in-memory-synthetic-grid")
    monkeypatch.setattr(nlr_cloudy, "get_synthesizer_nlr_backend", lambda _path: backend)
    monkeypatch.setattr(nlr_blocks, "_resolve_synthesizer_grid", lambda _region: "x")


@pytest.mark.parametrize("name", sorted(_BLOCKS))
def test_luminous_nlr_block_float32_finite_and_matches_float64(name, synthetic_synthesizer):
    block = _BLOCKS[name]

    def lam(dtype):
        wave = jnp.asarray(WAVE, dtype=dtype)
        _, out = block(wave, jnp.asarray(AGN_LOG_LBOL, dtype=dtype), jnp.zeros((), dtype=dtype))
        return np.asarray(out, dtype=np.float64)

    ref = lam(jnp.float64)
    assert ref.max() > 0.0
    with jax.enable_x64(False):
        out = lam(jnp.float32)
    assert np.all(np.isfinite(out)), "float32 NLR L_lambda is non-finite"
    assert np.any(out != 0.0), "float32 NLR L_lambda flushed to zero"
    np.testing.assert_allclose(out, ref, rtol=5e-4, atol=1e-6 * ref.max())


def _adapter(name):
    if name == "feltre":
        return nlr_cloudy.compute_nlr_sed_feltre, {}
    if name == "cue":
        return nlr_cloudy.compute_nlr_sed_cue, {}
    return nlr_cloudy.compute_nlr_sed_synthesizer, {"grid_path": "x"}


@pytest.mark.parametrize("name", ["feltre", "cue", "synthesizer"])
def test_1e46_disc_adapter_float32_finite_and_matches_float64(name, synthetic_synthesizer):
    fn, kw = _adapter(name)

    def lnu(dtype):
        wave = jnp.asarray(WAVE, dtype=dtype)
        out = fn(wave, jnp.asarray(LOG_L_DISC_ERG, dtype=dtype), **kw)
        return np.asarray(out, dtype=np.float64)

    ref = lnu(jnp.float64)
    assert ref.max() > 0.0
    with jax.enable_x64(False):
        out = lnu(jnp.float32)
    assert np.all(np.isfinite(out)), "float32 NLR L_nu is non-finite"
    assert np.any(out != 0.0), "float32 NLR L_nu flushed to zero"
    np.testing.assert_allclose(out, ref, rtol=5e-4, atol=1e-6 * ref.max())
