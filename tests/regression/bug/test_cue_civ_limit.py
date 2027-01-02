# SPDX-License-Identifier: BSD-3-Clause
"""Cue's C IV 1548, 1551 lines stay below a fixed multiple of H-beta (#4613).

For soft ionizing spectra Cue's C IV luminosity jumps by more than 40 dex over a small
step in ``logU``, and the network overshoots at the jump by up to many dex. That made the
FUV flux of some models too bright by up to a factor of 1e4.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, Observation, Photometry, SEDModel, load_ssp_data
from tengri.components.nebular import cue
from tengri.components.nebular._balmer_series import HBETA_VACUUM_AA

pytestmark = pytest.mark.regression_bug

_DATA = Path(os.environ.get("TENGRI_DATA_DIR", "data"))
_WEIGHTS = _DATA / "cue_weights.npz"
_SSP = _DATA / "fsps_prsc_miles_chabrier.h5"

#: Ionizing shape (four slopes, three log luminosity ratios) of a 56 Myr population on the
#: MIST/C3K grid, and the shape of a young starburst (Cue's own default).
_SOFT = (39.1, 29.6, 14.0, 8.0, 6.7, 1.9, 2.2)
_HARD = (19.7, 5.3, 1.6, 0.6, 3.9, 0.01, 0.2)
_LOG_Z_GAS = -0.9
_LOG_QION = 49.1
_LOG_U_SWEEP = np.linspace(-2.2, -1.2, 41)


@pytest.fixture(scope="module")
def weights():
    if not _WEIGHTS.exists():
        pytest.skip("Cue weights not available")
    return cue.load_cue_weights(str(_WEIGHTS))


def _log_lines(weights, shape, log_u):
    """log10 luminosity [Lsun] of every line, with the line wavelengths [Angstrom]."""
    params = cue._prepare_nn_params(*shape, log_u, 2.0, _LOG_Z_GAS, 0.0, 0.0)
    log_q = cue._logq_from_logu(log_u, 2.0)
    wave, lum = cue.predict_all_lines(params, weights, log_q, jnp.asarray(_LOG_QION))
    return np.asarray(wave), jnp.log10(lum)


def _is_civ(wave):
    return np.abs(wave - 1549.5) < 3.0


def _hbeta(wave):
    return int(np.argmin(np.abs(wave - HBETA_VACUUM_AA)))


def _sweep(weights, shape):
    wave, _ = _log_lines(weights, shape, jnp.asarray(-2.0))
    logs = jax.vmap(lambda u: _log_lines(weights, shape, u)[1])(jnp.asarray(_LOG_U_SWEEP))
    return wave, np.asarray(logs)


def test_civ_overshoot_is_cut_and_every_other_line_is_unchanged(weights, monkeypatch):
    """The limit binds at the jump, holds everywhere, and moves nothing but C IV."""
    wave, limited = _sweep(weights, _SOFT)
    monkeypatch.setattr(cue, "CUE_MAX_CIV_TO_HBETA", math.inf)
    _, network = _sweep(weights, _SOFT)

    civ, hbeta = _is_civ(wave), _hbeta(wave)
    assert civ.sum() == 2
    ratio_network = network[:, civ] - network[:, [hbeta]]
    ratio = limited[:, civ] - limited[:, [hbeta]]
    log_max = math.log10(20.0)
    assert ratio_network.max() > log_max + 1.0, "the sweep no longer reaches the overshoot"
    assert ratio.max() <= log_max + 1e-5
    np.testing.assert_array_equal(limited[:, ~civ], network[:, ~civ])
    below = ratio_network < log_max - 1e-5
    assert below.any()
    np.testing.assert_array_equal(limited[:, civ][below], network[:, civ][below])


def test_hard_spectrum_is_bit_identical(weights, monkeypatch):
    """A young starburst's C IV never reaches the limit, so no line changes."""
    _, limited = _sweep(weights, _HARD)
    monkeypatch.setattr(cue, "CUE_MAX_CIV_TO_HBETA", math.inf)
    _, network = _sweep(weights, _HARD)
    np.testing.assert_array_equal(limited, network)


def test_gradient_is_finite_and_nonzero_on_both_sides_of_the_limit(weights):
    """d log L(C IV) / d logU exists where the limit binds and where it does not."""
    wave, logs = _sweep(weights, _SOFT)
    civ = int(np.flatnonzero(_is_civ(wave))[0])
    ratio = logs[:, civ] - logs[:, _hbeta(wave)]
    bound = ratio > math.log10(20.0) - 1e-5
    assert bound.any() and not bound.all()
    slope = jax.vmap(jax.grad(lambda u: _log_lines(weights, _SOFT, u)[1][civ]))
    # Lines the network puts below the exponent clip have no slope by construction.
    clipped = logs[:, civ] < -49.0
    for side in (bound, ~bound & ~clipped):
        grads = np.asarray(slope(jnp.asarray(_LOG_U_SWEEP[side])))
        assert np.all(np.isfinite(grads))
        assert np.all(grads != 0.0)


def test_fuv_flux_of_an_affected_model_matches_the_composite_mode():
    """The FUV flux was 2.7 times the ``"composite"`` one for this galaxy."""
    if not (_SSP.exists() and _WEIGHTS.exists()):
        pytest.skip("PARSEC/MILES grid or Cue weights not available")
    ssp = load_ssp_data(str(_SSP))
    params = {
        "sfh_delayed_log_total_mass": 7.62,
        "sfh_delayed_u_age": 0.221,
        "sfh_delayed_u_w": 0.28,
    }

    def flux(combine):
        model = SEDModel.build(
            ssp_data=ssp,
            observation=Observation(photometry=Photometry.from_names(["galex_fuv", "sdss_r"])),
            redshift=Fixed(0.01),
            sfh={"type": "delayed", "all_params": FREE},
            met={"type": "delta", "logzsol": Fixed(-0.485)},
            neb={
                "type": "cue",
                "logU": Fixed(-1.77),
                "logZ_gas": Fixed(-1.494),
                "ionizing_combine": combine,
                "other_params": Fixed(DEFAULT),
            },
        )
        return np.asarray(model.predict_photometry(params))

    np.testing.assert_allclose(flux("per_age"), flux("composite"), rtol=5e-3)
