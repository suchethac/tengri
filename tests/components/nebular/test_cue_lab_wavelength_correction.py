# SPDX-License-Identifier: BSD-3-Clause
"""Cue far-IR line wavelengths corrected to laboratory values (#3998).

After the lab-wavelength correction at ingest, Cue's published catalog
places [C II] 158, [O I] 63, [O I] 145, [C I] 370, [C I] 609 and [N II] 122 and 205 at their
laboratory rest wavelengths. Optical lines are bit-identical to before.
"""

from __future__ import annotations

import os

import jax
import numpy as np
import pytest

from tengri import Fixed, SEDModel, recipes
from tengri.components.nebular.cue import CueBackend
from tengri.observation.line_list import _NAME_TO_WAVELENGTH

pytestmark = pytest.mark.contract

_CUE_WEIGHTS = "data/cue_weights.npz"

#: Written out here, not read from the code: the lines whose Cue wavelengths are off the
#: laboratory values by more than the 30 km/s matching window or by a known label error
#: (#3998, measured on cue_weights.npz).
_LAB_LINES = ("CII_158", "CI_609", "CI_370", "OI_145", "OI_63", "NII_122", "NII_205")
_OPTICAL_LINES = ("Halpha", "OIII_5007")

_LAB_WAVES = np.array([_NAME_TO_WAVELENGTH[n] for n in _LAB_LINES], dtype=np.float64)
_OPTICAL_WAVES = np.array([_NAME_TO_WAVELENGTH[n] for n in _OPTICAL_LINES], dtype=np.float64)


def _cue_backend():
    if not os.path.exists(_CUE_WEIGHTS):
        pytest.skip("Cue weights not found")
    return CueBackend(_CUE_WEIGHTS)


@pytest.fixture(scope="module")
def cue_model(synthetic_ssp_wide):
    recipe = dict(recipes.star_forming_photometry(), redshift=Fixed(0.1))
    recipe["igm"] = {"type": "inoue14"}
    recipe["dust_attenuation"] = {"type": "none"}
    recipe["dust_emission"] = {"type": "none"}
    model = SEDModel.build(ssp_data=synthetic_ssp_wide, observation=None, **recipe)
    params = model.spec.sample(jax.random.PRNGKey(24))
    return model, params, model.predict_state(params)


def test_published_wavelengths_match_lab_values():
    """Cue backend publishes lab wavelengths for every corrected far-IR line."""
    backend = _cue_backend()
    waves = backend.published_line_wavelengths(cloudyfsps_only=False)
    for name, lab in zip(_LAB_LINES, _LAB_WAVES, strict=True):
        idx = int(np.argmin(np.abs(waves - lab)))
        assert abs(waves[idx] - lab) < 1e-6, (name, waves[idx], lab)


def test_optical_lines_bit_identical():
    """Halpha and [O III] 5007 wavelengths are unchanged by the correction.

    The correction only touches the far-IR lines in _CUE_LAB_LINES; every other line is
    returned bit-identical to the plain Cloudy air-to-vacuum conversion.
    """
    backend = _cue_backend()
    waves = backend.published_line_wavelengths(cloudyfsps_only=False)
    # What the wavelengths were before the lab correction: plain air_to_vac,
    # sorted the same way the backend sorts.
    from tengri.components.nebular._line_ingest import cloudy_labels_to_vacuum

    raw_vac = cloudy_labels_to_vacuum(np.load(_CUE_WEIGHTS)["nn_line_wavelength"])
    raw_vac_sorted = np.sort(raw_vac)
    for name in _OPTICAL_LINES:
        lab = _NAME_TO_WAVELENGTH[name]
        # Find the line in the corrected catalog nearest the lab value.
        idx_new = int(np.argmin(np.abs(waves - lab)))
        # Find the same line in the pre-correction catalog (same sorted order).
        idx_old = int(np.argmin(np.abs(raw_vac_sorted - lab)))
        assert abs(waves[idx_new] - raw_vac_sorted[idx_old]) < 1e-12, (
            name,
            waves[idx_new],
            raw_vac_sorted[idx_old],
        )


def test_predict_line_fluxes_finds_lab_lines(cue_model):
    """predict_line_fluxes matches the corrected far-IR lines at default tolerance."""
    model, params, state = cue_model
    fluxes = model.predict_line_fluxes(params, target_wavelengths=_LAB_WAVES, state=state)
    assert fluxes.shape == (len(_LAB_LINES),)
    assert np.all(np.isfinite(fluxes))
    # The matched catalog wavelengths equal the lookup values.
    catalog = np.asarray(state.derived["line_waves"])
    for name, target in zip(_LAB_LINES, _LAB_WAVES, strict=True):
        idx = int(np.argmin(np.abs(catalog - target)))
        matched = catalog[idx]
        assert abs(matched - target) < 1e-6, (name, matched, target)
