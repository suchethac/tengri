# SPDX-License-Identifier: BSD-3-Clause
"""#3605: line treatment on the observation.

Two defects in the first cut of ``LineTreatment`` on ``Observation``:

* ``SEDModel.build`` read ``observation.line_treatment`` before a bare component
  (``observation=Photometry(...)``) was wrapped into an ``Observation``, so a
  supported form raised ``AttributeError``. The build now wraps first.
* ``Observation(line_treatment=LineTreatment(mode=...))`` with neither spectroscopy
  nor photometry was accepted and registered line parameters that nothing read.
  ``Observation`` refuses that combination.

Photometry-only line treatment was refused in the first cut. #3606 serves it: the
line columns are scored in the bands through the one line treatment on the
observation, so a photometry-only observation with a treatment builds and predicts.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import FREE, Fixed, Photometry, SEDModel
from tengri.observation.line_flux_data import LineFluxData
from tengri.observation.line_treatment import LineTreatment
from tengri.observation.observation import Observation
from tengri.observation.spectroscopy import Spectroscopy
from tests.contract import _channel_fixtures as fixtures

pytestmark = pytest.mark.regression_bug


def _wave(n: int = 300) -> jnp.ndarray:
    return jnp.linspace(4000.0, 7000.0, n)


def test_build_accepts_bare_photometry_observation(ssp_data_wne):
    """A bare ``Photometry`` observation builds; it is wrapped before the line-treatment read."""
    model = SEDModel.build(
        ssp_data=ssp_data_wne,
        observation=Photometry.from_names(["sdss_r"]),
        redshift=Fixed(0.05),
        sfh={"type": ["dpl", "field"], "all_params": FREE},
    )
    assert isinstance(model.observation, Observation)
    assert model.observation.line_treatment.mode == "off"


def test_photometry_only_line_treatment_builds_predicts_and_reaches_the_bands():
    """A photometry-only observation with a line treatment is served (#3606), not refused."""
    fitter = fixtures._photometry_fitter(eline="marginalized")
    model = fitter.model
    assert model.observation.line_treatment.mode == "marginalized"

    flux = np.asarray(model.predict_photometry(fixtures._reference_free(model)))
    assert np.all(np.isfinite(flux)) and np.all(flux > 0.0)

    term, physical = fixtures.build_term(fitter)
    design = np.asarray(term.predictions(physical, fitter._data_args).eline_design)
    n_lines = model.observation.line_treatment.effective_catalog.n_independent
    assert design.shape == (len(fixtures.BANDS), n_lines)
    assert np.any(design != 0.0), "no line column reached the photometry"


def test_line_treatment_with_neither_spectroscopy_nor_photometry_is_refused():
    """Line fitting needs a spectrum or a band to read; with neither, the lines are inert."""
    flux = jnp.array([1.0])
    fluxes = LineFluxData(
        names=("Halpha",),
        fluxes=flux,
        errors=jnp.array([0.1]),
        wavelengths=jnp.array([6564.6]),
    )
    with pytest.raises(ValueError, match="neither spectroscopy nor photometry"):
        Observation(line_fluxes=fluxes, line_treatment=LineTreatment(mode="marginalized"))


def test_line_treatment_with_spectroscopy_is_accepted():
    """The same treatment is accepted once a spectrum carries the lines."""
    obs = Observation(
        photometry=Photometry.from_names(["sdss_r"]),
        spectroscopy=Spectroscopy(wave_obs=_wave()),
        line_treatment=LineTreatment(mode="marginalized"),
    )
    assert obs.line_treatment.mode == "marginalized"


def test_line_treatment_off_without_spectroscopy_is_accepted():
    """Mode ``off`` is the default and never needs a spectrum."""
    obs = Observation(
        photometry=Photometry.from_names(["sdss_r"]),
        line_treatment=LineTreatment(mode="off"),
    )
    assert obs.line_treatment.mode == "off"
