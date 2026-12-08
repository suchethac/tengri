# SPDX-License-Identifier: BSD-3-Clause
"""#3605: line treatment on the observation.

Two defects in the first cut of ``LineTreatment`` on ``Observation``:

* ``SEDModel.build`` read ``observation.line_treatment`` before a bare component
  (``observation=Photometry(...)``) was wrapped into an ``Observation``, so a
  supported form raised ``AttributeError``. The build now wraps first.
* ``Observation(photometry=..., line_treatment=LineTreatment(mode=...))`` with no
  spectroscopy was accepted and registered line parameters that nothing read.
  ``Observation`` now refuses it. Photometry line columns come in a later PR.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from tengri import Fixed, Photometry, SEDModel
from tengri.observation.line_treatment import LineTreatment
from tengri.observation.observation import Observation
from tengri.observation.spectroscopy import Spectroscopy

pytestmark = pytest.mark.regression_bug


def _wave(n: int = 300) -> jnp.ndarray:
    return jnp.linspace(4000.0, 7000.0, n)


def test_build_accepts_bare_photometry_observation(ssp_data_wne):
    """A bare ``Photometry`` observation builds; it is wrapped before the line-treatment read."""
    model = SEDModel.build(
        ssp_data=ssp_data_wne,
        observation=Photometry.from_names(["sdss_r"]),
        redshift=Fixed(0.05),
    )
    assert isinstance(model.observation, Observation)
    assert model.observation.line_treatment.mode == "off"


def test_line_treatment_without_spectroscopy_is_refused():
    """Line fitting needs a spectrum to read; without one the line parameters are inert."""
    with pytest.raises(ValueError, match="no spectroscopy"):
        Observation(
            photometry=Photometry.from_names(["sdss_r"]),
            line_treatment=LineTreatment(mode="marginalized"),
        )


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
