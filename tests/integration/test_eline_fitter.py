# SPDX-License-Identifier: BSD-3-Clause
"""Integration test: Fitter with emission line marginalization (skips if no SSP data)."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from tengri.observation.line_list import LineList
from tengri.observation.line_treatment import LineTreatment
from tengri.observation.polynomial_calibration import PolynomialCalibration
from tengri.observation.spectroscopy import Spectroscopy


@pytest.fixture
def spec_config():
    return LineTreatment(
        mode="marginalized",
        catalog=LineList.default_13(),
        prior_type="flat",
        fix_doublets=True,
    )


class TestSpectroscopy:
    def test_has_eline_fitting_marginalized(self, spec_config):
        assert spec_config.has_fitting is True

    def test_has_eline_fitting_off(self):
        assert LineTreatment().has_fitting is False

    def test_effective_catalog_default(self):
        cat = LineTreatment().effective_catalog
        assert cat.n_lines == 13  # default_13

    def test_effective_catalog_custom(self, spec_config):
        cat = spec_config.effective_catalog
        assert cat.n_lines == 13

    def test_desi_like_factory(self):
        wave_obs = jnp.linspace(3600, 9800, 1000)
        cfg = Spectroscopy(
            wave_obs=wave_obs,
            resolution=2500.0,
            calibration=PolynomialCalibration(order=3, prior_sigma=0.1),
        )
        line = LineTreatment.desi_like()
        assert line.mode == "marginalized"
        assert line.prior_type == "cloudy"
        assert cfg.calibration.order == 3
        assert line.fix_doublets is True
        assert line.effective_catalog.n_lines >= 35
