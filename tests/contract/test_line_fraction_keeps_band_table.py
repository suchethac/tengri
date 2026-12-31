# SPDX-License-Identifier: BSD-3-Clause
"""A Cue model with ``publish_line_fraction`` fits on the band table, without a crash.

The published line fraction is formed from age-summed lines and continuum, which the per-age
Cue table does not carry. ``approx='auto'`` must therefore keep ``WavePrecomp`` alone, and an
explicit request for the pair must be refused by name instead of failing inside the forward pass.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import FeaturePrecomp, Fitter, Observation, WavePrecomp
from tengri.config.exceptions import PrecomputeRefusal
from tengri.inference.fitter import _resolve_batch_fit_approx
from tengri.observation import Photometry
from tengri.observation.line_flux_data import LineFluxData
from tests.contract.test_auto_approx_line_treatment import _cue_model, _line

pytestmark = pytest.mark.contract


@pytest.fixture(params=["bands", "bands+treatment", "bands+lines", "bands+lines+treatment"])
def model(request, synthetic_ssp_wide):
    parts = request.param.split("+")
    channels = {"photometry": Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])}
    if "lines" in parts:
        channels["line_fluxes"] = LineFluxData(
            names=("Hb", "OIII", "Ha"),
            wavelengths=np.array([4862.68, 5008.24, 6564.61]),
            fluxes=np.full(3, 1e-15),
            errors=np.full(3, 1e-16),
        )
    if "treatment" in parts:
        channels["line_treatment"] = _line(
            {"eline_mode": "marginalized", "eline_prior_type": "flat"}
        )
    built = _cue_model(Observation(**channels), synthetic_ssp_wide)
    assert built.spec.cue_publish_line_fraction
    return built


def _config_names(model):
    return [type(config).__name__ for config in model.approx_configs]


def test_single_fit_keeps_the_band_table(model):
    fitter = Fitter(model, jnp.ones(3), jnp.full(3, 0.1), data_type="photometry")
    assert _config_names(fitter.model) == ["WavePrecomp"]


def test_batch_fit_keeps_the_band_table(model):
    resolved = _resolve_batch_fit_approx(model, "auto", "photometry")
    assert _config_names(resolved) == ["WavePrecomp"]


def test_explicit_pair_is_refused_by_name(model):
    with pytest.raises(PrecomputeRefusal, match="publish_line_fraction"):
        model.with_approx((WavePrecomp(), FeaturePrecomp()))
