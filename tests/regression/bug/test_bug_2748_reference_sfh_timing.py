# SPDX-License-Identifier: BSD-3-Clause
r"""Regression: reference SFH onset timing follows the model's fixed history."""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

from tengri import DEFAULT, FeaturePrecomp, Fixed, Observation, SEDModel, Uniform, WavePrecomp
from tengri.config.exceptions import PrecomputeRefusal
from tengri.cosmology import age_at_z
from tengri.observation.photometry_config import Photometry
from tests.regression.bug.test_catalog_z_range_line_redshift import (
    BANDS,
    line_data,
    synthetic_ssp_wide,
)

pytestmark = pytest.mark.regression_bug


def _model(approx):

    ssp = synthetic_ssp_wide()
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            redshift=Fixed(0.1),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            met={"type": "delta", "logzsol": Fixed(0.0)},
            neb={
                "type": "cue",
                "ionizing_combine": "composite",
                "all_params": Fixed(DEFAULT),
                "logU": Uniform(-4.0, -1.0),
                "logZ_gas": Uniform(-1.5, 0.3),
            },
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "none"},
            approx=approx,
        )


def _record_grid_onsets(monkeypatch):
    recorded = []
    original = SEDModel._line_igm_transmission

    def record(self, params, line_wave_rest, z, kinematic_waves=None, **kwargs):
        frac = params.get("sfh_dpl_age_frac")
        if frac is not None and not isinstance(frac, jax.core.Tracer):
            recorded.append(float(frac))
        return original(self, params, line_wave_rest, z, kinematic_waves=kinematic_waves, **kwargs)

    monkeypatch.setattr(SEDModel, "_line_igm_transmission", record)
    model = _model((WavePrecomp(), FeaturePrecomp(n_grid=4)))
    return recorded, model


def test_catalog_composite_grid_refuses_free_catalog_redshift():
    ssp = synthetic_ssp_wide()
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(PrecomputeRefusal, match="redshift"):
            SEDModel.build(
                ssp_data=ssp,
                observation=obs,
                redshift=Fixed(0.1),
                sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
                met={"type": "delta", "logzsol": Fixed(0.0)},
                neb={
                    "type": "cue",
                    "ionizing_combine": "composite",
                    "all_params": Fixed(DEFAULT),
                    "logU": Uniform(-4.0, -1.0),
                    "logZ_gas": Fixed(0.0),
                },
                dust_attenuation={
                    "type": "two_component",
                    "law": "calzetti",
                    "all_params": Fixed(DEFAULT),
                },
                dust_emission={"type": "none"},
                approx=(
                    WavePrecomp(catalog_z_range=(0.01, 1.5), n_z=50),
                    FeaturePrecomp(n_grid=4),
                ),
            )


def test_grid_reads_the_exact_model_fixed_shape_onset(monkeypatch):
    """Every grid reference onset equals the fixed dpl fraction at model redshift."""
    recorded, model = _record_grid_onsets(monkeypatch)
    assert recorded
    frac = float(model.spec.get_fixed_values()["sfh_dpl_age_frac"])
    expected = frac * float(age_at_z(0.1))
    np.testing.assert_allclose(np.asarray(recorded) * float(age_at_z(0.1)), expected, rtol=1e-12)
