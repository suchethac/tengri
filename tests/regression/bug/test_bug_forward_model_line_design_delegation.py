# SPDX-License-Identifier: BSD-3-Clause
"""ForwardModel forwards ``line_design`` and ``_band_spec`` to its single inner SED.

The likelihood builder in ``inference/likelihood.py`` calls ``model._band_spec()``
and ``model.line_design(...)`` on the model it is given. ``ForwardModel`` is that
model on the canonical path, and neither name was forwarded (added by #3606 and
#3668), so a fit with fitted emission lines built through ``ForwardModel`` raised
``AttributeError``. Each forwarded call must return what the inner SED returns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tengri import (
    FREE,
    Fixed,
    ForwardModel,
    NoiseModel,
    Observation,
    Photometry,
    SEDModel,
    builders,
    load_ssp_data,
)

pytestmark = pytest.mark.regression_bug

_SSP = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
)


@pytest.mark.skipif(not _SSP.exists(), reason="wNE SSP grid not available")
def test_forward_model_forwards_band_spec_and_line_design_to_inner_sed():
    """``ForwardModel`` answers ``_band_spec()`` and ``line_design()`` as its SED does."""
    phot = Photometry.from_names(["galex_fuv", "sdss_g", "sdss_r", "2mass_ks"])
    observation = Observation(
        photometry=phot, noise=NoiseModel(noise_frac_cal=0.01, student_t_dof=None)
    )
    sed = SEDModel.build(
        ssp_data=load_ssp_data(str(_SSP)),
        observation=observation,
        sfh={"type": ["dpl", "field"], "all_params": FREE},
        met={"type": "delta", "logzsol": Fixed(-0.3)},
        dust_attenuation=builders.dust.two_component(all_params=FREE, law="calzetti"),
        neb=builders.neb.ssp(),
        redshift=Fixed(0.1),
        igm={"type": "none"},
        n_grid=8,
        approx=None,
    )
    forward = ForwardModel.build(sed=sed, observation=observation)

    inner_bands, bands = sed._band_spec(), forward._band_spec()
    assert bands is not None and bands.convention == inner_bands.convention
    for got, want in zip(bands.filters[0], inner_bands.filters[0], strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.skipif(not _SSP.exists(), reason="wNE SSP grid not available")
def test_forward_model_line_design_is_the_inner_sed_call(monkeypatch):
    """``ForwardModel.line_design`` calls the inner SED's ``line_design`` with the same arguments.

    The real method needs a spectroscopic observation, which this photometry model does not
    carry, so the inner method is replaced by a recorder on the instance.
    """
    phot = Photometry.from_names(["galex_fuv", "sdss_g"])
    observation = Observation(photometry=phot, noise=NoiseModel(noise_frac_cal=0.01))
    sed = SEDModel.build(
        ssp_data=load_ssp_data(str(_SSP)),
        observation=observation,
        sfh={"type": "dpl", "all_params": FREE},
        neb=builders.neb.ssp(),
        redshift=Fixed(0.1),
        igm={"type": "none"},
        n_grid=8,
        approx=None,
    )
    forward = ForwardModel.build(sed=sed, observation=observation)
    calls = []

    def recorder(*args, **kwargs):
        calls.append((args, kwargs))
        return "inner"

    monkeypatch.setattr(sed, "line_design", recorder)
    assert forward.line_design({}, "lines", "sigma", "dv", fixed_values={"z": 1}) == "inner"
    assert calls == [(({}, "lines", "sigma", "dv"), {"fixed_values": {"z": 1}})]
