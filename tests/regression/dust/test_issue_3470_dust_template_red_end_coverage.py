# SPDX-License-Identifier: BSD-3-Clause
"""Regression for #3470 item 4: dust-emission templates end at a finite red wavelength.

dh02_ce01 ends at 1.10e7 Angstrom and themis at 3.06e7; templates are
resampled with zero beyond those edges, while the band-coverage check only
compared bands with the model axis.
"""

from __future__ import annotations

import warnings

import pytest

import tengri
from tengri import DEFAULT, Fixed, SEDModel
from tengri.config.exceptions import FilterCoverageWarning
from tengri.observation import Observation
from tengri.observation.photometry_config import Photometry

pytestmark = pytest.mark.regression_bug


def test_red_edges_are_measured():
    from tengri._data_setup import find_data
    from tengri.components.dust.emission_templates import dust_emission_red_edge_aa

    if find_data("dh02_ce01_grid.h5") is None:
        pytest.skip("dust emission grid file is absent")
    dh02_edge = dust_emission_red_edge_aa("dh02_ce01")
    themis_edge = dust_emission_red_edge_aa("themis")
    if dh02_edge is None or themis_edge is None:
        pytest.skip("dust emission grid file is absent")
    assert dh02_edge == pytest.approx(1.1003e7, rel=1e-3)
    assert themis_edge == pytest.approx(3.0577e7, rel=1e-3)


def _build(emission, bands):
    ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
    obs = Observation(photometry=Photometry.from_names(bands))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SEDModel.build(
            ssp,
            observation=obs,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": emission, "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
        )
    return [
        warning.message
        for warning in caught
        if issubclass(warning.category, FilterCoverageWarning)
        and "red end of the dust_emission=" in str(warning.message)
    ]


def test_band_beyond_dh02_template_warns():
    found = _build("dh02_ce01", ["sdss_g", "PLANCK_HFI_143GHz"])
    assert len(found) == 1
    warning = found[0]
    assert "planck_hfi_143" in str(warning)
    assert warning.n_bands_beyond == 1
    assert warning.template_red_edge_aa == pytest.approx(1.1003e7, rel=1e-3)


def test_band_inside_dh02_template_is_silent():
    assert _build("dh02_ce01", ["sdss_g", "JCMT_SCUBA2_850GHz"]) == []


def test_band_beyond_themis_template_warns():
    found = _build("themis", ["sdss_g", "PLANCK_LFI_030GHz"])
    assert len(found) == 1
    assert "planck_lfi_030" in str(found[0])
    assert found[0].n_bands_beyond == 1
    assert found[0].template_red_edge_aa == pytest.approx(3.0577e7, rel=1e-3)


def test_band_inside_themis_is_silent():
    assert _build("themis", ["sdss_g", "JCMT_SCUBA2_850GHz"]) == []
