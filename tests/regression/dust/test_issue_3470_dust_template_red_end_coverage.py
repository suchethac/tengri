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


def test_a_band_blueward_of_the_model_axis_is_not_a_red_end_case():
    """A far-blue band (50 to 90 Angstrom, below the grid) is not past the template's red end.

    The check measures the share of a band's transmission past the template's red edge only;
    a band bluer than the model axis is the axis check's business.
    """
    from types import SimpleNamespace

    import numpy as np

    ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
    obs = Observation(photometry=Photometry.from_names(["sdss_g"]))
    model = SEDModel.build(
        ssp,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        dust_emission={"type": "dh02_ce01", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
    )
    real = model._photometry_or_none()
    wave = np.linspace(50.0, 90.0, 40)
    euv = SimpleNamespace(
        filters=[SimpleNamespace(name="euv")],
        filter_waves=[wave],
        filter_trans=[np.ones_like(wave)],
        convention=real.convention,
    )
    model._photometry_or_none = lambda: euv
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model._warn_dust_template_coverage(model.spec)
    assert [w for w in caught if "red end of the dust_emission=" in str(w.message)] == []


def _build_radio(radio, band="vla_l_1p4ghz"):
    ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
    obs = Observation(photometry=Photometry.from_names(["sdss_g", band]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SEDModel.build(
            ssp,
            observation=obs,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "single_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "dh02_ce01", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
            **({"radio": radio} if radio else {}),
        )
    return [
        w
        for w in caught
        if issubclass(w.category, FilterCoverageWarning)
        and "red end of the dust_emission=" in str(w.message)
    ]


def test_a_radio_band_beyond_the_template_warns_without_a_radio_block():
    assert len(_build_radio(None)) == 1


def test_a_radio_band_is_silent_when_the_radio_block_dominates_it():
    radio = {
        "sf": {"type": "bell2003_split"},
        "agn": {"type": "none"},
        "all_params": Fixed(DEFAULT),
    }
    assert _build_radio(radio) == []


def test_a_millimeter_band_still_warns_with_a_radio_block_on():
    """The dust Rayleigh-Jeans tail just past the edge is not radio: 2.7 mm rest vs 1.10 mm."""
    radio = {
        "sf": {"type": "bell2003_split"},
        "agn": {"type": "none"},
        "all_params": Fixed(DEFAULT),
    }
    found = _build_radio(radio, band="PLANCK_HFI_100GHz")
    assert len(found) == 1 and "planck_hfi_100" in str(found[0].message)
