# SPDX-License-Identifier: BSD-3-Clause
"""``Data(presence=, spectrum_presence=)`` marks bands and pixels nobody measured."""

from __future__ import annotations

import numpy as np
import pytest

from tengri import Data, Observation, Photometry
from tengri.observation import LineList
from tengri.observation.spectroscopy import Spectroscopy

pytestmark = pytest.mark.contract

BANDS = ["sdss_g", "sdss_r", "sdss_i"]
WAVE = np.linspace(4000.0, 7000.0, 10)
PHOT = (np.ones(3), np.full(3, 0.1))
SPEC = (np.ones(10), np.full(10, 0.1))
PIXELS = [0] + [1] * 9


@pytest.fixture(scope="module")
def observation():
    return Observation(
        photometry=Photometry.from_names(BANDS), spectroscopy=Spectroscopy(wave_obs=WAVE)
    )


@pytest.mark.parametrize("flags", [[1, 0, 1], [True, False, True], np.array([1.0, 0.0, 1.0])])
def test_one_means_measured_for_every_flag_type(observation, flags):
    record = Data(photometry=PHOT, presence=flags).validate_against(observation)
    np.testing.assert_array_equal(record.presence, [1.0, 0.0, 1.0])
    assert record.spectrum_presence is None


@pytest.mark.parametrize("flux, error", [(np.nan, 0.1), (1.0, np.nan), (1.0, 0.0), (1.0, -1.0)])
def test_bad_numbers_pass_only_where_the_datum_is_absent(observation, flux, error):
    band = (np.array([1.0, flux, 1.0]), np.array([0.1, error, 0.1]))
    pixel = (np.r_[flux, SPEC[0][1:]], np.r_[error, SPEC[1][1:]])
    Data(
        photometry=band, spectrum=pixel, presence=[1, 0, 1], spectrum_presence=PIXELS
    ).validate_against(observation)
    for bad in (
        Data(photometry=band, presence=[0, 1, 1]),
        Data(photometry=band),
        Data(spectrum=pixel, spectrum_presence=PIXELS[::-1]),
        Data(spectrum=pixel),
    ):
        with pytest.raises(ValueError, match=r"NaN/inf|non-positive"):
            bad.validate_against(observation)


@pytest.mark.parametrize(
    "record, match",
    [
        ({"photometry": PHOT, "presence": [1, 0]}, r"presence has shape \(2,\)"),
        ({"photometry": PHOT, "presence": [1, 2, 0]}, r"invalid value\(s\) \[2\]"),
        ({"photometry": PHOT, "presence": [1, np.nan, 0]}, "invalid value"),
        ({"photometry": PHOT, "presence": [0, 0, 0]}, "every datum absent"),
        ({"spectrum": SPEC, "spectrum_presence": [1]}, "spectrum_presence has shape"),
        ({"spectrum": SPEC, "spectrum_presence": [0] * 10}, "every datum absent"),
        ({"spectrum": SPEC, "presence": [1, 1, 1]}, "presence= requires photometry="),
        ({"photometry": PHOT, "spectrum_presence": PIXELS}, "requires spectrum="),
        (
            {"photometry": PHOT, "presence": [0, 1, 1], "censor": [1, 0, 0]},
            r"sdss_g.*marked absent",
        ),
    ],
)
def test_a_wrong_mask_is_refused(observation, record, match):
    with pytest.raises(ValueError, match=match):
        Data(**record).validate_against(observation)


def test_line_fluxes_do_not_replace_an_absent_data_vector():
    observation = Observation(
        photometry=Photometry.from_names(BANDS), lines=LineList.from_names(["Halpha"])
    )
    record = {"photometry": PHOT, "lines": {"Halpha": (1e-16, 1e-17)}}
    Data(**record, presence=[0, 1, 1]).validate_against(observation)
    with pytest.raises(ValueError, match="every datum absent"):
        Data(**record, presence=[0, 0, 0]).validate_against(observation)


def test_a_record_with_one_absent_channel_still_has_data(observation):
    record = Data(photometry=PHOT, spectrum=SPEC, presence=[0, 0, 0]).validate_against(observation)
    assert not np.any(record.presence)
