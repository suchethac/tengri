# SPDX-License-Identifier: BSD-3-Clause
"""A comma-separated filter file with a header loads through every file intake path.

The public custom-filter loader and the SVO cache read both parse the same
two-column file, so both must accept a spreadsheet-style CSV with one header row.

Markers: bounds (CI-enforced per tests/TESTING.md)
"""

import numpy as np
import pytest

from tengri.observation.filters import download_filter, load_custom_filter

pytestmark = pytest.mark.bounds

CSV_TEXT = "wavelength,transmission\n4000,0.0\n5000,0.5\n6000,1.0\n7000,0.5\n8000,0.0\n"
EXPECTED_WAVE = np.array([4000.0, 5000.0, 6000.0, 7000.0, 8000.0])
EXPECTED_TRANS = np.array([0.0, 0.5, 1.0, 0.5, 0.0])


def test_load_custom_filter_reads_comma_separated_file_with_header(tmp_path):
    path = tmp_path / "csv_band.csv"
    path.write_text(CSV_TEXT)

    fc = load_custom_filter(str(path))

    np.testing.assert_allclose(np.asarray(fc.wave), EXPECTED_WAVE)
    np.testing.assert_allclose(np.asarray(fc.trans), EXPECTED_TRANS)


def test_download_filter_cache_reads_comma_separated_file_with_header(tmp_path):
    (tmp_path / "SLOAN_SDSS_r.dat").write_text(CSV_TEXT)

    wave, trans = download_filter("SLOAN/SDSS.r", cache_dir=tmp_path)

    np.testing.assert_allclose(wave, EXPECTED_WAVE)
    np.testing.assert_allclose(trans, EXPECTED_TRANS)
