# SPDX-License-Identifier: BSD-3-Clause
"""The grid the docs and recipes name, FSPS MIST C3K, has far-UV light when old (#3465).

In ``fsps_prsc_miles_chabrier`` a 10 Gyr, solar-metallicity population has FUV-NUV
of about 11 mag, against about 2 mag for MIST: the Padova grids lack the far-UV of
hot post-AGB and horizontal-branch stars. The documented grid must not share that defect.
"""

import numpy as np
import pytest

from tengri import load_ssp
from tengri._data_setup import data_dirs, find_data_str

pytestmark = pytest.mark.regression_bug

MIST_C3K = "mist_c3k_hr_chabrier_wNE"  # re-pinned from fsps_mist_c3k_a_chabrier (#3465)
LOG10_ZSUN = -1.8477  # Asplund+2009, matches the grid's solar node
GRID_FILE = "ssp_mist_c3k_hr_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"


def _require_grid() -> str:
    """The grid's path, or a failure that says how to fetch it. Never a skip.

    CI fetches the grid into ``data/`` in a cached step (#3465), so its absence is a
    setup error. A skip would report that as "not applicable here".
    """
    path = find_data_str(GRID_FILE)
    if path is None:
        searched = ", ".join(str(d) for d in data_dirs()[:4])
        pytest.fail(
            f"SSP grid {GRID_FILE!r} is missing. Searched: {searched} "
            '(and further ancestors). Fetch it with tengri.download_ssp("'
            f'{MIST_C3K}") '
            "(or set TENGRI_DATA_DIR to the directory that holds it)."
        )
    return path


def test_documented_grid_old_population_fuv_minus_nuv_below_3_mag():
    _require_grid()
    ssp = load_ssp(MIST_C3K)
    k = int(np.argmin(np.abs(np.asarray(ssp.ssp_lgmet) - LOG10_ZSUN)))
    i = int(np.argmin(np.abs(np.asarray(ssp.ssp_lg_age_gyr) - np.log10(10.0))))
    wave = np.asarray(ssp.ssp_wave)
    j_fuv = int(np.argmin(np.abs(wave - 1528.0)))
    j_nuv = int(np.argmin(np.abs(wave - 2271.0)))
    flux = np.asarray(ssp.ssp_flux)
    # F_nu is proportional to F_lambda * lambda^2; the constant cancels in the ratio.
    fnu_fuv = flux[k, i, j_fuv] * wave[j_fuv] ** 2
    fnu_nuv = flux[k, i, j_nuv] * wave[j_nuv] ** 2
    if not (fnu_fuv > 0 and fnu_nuv > 0):
        pytest.fail("grid has non-positive FUV or NUV flux at 10 Gyr")
    fuv_minus_nuv = -2.5 * np.log10(fnu_fuv / fnu_nuv)
    assert fuv_minus_nuv < 3.0, f"FUV-NUV at 10 Gyr = {fuv_minus_nuv:.2f} mag (expected < 3)"
