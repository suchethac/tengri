# SPDX-License-Identifier: BSD-3-Clause
"""A CLOUDY grid whose line axes differ from its continuum axes is refused (#3368).

FSPS nebular tables before fsps#84 labeled the MIST, PARSEC and Padova line tables
with the wrong metallicity and age; the data rows were right, so a grid converted
from them returned every line at the wrong gas metallicity and age, silently.
"""

import h5py
import numpy as np
import pytest

from tengri.components.nebular.cloudy_grid import load_cloudy_grid

pytestmark = pytest.mark.regression_bug

_MET = np.array([-1.98, -1.5, -0.98, -0.58, -0.39, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2])
_MET_MISLABELED = np.array([-1.3, -1.0, -0.82, -0.7, -0.52, -0.4, -0.3, -0.15, 0.0, 0.18, 0.3])
_AGE = np.log10([5e5, 1e6, 2e6, 3e6, 4e6, 5e6, 6e6, 7e6, 1e7, 2e7])
_LOGU = np.linspace(-4.0, -1.0, 7)


def _write_grid(path, line_met):
    with h5py.File(path, "w") as f:
        f.attrs["isoc_type"] = "mist"
        f.attrs["zsun"] = 0.0142
        for group, n_wave in (("lines", 3), ("continuum", 5)):
            met = line_met if group == "lines" else _MET
            f[f"{group}/axes/log_met"] = met
            f[f"{group}/axes/log_age_yr"] = _AGE
            f[f"{group}/axes/log_U"] = _LOGU
            f[f"{group}/wavelength"] = np.linspace(1e3, 1e4, n_wave)
            f[f"{group}/luminosity"] = np.ones((met.size, _AGE.size, _LOGU.size, n_wave))
    return str(path)


def test_mislabeled_line_axes_are_refused(tmp_path):
    path = _write_grid(tmp_path / "cloudy_grid_mist.h5", _MET_MISLABELED)
    with pytest.raises(ValueError, match=r"log_met.*fsps#84.*4adeca33"):
        load_cloudy_grid(path)


def test_matching_axes_load_on_the_continuum_axes(tmp_path):
    grid = load_cloudy_grid(_write_grid(tmp_path / "cloudy_grid_mist.h5", _MET))
    np.testing.assert_array_equal(np.asarray(grid.line_log_met), np.asarray(grid.cont_log_met))
    np.testing.assert_array_equal(np.asarray(grid.line_log_age), _AGE)
