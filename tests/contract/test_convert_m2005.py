# SPDX-License-Identifier: BSD-3-Clause
"""``scripts/convert_m2005_to_h5.py`` on small tables with the Maraston (2005) layout."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tengri.components.stellar.sps import load_ssp_data
from tengri.utils.physics_constants import L_SUN

pytestmark = pytest.mark.contract

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "convert_m2005_to_h5.py"
_SPEC = importlib.util.spec_from_file_location("convert_m2005_to_h5", _SCRIPT)
MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MOD)

WAVE = np.array([1000.0, 2000.0, 5430.0])
AGE_GYR = np.array([1.0e-6, 10.0])
FLUX = np.array([[3.0e33, 2.0e33, 1.0e33], [1.0e26, 4.0e28, 9.0e28]])
C_A_PER_S = 2.99792458e18


def _write(path: Path, flux: np.ndarray = FLUX, wave: np.ndarray = WAVE, drop: int = 0) -> None:
    rows = [
        f"  {age:.8f}   0.00  {w:8.1f}   {flux[i, j]:.4E}"
        for i, age in enumerate(AGE_GYR)
        for j, w in enumerate(wave)
    ]
    path.write_text("\n".join(rows[: len(rows) - drop]) + "\n", encoding="ascii")


@pytest.mark.filterwarnings("ignore::UserWarning")  # the grid has no surviving mass
def test_loaded_grid_has_the_source_luminosity(tmp_path):
    """Two metallicities through the converter and the loader: units, axes, order, IMF."""
    _write(tmp_path / "sed.krz002.rhb")
    _write(tmp_path / "sed.krz0001.rhb", 2.0 * FLUX)
    _write(tmp_path / "sed.ssz002.rhb", 7.0 * FLUX)
    out = tmp_path / "grid.h5"
    MOD.convert_m2005(tmp_path, out, imf="kroupa")
    ssp = load_ssp_data(str(out))

    np.testing.assert_allclose(ssp.ssp_wave, WAVE, rtol=1e-6)
    np.testing.assert_allclose(ssp.ssp_lgmet, np.log10([0.001, 0.02]), rtol=1e-6)
    np.testing.assert_allclose(ssp.ssp_lg_age_gyr, [-6.0, 1.0], rtol=1e-6)
    assert ssp.imf == "kroupa"
    expected = np.stack([2.0 * FLUX, FLUX]) * WAVE**2 / C_A_PER_S
    np.testing.assert_allclose(np.asarray(ssp.ssp_flux) * L_SUN, expected, rtol=1e-6)


def test_unknown_metallicity_code_is_refused(tmp_path):
    _write(tmp_path / "sed.krz003.rhb")
    with pytest.raises(ValueError, match=r"sed\.krz003\.rhb"):
        MOD.convert_m2005(tmp_path, tmp_path / "grid.h5", imf="kroupa")


def test_incomplete_table_is_refused(tmp_path):
    _write(tmp_path / "sed.krz002.rhb", drop=1)
    with pytest.raises(ValueError, match="not a full table"):
        MOD.convert_m2005(tmp_path, tmp_path / "grid.h5", imf="kroupa")


def test_different_wavelengths_are_refused(tmp_path):
    _write(tmp_path / "sed.krz001.rhb")
    _write(tmp_path / "sed.krz002.rhb", wave=WAVE + 1.0)
    with pytest.raises(ValueError, match="wavelengths or ages differ"):
        MOD.convert_m2005(tmp_path, tmp_path / "grid.h5", imf="kroupa")
