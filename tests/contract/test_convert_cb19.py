# SPDX-License-Identifier: BSD-3-Clause
"""``scripts/convert_cb19_to_h5.py`` on small files with the layout of the CB19 release."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from tengri.components.stellar.sps import load_ssp_data
from tengri.utils.physics_constants import L_SUN

pytestmark = pytest.mark.contract

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "convert_cb19_to_h5.py"
_SPEC = importlib.util.spec_from_file_location("convert_cb19_to_h5", _SCRIPT)
MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MOD)

WAVE = np.array([1000.0, 2000.0, 5000.0])
AGE_YR = np.array([0.0, 1.5e4, 1.0e9])
MASS = np.array([1.0, 1.0, 0.7])
C_A_PER_S = 2.99792458e18


def _write(path: Path, flux: np.ndarray, wave: np.ndarray = WAVE) -> None:
    def table(**columns):
        return fits.BinTableHDU.from_columns(
            [fits.Column(name=k, format="1E", array=v) for k, v in columns.items()]
        )

    sed = fits.BinTableHDU.from_columns(
        [fits.Column(name="Wavelength", format="1E", array=wave)]
        + [fits.Column(name=f"t{i}", format="1E", array=row) for i, row in enumerate(flux)]
    )
    filler = table(x=[0.0])
    # Mstars precedes Mtot in the release; only Mtot includes the remnants.
    evolution = table(Mstars=MASS - 0.2, Mtot=MASS)
    ages = fits.BinTableHDU.from_columns([fits.Column(name="age-yr", format="1E", array=AGE_YR)])
    fits.HDUList([fits.PrimaryHDU(), sed, evolution, filler, filler.copy(), ages]).writeto(path)


def _flux(scale: float) -> np.ndarray:
    return scale * np.array([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0], [0.1, 0.2, 0.4]])


def test_loaded_grid_has_the_source_luminosity(tmp_path):
    """Two metallicities through the converter and the loader: units, axes, order, mass."""
    _write(tmp_path / "cb2019_z020_chab_hr_xmilesi_ssp.fits", _flux(1.0))
    _write(tmp_path / "cb2019_z0001_chab_hr_xmilesi_ssp.fits", _flux(5.0))
    out = tmp_path / "grid.h5"
    MOD.convert_cb19(tmp_path, out)
    ssp = load_ssp_data(str(out))

    np.testing.assert_allclose(ssp.ssp_wave, WAVE, rtol=1e-6)
    np.testing.assert_allclose(ssp.ssp_lgmet, np.log10([0.0001, 0.02]), rtol=1e-6)
    np.testing.assert_allclose(ssp.ssp_lg_age_gyr, np.log10([1.5e-5, 1.0]), atol=1e-6)
    np.testing.assert_allclose(ssp.ssp_mass_remaining, [[1.0, 0.7]] * 2, rtol=1e-6)
    assert ssp.imf == "chabrier"
    # erg/s/Hz per Msun: the files' Lsun is 3.826e33 erg/s, tengri's is L_SUN.
    expected = np.stack([_flux(5.0)[1:], _flux(1.0)[1:]]) * 3.826e33 * WAVE**2 / C_A_PER_S
    np.testing.assert_allclose(np.asarray(ssp.ssp_flux) * L_SUN, expected, rtol=1e-6)


@pytest.mark.parametrize(
    ("name", "z"), [("z0005", 0.0005), ("z001", 0.001), ("z010", 0.01), ("z060", 0.06)]
)
def test_metallicity_is_read_from_the_file_name(name, z):
    assert MOD.parse_name(Path(f"cb2019_{name}_salp_hr_xmilesi_ssp.fits")) == (z, "salpeter", "")


@pytest.mark.parametrize("name", ["z020.fits", "cb2019_z0000_chab_hr_xmilesi_ssp.fits"])
def test_unknown_file_name_is_refused(tmp_path, name):
    _write(tmp_path / name, _flux(1.0))
    with pytest.raises(ValueError, match=name):
        MOD.convert_cb19(tmp_path, tmp_path / "grid.h5")


@pytest.mark.parametrize("second", ["z004_kroup_hr", "z004_chab_MU300_hr"])
def test_mixed_populations_are_refused(tmp_path, second):
    _write(tmp_path / "cb2019_z020_chab_hr_xmilesi_ssp.fits", _flux(1.0))
    _write(tmp_path / f"cb2019_{second}_xmilesi_ssp.fits", _flux(1.0))
    with pytest.raises(ValueError, match="mixes IMFs or upper mass limits"):
        MOD.convert_cb19(tmp_path, tmp_path / "grid.h5")


def test_different_wavelengths_are_refused(tmp_path):
    _write(tmp_path / "cb2019_z004_chab_hr_xmilesi_ssp.fits", _flux(1.0))
    _write(tmp_path / "cb2019_z020_chab_hr_xmilesi_ssp.fits", _flux(1.0), wave=WAVE + 1.0)
    with pytest.raises(ValueError, match="wavelengths or ages differ"):
        MOD.convert_cb19(tmp_path, tmp_path / "grid.h5")
