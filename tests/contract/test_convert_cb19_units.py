# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for ``scripts/convert_cb19_to_h5.py``.

The CB19 ASCII tables are already in Lsun/Angstrom per Msun, so the converter
must write ``ssp_flux`` in Lsun/Hz/Msun via ``F_nu = F_lambda * lambda^2 / c``
with no L_sun factor, write a ``flux_units='Lsun/Hz/Msun'`` root attribute, and
raise ``ValueError`` naming a file whose metallicity cannot be parsed (no silent
-2.0 fallback).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.contract

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "convert_cb19_to_h5.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("convert_cb19_to_h5", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module()


def test_convert_flux_lsun_a_to_lsun_hz():
    """1 Lsun/A at 5000 A is lambda^2/c Lsun/Hz, with no L_sun factor."""
    flux = MOD.convert_flux_lsun_a_to_lsun_hz(np.array([1.0]), np.array([5000.0]))
    expected = 5000.0**2 / 2.99792458e18
    assert flux == pytest.approx(expected, rel=1e-12)


def test_bad_metallicity_filename_raises_value_error(tmp_path):
    # An unparsed metallicity filename must raise ValueError naming the file,
    # never silently fall back to log10(Z) = -2.0.
    (tmp_path / "zz_unknown.ised").write_text("1000.0 1.0\n2000.0 1.0\n", encoding="ascii")
    with pytest.raises(ValueError, match=r"zz_unknown\.ised"):
        MOD.convert_cb19(tmp_path, tmp_path / "out.h5")


def test_end_to_end_writes_lsun_per_hz_per_msun(tmp_path):
    import h5py

    # "002" is the token for Z = 0.02 (log10 Z = -1.699). First line is a
    # header; read_cb19_ised skips the line that sets data_start.
    ised = tmp_path / "002.ised"
    ised.write_text("header\n1000.0 1.5\n2000.0 3.0\n", encoding="ascii")
    out = tmp_path / "ssp.h5"
    MOD.convert_cb19(tmp_path, out)

    with h5py.File(out, "r") as f:
        assert f.attrs["flux_units"] == "Lsun/Hz/Msun"
        flux = np.asarray(f["ssp_flux"][:], dtype=np.float64)
        wave = np.asarray(f["ssp_wave"][:], dtype=np.float64)
        lgmet = np.asarray(f["ssp_lgmet"][:], dtype=np.float64)

    expected = np.array([[1.5, 3.0]]) * (wave**2) / 2.99792458e18
    np.testing.assert_allclose(flux[0], expected, rtol=1e-6)
    assert lgmet[0] == pytest.approx(-1.699, abs=1e-6)
