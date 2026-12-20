# SPDX-License-Identifier: BSD-3-Clause
"""Flury+2024 infrared line wavelengths take the exact vacuum table.

The 35 infrared "um" labels in data/flury2024_grids.h5 give the wavelength only
to hundredths of a micron; the generated table
``FLURY_INFRARED_VACUUM_AA`` maps each resolved label to its exact vacuum
wavelength [Angstrom]. The stellar (sb99/bpass) and AGN (OPTXAGNF) loaders
apply it via ``flury_infrared_to_vacuum``; unresolved labels keep the rounded
label value.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.constants import Rydberg, m_e, m_p

from tengri.components.nebular._flury_infrared_wavelengths import (
    FLURY_INFRARED_UNRESOLVED,
)
from tengri.components.nebular._line_ingest import (
    FLURY_INFRARED_VACUUM_AA,
    flury_infrared_to_vacuum,
    rounded_labels_to_vacuum,
)
from tengri.components.nebular.mappings_photo import _load_agn_grid, _load_stellar_grid

pytestmark = [pytest.mark.contract]

ROOT = Path(__file__).resolve().parents[3]
FLURY_H5 = ROOT / "data" / "flury2024_grids.h5"


def _rydberg_pa_alpha() -> float:
    """Hydrogen Rydberg 4 -> 3 (Pa-alpha) vacuum wavelength [Angstrom]."""
    r_h = Rydberg / (1.0 + m_e / m_p)
    return 1.0 / (r_h * (1.0 / 9.0 - 1.0 / 16.0)) * 1.0e10


def _um_names_waves(filepath, group):
    """Read the um line names and stored wavelengths from one grid group."""
    with h5py.File(filepath, "r") as f:
        grp = f[group]
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in grp["line_names"][:]]
        waves = grp["line_wavelengths_aa"][:].astype(np.float64)
    um = [(n, w) for n, w in zip(names, waves) if n.endswith("um")]
    return names, waves, um


# ── The helper itself ───────────────────────────────────────────────


def test_helper_returns_a_new_array():
    names = ["H1r_0187um", "O3_5007A", "O4_2589um"]
    waves = np.array([18700.0, 5007.0, 258900.0])
    out = flury_infrared_to_vacuum(names, waves)
    assert out is not waves
    assert out[0] == pytest.approx(FLURY_INFRARED_VACUUM_AA["H1r_0187um"], abs=1e-9)
    assert out[1] == pytest.approx(5007.0, abs=1e-9)
    assert out[2] == pytest.approx(258900.0, abs=1e-9)


def test_helper_leaves_unresolved_untouched():
    names = list(FLURY_INFRARED_UNRESOLVED)
    waves = np.array([float(n.split("_")[-1][:-2]) * 100.0 for n in names])
    out = flury_infrared_to_vacuum(names, waves)
    np.testing.assert_array_equal(out, waves)


# ── Stellar loader ──────────────────────────────────────────────────


@pytest.mark.skipif(not FLURY_H5.exists(), reason="data/flury2024_grids.h5 not present")
@pytest.mark.parametrize("model,density", [("sb99", "cpr"), ("bpass", "cpr")])
def test_stellar_um_lines_take_the_table_value(model, density):
    """Every resolved um line takes the table value; unresolved keep label*100 A."""
    load = _load_stellar_grid(FLURY_H5, model, density)
    names, _waves, um = _um_names_waves(FLURY_H5, f"{model}/{density}")
    got = dict(zip(names, np.asarray(load.grid.line_wavelengths), strict=True))
    for name, _ in um:
        if name in FLURY_INFRARED_VACUUM_AA:
            assert got[name] == pytest.approx(FLURY_INFRARED_VACUUM_AA[name], abs=0.01), name
        else:
            assert name in FLURY_INFRARED_UNRESOLVED, name
            label_value = float(name.split("_")[-1][:-2]) * 100.0
            assert got[name] == pytest.approx(label_value, abs=0.01), name


@pytest.mark.skipif(not FLURY_H5.exists(), reason="data/flury2024_grids.h5 not present")
def test_stellar_pa_alpha_is_the_rydberg_value():
    """Pa-alpha (4 -> 3) sits at the hydrogen Rydberg value to 0.01 A."""
    load = _load_stellar_grid(FLURY_H5, "sb99", "cpr")
    names, _waves, _ = _um_names_waves(FLURY_H5, "sb99/cpr")
    got = dict(zip(names, np.asarray(load.grid.line_wavelengths), strict=True))
    expected = _rydberg_pa_alpha()
    assert got["H1r_0187um"] == pytest.approx(expected, abs=0.01)


@pytest.mark.skipif(not FLURY_H5.exists(), reason="data/flury2024_grids.h5 not present")
def test_stellar_optical_lines_unchanged():
    """Optical (non-um) lines equal rounded_labels_to_vacuum of the stored labels."""
    load = _load_stellar_grid(FLURY_H5, "sb99", "cpr")
    names, waves, um = _um_names_waves(FLURY_H5, "sb99/cpr")
    um_names = {n for n, _ in um}
    reference = rounded_labels_to_vacuum(waves, half_width_aa=0.5)
    got = np.asarray(load.grid.line_wavelengths)
    for i, name in enumerate(names):
        if name in um_names:
            continue
        assert got[i] == pytest.approx(reference[i], abs=1e-6), name


# ── AGN loader ──────────────────────────────────────────────────────


@pytest.mark.skipif(not FLURY_H5.exists(), reason="data/flury2024_grids.h5 not present")
def test_agn_um_lines_take_the_table_value():
    """Every resolved um line takes the table value; unresolved keep label*100 A."""
    grid = _load_agn_grid(FLURY_H5, "cpr")
    names, _waves, um = _um_names_waves(FLURY_H5, "agn_oxaf/cpr")
    got = dict(zip(names, np.asarray(grid.line_wavelengths), strict=True))
    for name, _ in um:
        if name in FLURY_INFRARED_VACUUM_AA:
            assert got[name] == pytest.approx(FLURY_INFRARED_VACUUM_AA[name], abs=0.01), name
        else:
            assert name in FLURY_INFRARED_UNRESOLVED, name
            label_value = float(name.split("_")[-1][:-2]) * 100.0
            assert got[name] == pytest.approx(label_value, abs=0.01), name


@pytest.mark.skipif(not FLURY_H5.exists(), reason="data/flury2024_grids.h5 not present")
def test_agn_pa_alpha_is_the_rydberg_value():
    """Pa-alpha (4 -> 3) sits at the hydrogen Rydberg value to 0.01 A."""
    grid = _load_agn_grid(FLURY_H5, "cpr")
    names, _waves, _ = _um_names_waves(FLURY_H5, "agn_oxaf/cpr")
    got = dict(zip(names, np.asarray(grid.line_wavelengths), strict=True))
    expected = _rydberg_pa_alpha()
    assert got["H1r_0187um"] == pytest.approx(expected, abs=0.01)


@pytest.mark.skipif(not FLURY_H5.exists(), reason="data/flury2024_grids.h5 not present")
def test_agn_optical_lines_unchanged():
    """Optical (non-um) lines equal rounded_labels_to_vacuum of the stored labels."""
    grid = _load_agn_grid(FLURY_H5, "cpr")
    names, waves, um = _um_names_waves(FLURY_H5, "agn_oxaf/cpr")
    um_names = {n for n, _ in um}
    reference = rounded_labels_to_vacuum(waves, half_width_aa=0.5)
    got = np.asarray(grid.line_wavelengths)
    for i, name in enumerate(names):
        if name in um_names:
            continue
        assert got[i] == pytest.approx(reference[i], abs=1e-6), name
