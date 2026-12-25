# SPDX-License-Identifier: BSD-3-Clause
"""Contract: Maraston 2005 m05_rhb_kroupa shipped grid parity with source data."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.contract

# Load the M2005 conversion script by path so this contract test exercises the
# same converter that built the shipped grid (repo root is two levels up).
_REPO = Path(__file__).resolve().parents[2]
_SPEC = spec_from_file_location(
    "convert_m2005_to_h5", _REPO / "scripts" / "convert_m2005_to_h5.py"
)
MOD = module_from_spec(_SPEC)
_SPEC.loader.exec_module(MOD)


def _load_source_reference(path: str) -> dict:
    """Load the verbatim source reference data."""
    ages = []
    zs = []
    wavelengths = []
    fluxes = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                ages.append(float(parts[0]))
                zs.append(float(parts[1]))
                wavelengths.append(float(parts[2]))
                fluxes.append(float(parts[3]))
    return {
        "ages": np.array(ages),
        "zs": np.array(zs),
        "wavelengths": np.array(wavelengths),
        "fluxes": np.array(fluxes),
    }


# measured 2026-12-24 from the hosted m05_rhb_kroupa.h5 (Benson 2022 repackaging); see #352
# Shipped ssp_flux values in Lsun/Hz/Msun at Z=0.02 (z_idx=2), ages 0.1/1/10 Gyr
# (shipped age indices 42/51/61, exact log10(age_Gyr) nodes) at shipped wavelength
# indices 131-150 (1005-1195 A, exact wave nodes of both grids). Each tuple holds the
# 20 values in wavelength-index order 131..150, keyed by age in Gyr.
_SHIPPED_VALUES = {
    0.1: (
        1.8544447387298102e-16,
        1.222400771973091e-16,
        6.5627722236500585e-18,
        5.690301571495477e-17,
        2.6200188520871383e-16,
        3.474822668850152e-16,
        2.962541415482773e-16,
        3.6914398761048923e-16,
        2.900380921311193e-16,
        3.8959290293546454e-16,
        5.696169614906191e-16,
        6.000248292379621e-16,
        6.573988644459611e-16,
        7.519097393557719e-16,
        6.84638316989162e-16,
        7.920169684476879e-16,
        8.880265555151422e-16,
        8.033140101765003e-16,
        7.568139127077923e-16,
        1.639626735823534e-16,
    ),
    1.0: (
        3.8920445133835523e-25,
        5.051272550754345e-25,
        5.973817228561853e-25,
        8.293103225813202e-25,
        1.0643826586604e-24,
        1.3516972850344208e-24,
        1.6829924863657146e-24,
        2.1358767842091626e-24,
        2.6786957553511017e-24,
        3.2948667294139637e-24,
        1.5041464522262096e-23,
        2.866809381023139e-23,
        4.021851058921665e-23,
        5.2785299103392504e-23,
        6.706940975112525e-23,
        7.330518285059878e-23,
        9.906140336805824e-23,
        1.1833053692006555e-22,
        1.2177334179398917e-22,
        8.073636584522109e-23,
    ),
    10.0: (
        3.443843007204315e-29,
        4.8132591748742063e-29,
        6.152427219296224e-29,
        9.348419289458351e-29,
        1.2976328835010064e-28,
        1.7456593078082723e-28,
        2.379130389069277e-28,
        3.2370623149358675e-28,
        4.3741767468606885e-28,
        5.744064935954864e-28,
        2.1002696038516008e-27,
        3.642853054676284e-27,
        5.423154445706443e-27,
        7.957103066968849e-27,
        1.0757622436564262e-26,
        1.2839746448843575e-26,
        1.7665871384198633e-26,
        2.2905402477762663e-26,
        2.5904533149299393e-26,
        2.2509074702877367e-26,
    ),
}


@pytest.fixture
def source_reference():
    """Load the verbatim Maraston 2005 source reference data."""
    return _load_source_reference("tests/data/m2005_krz002_reference.txt")


def test_m2005_parity_shipped_vs_source_erg_per_hz(source_reference):
    """Assert converted M2005 source table matches the shipped grid's values.

    For ages 0.1, 1, 10 Gyr at Z=0.02 and 20 wavelengths spanning 1005-1195 A
    (exact nodes of both grids), convert the source flux from erg/s/A per Msun to
    Lsun/Hz per Msun with MOD.convert_flux_erg_a_to_lsun_hz and compare against the
    pinned shipped-grid values above. Tolerance rtol=2e-3 accounts for float rounding
    in the source table and HDF5 repackaging; measured agreement is ~5e-4.
    """
    ref = source_reference
    ref_ages = ref["ages"]
    ref_wavelengths = ref["wavelengths"]
    ref_fluxes = ref["fluxes"]

    rtol = 2e-3
    max_rel_diff = 0.0

    for age_group_start in [0, 20, 40]:
        sample_age_Gyr = float(ref_ages[age_group_start])
        shipped_row = _SHIPPED_VALUES[sample_age_Gyr]

        for wi_local in range(20):
            row_idx = age_group_start + wi_local
            source_wl = ref_wavelengths[row_idx]
            source_flux_lambda = ref_fluxes[row_idx]

            converted = MOD.convert_flux_erg_a_to_lsun_hz(
                np.asarray(source_flux_lambda), np.asarray(source_wl)
            )

            shipped_val = shipped_row[wi_local]

            if abs(shipped_val) > 1e-30:
                rel_diff = abs(converted - shipped_val) / abs(shipped_val)
            else:
                rel_diff = abs(converted)

            if rel_diff > max_rel_diff:
                max_rel_diff = rel_diff

    assert max_rel_diff <= rtol, (
        f"Parity test failed: max relative difference = {max_rel_diff:.6e} > "
        f"rtol={rtol:.6e}. "
        "Expected agreement is ~5e-4 from float rounding in the source table and "
        "HDF5 repackaging."
    )
