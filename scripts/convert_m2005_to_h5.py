"""Convert Maraston (2005) SSP spectra to a tengri HDF5 grid.

Source: the ``sed.<imf><metallicity>.rhb`` tables of Maraston (2005) [1]_ with the red
horizontal branch, which CIGALE ships under ``database_builder/maraston2005/data``
(https://gitlab.lam.fr/cigale/cigale)::

    sed.krz002.rhb     (Kroupa, Z = 0.02)
    sed.ssz0001.rhb    (Salpeter, Z = 0.001)

Each table holds one metallicity in four columns: age [Gyr], [Z/H], wavelength
[Angstrom] and luminosity [erg/s/Angstrom per Msun formed], with the wavelengths of one
age in consecutive rows.

The grid holds ``L_nu = L_lambda * lambda**2 / c / L_sun`` in Lsun/Hz/Msun with the IAU
2015 solar luminosity, the unit ``load_ssp_data`` reads. The tables carry no surviving
mass, so the grid has none, and ``load_ssp_data`` warns that it uses a fit for it.

Usage::

    python scripts/convert_m2005_to_h5.py --input-dir maraston2005 --imf kroupa \\
        --output ssp_m2005_kroupa.h5

References
----------
.. [1] Maraston, C. 2005, MNRAS, 362, 799, doi:10.1111/j.1365-2966.2005.09270.x.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

C_ANGSTROM_PER_S = 2.99792458e18
#: IAU 2015 nominal solar luminosity [erg/s].
LSUN_ERG_PER_S = 3.828e33
IMF_CODES = {"kroupa": "krz", "salpeter": "ssz"}
#: Metallicity code in the file name to total metal mass fraction Z.
METALLICITIES = {"0001": 0.001, "001": 0.01, "002": 0.02, "004": 0.04}


def convert_flux_erg_a_to_lsun_hz(flux_erg_per_a: np.ndarray, wave_a: np.ndarray) -> np.ndarray:
    """Convert erg/s/Angstrom to Lsun/Hz; ``wave_a`` [Angstrom] is the last axis."""
    return flux_erg_per_a * wave_a**2 / C_ANGSTROM_PER_S / LSUN_ERG_PER_S


def read_m2005(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one table: wavelength [A], age [Gyr], luminosity [erg/s/A/Msun] (age, wave)."""
    age, _, wave, flux = np.loadtxt(path, unpack=True, ndmin=2)
    ages, waves = np.unique(age), np.unique(wave)
    shape = (len(ages), len(waves))
    if len(flux) != len(ages) * len(waves) or not (
        np.array_equal(age.reshape(shape), np.broadcast_to(ages[:, None], shape))
        and np.array_equal(wave.reshape(shape), np.broadcast_to(waves, shape))
    ):
        raise ValueError(f"{path.name}: not a full table of ages by wavelengths")
    return waves, ages, flux.reshape(shape)


def convert_m2005(input_dir: Path, output_path: Path, imf: str) -> None:
    """Write the tables of one IMF in ``input_dir`` to one grid, ordered by metallicity."""
    prefix = f"sed.{IMF_CODES[imf]}"
    found = {}
    for path in Path(input_dir).glob(f"{prefix}*.rhb"):
        code = path.name.removeprefix(prefix).removesuffix(".rhb")
        if code not in METALLICITIES:
            raise ValueError(
                f"{path.name}: metallicity code is not one of {sorted(METALLICITIES)}"
            )
        found[METALLICITIES[code]] = path
    if not found:
        raise FileNotFoundError(f"no {prefix}*.rhb files in {input_dir}")

    metallicities = sorted(found)
    tables = [read_m2005(found[z]) for z in metallicities]
    wave, age_gyr = tables[0][:2]
    for z, table in zip(metallicities, tables, strict=True):
        if not (np.array_equal(table[0], wave) and np.array_equal(table[1], age_gyr)):
            raise ValueError(f"{found[z].name}: wavelengths or ages differ from the other files")

    flux = np.stack([convert_flux_erg_a_to_lsun_hz(t[2], wave) for t in tables])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as f:
        f["ssp_wave"] = wave
        f["ssp_lg_age_gyr"] = np.log10(age_gyr)
        f["ssp_lgmet"] = np.log10(metallicities)
        f.create_dataset("ssp_flux", data=flux.astype(np.float32), compression="gzip")
        f.attrs["flux_units"] = "Lsun/Hz/Msun"
        f.attrs["lsun_erg_per_s"] = LSUN_ERG_PER_S
        f.attrs["imf"] = imf
        f.attrs["metallicity_axis"] = "total Z"
    print(f"wrote {output_path}: {flux.shape} (metallicity, age, wavelength), {imf} IMF")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="directory of .rhb tables")
    parser.add_argument("--imf", choices=sorted(IMF_CODES), required=True)
    parser.add_argument("--output", type=Path, required=True, help="HDF5 grid to write")
    args = parser.parse_args()
    convert_m2005(args.input_dir, args.output, args.imf)


if __name__ == "__main__":
    main()
