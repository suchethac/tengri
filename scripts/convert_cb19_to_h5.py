"""Convert Charlot & Bruzual 2019 (CB19) SSP spectra to a tengri HDF5 grid.

Source: the FITS files under http://www.bruzual.org/CB19/, one directory per IMF
(``ChabrierIMF``, ``KroupaIMF``, ``SalpeterIMF``) and upper mass limit (``Mup100``,
...). Put the files of one IMF and one upper mass limit in a directory of their own::

    cb2019_z020_chab_hr_xmilesi_ssp.fits(Chabrier, Z=0.020)

Each file holds one metallicity:

- extension 1: column ``Wavelength`` [Angstrom], then one spectrum per age
  [Lsun/Angstrom per Msun formed];
- extension 2: ``Mtot``, living stars plus remnants [Msun per Msun formed];
- extension 5: ``age-yr`` [yr].

The grid holds ``L_nu = L_lambda * lambda**2 / c`` in Lsun/Hz/Msun, the unit
``load_ssp_data`` reads. The files' solar luminosity is 3.826e33 erg/s (the value
CIGALE's CB19 builder uses [1]_); it is written as the ``lsun_erg_per_s`` attribute, and
the loader rescales to the IAU value from it. The age-zero spectrum equals the one at
the next age (1.5e4 yr) and is dropped, because the age axis is logarithmic.

Usage::

    python scripts/convert_cb19_to_h5.py --input-dir cb19_chabrier --output ssp_cb19_chabrier.h5

References
----------
.. [1] Boquien, M. et al. 2019, A&A, 622, A103, doi:10.1051/0004-6361/201834156.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import h5py
import numpy as np
from astropy.io import fits

C_ANGSTROM_PER_S = 2.99792458e18
#: Solar luminosity of the CB19 files [erg/s].
LSUN_CB19_ERG_PER_S = 3.826e33
IMF_NAMES = {"chab": "chabrier", "kroup": "kroupa", "salp": "salpeter"}
#: ``cb2019_z<digits>_<imf>_...fits``; the digits are the decimals of Z (z0001 is 0.0001).
_NAME = re.compile(r"cb2019_z(\d+)_(chab|kroup|salp)(_MU\d+)?_.*\.fits")


def parse_name(path: Path) -> tuple[float, str, str]:
    """Return (Z, IMF name, upper-mass tag) from a CB19 file name."""
    match = _NAME.fullmatch(path.name)
    if match is None or int(match[1]) == 0:
        raise ValueError(f"{path.name}: expected cb2019_z<digits>_<chab|kroup|salp>_*.fits, Z > 0")
    return float(f"0.{match[1]}"), IMF_NAMES[match[2]], match[3] or ""


def convert_flux_lsun_a_to_lsun_hz(flux_lsun_per_a: np.ndarray, wave_a: np.ndarray) -> np.ndarray:
    """Convert Lsun/Angstrom to Lsun/Hz; ``wave_a`` [Angstrom] is the last axis."""
    return flux_lsun_per_a * wave_a**2 / C_ANGSTROM_PER_S


def read_cb19(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read one file: wavelength [A], age [yr], flux [Lsun/A/Msun] (age, wave), surviving mass."""
    with fits.open(path) as hdus:
        sed = hdus[1].data
        wave = np.asarray(sed["Wavelength"], dtype=np.float64)
        flux = np.array([sed.field(i) for i in range(1, len(sed.columns))], dtype=np.float64)
        mass = np.asarray(hdus[2].data["Mtot"], dtype=np.float64)
        age_yr = np.asarray(hdus[5].data["age-yr"], dtype=np.float64)
    if not len(flux) == len(mass) == len(age_yr):
        raise ValueError(
            f"{path.name}: {len(flux)} spectra, {len(mass)} masses, {len(age_yr)} ages"
        )
    keep = age_yr > 0.0
    return wave, age_yr[keep], flux[keep], mass[keep]


def convert_cb19(input_dir: Path, output_path: Path) -> None:
    """Write every CB19 file in ``input_dir`` to one grid, ordered by metallicity."""
    paths = sorted(Path(input_dir).glob("*.fits"))
    if not paths:
        raise FileNotFoundError(f"no .fits files in {input_dir}")
    named = sorted((*parse_name(p), p) for p in paths)
    if len({(imf, upper) for _, imf, upper, _ in named}) > 1:
        raise ValueError(f"{input_dir} mixes IMFs or upper mass limits; convert them separately")
    if len({z for z, *_ in named}) < len(named):
        raise ValueError(f"{input_dir} holds two files of the same metallicity")

    tables = [read_cb19(p) for *_, p in named]
    wave, age_yr = tables[0][:2]
    for (*_, path), table in zip(named, tables, strict=True):
        if not (np.array_equal(table[0], wave) and np.array_equal(table[1], age_yr)):
            raise ValueError(f"{path.name}: wavelengths or ages differ from {named[0][-1].name}")

    flux = np.stack([convert_flux_lsun_a_to_lsun_hz(t[2], wave) for t in tables])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as f:
        f["ssp_wave"] = wave
        f["ssp_lg_age_gyr"] = np.log10(age_yr) - 9.0
        f["ssp_lgmet"] = np.log10([z for z, *_ in named])
        f.create_dataset("ssp_flux", data=flux.astype(np.float32), compression="gzip")
        f["ssp_mass_remaining"] = np.stack([t[3] for t in tables])
        f.attrs["flux_units"] = "Lsun/Hz/Msun"
        f.attrs["lsun_erg_per_s"] = LSUN_CB19_ERG_PER_S
        f.attrs["imf"] = named[0][1]
        f.attrs["metallicity_axis"] = "total Z"
    print(f"wrote {output_path}: {flux.shape} (metallicity, age, wavelength), {named[0][1]} IMF")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="CB19 .fits files, one IMF")
    parser.add_argument("--output", type=Path, required=True, help="HDF5 grid to write")
    args = parser.parse_args()
    convert_cb19(args.input_dir, args.output)


if __name__ == "__main__":
    main()
