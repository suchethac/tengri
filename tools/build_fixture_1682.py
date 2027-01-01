# SPDX-License-Identifier: BSD-3-Clause
# ruff: noqa: E501  (README template holds the DESI acknowledgement verbatim)
"""Build the single-target DESI DR1 coadd fixture for #1682.

Reads ``.desi_raw/coadd-sv3-bright-10016.fits`` and ``redrock-sv3-bright-10016.fits``
(DR1, iron, healpix sv3/bright/10016; not committed), picks the GALAXY with
ZWARN == 0 and the highest median R-camera SNR, and writes that one target as a
coadd FITS that ``tengri.io.read_spectrum(path, "desi")`` reads, plus its README.

Run: ``.venv/bin/python tools/build_fixture_1682.py``
"""

from pathlib import Path

import numpy as np
from astropy.io import fits

RAW = Path(".desi_raw")
OUT = Path("tests/fixtures/desi/coadd_sv3_bright_10016_one_target.fits")
CAMERAS = ("B", "R", "Z")

README = """# Single-target DESI DR1 coadd (issue #1682)

File: `tests/fixtures/desi/coadd_sv3_bright_10016_one_target.fits`

## Data Source
- Coadd file: `coadd-sv3-bright-10016.fits`, from https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/healpix/sv3/bright/100/10016/
- Redshift file: `redrock-sv3-bright-10016.fits`, same directory
- To regenerate, download both files into `.desi_raw/` (not committed)
## Selection Rule
- SPECTYPE==GALAXY, ZWARN==0
- Selected TARGETID={tid}, z={z:.6f}
- Chosen as the highest median R-camera SNR (flux*sqrt(ivar), mask==0 and ivar>0) among them
- Median SNR per camera: {snr}

## Wavelength Range
- B camera: 3600.0 - 5800.0 A (2751 pixels)
- R camera: 5760.0 - 7620.0 A (2326 pixels)
- Z camera: 7520.0 - 9824.0 A (2881 pixels)

## Regenerate Command
.venv/bin/python tools/build_fixture_1682.py

## Data License
DESI DR1 data are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0); see https://data.desi.lbl.gov/doc/releases/dr1/ and https://data.desi.lbl.gov/doc/acknowledgments/.

- Citation: DESI Collaboration et al. (2026), "Data Release 1 of the Dark Energy Spectroscopic Instrument", AJ 171, 285 (https://ui.adsabs.harvard.edu/abs/2026AJ....171..285D/abstract).
- Changes made: this fixture is a full-wavelength-range subset of the two files above (one target, full wavelength per camera: wavelength, flux, inverse variance, mask and resolution-matrix rows), rows sliced unchanged into a single-target coadd FITS by `tools/build_fixture_1682.py`. No values were otherwise modified.

### DESI acknowledgement (verbatim, as DESI requires in derived works)
This research used data obtained with the Dark Energy Spectroscopic Instrument (DESI). DESI construction and operations is managed by the Lawrence Berkeley National Laboratory. This material is based upon work supported by the U.S. Department of Energy, Office of Science, Office of High-Energy Physics, under Contract No. DE–AC02–05CH11231, and by the National Energy Research Scientific Computing Center, a DOE Office of Science User Facility under the same contract. Additional support for DESI was provided by the U.S. National Science Foundation (NSF), Division of Astronomical Sciences under Contract No. AST-0950945 to the NSF’s National Optical-Infrared Astronomy Research Laboratory; the Science and Technology Facilities Council of the United Kingdom; the Gordon and Betty Moore Foundation; the Heising-Simons Foundation; the French Alternative Energies and Atomic Energy Commission (CEA); the National Council of Humanities, Science and Technology of Mexico (CONAHCYT); the Ministry of Science and Innovation of Spain (MICINN), and by the DESI Member Institutions: www.desi.lbl.gov/collaborating-institutions. The DESI collaboration is honored to be permitted to conduct scientific research on I’oligam Du’ag (Kitt Peak), a mountain with particular significance to the Tohono O’odham Nation. Any opinions, findings, and conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the U.S. National Science Foundation, the U.S. Department of Energy, or any of the listed funding agencies.
"""


def _median_snr(hdul, cam: str, row: int) -> float:
    flux, ivar = hdul[f"{cam}_FLUX"].data[row], hdul[f"{cam}_IVAR"].data[row]
    good = (hdul[f"{cam}_MASK"].data[row] == 0) & (ivar > 0)
    return float(np.median(flux[good] * np.sqrt(ivar[good])))


def main() -> None:
    coadd = fits.open(RAW / "coadd-sv3-bright-10016.fits")
    zcat = fits.open(RAW / "redrock-sv3-bright-10016.fits")["REDSHIFTS"].data
    tids = coadd["FIBERMAP"].data["TARGETID"]
    ok = (np.char.strip(zcat["SPECTYPE"].astype(str)) == "GALAXY") & (zcat["ZWARN"] == 0)
    candidates = [int(np.flatnonzero(tids == t)[0]) for t in zcat["TARGETID"][ok]]
    row = max(candidates, key=lambda r: _median_snr(coadd, "R", r))
    tid = int(tids[row])
    z = float(zcat["Z"][zcat["TARGETID"] == tid][0])
    snr = ", ".join(f"{c} {_median_snr(coadd, c, row):.2f}" for c in CAMERAS)

    hdus = [fits.PrimaryHDU(header=coadd[0].header)]
    fm = coadd["FIBERMAP"]
    hdus.append(fits.BinTableHDU(fm.data[row : row + 1], header=fm.header, name="FIBERMAP"))
    for cam in CAMERAS:
        hdus.append(
            fits.ImageHDU(
                coadd[f"{cam}_WAVELENGTH"].data, header=coadd[f"{cam}_WAVELENGTH"].header
            )
        )
        for ext in ("FLUX", "IVAR", "MASK", "RESOLUTION"):
            src = coadd[f"{cam}_{ext}"]
            hdus.append(fits.ImageHDU(src.data[row : row + 1], header=src.header))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(OUT, overwrite=True, checksum=False)
    OUT.with_suffix(".README.md").write_text(README.format(tid=tid, z=z, snr=snr))
    print(f"TARGETID {tid} z {z:.6f} median SNR {snr}; {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
