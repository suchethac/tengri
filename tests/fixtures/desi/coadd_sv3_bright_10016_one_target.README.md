# Single-target DESI DR1 coadd (issue #1682)

File: `tests/fixtures/desi/coadd_sv3_bright_10016_one_target.fits`

## Data Source
- Coadd file: `coadd-sv3-bright-10016.fits`, from https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/healpix/sv3/bright/100/10016/
- Redshift file: `redrock-sv3-bright-10016.fits`, same directory
- To regenerate, download both files into `.desi_raw/` (not committed)
## Selection Rule
- SPECTYPE==GALAXY, ZWARN==0
- Selected TARGETID=39633166985596017, z=0.115321
- Chosen as the highest median R-camera SNR (flux*sqrt(ivar), mask==0 and ivar>0) among them
- Median SNR per camera: B 4.15, R 11.65, Z 16.54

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
