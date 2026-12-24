# Tuffs+2004 / Popescu+2011 attenuation coefficient table

## tuffs04_coefficients.npz

**Original paper**: Tuffs, R. J., et al. 2004, A&A, 419, 821 ("Modelling the
spectral energy distribution of galaxies. III. Attenuation of stellar light in
spiral galaxies"), DOI: [10.1051/0004-6361:20035689](https://doi.org/10.1051/0004-6361:20035689), arXiv:astro-ph/0401630,
as updated by Popescu, C. C., et al. 2011, A&A, 527, A109,
DOI: [10.1051/0004-6361/201015217](https://doi.org/10.1051/0004-6361/201015217), arXiv:1011.2942.

**Source**: the CDS table ``J/A+A/527/A109/coeff.dat`` (Popescu et al. 2011),
repackaged in the Lightning SED code (Doore et al. 2023, ApJS 266, 39; MIT
license), file ``tuffs_coeff.sav`` (Copyright (c) 2022 Rafael Eufrasio,
Keith Doore, Erik Monson). The save holds arrays ``adisk``, ``atdisk``,
``abulge``, each float32 of shape ``(6, 14, 7)`` = [poly coeff j=0..5, band,
tau], transposed and stored here as float64 arrays ``disk``, ``thin_disk``,
``bulge`` of shape ``(7 tau, 14 band, 6 coeff)``, plus ``tau_b_f`` (7,) and
``wave_aa`` (14,) [Angstrom].

**License**: The numerical data is the Popescu et al. (2011) CDS table itself,
not Lightning code — Lightning only provided the convenient tabulated form.
Lightning is MIT-licensed; the copyright notice is reproduced in full below.
Tengri ships the repackaged table under its own BSD-3-Clause license.

**Wavelength range**: 912 — 22000 Angstrom, 14 band nodes.
**tau_B^f nodes**: 0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 8.0.

**Used by**: `src/tengri/components/dust/tuffs04.py` —
`tuffs04_delta_m(wave_aa, tau_b_f, cos_i, f_clump, b_to_d, population)`.

---

MIT License

Copyright (c) 2022 Rafael Eufrasio
Copyright (c) 2022 Keith Doore
Copyright (c) 2022 Erik Monson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
