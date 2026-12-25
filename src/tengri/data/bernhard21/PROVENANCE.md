# AGN IR Templates — Bernhard et al. 2021 (MNRAS 503, 2598)

## CSV Source

**File**: `iragnsep/iragnsep_templ.csv`
**Package**: iragnsep v7.3.2 (MIT License; Copyright (c) 2020 Emmanuel Bernhard)

The CSV contains 4000 wavelength rows from 0.1 µm to 997.7 µm, uniform in ln λ,
followed by galaxy columns (ignored here), then:

- `AGN_A` — intrinsic AGN continuum template A
- `AGN_B` — intrinsic AGN continuum template B
- `AGN_Siem` — silicate-emission template; in νL_ν its main peak is at 10.8 µm and a second at 17.7 µm (0.69 of the main peak), measured on the table
- Asymmetric error columns: `eAGN_A_up/down`, `eAGN_B_up/down`, `eAGN_Siem_up/down`

All νL_ν values are in [Lsun], with a free log-normalization convention when fit.

**Extraction**: loaded via `np.genfromtxt` with column names; wavelength converted
to ascending Angstrom via `λ [Å] = λ [µm] × 1e4`.

**Used by**: `src/tengri/components/agn/bernhard21.py` — the standalone function
`bernhard21_agn_lnu(wave_aa, log_l_ir, log_si_ratio, *, template)`, which
evaluates the AGN_A, AGN_B and AGN_Siem templates at a rest-frame wavelength
grid.

## Licence of the source data

The iragnsep source data is distributed under the MIT licence. Reproduced in
full, including the copyright line:

```
MIT License

Copyright (c) 2020 Emmanuel Bernhard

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
```

## See also

- `agn_bbb/PROVENANCE.md` — richards2006 (Richards+2006 mean quasar SED).
