#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Extract the Neufeld (2026) H2 population subset used by the #4002 cross-check.

Source: ``h2_population_grids.fits`` from Zenodo, doi:10.5281/zenodo.20663618 (CC BY 4.0),
SHA-256 a6fb8376297f2dbe07650f7939a58135fe384441b4a9b2ad5dfe54b784a9eec5. The grid holds
log10 of the population per statistical weight, normalized per spin isomer, at 161
temperatures (100 to 3981 K, 0.01 dex) and 111 H2 densities (10 to 1e12 cm^-3, 0.1 dex),
for the 8 lowest levels of each isomer, H2 colliders only.

The subset is fixed in advance, not chosen from the agreement: log10 T = 2.0 to 3.3 in
0.1 dex steps (the 100 to 2000 K range of the tengri kernel) and log10 n(H2) = 2 to 8 in
1 dex steps, all 8 levels of both isomers.

Usage::

    python scripts/make_neufeld2026_h2_fixture.py h2_population_grids.fits \\
        tests/fixtures/h2/neufeld2026_h2_population_subset.csv
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

SHA256 = "a6fb8376297f2dbe07650f7939a58135fe384441b4a9b2ad5dfe54b784a9eec5"
LOG_T = np.round(np.arange(2.0, 3.31, 0.1), 2)
LOG_N = np.arange(2, 9)
HEADER = """\
# Subset of the Neufeld (2026) H2 population grids (arXiv:2607.03816), Zenodo
# doi:10.5281/zenodo.20663618, file h2_population_grids.fits (CC BY 4.0), SHA-256
# {sha}. Made by scripts/make_neufeld2026_h2_fixture.py.
# Subset fixed in advance: log10 T = 2.0..3.3 (0.1 dex), log10 n(H2) = 2..8 (1 dex), all 8
# levels of each isomer. H2 colliders only (Flower & Roueff rates, as in the source).
# Columns: log10 T [K] and log10 n(H2) [cm^-3] as on the source grid (rounded to the
# subset node), isomer, J, g (statistical weight), E_K (level energy over k [K], ortho
# measured from para J = 0), log10_pop_per_g (source LOGPOP: log10 of the population per
# weight, normalized per isomer; values below -15 are numerical noise in the source).
"""


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{src}: SHA-256 {digest} is not the recorded {SHA256}")
    h = fits.open(src)
    t = np.asarray(h["TEMPERATURE"].data["T_K"], dtype=float)
    n = np.asarray(h["DENSITY"].data["N_H2"], dtype=float)
    it = [int(np.argmin(np.abs(np.log10(t) - x))) for x in LOG_T]
    in_ = [int(np.argmin(np.abs(np.log10(n) - x))) for x in LOG_N]
    for idx, axis, want in ((it, t, LOG_T), (in_, n, LOG_N)):
        if np.max(np.abs(np.log10(axis[idx]) - want)) > 1.0e-6:
            raise SystemExit("subset node not on the source grid")
    lines = [HEADER.format(sha=SHA256), "log10_T_K,log10_n_H2_cm3,isomer,J,g,E_K,log10_pop_per_g"]
    for iso in ("para", "ortho"):
        lev = h[f"{iso.upper()}_LEVELS"].data
        logpop = np.asarray(h[f"{iso.upper()}_LOGPOP"].data, dtype=float)
        for a, i in enumerate(it):
            for b, j in enumerate(in_):
                for k in range(len(lev)):
                    lines.append(
                        f"{LOG_T[a]:.1f},{LOG_N[b]:d},{iso},{int(lev['J'][k])},{lev['G'][k]:.0f},"
                        f"{lev['ENERGY_K'][k]:.6f},{logpop[i, j, k]:.10g}"
                    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines) - 2} rows to {out}")


if __name__ == "__main__":
    main()
