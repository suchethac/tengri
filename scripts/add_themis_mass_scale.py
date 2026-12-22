#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Add the THEMIS dust-mass scale to ``data/themis_templates.h5`` (#4003).

The shipped THEMIS spectra are normalized (integral over nu = 1), so they carry no
dust mass. This script adds the power each H nucleon radiates at U = 1, per q_hAC
node, from the per-H spectra the shipped file was built from, and the two published
dust-to-H mass ratios. Every existing dataset and attribute stays byte-identical.

Source: CIGALE's copy of the THEMIS DustEM spectra (Jones et al. 2017), one file per
q_hAC model at U = 1::

    https://gitlab.lam.fr/api/v4/projects/cigale%2Fcigale/repository/files/
    database_builder%2Fthemis%2Fdata%2FU1.000_1.000_MW3.1_<jm>%2Fspec_1.0.dat/raw?ref=master

Columns: lambda [um], nu dP/dnu [erg s^-1 H^-1], j_nu [Jy cm^2 sr^-1 H^-1], ...

Before writing, the script checks that each source spectrum, normalized as
``single_u`` is, equals ``single_u`` at U = 1 on the node it is assigned to
(relative difference below 1e-6 where ``single_u`` exceeds 1e-3 of its peak), which
also fixes the node order.

Usage::

    python scripts/add_themis_mass_scale.py <dir with the 11 spec files> \
        [--h5 data/themis_templates.h5]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import re
from pathlib import Path

import h5py
import numpy as np

C_AA = 2.99792458e18  # speed of light [Angstrom/s]
JY = 1.0e-23  # erg s^-1 cm^-2 Hz^-1

#: CIGALE model codes, in the order of the shipped ``qhac_grid``.
MODELS = ("000", "010", "020", "030", "040", "050", "060", "070", "080", "090", "100")
#: CIGALE's q_hAC per model (``database_builder/themis/__init__.py``); the shipped
#: ``qhac_grid`` [%] is 100 * qhac / 2.2.
CIGALE_QHAC = (0.02, 0.06, 0.10, 0.14, 0.17, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40)
URL = (
    "https://gitlab.lam.fr/api/v4/projects/cigale%2Fcigale/repository/files/"
    "database_builder%2Fthemis%2Fdata%2FU1.000_1.000_MW3.1_{jm}%2Fspec_1.0.dat/raw?ref=master"
)
NEW_DATASET = "power_per_h_u1"
SHAPE_RTOL = 1.0e-6

ATTRS = {
    "md_over_mh_jones2017": 7.4e-3,
    "md_over_mh_jones2017_source": (
        "Jones et al. 2017, A&A 602, A46, Table 1 (THEMIS elemental abundance "
        "requirements), thin a-C mantles: 1.7e-3 (nano a-C) + 6.0e-4 (large a-C:H/a-C) "
        "+ 5.1e-3 (large a-Sil/a-C); CIGALE's database_builder/themis uses 7.4e-3"
    ),
    "md_over_mh_hensley_draine2023": 6.6e-3,
    "md_over_mh_hensley_draine2023_source": (
        "Hensley & Draine 2023, ApJ 948, 55 (arXiv:2208.12365), subsection "
        "'Comparison with Previous Models': THEMIS dust to gas mass ratio 0.0066"
    ),
    "md_over_mh_default": "jones2017",
    "power_per_h_u1_unit": "erg s-1 per H nucleon, at U = 1, aligned with qhac_grid",
    "power_per_h_u1_formula": (
        "4 pi int j_nu dnu (trapezoid in nu over the full 576-point source grid)"
    ),
}


def _load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return wavelength [um] and j_nu [Jy cm^2 sr^-1 H^-1] from one CIGALE spec file."""
    number = re.compile(r"^\s*[0-9.]+(?:[eE][-+]?\d+)?\s+[0-9.]")
    rows = [line.split() for line in path.read_text().splitlines() if number.match(line)]
    table = np.array([[float(x) for x in row[:3]] for row in rows])
    return table[:, 0], table[:, 2]


def _power_and_shape(path: Path, wave_aa: np.ndarray) -> tuple[float, np.ndarray]:
    """Power per H at U = 1 [erg/s] and the spectrum normalized like ``single_u``."""
    um, jnu = _load(path)
    if not np.allclose(um * 1.0e4, wave_aa, rtol=1.0e-12, atol=0.0):
        raise SystemExit(f"{path.name}: wavelength grid differs from the shipped one")
    lnu = 4.0 * np.pi * jnu * JY
    nu = C_AA / wave_aa
    power = float(abs(np.trapezoid(lnu, nu)))
    return power, lnu / power


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--h5", type=Path, default=Path("data/themis_templates.h5"))
    args = parser.parse_args()

    with h5py.File(args.h5, "r") as f:
        wave = f["wavelength_aa"][()]
        qhac = f["qhac_grid"][()]
        umin = f["umin_grid"][()]
        single_u = f["single_u"][()]
    if not np.allclose(qhac, 100.0 * np.asarray(CIGALE_QHAC) / 2.2, rtol=1.0e-12):
        raise SystemExit(f"qhac_grid {qhac} is not 100 * CIGALE qhac / 2.2")
    iu = int(np.flatnonzero(umin == 1.0)[0])

    power, sha = [], {}
    for k, jm in enumerate(MODELS):
        path = args.source_dir / f"U1.000_1.000_MW3.1_{jm}_spec_1.0.dat"
        p, shape = _power_and_shape(path, wave)
        ref = single_u[k, iu]
        mask = ref > 1.0e-3 * ref.max()
        worst = float(np.max(np.abs(shape[mask] / ref[mask] - 1.0)))
        if worst > SHAPE_RTOL:
            raise SystemExit(f"{jm}: shape differs from single_u node {k} by {worst:.2e}")
        power.append(p)
        sha[jm] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{jm} -> node {k} (qhac {qhac[k]:.4f} %): shape rel diff {worst:.1e}, P_H {p:.6e}")

    with h5py.File(args.h5, "a") as f:
        if NEW_DATASET in f:
            del f[NEW_DATASET]
        f.create_dataset(NEW_DATASET, data=np.asarray(power, dtype=np.float64))
        for key, value in ATTRS.items():
            f.attrs[key] = value
        f.attrs["power_per_h_u1_source_url"] = URL
        f.attrs["power_per_h_u1_source_sha256"] = " ".join(f"{jm}:{h}" for jm, h in sha.items())
        f.attrs["power_per_h_u1_added"] = (
            f"{datetime.date.today().isoformat()} by scripts/add_themis_mass_scale.py"
        )
    print(f"wrote {NEW_DATASET} and {len(ATTRS) + 3} attributes to {args.h5}")


if __name__ == "__main__":
    main()
