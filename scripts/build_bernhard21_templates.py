#!/usr/bin/env python3
"""Build Bernhard+2021 AGN IR template tables from iragnsep CSV.

Reads an iragnsep ``iragnsep_templ.csv`` export and writes an .npz with
float64 arrays:

- ``wave_aa``: wavelength [AA], ascending (micron * 1e4)
- ``agn_a``: nu L_nu [Lsun], template A
- ``agn_b``: nu L_nu [Lsun], template B
- ``agn_siem``: nu L_nu [Lsun], silicate emission template
- Six asymmetric error columns: ``eA_up, eA_down, eB_up, eB_down, eS_up, eS_down``
- ``source``: scalar string ``'iragnsep v7.3.2, Bernhard et al. 2021'``

The CSV column convention is nuL_nu [Lsun] with log-normalization free.

Usage
-----
    python scripts/build_bernhard21_templates.py <csv> <npz>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build Bernhard+2021 AGN IR template tables from iragnsep CSV"
    )
    parser.add_argument("csv", help="Path to the iragnsep iragnsep_templ.csv input file")
    parser.add_argument("out", help="Path to the output .npz file")
    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    if not csv_path.exists():
        sys.exit(f"CSV not found at {csv_path}")

    d = np.genfromtxt(str(csv_path), delimiter=",", names=True)
    lam_mic = d["lambda_mic"]
    agn_a = d["AGN_A"]
    agn_b = d["AGN_B"]
    agn_siem = d["AGN_Siem"]
    eA_up = d["eAGN_A_up"]
    eA_down = d["eAGN_A_down"]
    eB_up = d["eAGN_B_up"]
    eB_down = d["eAGN_B_down"]
    eS_up = d["eAGN_Siem_up"]
    eS_down = d["eAGN_Siem_down"]

    # Convert wavelength to Angstrom (1 micron = 1e4 Angstrom)
    wave_aa = lam_mic * 1e4  # ascending already

    out = {
        "wave_aa": wave_aa.astype(np.float64),
        "agn_a": agn_a.astype(np.float64),
        "agn_b": agn_b.astype(np.float64),
        "agn_siem": agn_siem.astype(np.float64),
        "eA_up": eA_up.astype(np.float64),
        "eA_down": eA_down.astype(np.float64),
        "eB_up": eB_up.astype(np.float64),
        "eB_down": eB_down.astype(np.float64),
        "eS_up": eS_up.astype(np.float64),
        "eS_down": eS_down.astype(np.float64),
        "source": np.array("iragnsep v7.3.2, Bernhard et al. 2021", dtype=np.str_),
    }

    npz_path = Path(args.out)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(str(npz_path), **out)
    size_mb = npz_path.stat().st_size / 1e6
    print(f"Wrote {npz_path} ({size_mb:.3f} MB compressed)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
