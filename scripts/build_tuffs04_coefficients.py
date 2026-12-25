#!/usr/bin/env python3
"""Build ``src/tengri/data/tuffs04/tuffs04_coefficients.npz`` from the Lightning SED save.

Reads an IDL save file (``.sav``) given on the command line that holds the
Popescu et al. (2011, A&A 527, A109) CDS table ``coeff.dat`` repackaged by the
Lightning SED code (MIT license; full notice in
``src/tengri/data/tuffs04/PROVENANCE.md``): arrays ``adisk``, ``atdisk``,
``abulge``, each of numpy shape ``(6, 14, 7)`` = [poly coeff j=0..5, band,
tau], in float32.

Writes ``src/tengri/data/tuffs04/tuffs04_coefficients.npz`` with float64 arrays
``disk``, ``thin_disk``, ``bulge`` of shape ``(7, 14, 6)`` = [tau, band, coeff]
(transposed from the save), plus ``tau_b_f`` (7,) and ``wave_aa`` (14,).

The bands are, in Angstrom::

    (
        912,
        1350,
        1500,
        1650,
        2000,
        2200,
        2500,
        2800,
        3650,
        4430,
        5640,
        8090,
    )
    12590, 22000

and the tau_B^f nodes are::

    0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 8.0

Usage::

    python scripts/build_tuffs04_coefficients.py /path/to/tuffs_coeff.sav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import readsav

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "src" / "tengri" / "data" / "tuffs04" / "tuffs04_coefficients.npz"

# Order matches the CDS table coeff.dat as repackaged by Lightning.
BANDS_AA = np.array(
    [912, 1350, 1500, 1650, 2000, 2200, 2500, 2800, 3650, 4430, 5640, 8090, 12590, 22000],
    dtype=np.float64,
)

# Face-on B-band optical depth nodes.
TAU_B_F = np.array([0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=np.float64)

# Source array names in the save, mapped to the stored component names.
_SOURCE_NAMES = {"adisk": "disk", "atdisk": "thin_disk", "abulge": "bulge"}


def _build(sav_path: Path) -> dict[str, np.ndarray]:
    saved = readsav(str(sav_path))
    missing = [name for name in _SOURCE_NAMES if name not in saved]
    if missing:
        raise SystemExit(f"save file {sav_path} lacks arrays: {', '.join(missing)}")

    out: dict[str, np.ndarray] = {}
    for src_name, out_name in _SOURCE_NAMES.items():
        arr = np.asarray(saved[src_name], dtype=np.float64)
        if arr.shape != (6, 14, 7):
            raise SystemExit(
                f"{src_name} has shape {arr.shape}, expected (6, 14, 7) = [coeff, band, tau]"
            )
        # Save stores [coeff j=0..5, band, tau]; store [tau, band, coeff].
        out[out_name] = np.transpose(arr, (2, 1, 0))

    out["tau_b_f"] = TAU_B_F
    out["wave_aa"] = BANDS_AA
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the Tuffs+2004 / Popescu+2011 coefficient npz from a Lightning .sav."
    )
    parser.add_argument(
        "sav_path",
        type=Path,
        help="Path to the Lightning SED .sav holding adisk, atdisk, abulge.",
    )
    args = parser.parse_args(argv)

    if not args.sav_path.exists():
        raise SystemExit(f"save file not found: {args.sav_path}")

    arrays = _build(args.sav_path)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_PATH, **arrays)
    print(f"wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
