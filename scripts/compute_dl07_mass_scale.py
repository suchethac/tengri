#!/usr/bin/env python3
"""Re-derive the DL07 dust-mass scale P0(q_PAH) from the original tables.

Downloads the U = 1 single-U DL07 template files (the seven MW3.1 q_PAH
nodes of the shipped grid), integrates the emissivity over frequency the
way tengri integrates the templates for L_IR (trapezoid in nu = c/lambda
over 1 to 1e4 micron, the source spectra's own range), and converts to
erg/s per solar mass of dust with M_dust/M_H from Draine & Li 2007
Table 3. Prints the table and verifies it against the literals stored in
``tengri.components.dust.emission.templates._dl07_mass_scale`` (10
significant digits).

Usage:
    python scripts/compute_dl07_mass_scale.py [--work-dir scratch_dl07]

The downloaded files are cached under --work-dir/files and deleted with
the work directory; nothing is written under data/.
"""

import argparse
import hashlib
import math
import urllib.request
from pathlib import Path

import numpy as np

from tengri.components.dust.emission.templates._dl07_mass_scale import (
    DL07_LOG10_P0,
    DL07_QPAH,
)
from tengri.utils.physics_constants import C_CGS, M_PROTON, M_SUN

URL_BASE = "https://www.astro.princeton.edu/~draine/dust/irem4/U1.00/"

# q_PAH [percent], M_dust/M_H (Draine & Li 2007, ApJ 657, 810, Table 3),
# and the DL07 model tag in the file name, per node.
MODELS = (
    (0.47, 0.0100, "00"),
    (1.12, 0.0100, "10"),
    (1.77, 0.0101, "20"),
    (2.50, 0.0102, "30"),
    (3.19, 0.0102, "40"),
    (3.90, 0.0103, "50"),
    (4.58, 0.0104, "60"),
)

JY_TO_ERG = 1.0e-23  # 1 Jy = 1e-23 erg s^-1 cm^-2 Hz^-1


def read_template(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Parse one DL07 template file: wavelength [um], j_nu, header power/H.

    j_nu is the third column of the continuous-spectrum rows (three
    columns, wavelength descending in the file), in Jy cm^-2 sr^-1 H^-1.
    """
    wavelengths = []
    j_nu = []
    power_per_h = None
    for line in path.read_text().splitlines():
        if "power/H" in line:
            power_per_h = float(line.split("=")[0].strip())
        parts = line.split()
        if len(parts) == 3:
            try:
                lam = float(parts[0])
                jnu = float(parts[2])
            except ValueError:
                continue
            wavelengths.append(lam)
            j_nu.append(jnu)
    order = np.argsort(wavelengths)  # wavelength ascending, nu descending
    return np.asarray(wavelengths)[order], np.asarray(j_nu)[order], power_per_h


def mass_scale(
    j_nu: np.ndarray, wave_um: np.ndarray, m_dust_over_m_h: float
) -> tuple[float, float]:
    """Return (P0 [erg/s per Msun of dust], power per H [erg/s]) at U = 1."""
    nu = C_CGS / (wave_um * 1.0e-4)  # Hz, descending
    power_per_h = -np.trapezoid(4.0 * math.pi * JY_TO_ERG * j_nu, nu)
    p0 = power_per_h / (M_PROTON * m_dust_over_m_h) * M_SUN
    return p0, power_per_h


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--work-dir",
        default=str(Path(__file__).resolve().parent.parent / "scratch_dl07"),
        help="Directory to cache the downloaded files in (default: scratch_dl07/).",
    )
    args = parser.parse_args()

    files_dir = Path(args.work_dir) / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    qpah = []
    log10_p0 = []
    for q, m_dust_over_m_h, tag in MODELS:
        name = f"U1.00_1.00_MW3.1_{tag}.txt"
        path = files_dir / name
        if not path.exists():
            url = URL_BASE + name
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        wave_um, j_nu, power_per_h = read_template(path)
        p0, power_per_h_integral = mass_scale(j_nu, wave_um, m_dust_over_m_h)
        # The source header quotes its own power/H; the integral must agree
        # to the ASCII release's print precision.
        ratio = power_per_h_integral / power_per_h
        print(
            f"q_PAH={q:.2f}%  range=[{wave_um.min():.3e}, {wave_um.max():.3e}] um  "
            f"sha256={digest}  int/(power/H)={ratio:.5f}  "
            f"P0={p0:.6e}  log10(P0)={format(math.log10(p0), '.10g')}"
        )
        qpah.append(q)
        log10_p0.append(math.log10(p0))

    ok = True
    if tuple(qpah) != tuple(DL07_QPAH):
        ok = False
        print(f"MISMATCH q_PAH: computed {tuple(qpah)} vs module {tuple(DL07_QPAH)}")
    for computed, stored in zip(log10_p0, DL07_LOG10_P0):
        # Stored literals carry 10 significant digits: half an ulp of the
        # last digit is 5e-9 at values near 35.7. Negated form so a NaN
        # computed value (all comparisons False) is caught, not waved through.
        if not abs(computed - stored) <= 5.0e-9:
            ok = False
            print(f"MISMATCH log10(P0): computed {computed:.10f} vs module {stored}")
    print("module matches recomputation" if ok else "MISMATCH: module is stale")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
