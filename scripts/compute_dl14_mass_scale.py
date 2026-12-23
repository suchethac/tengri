#!/usr/bin/env python3
import io
from pathlib import Path

import numpy as np

from tengri.components.dust.emission.templates._dl14_mass_scale import (
    DL14_LOG10_P0,
    DL14_QPAH,
)
from tengri.utils.physics_constants import M_PROTON, M_SUN

# DL14 dust models and their q_PAH values (percent)
QPAH_MAP = {
    "000": 0.47,
    "010": 1.12,
    "020": 1.77,
    "030": 2.50,
    "040": 3.19,
    "050": 3.90,
    "060": 4.58,
    "070": 5.26,
    "080": 5.95,
    "090": 6.63,
    "100": 7.32,
}

# Dust mass per H atom (Mdust/MH) for each model
# Source: scripts/convert_dl14_templates.py
MDMH = {
    "000": 0.0100,
    "010": 0.0100,
    "020": 0.0101,
    "030": 0.0102,
    "040": 0.0102,
    "050": 0.0103,
    "060": 0.0104,
    "070": 0.0105,
    "080": 0.0106,
    "090": 0.0107,
    "100": 0.0108,
}


def compute_p0():
    # - Constant
    JY = 1e-23  # Jy to erg/s/cm2/Hz
    C_UM = 2.99792458e14  # c in um/s

    results = []
    model_keys = sorted(QPAH_MAP.keys())

    for key in model_keys:
        # Target file: U=1, Umin=1, gamma=0 (delta function)
        path = Path(f"scratch_dl14/U1.000_1.000_MW3.1_{key}_spec_1.0.dat")
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")

        with open(path) as f:
            lines = f.readlines()

        # Spectrum is the last 1001 lines
        spec_lines = lines[-1001:]
        data = np.genfromtxt(io.BytesIO("".join(spec_lines).encode()), usecols=(0, 2))

        wave_um = data[:, 0]
        j_nu = data[:, 1]

        # Integrate over frequency
        nu = C_UM / wave_um
        # nu is descending (wave_um is ascending from 1 to 10000)
        # integral = -trapz(j_nu, nu)
        integral = -np.trapezoid(j_nu, nu)

        # P_tot = 4 * pi * abs(integral) * JY [erg/s/H]
        p_tot = 4 * np.pi * abs(integral) * JY

        # P0 = P_tot * M_SUN / (M_PROTON * MDMH[key]) [erg/s/Msun_dust]
        p0 = p_tot * M_SUN / (M_PROTON * MDMH[key])

        results.append((QPAH_MAP[key], np.log10(p0), p_tot))

    return results


if __name__ == "__main__":
    res = compute_p0()

    print(f"{'qPAH':>6} {'log10(P0)':>12} {'P_tot':>15}")
    for _i, (q, lp0, pt) in enumerate(res):
        print(f"{q:6.2f} {lp0:12.10f} {pt:15.4e}")

    # Check against module literals
    computed_lp0 = [r[1] for r in res]
    np.testing.assert_allclose(computed_lp0, DL14_LOG10_P0, atol=1e-10)
    np.testing.assert_allclose(DL14_QPAH, [r[0] for r in res], atol=1e-10)
    print("\nModule literals match computed values.")
