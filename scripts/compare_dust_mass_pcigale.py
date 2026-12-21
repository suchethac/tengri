#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Compare tengri's Draine & Li dust-mass scale with pcigale's ``dust.mass`` (#4003).

pcigale computes ``dust.mass = L / emissivity``, with the emissivity [W/kg] the integral of
its mixed (1 - gamma) single-U + gamma power-law spectrum per kg of dust. tengri computes
``log10 M = log10 L - log10 P0(q_PAH) - log10 <U>``. So the two agree when pcigale's
emissivity, in erg/s per Msun, equals tengri's P0 <U>; this script compares exactly that.

pcigale and tengri need different numpy versions, so it runs in two steps:

    # 1. in a pcigale environment (pcigale 2025.1 from https://gitlab.lam.fr/cigale/cigale,
    #    git-lfs data, numpy < 2.4, ``python setup.py build``):
    python scripts/compare_dust_mass_pcigale.py cigale out.json
    # 2. in tengri's environment:
    python scripts/compare_dust_mass_pcigale.py compare out.json

Measured 2026-12-20 (pcigale 2025.1): DL07 within 0.19 %, DL14 within 0.06 %, <U> equal to
1e-16, at q_PAH 3 values x U_min 1/5/25 x gamma 0/0.1.
"""

from __future__ import annotations

import itertools
import json
import sys

GRID = {
    "dl2007": {
        "qpah": [0.47, 2.50, 4.58],
        "umin": [1.0, 5.0, 25.0],
        "gamma": [0.0, 0.1],
        "umax": [1e6],
    },
    "dl2014": {
        "qpah": [0.47, 2.50, 7.32],
        "umin": [1.0, 5.0, 25.0],
        "gamma": [0.0, 0.1],
        "alpha": [2.0],
    },
}


def cigale(path: str) -> None:
    """Write pcigale's emissivity [W/kg] and <U> at every grid point to ``path``."""
    from pcigale.sed_modules import get_module

    rows = []
    for name, axes in GRID.items():
        for values in itertools.product(*axes.values()):
            par = dict(zip(axes, values, strict=True))
            module = get_module(name, **par)
            rows.append(
                {
                    "model": name,
                    **par,
                    "emissivity_W_per_kg": float(module.emissivity),
                    "umean": float(module.umean),
                }
            )
    with open(path, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"wrote {len(rows)} points to {path}")


def compare(path: str) -> None:
    """Print tengri P0 <U> against pcigale's emissivity at each point, and the worst case."""
    import numpy as np

    from tengri.components.dust.emission.templates import draine_li as dl
    from tengri.utils.physics_constants import M_SUN  # [g]

    tables = {
        "dl2007": (dl._DL07_QPAH_GRID, dl._DL07_LOG10_P0_NODES, 1.0e6),
        "dl2014": (dl._DL14_QPAH_GRID, dl._DL14_LOG10_P0_NODES, 1.0e7),
    }
    with open(path) as f:
        rows = json.load(f)
    worst: dict[str, float] = {}
    for r in rows:
        grid, nodes, umax = tables[r["model"]]
        umean = float(dl._dl_umean(r["umin"], r["gamma"], umax, r.get("alpha", 2.0)))
        log_tengri = float(dl._dl_log_p0_at_qpah(r["qpah"], grid, nodes)) + np.log10(umean)
        log_cigale = np.log10(r["emissivity_W_per_kg"] * 1.0e7 * M_SUN / 1.0e3)
        diff = log_tengri - log_cigale
        worst[r["model"]] = max(worst.get(r["model"], 0.0), abs(diff))
        print(
            f"{r['model']} qpah={r['qpah']} umin={r['umin']} gamma={r['gamma']}: "
            f"{diff:+.4f} dex, <U> rel {umean / r['umean'] - 1:+.1e}"
        )
    for model, w in worst.items():
        print(f"{model}: max |tengri - pcigale| = {w:.4f} dex ({(10**w - 1) * 100:.2f} %)")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("cigale", "compare"):
        sys.exit(__doc__)
    {"cigale": cigale, "compare": compare}[sys.argv[1]](sys.argv[2])
