# SPDX-License-Identifier: BSD-3-Clause
"""Cross-validation: tengri's non-LTE H2 level populations against Neufeld (2026).

Neufeld (2026, arXiv:2607.03816) publishes non-LTE populations of the 8 lowest levels of
para- and ortho-H2 on a grid of temperature and H2 density, with H2 colliders only and
the Flower & Roueff rates (Zenodo doi:10.5281/zenodo.20663618, CC BY 4.0). The fixture
``tests/fixtures/h2/neufeld2026_h2_population_subset.csv`` is a subset fixed in advance
(log10 T = 2.0 to 3.3 in 0.1 dex, log10 n(H2) = 2 to 8 in 1 dex, all levels), made by
``scripts/make_neufeld2026_h2_fixture.py`` from the file with the SHA-256 it records.

tengri is run the same way: ``rates="flower_roueff1998"``, no atomic H (``h_to_h2 = 0``)
and helium switched off (the H2-He rates zeroed). With helium on, as in tengri's default
(He/H2 = 0.2), the departure coefficients differ from the grid by up to ~34 %: that is the
physics the grid leaves out, not a disagreement.

What this checks: the level equations, the detailed balance, the radiative rates and the
temperature interpolation of the rates. It does not check the collision rates themselves,
since both sides use Flower & Roueff.

Measured on the fixture (2026-12-19):

* departure coefficients b_J, where the grid's b_J > 0.1: median 0.07 %, 95th percentile
  4.6 %, maximum 11.8 % (ortho J = 11 at 398 K, 1e7 cm^-3, b_J = 0.18; next ortho J = 3 at
  158 K, 1e2 cm^-3, b_J = 0.14, 10.9 %). Every point with b_J > 0.2 is within 10 %.
* integrated S(0) to S(7) for a power law dN/dT ~ T^-4.5 between 100 and 2000 K: at most
  0.057 dex (S(7) at 1e2 cm^-3), where the high levels are far from LTE.

Masked as numerical noise of the source: LOGPOP < -15 (the source's own floor), and
b_J > 2, which collisions alone cannot produce (one point, para J = 14 at 398 K and
1e8 cm^-3, has LOGPOP -14.95 and b_J = 255).

Usage:
    pytest -m crossval tests/crossval/test_h2_neufeld2026.py
"""

from __future__ import annotations

import csv
from functools import cache
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.molecular.h2_levels import h2_departure_coefficients, load_h2_levels

pytestmark = pytest.mark.crossval

_FIXTURE = Path(__file__).parents[1] / "fixtures" / "h2" / "neufeld2026_h2_population_subset.csv"
_ISOMERS = ("para", "ortho")  # the order of tengri's ladders
_LOGPOP_FLOOR = -15.0
_B_NOISE = 2.0
#: Compared where the grid's b_J exceeds this (#3999 acceptance).
_B_MIN = 0.1
#: Measured maximum 11.8 % (see the module docstring), rounded up.
_B_RTOL = 0.12
#: Measured maximum 0.057 dex, rounded up.
_LINE_DEX = 0.06
_SLOPE = 4.5


@cache
def _grid() -> tuple[np.ndarray, np.ndarray, dict]:
    """log10 T, log10 n and {(isomer, log T, log n): (J, g, E_K, log10 pop/g)} from the CSV."""
    with _FIXTURE.open() as f:
        rows = list(
            csv.DictReader(line for line in f if line.strip() and not line.startswith("#"))
        )
    table: dict = {}
    for r in rows:
        key = (r["isomer"], float(r["log10_T_K"]), int(r["log10_n_H2_cm3"]))
        table.setdefault(key, []).append(
            (int(r["J"]), float(r["g"]), float(r["E_K"]), float(r["log10_pop_per_g"]))
        )
    log_t = np.array(sorted({k[1] for k in table}))
    log_n = np.array(sorted({k[2] for k in table}))
    levels = {k: np.array(sorted(v)) for k, v in table.items()}
    return log_t, log_n, levels


@cache
def _tengri_b(log_n: int) -> np.ndarray:
    """tengri b_J, shape (2, n_T, 8), at the fixture temperatures, H2 colliders only."""
    log_t = _grid()[0]
    levels = load_h2_levels(10.0**log_t, rates="flower_roueff1998")
    h2_only = levels._replace(k_he=jnp.zeros_like(levels.k_he))
    return np.asarray(h2_departure_coefficients(10.0**log_n, 0.0, h2_only))


def _grid_b(rows: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    """The source's b_J for one isomer at one node, and a mask of usable levels."""
    g, energy, logpop = rows[:, 1], rows[:, 2], rows[:, 3]
    boltzmann = np.exp(-(energy - energy[0]) / temperature)
    b = 10.0**logpop / (boltzmann / np.sum(g * boltzmann))
    usable = np.isfinite(logpop) & (logpop >= _LOGPOP_FLOOR) & (b <= _B_NOISE)
    return b, usable


def test_departure_coefficients_match_neufeld2026() -> None:
    """b_J agrees with the grid within 12 % wherever the grid's b_J > 0.1."""
    log_t, log_n, levels = _grid()
    worst, where = 0.0, None
    for ln in log_n:
        b_tengri = _tengri_b(int(ln))
        # A NaN never compares greater than ``worst``: check it explicitly.
        assert np.all(np.isfinite(b_tengri)), f"non-finite tengri b_J at log n = {ln}"
        for s, iso in enumerate(_ISOMERS):
            for a, lt in enumerate(log_t):
                rows = levels[(iso, lt, int(ln))]
                b_grid, usable = _grid_b(rows, 10.0**lt)
                compare = usable & (b_grid > _B_MIN)
                rel = np.abs(b_tengri[s, a][compare] / b_grid[compare] - 1.0)
                if rel.size and rel.max() > worst:
                    j = int(rows[compare, 0][np.argmax(rel)])
                    worst, where = float(rel.max()), (iso, j, round(10.0**lt), int(ln))
    assert worst <= _B_RTOL, f"b_J differs by {worst:.3f} at (isomer, J, T, log n) = {where}"


def test_power_law_line_luminosities_match_neufeld2026() -> None:
    """S(0)-S(7) after integrating over dN/dT ~ T^-4.5 agree within 0.06 dex at every density."""
    log_t, log_n, levels = _grid()
    temperature = 10.0**log_t
    weight = temperature ** (1.0 - _SLOPE)  # dN/d ln T
    worst, where = 0.0, None
    for ln in log_n:
        b_tengri = _tengri_b(int(ln))
        for j_up in range(2, 10):
            s, k = j_up % 2, j_up // 2
            iso = _ISOMERS[s]
            f_tengri, f_grid = [], []
            for a, lt in enumerate(log_t):
                rows = levels[(iso, lt, int(ln))]
                g, energy, logpop = rows[:, 1], rows[:, 2], rows[:, 3]
                boltzmann = g * np.exp(-(energy - energy[0]) / 10.0**lt)
                f_tengri.append(
                    b_tengri[s, a, k] * boltzmann[k] / np.sum(b_tengri[s, a] * boltzmann)
                )
                usable = np.isfinite(logpop[k]) and logpop[k] >= _LOGPOP_FLOOR
                f_grid.append(g[k] * 10.0 ** logpop[k] if usable else 0.0)
            ratio = np.trapezoid(weight * np.array(f_tengri), log_t) / np.trapezoid(
                weight * np.array(f_grid), log_t
            )
            assert np.isfinite(ratio) and ratio > 0.0, (
                f"S({j_up - 2}) at log n = {ln}: ratio {ratio}"
            )
            dex = abs(float(np.log10(ratio)))
            if dex > worst:
                worst, where = dex, (f"S({j_up - 2})", int(ln))
    assert worst <= _LINE_DEX, f"line luminosity differs by {worst:.3f} dex at {where}"
