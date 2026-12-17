#!/usr/bin/env python3
r"""Build ``data/h2_levels.h5``: non-LTE rotational populations of H2 (#3999).

Statistical equilibrium of the v = 0, J = 0 to 15 levels, optically thin, with
collisions and quadrupole decay. Ortho and para H2 do not mix, so the
ortho-to-para ratio stays free. The table holds the departure coefficient

    b_J = (n_J / n_species) / (n_J / n_species)_LTE

on a grid of temperature and H2 density. Upward collision rates follow from
detailed balance. Colliders are H2 (ortho-to-para 3) and He.

The table is solved twice, with two sets of H2-H2 rates:

- ``wan2018`` (default): Wan et al. 2018, doi:10.3847/1538-4357/aaccf8;
- ``flower_roueff1998``: Flower & Roueff 1998, doi:10.1088/0953-4075/31/13/012,
  and 1999, doi:10.1088/0953-4075/32/14/310.

Inputs
------
Downloaded at pinned commits and checked by SHA-256.

- ``o-h2.dat``, ``p-h2.dat`` from UCLCHEM: level energies (Dabrowski 1984,
  doi:10.1139/p84-210), Einstein A (Wolniewicz et al. 1998, doi:10.1086/313091),
  the Flower & Roueff H2-H2 rates, and H2-He rates (Flower et al. 1998,
  doi:10.1088/0953-4075/31/5/017).
- ``coll_rates_H2ortho_ORNL.dat``, ``coll_rates_H2para_ORNL.dat`` from Cloudy,
  through a public GitHub copy: the Wan et al. H2-H2 rates. The file names are
  Cloudy's; the headers cite Wan et al. 2018.

Known limits
------------
- The H2-H2 rates dominate the error. The Wan J -> J-2 rates are lower than the
  Flower & Roueff ones by 20% (J = 2) to 75% (J = 9) at 1000 K. The same line
  ratios give a density 0.4 dex higher with ``wan2018``.
- No collisions with H, no UV or formation pumping, no v > 0 levels. Leaving out
  v > 0 changes J <= 9 by at most 2% at 2000 K and 8% at 3000 K (n = 1e6,
  Flower & Roueff rates).

Usage
-----
    python scripts/build_h2_level_table.py            # downloads the rate files
    python scripts/build_h2_level_table.py --raw DIR  # uses the four files in DIR
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

REPO = Path(__file__).resolve().parent.parent
UCLCHEM = (
    "https://raw.githubusercontent.com/uclchem/UCLCHEM/"
    "ec9f78ba37dedbc6c8b74be7e6e9c1c4fd86ff1a/src/uclchem/data/collisional_rates/"
)
CLOUDY = (
    "https://raw.githubusercontent.com/hanyk/cloudy/"
    "22d7a8abb76a2d408f0581581733df6fe447aab1/data/h2/"
)
#: ``{file name: (directory URL, SHA-256)}``
INPUTS = {
    "o-h2.dat": (
        UCLCHEM,
        "51dff5f31c2a809c54ec5aea55603f4f1aa8f097d8f972af59069904085cbcf6",
    ),
    "p-h2.dat": (
        UCLCHEM,
        "ba0fdc6616e78ae2cffe6fe6d6d99fc4ca3030e7adb497160c35c4acd3fba456",
    ),
    "coll_rates_H2ortho_ORNL.dat": (
        CLOUDY,
        "2f53fb0d4a9366f3d7bd1dd740fe25a4daae6886bcf9e508e46cb5d7f37910ef",
    ),
    "coll_rates_H2para_ORNL.dat": (
        CLOUDY,
        "76049077cbc0f25eff20966c5407b68b8be5d55c8c7c9209332ffe9b2eaedafa",
    ),
}
#: H2-H2 rate sets in the table; the first is the default.
RATE_SETS = ("wan2018", "flower_roueff1998")

HC_K = 1.438776877  # second radiation constant [cm K]
C_UM_GHZ = 2.99792458e5  # speed of light [micron GHz]
N_J = 16
HE_PER_H2 = 0.2  # fully molecular gas with He/H = 0.1 by number
ORTHO_FRACTION = 0.75  # of the H2 colliders

LOG_T = np.round(np.linspace(2.0, 3.6, 33), 10)
LOG_N_H2 = np.round(np.linspace(2.0, 8.0, 61), 10)


def fetch(raw_dir: Path) -> None:
    """Download the rate files into ``raw_dir`` unless they are there."""
    for name, (url, _) in INPUTS.items():
        target = raw_dir / name
        if not target.exists():
            urllib.request.urlretrieve(url + name, target)


def read_pinned(path: Path) -> list[str]:
    """Lines of an input file; ValueError if it is not the pinned version."""
    data = path.read_bytes()
    url, sha256 = INPUTS[path.name]
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path} is not the pinned file {url}{path.name}")
    return data.decode().splitlines()


def read_rates(path: Path) -> tuple[dict, dict, dict, dict, np.ndarray, dict]:
    """Read one RADEX-format file, keeping the v = 0, J < 16 levels.

    Parameters
    ----------
    path : Path
        ``o-h2.dat`` or ``p-h2.dat``.

    Returns
    -------
    energy, weight : dict
        ``{J: E [cm^-1]}`` and ``{J: 2J + 1}``, as in the file (no spin factor).
    einstein_a : dict
        ``{J_up: A(J_up -> J_up - 2) [s^-1]}``.
    freq_ghz : dict
        ``{J_up: frequency of J_up -> J_up - 2 [GHz]}``.
    temperature : ndarray, shape (n_t,)
        Temperatures of the rate coefficients [K].
    rates : dict
        ``{collider: {(J_up, J_low): k [cm^3/s], shape (n_t,)}}`` with RADEX
        collider codes 2 (para-H2), 3 (ortho-H2), 5 (H), 6 (He).
    """
    lines = read_pinned(path)
    n_lev = int(lines[5])
    energy, weight, keep = {}, {}, {}
    for row in lines[7 : 7 + n_lev]:
        idx, e_cm, g, j, v = row.split()[:5]
        if v == "0" and int(j) < N_J:
            keep[idx] = int(j)
            energy[int(j)], weight[int(j)] = float(e_cm), float(g)
    pos = 8 + n_lev
    n_rad = int(lines[pos])
    einstein_a, freq_ghz = {}, {}
    for row in lines[pos + 2 : pos + 2 + n_rad]:
        _, up, low, a, nu = row.split()[:5]
        if up in keep and low in keep:
            einstein_a[keep[up]], freq_ghz[keep[up]] = float(a), float(nu)
    pos += 2 + n_rad
    n_partner, pos = int(lines[pos + 1]), pos + 2
    rates, temperature = {}, None
    for _ in range(n_partner):
        collider = int(lines[pos + 1].split()[0])
        n_trans = int(lines[pos + 3])
        temperature = np.array(lines[pos + 7].split(), dtype=float)
        rates[collider] = {}
        for row in lines[pos + 9 : pos + 9 + n_trans]:
            _, up, low, *k = row.split()
            if up in keep and low in keep:
                rates[collider][keep[up], keep[low]] = np.array(k, dtype=float)
        pos += 9 + n_trans
    return energy, weight, einstein_a, freq_ghz, temperature, rates


def read_wan_rates(path: Path) -> tuple[np.ndarray, dict]:
    """Read one Cloudy H2-H2 file: temperatures [K] and ``{(J_up, J_low): k [cm^3/s]}``."""
    rows = [line.split() for line in read_pinned(path) if line.strip() and line[0] != "#"]
    temperature = np.array(rows[1], dtype=float)  # rows[0] is the file's version number
    rates = {}
    for v_up, up, v_low, low, *k in rows[2:]:
        if v_up == v_low == "0" and int(up) < N_J:
            rates[int(up), int(low)] = np.array(k[: temperature.size], dtype=float)
    return temperature, rates


def interpolate_rates(t_tab: np.ndarray, k_tab: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Cubic spline of log k in log T through the computed rates, 100 to 6000 K.

    The Flower & Roueff temperatures are a factor of 3 apart at 100 K. Linear
    interpolation changes b_J by up to 24%, the spline by up to 3% (J <= 9,
    b_J > 0.01; measured on the densely tabulated Wan et al. 2018 rates, thinned
    to these temperatures).
    """
    use = (t_tab >= 100.0) & (t_tab <= 6000.0)
    return np.exp(CubicSpline(np.log(t_tab[use]), np.log(k_tab[use]))(np.log(t)))


def load_inputs(raw_dir: Path, t: np.ndarray) -> dict:
    """Level data and collision rates at the temperatures ``t``.

    Parameters
    ----------
    raw_dir : Path
        Directory with the files of ``INPUTS``.
    t : ndarray, shape (n_t,)
        Temperatures [K].

    Returns
    -------
    dict
        ``E_K`` [K], ``g`` (spin factor 3 for ortho), ``A`` [s^-1]
        and ``wave_um`` [micron, vacuum] of J -> J - 2, all shape (16,);
        ``k_He`` [cm^3/s], downward J -> J', shape (n_t, 16, 16), and ``k_H2``,
        ``{rate set: array like k_He}``.
    """
    e_cm, g = np.zeros(N_J), np.zeros(N_J)
    a, wave_um = np.zeros(N_J), np.zeros(N_J)
    k_he = np.zeros((t.size, N_J, N_J))
    k_h2 = {name: np.zeros_like(k_he) for name in RATE_SETS}
    weight_para, weight_ortho = 1.0 - ORTHO_FRACTION, ORTHO_FRACTION
    for name, spin in (("p-h2.dat", 1.0), ("o-h2.dat", 3.0)):
        energy, weight, einstein_a, freq_ghz, t_tab, rates = read_rates(raw_dir / name)
        for j in energy:
            e_cm[j], g[j] = energy[j], spin * weight[j]
        for j, value in einstein_a.items():
            a[j], wave_um[j] = value, C_UM_GHZ / freq_ghz[j]
        for collider, share in ((2, weight_para), (3, weight_ortho)):
            for (up, low), k in rates[collider].items():
                k_h2["flower_roueff1998"][:, up, low] += share * interpolate_rates(t_tab, k, t)
        for (up, low), k in rates[6].items():
            k_he[:, up, low] = interpolate_rates(t_tab, k, t)
    for collider, share in (("para", weight_para), ("ortho", weight_ortho)):
        t_tab, rates = read_wan_rates(raw_dir / f"coll_rates_H2{collider}_ORNL.dat")
        for (up, low), k in rates.items():
            k_h2["wan2018"][:, up, low] += share * interpolate_rates(t_tab, k, t)
    return {"E_K": HC_K * e_cm, "g": g, "A": a, "wave_um": wave_um, "k_H2": k_h2, "k_He": k_he}


def solve_log_b(t: np.ndarray, n_h2: np.ndarray, k_down: np.ndarray, level: dict) -> np.ndarray:
    """Steady-state departure coefficients of the 16 levels.

    Grassmann-Taksar-Heyman elimination: no subtractions, so populations that
    span 70 decades keep their relative accuracy.

    Parameters
    ----------
    t : ndarray, shape (n_t,)
        Temperature [K].
    n_h2 : ndarray, shape (n_n,)
        H2 density [cm^-3].
    k_down : ndarray, shape (n_t, 16, 16)
        Downward rate per H2 molecule, all colliders [cm^3/s].
    level : dict
        ``E_K``, ``g`` and ``A`` as from :func:`load_inputs`.

    Returns
    -------
    ndarray, shape (n_t, n_n, 16)
        log10 of b_J.
    """
    log_b = np.empty((t.size, n_h2.size, N_J))
    for parity in (0, 1):
        js = np.arange(parity, N_J, 2)
        e, g = level["E_K"][js], level["g"][js]
        lte = g * np.exp(-(e - e[0]) / t[:, None])
        down = k_down[:, js[:, None], js]
        up = np.swapaxes(down * lte[:, :, None], 1, 2) / lte[:, :, None]
        q = (down + up)[:, None] * n_h2[None, :, None, None]
        i = np.arange(1, js.size)
        q[..., i, i - 1] += level["A"][js[1:]]
        for m in range(js.size - 1, 0, -1):
            q[..., :m, m] /= q[..., m, :m].sum(-1, keepdims=True)
            q[..., :m, :m] += q[..., :m, m, None] * q[..., m, None, :m]
        pop = np.ones(q.shape[:-1])
        for m in range(1, js.size):
            pop[..., m] = (pop[..., :m] * q[..., :m, m]).sum(-1)
        lte = lte[:, None]
        ratio = (pop / pop.sum(-1, keepdims=True)) / (lte / lte.sum(-1, keepdims=True))
        log_b[..., js] = np.log10(ratio)
    return log_b


def write_table(path: Path, raw_dir: Path) -> None:
    """Solve the grid and write the HDF5 table."""
    t = 10.0**LOG_T
    level = load_inputs(raw_dir, t)
    arrays = {"log_T": LOG_T, "log_n_H2": LOG_N_H2}
    arrays |= {name: level[name] for name in ("E_K", "g", "A", "wave_um", "k_He")}
    for name in RATE_SETS:
        k_down = level["k_H2"][name] + HE_PER_H2 * level["k_He"]
        arrays[f"k_H2/{name}"] = level["k_H2"][name]
        arrays[f"log_b/{name}"] = solve_log_b(t, 10.0**LOG_N_H2, k_down, level)
    units = {
        "log_T": "log10 K",
        "log_n_H2": "log10 cm^-3",
        "E_K": "K",
        "g": "statistical weight, spin factor 3 for ortho",
        "A": "s^-1, J to J-2; 0 for J < 2",
        "wave_um": "micron, vacuum, J to J-2; 0 for J < 2",
        "k_He": "cm^3/s, downward J to J', (T, J, J'), He",
        "k_H2": "cm^3/s, downward J to J', (T, J, J'), H2 with ortho-to-para 3",
        "log_b": "log10 departure coefficient, (T, n_H2, J)",
    }
    with h5py.File(path, "w", track_order=True) as f:
        for name, value in arrays.items():
            grid = value.ndim == 3
            dset = f.create_dataset(
                name,
                data=value.astype("f4" if grid else "f8"),
                compression="gzip" if grid else None,
                shuffle=grid or None,
            )
            dset.attrs["unit"] = units[name.split("/")[0]]
        f.attrs["generator"] = "scripts/build_h2_level_table.py"
        f.attrs["default_rates"] = RATE_SETS[0]
        f.attrs["He_per_H2"] = HE_PER_H2
        f.attrs["H_per_H2"] = 0.0
        f.attrs["H2_collider_ortho_fraction"] = ORTHO_FRACTION
        f.attrs["source"] = "; ".join(url + name for name, (url, _) in INPUTS.items())
        f.attrs["citation"] = (
            "Wan et al. 2018 (wan2018); Flower & Roueff 1998, 1999 (flower_roueff1998); "
            "Flower, Roueff & Zeippen 1998; Wolniewicz, Simbotin & Dalgarno 1998; Dabrowski 1984"
        )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, help="directory with the four rate files")
    parser.add_argument("--out", type=Path, default=REPO / "data" / "h2_levels.h5")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = args.raw or Path(tmp)
        if args.raw is None:
            fetch(raw_dir)
        write_table(args.out, raw_dir)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
