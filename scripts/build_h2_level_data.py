#!/usr/bin/env python3
"""Build ``src/tengri/data/h2_levels/h2_levels.h5``: H2 level data (#3999).

Energies, Einstein A values and collision rates of the v = 0, J = 0 to 15 levels,
on 33 temperatures from 100 to 3981 K. ``tengri.components.molecular.h2_levels``
solves the level equations with them. Sources and limits are in the
``PROVENANCE.md`` beside the file.

Usage
-----
    python scripts/build_h2_level_data.py            # downloads the rate files
    python scripts/build_h2_level_data.py --raw DIR  # uses the files of INPUTS in DIR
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

OUT = Path(__file__).resolve().parents[1] / "src/tengri/data/h2_levels/h2_levels.h5"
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
    "coll_rates_H_15.dat": (
        CLOUDY,
        "feb241f5451d78315aafb9b4309f5bc6c4e95a244d374aa6ac22bab50064d4e6",
    ),
}
#: H2-H2 rate sets in the file.
RATE_SETS = ("wan2018", "flower_roueff1998")

HC_K = 1.438776877  # second radiation constant [cm K]
C_UM_GHZ = 2.99792458e5  # speed of light [micron GHz]
N_J = 16
ORTHO_FRACTION = 0.75  # of the H2 colliders

LOG_T = np.round(np.linspace(2.0, 3.6, 33), 10)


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


def read_cloudy_rates(path: Path) -> tuple[np.ndarray, dict]:
    """Read one Cloudy file: temperatures [K] and ``{(J_up, J_low): k [cm^3/s]}``.

    Keeps v = 0, J < 16 and even J_up - J_low. The odd ones are ortho-para
    conversion in collisions with H.
    """
    lines = (line.split() for line in read_pinned(path))
    rows = [row for row in lines if row and not row[0].startswith("#")]
    temperature = np.array(rows[1], dtype=float)  # rows[0] is the file's version number
    rates = {}
    for v_up, up, v_low, low, *k in rows[2:]:
        if v_up == v_low == "0" and int(up) < N_J and (int(up) - int(low)) % 2 == 0:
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
        ``k_He`` and ``k_H`` [cm^3/s], downward J -> J', shape (n_t, 16, 16), and
        ``k_H2``, ``{rate set: array like k_He}``.
    """
    e_cm, g = np.zeros(N_J), np.zeros(N_J)
    a, wave_um = np.zeros(N_J), np.zeros(N_J)
    k_he, k_h = np.zeros((2, t.size, N_J, N_J))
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
        t_tab, rates = read_cloudy_rates(raw_dir / f"coll_rates_H2{collider}_ORNL.dat")
        for (up, low), k in rates.items():
            k_h2["wan2018"][:, up, low] += share * interpolate_rates(t_tab, k, t)
    t_tab, rates = read_cloudy_rates(raw_dir / "coll_rates_H_15.dat")
    for (up, low), k in rates.items():
        k_h[:, up, low] = interpolate_rates(t_tab, k, t)
    level = {"E_K": HC_K * e_cm, "g": g, "A": a, "wave_um": wave_um}
    return level | {"k_H2": k_h2, "k_He": k_he, "k_H": k_h}


def write_level_data(path: Path, raw_dir: Path) -> None:
    """Write the HDF5 file."""
    level = load_inputs(raw_dir, 10.0**LOG_T)
    k_h2 = level.pop("k_H2")
    arrays = {"log_T": LOG_T} | level | {f"k_H2/{name}": k_h2[name] for name in RATE_SETS}
    units = {
        "log_T": "log10 K",
        "E_K": "K",
        "g": "statistical weight, spin factor 3 for ortho",
        "A": "s^-1, J to J-2; 0 for J < 2",
        "wave_um": "micron, vacuum, J to J-2; 0 for J < 2",
        "k_He": "cm^3/s, downward J to J', (T, J, J'), He",
        "k_H": "cm^3/s, downward J to J', (T, J, J'), H, even J - J' only",
        "k_H2": "cm^3/s, downward J to J', (T, J, J'), H2 with ortho-to-para 3",
    }
    with h5py.File(path, "w", track_order=True) as f:
        for name, value in arrays.items():
            table = value.ndim == 3
            dset = f.create_dataset(
                name,
                data=value.astype("f4" if table else "f8"),
                compression="gzip" if table else None,
                shuffle=table or None,
            )
            dset.attrs["unit"] = units[name.split("/")[0]]
        f.attrs["generator"] = "scripts/build_h2_level_data.py"
        f.attrs["H2_collider_ortho_fraction"] = ORTHO_FRACTION
        f.attrs["source"] = "; ".join(url + name for name, (url, _) in INPUTS.items())
        f.attrs["citation"] = (
            "Wan et al. 2018 (wan2018); Flower & Roueff 1998, 1999 (flower_roueff1998); "
            "Lique 2015 (H); Flower, Roueff & Zeippen 1998 (He); "
            "Wolniewicz, Simbotin & Dalgarno 1998 (A); Dabrowski 1984 (energies)"
        )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, help="directory with the rate files")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = args.raw or Path(tmp)
        if args.raw is None:
            fetch(raw_dir)
        write_level_data(args.out, raw_dir)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
