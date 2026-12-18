#!/usr/bin/env python
"""Find the exact vacuum wavelength behind every ``um`` line label of the
Flury+2025 MAPPINGS V shock grid and write it into a committed module.

The ``um`` labels in ``data/flury2025_shock_grids.h5`` give the wavelength only
to hundredths of a micron (the stored value is the label in Angstrom, e.g.
``H1r_0187um`` at 18700 A where Pa-alpha is really 18751 A), so every infrared
shock line sits up to ~100 A off. For each label this script finds the exact
transition:

* ``H1r_*``: hydrogen n_up -> n_lo with the Rydberg formula,
  R_H = R_inf / (1 + m_e/m_p) (R_inf, m_e/m_p from scipy.constants/CODATA),
  vacuum wavelength.
* ``He2r_*``: the same for He II (Z=2, He-4 nuclear mass).
* ``He1r_*``: He I recombination lines from pyneb's RecAtom('He', 1).
* metal labels (Fe2 = Fe II, Ne3 = [Ne III], ...): pyneb's default atom data,
  whose ``lineList`` quotes air wavelengths above 2000 A (this includes the
  far-infrared fine-structure lines), converted to vacuum with tengri's
  air_to_vac (Morton 2000 IAU standard). The conversion runs once, in a
  subprocess under .venv/bin/python (which has jax/tengri); this script itself
  only needs pyneb, scipy and h5py.

Tolerance: a candidate is a transition with
``|lambda_vac - label*100 A| < 100 A``, the label quantum (a label may be rounded or
truncated to hundredths of a micron), at every wavelength. It is not widened in the
far infrared: there the 4-digit labels are already NIST vacuum values (C2_15774um is
157.74 um), while pyneb's level energies are good to ~1e-3 only, so a wider window
admits pyneb values worse than the label (C2_15774um -116 km/s, O4_2589um +271 km/s,
O1_14560um -134 km/s; the last is a different line from O1_14554um, its fluxes differ).
Such labels stay unresolved and the loader keeps the label. Several metal candidates
are broken by the largest pyneb emissivity at Te=1e4 K, ne=100 cm^-3; several Rydberg
candidates by the lowest upper level (the strongest in case B). The runner-up is
recorded. A label with no atom in pyneb or no candidate stays unresolved, and the
printed table gives the reason.

Run with the pyneb environment::

    PYTHONPATH=src .flury_csv/pn/bin/python scripts/flury_infrared_wavelengths.py

It writes src/tengri/components/nebular/_flury_infrared_wavelengths.py and
prints the resolution table (label, transition, vacuum A, offset km/s,
runner-up). It checks that every ``um`` label of the grid lands in exactly one
of the two lists, and that every resolved value is within its tolerance.
"""

from __future__ import annotations

import json
import subprocess
from datetime import date
from pathlib import Path

import h5py
import numpy as np
import pyneb as pn
from scipy import constants

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID = REPO_ROOT / "data" / "flury2025_shock_grids.h5"
OUT = REPO_ROOT / "src" / "tengri" / "components" / "nebular" / "_flury_infrared_wavelengths.py"
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"

#: Absolute label tolerance [A] below 10 um; from 10 um up the relative
#: tolerance below applies instead.
TOLERANCE_AA = 100.0
#: Margin of the air-scale prescreen only (air->vacuum adds up to ~2.7e-4); the
#: vacuum check that decides a candidate uses TOLERANCE_AA.
AIR_PRESCREEN_REL = 1.0e-3
C_KMS = 299792.458
TE_EMISSIVITY_K = 1.0e4
NE_EMISSIVITY_CM3 = 100.0

#: Label prefix -> (element, ionic charge = roman numeral) for pyneb's Atom.
#: Fe2 = Fe II ... Ar5 = [Ar V]. H1r/He2r use the Rydberg formula below;
#: He1r uses pyneb's recombination atom.
_ATOM: dict[str, tuple[str, int]] = {
    "C2": ("C", 2),
    "Fe1": ("Fe", 1),
    "Fe2": ("Fe", 2),
    "Fe3": ("Fe", 3),
    "Fe6": ("Fe", 6),
    "Fe7": ("Fe", 7),
    "Fe8": ("Fe", 8),
    "Mg5": ("Mg", 5),
    "Mg7": ("Mg", 7),
    "Ne2": ("Ne", 2),
    "Ne3": ("Ne", 3),
    "Ne5": ("Ne", 5),
    "Ne6": ("Ne", 6),
    "O1": ("O", 1),
    "O3": ("O", 3),
    "O4": ("O", 4),
    "S3": ("S", 3),
    "S4": ("S", 4),
    "Si2": ("Si", 2),
    "Si4": ("Si", 4),
    "Si7": ("Si", 7),
    "Ar2": ("Ar", 2),
    "Ar3": ("Ar", 3),
    "Ar5": ("Ar", 5),
}

# Roman numerals for table text.
_ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII"}

# CODATA via scipy.constants: Rydberg constant R_inf and the electron-to-nucleus
# mass ratios. The reduced-mass Rydberg constants give vacuum wavelengths.
R_INF = float(constants.Rydberg)
R_H = R_INF / (1.0 + float(constants.electron_mass / constants.proton_mass))
# scipy.constants exposes the He-4 nucleus mass as "alpha particle mass" in
# physical_constants (no top-level attribute).
R_HE = R_INF / (
    1.0 + float(constants.electron_mass / constants.physical_constants["alpha particle mass"][0])
)


def _label_aa(label: str) -> float:
    """'Fe2_0164um' -> 16400.0 A; the stored value is label*100 Angstrom."""
    return float(label.split("_")[1][:-2]) * 100.0


def _tolerance_aa(label_aa: float) -> float:
    """Half-width [A] of the candidate window for a label at ``label_aa``."""
    return TOLERANCE_AA


def _offset_kms(vac_aa: float, label_aa: float) -> float:
    return (vac_aa - label_aa) / label_aa * C_KMS


def _hydrogenic_transitions(r: float, z: int):
    """(n_up, n_lo, lambda_vac [A]) for n_lo <= 8, n_up <= 30, vacuum wavelengths."""
    out = []
    for n_lo in range(1, 9):
        for n_up in range(n_lo + 1, 31):
            inv_lam = z * z * r * (1.0 / n_lo**2 - 1.0 / n_up**2)  # m^-1
            out.append((n_up, n_lo, 1.0 / inv_lam * 1.0e10))
    return out


def _rydberg_match(waves, label_aa: float):
    """Transition within tolerance of the label: the lowest upper level if several.

    Returns ``(match, others)``; ``match`` is None when nothing is inside the window.
    """
    tol = _tolerance_aa(label_aa)
    matches = [(n_up, n_lo, lam) for (n_up, n_lo, lam) in waves if abs(lam - label_aa) < tol]
    if not matches:
        return None, []
    matches.sort(key=lambda m: m[0])
    return matches[0], matches[1:]


def _roman(ion: int) -> str:
    return _ROMAN.get(ion, f"{ion}")


def _load_atom(elem: str, ion: int):
    """pyneb Atom(elem, ion), or (None, reason) when pyneb has no usable data."""
    try:
        atom = pn.Atom(elem, ion)
    except Exception as exc:
        return None, f"pyneb has no {elem} {_roman(ion)} atom ({exc})"
    if not bool(atom.is_valid):
        return None, f"pyneb {elem} {_roman(ion)} atom not valid"
    return atom, ""


def _air_to_vac_tengri(air_aa: np.ndarray) -> np.ndarray:
    """Convert air wavelengths [A] to vacuum with tengri's air_to_vac.

    Runs tengri (jax) in the .venv, which this (pyneb) environment lacks.
    One call converts every candidate of the run.
    """
    if air_aa.size == 0:
        return np.zeros(0)
    values = ",".join(repr(float(a)) for a in np.atleast_1d(air_aa))
    code = (
        "import json, sys\n"
        "import numpy as np\n"
        "from tengri.utils.air_vacuum import air_to_vac\n"
        f"print(json.dumps(air_to_vac(np.asarray([{values}], dtype=np.float64)).tolist()))"
    )
    proc = subprocess.run(
        [str(VENV_PYTHON), "-c", code],
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "PATH": "/usr/bin:/bin",
            "JAX_PLATFORMS": "cpu",
        },
    )
    if proc.returncode != 0:
        raise RuntimeError(f"tengri air->vac step failed:\n{proc.stderr}")
    return np.asarray(json.loads(proc.stdout), dtype=np.float64)


def main() -> None:
    with h5py.File(GRID, "r") as f:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in f["line_names"][:]]
    um_labels = [n for n in names if n.endswith("um")]

    hydro_H = _hydrogenic_transitions(R_H, 1)
    hydro_HeII = _hydrogenic_transitions(R_HE, 2)
    he1 = pn.RecAtom("He", 1)  # He I recombination lines, air labels

    # Per label: (vacuum A or None, transition text, runner-up text, reason if None).
    result: dict[str, tuple] = {}
    # Labels on the air scale, waiting for one batched air->vacuum conversion.
    # Entries: (label, label_aa, tol, air candidates [A], kind, atom or None).
    pending: list[tuple] = []
    atoms: dict[str, tuple] = {}  # prefix -> (atom or None, reason)
    emissivity: dict[str, np.ndarray] = {}  # prefix -> pyneb emissivity matrix, for tie-breaks

    for label in um_labels:
        label_aa = _label_aa(label)
        tol = _tolerance_aa(label_aa)
        prefix = label.split("_")[0]

        if prefix in ("H1r", "He2r"):
            waves = hydro_H if prefix == "H1r" else hydro_HeII
            match, others = _rydberg_match(waves, label_aa)
            if match is None:
                result[label] = (None, "", "", f"no Rydberg transition within {tol:.1f} A")
                continue
            n_up, n_lo, vac = match
            name = "H" if prefix == "H1r" else "He II"
            runner = (
                "; ".join(f"{u}->{lo} {lam:.2f} A" for u, lo, lam in others)
                if others
                else "none (unique)"
            )
            result[label] = (vac, f"{name} {n_up}->{n_lo}", runner, None)

        elif prefix == "He1r":
            air = np.array(
                [
                    float(lab)
                    for lab in he1.labels
                    if abs(float(lab) - label_aa) < tol + AIR_PRESCREEN_REL * label_aa
                ]
            )
            if air.size == 0:
                result[label] = (None, "", "", f"no He I recombination line within {tol:.1f} A")
                continue
            pending.append((label, label_aa, tol, air, "He1r", None))

        else:
            if prefix not in _ATOM:
                result[label] = (None, "", "", f"no pyneb atom for prefix {prefix!r}")
                continue
            if prefix not in atoms:
                atoms[prefix] = _load_atom(*_ATOM[prefix])
            atom, reason = atoms[prefix]
            if atom is None:
                result[label] = (None, "", "", reason)
                continue
            lines = np.asarray(atom.lineList, dtype=np.float64)
            # Prescreen on the air scale with a margin; the vacuum check follows.
            window = tol + AIR_PRESCREEN_REL * label_aa
            air = lines[(lines > 0.0) & (np.abs(lines - label_aa) < window)]
            if air.size == 0:
                elem, ion = _ATOM[prefix]
                result[label] = (None, "", "", f"no {elem} {_roman(ion)} line within {tol:.1f} A")
                continue
            pending.append((label, label_aa, tol, air, "metal", atom))

    # One conversion for every air-scale candidate of every label.
    if pending:
        all_air = np.concatenate([p[3] for p in pending])
        all_vac = _air_to_vac_tengri(all_air)
        start = 0
        for label, label_aa, tol, air, kind, atom in pending:
            vac_all = all_vac[start : start + air.size]
            start += air.size
            keep = np.abs(vac_all - label_aa) < tol
            if not keep.any():
                result[label] = (None, "", "", f"no line within {tol:.1f} A (vacuum)")
                continue
            cands = [(float(a), float(v)) for a, v, k in zip(air, vac_all, keep) if k]
            prefix = label.split("_")[0]
            if kind == "He1r":
                if len(cands) > 1:
                    result[label] = (None, "", "", f"several He I lines within tolerance: {cands}")
                    continue
                air_w, vac = cands[0]
                result[label] = (vac, f"He I rec {air_w:.1f} air -> vac", "none (unique)", None)
                continue
            # Emissivity is only needed to break a tie. One call with no level
            # arguments returns the whole (level_i, level_j) matrix from a single
            # population solve (about 3.5 s for Fe II); a per-line call would
            # repeat that solve for every candidate.
            scored = []
            for air_w, vac in cands:
                lev_i, lev_j = [int(x) for x in atom.getTransition(air_w)]
                if len(cands) > 1:
                    if prefix not in emissivity:
                        emissivity[prefix] = np.asarray(
                            atom.getEmissivity(TE_EMISSIVITY_K, NE_EMISSIVITY_CM3)
                        )
                    emi = float(emissivity[prefix][lev_i - 1, lev_j - 1])
                else:
                    emi = float("nan")
                scored.append((emi, vac, lev_i, lev_j))
            if len(scored) > 1:
                scored.sort(key=lambda c: c[0], reverse=True)
            emi, vac, lev_i, lev_j = scored[0]
            elem, ion = _ATOM[prefix]
            runner = "none (unique)"
            if len(scored) > 1:
                runner = f"{scored[1][1]:.4f} A (emi {scored[1][0]:.3e})"
            result[label] = (vac, f"[{elem} {_roman(ion)}] lev {lev_i}->{lev_j}", runner, None)

    # ---- collect and check ----------------------------------------------
    resolved: dict[str, float] = {}
    unresolved: list[str] = []
    for label in um_labels:
        vac, _, _, reason = result[label]
        if vac is None:
            unresolved.append(label)
        else:
            resolved[label] = vac

    n_um = len(um_labels)
    if len(resolved) + len(unresolved) != n_um:
        raise RuntimeError(
            f"{len(resolved)} resolved + {len(unresolved)} unresolved != {n_um} um labels"
        )
    if set(resolved) & set(unresolved):
        raise RuntimeError("a label is in both the resolved dict and the unresolved list")
    for label, vac in resolved.items():
        label_aa = _label_aa(label)
        if abs(vac - label_aa) >= _tolerance_aa(label_aa):
            raise RuntimeError(f"{label}: {vac:.4f} A outside its tolerance of {label_aa:.1f} A")

    # ---- write the committed module -------------------------------------
    unresolved_block = "\n".join(f"#   - {n}" for n in unresolved) or "#   - none"

    lines = [f'    "{n}": {resolved[n]!r},' for n in um_labels if n in resolved]
    dict_block = (
        "FLURY_INFRARED_VACUUM_AA: dict[str, float] = {\n" + "\n".join(lines) + "\n    }\n"
    )
    unresolved_tuple = (
        "FLURY_INFRARED_UNRESOLVED: tuple[str, ...] = (\n"
        + "\n".join(f"    {n!r}," for n in unresolved)
        + "\n)\n"
    )

    header = (
        "# SPDX-License-Identifier: BSD-3-Clause\n"
        '"""Exact vacuum wavelengths of the Flury+2025 infrared shock lines.\n'
        "\n"
        "DO NOT EDIT BY HAND: regenerate with scripts/flury_infrared_wavelengths.py\n"
        " (run with the pyneb environment, .flury_csv/pn/bin/python, PYTHONPATH=src).\n"
        "\n"
        "The ``um`` labels of data/flury2025_shock_grids.h5 give the wavelength only\n"
        "to hundredths of a micron (the stored value is the label in Angstrom), so\n"
        "every infrared line sat up to ~100 A off. This module maps each resolved\n"
        "label to its exact vacuum wavelength [Angstrom].\n"
        "\n"
        "Generated: {date}\n"
        "Generator: scripts/flury_infrared_wavelengths.py\n"
        "pyneb version: {pyneb} (default atomic data, its AtomData/RecAtom files)\n"
        "Rydberg formula (H1r_*, He2r_*): 1/lambda = R Z^2 (1/n_lo^2 - 1/n_up^2),\n"
        "  R_H = R_inf / (1 + m_e/m_p), R_He = R_inf / (1 + m_e/m_He-4),\n"
        "  R_inf = {rinf:.10g} m^-1, m_e/m_p = {me_over_mp:.10g},\n"
        "  m_e/m_He-4 = {me_over_he4:.10g}  (scipy.constants / CODATA; vacuum wavelengths)\n"
        "  n_lo <= 8, n_up <= 30; several matches: the lowest upper level (case B strongest).\n"
        "He1r_*: pyneb RecAtom('He', 1) recombination labels (air), converted below.\n"
        "Metal labels: pyneb Atom(elem, ion).lineList gives AIR wavelengths above\n"
        "  2000 A (far-infrared fine-structure lines included), converted to vacuum\n"
        "  with tengri.utils.air_vacuum.air_to_vac (Morton 2000 IAU standard,\n"
        "  fixed-point solution of lambda_vac = n(lambda_vac) lambda_air,\n"
        "  tenuous-air extrapolation beyond 2.5 micron).\n"
        "Label tolerance: a transition is a candidate when\n"
        "  |lambda_vac - label * 100 A| < {tol:.0f} A (the label quantum), at every\n"
        "  wavelength. Not widened in the far infrared: the 4-digit labels there are\n"
        "  NIST vacuum values, better than pyneb's ~1e-3 level energies (C2_15774um\n"
        "  would be -116 km/s, O4_2589um +271 km/s), so those keep their label.\n"
        "  Several metal candidates: largest pyneb emissivity at Te = {te:.0f} K,\n"
        "  ne = {ne:.0f} cm^-3.\n"
        "Offset km/s = (lambda_vac - label*100 A) / (label*100 A) * c, c = {c:.2f} km/s.\n"
        "\n"
        "Unresolved labels (no pyneb atom, no candidate within the tolerance, or a\n"
        "never typed from memory):\n"
        "{unresolved}\n"
        "The shock loader replaces each resolved label's wavelength with this value;\n"
        "unresolved labels keep the rounded label value from the file.\n"
        '"""\n'
        "\n"
        '__all__ = ["FLURY_INFRARED_VACUUM_AA", "FLURY_INFRARED_UNRESOLVED"]\n'
        "\n"
    )

    text = (
        header.format(
            date=date.today().isoformat(),
            pyneb=pn.__version__,
            rinf=R_INF,
            me_over_mp=float(constants.electron_mass / constants.proton_mass),
            me_over_he4=float(
                constants.electron_mass / constants.physical_constants["alpha particle mass"][0]
            ),
            tol=TOLERANCE_AA,
            te=TE_EMISSIVITY_K,
            ne=NE_EMISSIVITY_CM3,
            c=C_KMS,
            unresolved=unresolved_block,
        )
        + dict_block
        + "\n"
        + unresolved_tuple
    )

    OUT.write_text(text)
    print(
        f"wrote {OUT} ({len(resolved)} resolved, {len(unresolved)} unresolved, {n_um} um labels)"
    )
    print()
    print(f"{'label':<14} {'transition':<40} {'vacuum A':>12} {'offset km/s':>12}   runner-up")
    print("-" * 120)
    for label in um_labels:
        vac, transition, runner, reason = result[label]
        if vac is None:
            print(f"{label:<14} {'UNRESOLVED: ' + reason:<40} {'unresolved':>12} {'':>12}")
        else:
            off = _offset_kms(vac, _label_aa(label))
            print(f"{label:<14} {transition:<40} {vac:>12.4f} {off:>12.3f}   {runner}")


if __name__ == "__main__":
    main()
