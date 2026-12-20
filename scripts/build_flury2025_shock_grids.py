#!/usr/bin/env python3
"""Build the Flury et al. (2025) MAPPINGS V shock grid.

Zenodo record 24088993 (CC-BY-4.0). The source CSV files are supplied by the
user; Zenodo refuses scripted requests, so this script does not download them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

import h5py
import numpy as np

_SHA = {
    "shck": "11822bee0dbd38a7d15c7c3672ec972ebb38670eff93d3823bd488c4bfe3be74",
    "prec": "6132b115ccf01d668f26cf6fa91ec28e30ba6c2a8cb08c58588c3f95e0065a46",
    "shckprec": "4fd5a686c77b82c0f28f3e333630c9b168ebfb5b0ed99e122a16986244769724",
}
_DROP = {"He2r_0972A", "C3_0977A"}


def _wavelength(label: str) -> float:
    match = re.fullmatch(r".+?_(\d+)(A[a-b]?|um)?", label)
    if not match:
        raise ValueError(f"Unparseable line label: {label!r}")
    value, unit = int(match.group(1)), match.group(2)
    return float(value * 100 if unit == "um" else value)


def _read(path: Path, expected_sha: str):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha:
        raise ValueError(f"SHA256 mismatch for {path}: {digest}")
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        line_names = [name for name in fields[18:] if name not in _DROP]
        if len(fields[18:]) != 220:
            raise ValueError(
                f"Expected exactly 220 line columns in {path}; found {len(fields[18:])}"
            )
        rows = list(reader)
    result = {}
    for row in rows:
        key = tuple(float(row[k]) for k in ("z_zsun", "log_n", "v", "log_b"))
        if key in result:
            raise ValueError(f"Duplicate grid node {key} in {path}")
        flux = np.asarray([float(row[n]) for n in line_names])
        if not np.all(np.isfinite(flux)) or np.any(flux < 0):
            raise ValueError(f"Invalid line flux at {key} in {path}")
        result[key] = (float(row["logHB"]), flux)
    if len(result) != 1728:
        raise ValueError(f"Expected 1728 grid rows in {path}; found {len(result)}")
    return result, line_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/flury2025_shock_grids.h5"))
    args = parser.parse_args()
    tables, labels = {}, None
    for key in _SHA:
        table, names = _read(args.csv_dir / f"{key}_fluxes.csv", _SHA[key])
        if labels is not None and names != labels:
            raise ValueError("Line columns differ between input files")
        tables[key], labels = table, names
    axes = [np.asarray(sorted({k[i] for k in tables["shck"]}), dtype=np.float64) for i in range(4)]
    if tuple(map(len, axes)) != (8, 6, 9, 4):
        raise ValueError("Unexpected Flury grid axes")
    expected = {(z, n, v, b) for z in axes[0] for n in axes[1] for v in axes[2] for b in axes[3]}
    if any(set(t) != expected for t in tables.values()):
        raise ValueError("Input grid is incomplete or its nodes differ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as out:
        out.attrs.update(
            description="Flury et al. 2025 MAPPINGS V shock grids",
            zenodo_record="24088993",
            license="CC-BY-4.0",
            doi="10.1093/mnras/staf1615",
            arxiv="2412.06763",
            mappings_version="5.2.1",
            schema_version="1",
            wavelength_convention="air",
        )
        for name, digest in _SHA.items():
            out.attrs[f"sha256_{name}"] = digest
        dt = h5py.string_dtype("utf-8")
        out.create_dataset("line_names", data=np.asarray(labels, dtype=dt))
        out.create_dataset(
            "line_wavelengths_aa",
            data=np.asarray([_wavelength(n) for n in labels], dtype=np.float32),
        )
        for name, axis in zip(
            ("z_zsun_axis", "log_density_cm3", "velocities_kms", "log_b_uG"), axes
        ):
            out.create_dataset(name, data=axis)
        shape = tuple(map(len, axes))
        for tag, key in (("shock", "shck"), ("precursor", "prec"), ("combined", "shckprec")):
            ratios = np.empty((*shape, len(labels)), dtype=np.float32)
            hb = np.empty(shape, dtype=np.float32)
            for (z, n, v, b), (loghb, values) in tables[key].items():
                idx = tuple(
                    int(np.searchsorted(axis, val)) for axis, val in zip(axes, (z, n, v, b))
                )
                ratios[idx], hb[idx] = values, loghb
            for suffix, array in (("ratios", ratios), ("hbeta_log_flux", hb)):
                out.create_dataset(f"{tag}_{suffix}", data=array, compression="gzip", dtype="f4")


if __name__ == "__main__":
    main()
