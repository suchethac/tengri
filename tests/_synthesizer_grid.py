# SPDX-License-Identifier: BSD-3-Clause
"""Small synthetic Synthesizer AGN grids with the layout of the real files.

The real test grids come from ``synthesizer-download --agn-test-grids`` and are not
tracked, so a test that needs them skips on every machine without them. These stand-ins
carry the same datasets, units and axis values. Every table varies along every axis, so
no parameter is inert by construction.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

__all__ = ["AXES", "AXIS_EXTENT_LOG10", "write_synthesizer_agn_grids"]

_M_SUN_KG = 1.98841586e30

#: Stored axis values: mass [kg], Eddington ratio, cosine, Z, U, n_H [cm^-3].
AXES = {
    "mass": (1e8 * _M_SUN_KG, 1e9 * _M_SUN_KG),
    "accretion_rate_eddington": (0.1, 1.0),
    "cosine_inclination": (0.09, 0.5),
    "metallicities": (1e-3, 1e-2),
    "ionisation_parameter": (1e-2, 1e-1),
    "hydrogen_density": (1e4, 1e10),
}

#: The same extents in the units of the parameters that read them (log10, Msun).
AXIS_EXTENT_LOG10 = {
    "mass": (8.0, 9.0),
    "accretion_rate_eddington": (-1.0, 0.0),
    "metallicities": (-3.0, -2.0),
    "ionisation_parameter": (-2.0, -1.0),
    "hydrogen_density": (4.0, 10.0),
}

#: Cloudy labels: air above 2000 Angstrom. ``lines/id`` is stored alphabetically.
_LINES = {"H 1 1215.67A": 1215.67, "H 1 4861.32A": 4861.32, "H 1 6562.80A": 6562.80}
_LINE_LOG_LUM = {"H 1 1215.67A": -1.0, "H 1 4861.32A": -2.0, "H 1 6562.80A": -1.6}
#: A catalog line the grid never emits: the stored zero goes through the log floor.
_DARK_LINE = ("Fe 2 5169.03A", 5169.03)


def _tilt(slopes) -> np.ndarray:
    """A multilinear function of the six axis indices, shape ``(2,) * 6``."""
    index = np.indices((2,) * 6)
    return np.tensordot(np.asarray(slopes), index, axes=1) + 0.03 * index.prod(axis=0)


def _write(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    waves = {**_LINES, _DARK_LINE[0]: _DARK_LINE[1]}
    by_wave = sorted(waves, key=waves.get)
    lum = np.zeros((*(2,) * 6, len(by_wave)))
    for k, name in enumerate(by_wave):
        if name in _LINES:
            lum[..., k] = 10.0 ** (_LINE_LOG_LUM[name] + _tilt(rng.uniform(-0.3, 0.3, 6)))
    wave = np.geomspace(500.0, 30000.0, 600)
    shape = 1e-15 * (wave / 5000.0) ** 0.5
    spectra = 10.0 ** _tilt(rng.uniform(-0.2, 0.2, 6))[..., None] * shape
    for center in _LINES.values():
        bump = 1e-14 * np.exp(-0.5 * ((wave - center) / (0.02 * center)) ** 2)
        spectra = spectra + 10.0 ** _tilt(rng.uniform(-0.3, 0.3, 6))[..., None] * bump
    with h5py.File(path, "w") as f:
        for name, values in AXES.items():
            f[f"axes/{name}"] = np.asarray(values, dtype=np.float64)
        f["lines/id"] = [s.encode() for s in sorted(waves)]
        f["lines/wavelength"] = np.array([waves[s] for s in by_wave])
        f["lines/luminosity"] = lum
        f["log10_specific_ionising_luminosity/HI"] = 10.0 + _tilt(rng.uniform(-0.2, 0.2, 6))
        f["spectra/wavelength"] = wave
        f["spectra/nebular"] = spectra


def write_synthesizer_agn_grids(directory: Path) -> Path:
    """Write ``test_grid_agn-{nlr,blr}.hdf5`` into ``directory`` and return it.

    Point ``TENGRI_SYNTHESIZER_AGN_GRID_DIR`` at the result.
    """
    for seed, region in enumerate(("nlr", "blr")):
        _write(directory / f"test_grid_agn-{region}.hdf5", seed)
    return directory
