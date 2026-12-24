# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Suchetha Cooray

"""Bernhard et al. 2021 X-ray-selected intrinsic AGN IR templates.

Data files:
- ``bernhard21_agn_templates.npz`` — wavelength, AGN_A, AGN_B, AGN_Siem
  and asymmetric error columns, sourced from iragnsep v7.3.2.

Provenance is documented in ``PROVENANCE.md``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from tengri._data_setup import find_data

__all__ = [
    "bernhard21_agn_templates_npz",
]

_DATA_DIR = Path(__file__).resolve().parent


def bernhard21_agn_templates_npz():
    """Return the path to the precomputed Bernhard+2021 template npz.

    The file is bundled in the ``tengri.data.bernhard21`` package and
    shipped under the MIT license (same as the iragnsep source).

    Returns
    -------
    path : str or pathlib.Path
        Absolute path to ``bernhard21_agn_templates.npz``.
    """
    return str(_DATA_DIR / "bernhard21_agn_templates.npz")


def load_tables():
    """Load the template tables from the bundled npz.

    Returns
    -------
    dict with keys ``wave_aa``, ``agn_a``, ``agn_b``, ``agn_siem``,
    ``eA_up``, ``eA_down``, ``eB_up``, ``eB_down``, ``eS_up``, ``eS_down``,
    ``source``.  All arrays are float64 unless the npz was built with float32.
    """
    path = find_data("bernhard21_agn_templates.npz", __package__)
    npz = np.load(path, allow_pickle=False)
    return {k: npz[k] for k in npz}
