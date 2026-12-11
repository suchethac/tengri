# SPDX-License-Identifier: BSD-3-Clause
"""Line columns on a bare pixel grid, for tests that have no model.

The columns are the library's own: ``build_eline_design_matrix`` renders unit-flux lines on a
rest grid and projects them with the instrument-only leg of the forward model. A test without
a model supplies the rest grid (fine and logarithmic, so a line is resolved at any width the
tests use) and the instrument settings of a plain constant-R spectrograph.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tengri.observation.eline_marginalization import build_eline_design_matrix
from tengri.observation.spectrum import lattice_cells_for

#: Spacing of the test rest grid in ln(lambda): 0.5 Angstrom at 5000 Angstrom.
REST_DLNLAMBDA = 1e-4


def rest_grid(wave_obs, redshift=0.0):
    """Log-uniform rest grid covering ``wave_obs`` at redshifts up to ``redshift`` (or 1)."""
    try:
        z_top = max(float(np.max(np.asarray(redshift))), 0.0)
    except (TypeError, jax.errors.TracerArrayConversionError):
        z_top = 1.0
    w = np.asarray(wave_obs, dtype=np.float64)
    lo, hi = w[0] / (1.0 + z_top) * 0.99, w[-1] * 1.01
    return jnp.asarray(np.exp(np.arange(np.log(lo), np.log(hi), REST_DLNLAMBDA)))


@partial(jax.jit, static_argnames=("conserving", "lattice_cells"))
def _columns(
    rest, lines, resolution, redshift, sigma, delta_v, wave_obs, *, conserving, lattice_cells
):
    return build_eline_design_matrix(
        rest,
        lines,
        sigma,
        delta_v,
        wave_obs,
        redshift,
        resolution=resolution,
        sigma_lib_kms=0.0,
        sigma_v_kms=0.0,
        lsf_scale=1.0,
        n_bins=16,
        conserving=conserving,
        resolution_matrix=None,
        # The pixel grid is traced here, so the kernel's lattice takes a static cell count
        # and lets its origin follow the redshift (#3500).
        lattice_window=(None, lattice_cells),
    )


def line_columns(
    wave_obs,
    line_wavelengths,
    spectral_resolution,
    redshift,
    eline_sigma_kms=0.0,
    eline_delta_v_kms=0.0,
    *,
    conserving=True,
):
    """``build_eline_design_matrix`` on a test rest grid with a scalar-R spectrograph.

    Pixels integrate the light by default: a point-sampled pixel grid aliases a line narrower
    than a pixel, as it does for the model's own lines.
    """
    return _columns(
        rest_grid(wave_obs, redshift),
        jnp.asarray(line_wavelengths),
        spectral_resolution,
        redshift,
        eline_sigma_kms,
        eline_delta_v_kms,
        jnp.asarray(wave_obs),
        conserving=conserving,
        lattice_cells=lattice_cells_for(np.asarray(wave_obs, dtype=np.float64)),
    )
