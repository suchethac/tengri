# SPDX-License-Identifier: BSD-3-Clause
"""Constants and grid-slicing defects in utils (#3624).

* ``E_CHARGE_ESU`` must equal the product of the two exact numbers it is derived from
  (CODATA 2018 elementary charge times the SI-to-Gaussian factor). The stored value was
  2.3e-5 too high, which moved every DLA Lyman-alpha optical depth.
* ``slice_fixed_axes`` must carry the rest-frame sub-band numerator through the slice
  (#3541 added the field and a native-slope sibling reads it).
* ``library_lookup`` with a population mask and default ``extrapolate`` must not raise:
  the default holds the first axis and the masked lookup refuses extrapolation on the
  rest.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.grid_interp import (
    PreintegratedGrid,
    edges_for_grid,
    library_lookup,
    slice_fixed_axes,
)
from tengri.utils.physics_constants import E_CHARGE_ESU

pytestmark = pytest.mark.regression_bug


def test_elementary_charge_cgs_is_the_product_of_its_exact_factors():
    """e [statC] = 1.602176634e-19 C x 2.99792458e9 statC/C, to float64 precision."""
    expected = 1.602176634e-19 * 2.99792458e9
    assert pytest.approx(expected, rel=1e-12, abs=0.0) == E_CHARGE_ESU


def _grid_with_rest_numerator():
    """Smallest 2-axis PreintegratedGrid that carries ``subband_num_rest``."""
    n0, n1, n_filt = 4, 3, 2
    axes = (np.linspace(1.0, 2.0, n0), np.linspace(1.0, 2.0, n1))
    phot = np.arange(n0 * n1 * n_filt, dtype=np.float64).reshape(n0, n1, n_filt)
    numerator = 2.0 * phot + 1.0
    return PreintegratedGrid(
        phot=jnp.asarray(phot),
        moment=None,
        axes=tuple(jnp.asarray(a) for a in axes),
        edges=tuple(edges_for_grid(a) for a in axes),
        effective_wavelengths=jnp.linspace(4000.0, 8000.0, n_filt),
        effective_wavelengths_rest=jnp.linspace(4000.0, 8000.0, n_filt),
        log10_flux_scale=0.0,
        n_filters=n_filt,
        subband_num_rest=jnp.asarray(numerator),
    )


def test_slice_fixed_axes_keeps_subband_num_rest_sliced_at_the_node():
    """A node-exact slice of axis 0 returns the stored numerator at that node."""
    preint = _grid_with_rest_numerator()
    node = 1
    sliced = slice_fixed_axes(preint, {0: float(preint.axes[0][node])})
    assert sliced.subband_num_rest is not None
    np.testing.assert_allclose(
        np.asarray(sliced.subband_num_rest),
        np.asarray(preint.subband_num_rest)[node],
        rtol=1e-12,
    )


def test_library_lookup_population_mask_default_extrapolate_does_not_raise():
    """Default extrapolate with a mask holds the first axis and refuses none of the rest."""
    v = np.linspace(0.0, 1.0, 4)
    b = np.linspace(0.0, 1.0, 5)
    n = np.linspace(0.0, 1.0, 6)
    axes = (jnp.asarray(v), jnp.asarray(b), jnp.asarray(n))
    rng = np.random.default_rng(3624)
    grid = jnp.asarray(rng.normal(size=(len(v), len(b), len(n), 2)))
    mask = jnp.asarray(np.ones((len(n), len(b))))
    point = (0.3, 0.4, 0.5)
    default = library_lookup(grid, axes, point, population_mask=mask)
    explicit = library_lookup(
        grid, axes, point, extrapolate=(True, False, False), population_mask=mask
    )
    np.testing.assert_allclose(np.asarray(default), np.asarray(explicit), rtol=1e-12)
