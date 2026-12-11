# SPDX-License-Identifier: BSD-3-Clause
"""Template resampling evaluates its log-log interpolant in float64 (precision).

``resample_template`` takes the logarithm of the template nodes and of the query
points. A float32 wavelength rounds its log to about one float32 ulp, and the
bracket coordinate ``t = (log x - log x0) / h`` divides that error by the node
spacing ``h`` (about 0.0126 in log for the 1000-node astrodust grid, so a 1e-7
log error becomes about 1e-5 in ``t``). The output then moves by 1e-6 to 1e-5 with
the library version that rounds the log. Promoting the coordinates to float64 before
the log keeps the last bits of the float32 nodes from moving the SED.

The arm is compared with a float64 reference written out in numpy from the same
float32 node values, so the test does not depend on which JAX is installed.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.grid_interp import resample_template

pytestmark = pytest.mark.regression_bug

#: Agreement with the float64 reference on every point above ``PEAK_FRACTION`` of the peak.
REL_TOL = 1e-9
PEAK_FRACTION = 1e-6


def _reference_loglog(wave_out, wave_in, flux_in):
    """Log-log linear interpolant in float64, written out (zero outside the nodes)."""
    x = np.log(np.asarray(wave_in, dtype=np.float64))
    y = np.asarray(flux_in, dtype=np.float64)
    wave_out = np.asarray(wave_out, dtype=np.float64)
    xq = np.log(wave_out)
    i = np.clip(np.searchsorted(x, xq) - 1, 0, x.size - 2)
    h = x[i + 1] - x[i]
    t = np.clip((xq - x[i]) / h, 0.0, 1.0)
    y0, y1 = y[i], y[i + 1]
    both = (y0 > 0.0) & (y1 > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ly0, ly1 = np.log(np.where(both, y0, 1.0)), np.log(np.where(both, y1, 1.0))
    out = np.where(both, np.exp(ly0 + t * (ly1 - ly0)), y0 + t * (y1 - y0))
    out = np.where(wave_out < np.float64(np.asarray(wave_in)[0]), 0.0, out)
    return np.where(wave_out > np.float64(np.asarray(wave_in)[-1]), 0.0, out)


def _max_rel_err_vs_reference(wave_out, wave_in, flux_in):
    """Largest relative error of ``resample_template`` above the peak-fraction floor."""
    got = np.asarray(
        resample_template(jnp.asarray(wave_out), jnp.asarray(wave_in), jnp.asarray(flux_in)),
        dtype=np.float64,
    )
    ref = _reference_loglog(wave_out, wave_in, flux_in)
    keep = ref > PEAK_FRACTION * ref.max()
    assert keep.any(), "no evaluation point above the peak-fraction floor"
    return float(np.max(np.abs(got - ref)[keep] / ref[keep]))


def _query_grid(wave_in, n=4096):
    """Float64 query points spanning the interior of the node range."""
    lo, hi = float(np.min(wave_in)), float(np.max(wave_in))
    return np.geomspace(lo * 1.0001, hi * 0.9999, n)


def test_x64_is_on_for_the_reference_arm():
    """The float64 comparison is meaningless unless x64 is on (tests/conftest.py forces it)."""
    assert jnp.asarray(1.0).dtype == jnp.float64


def test_synthetic_float32_nodes_match_float64_reference():
    """Data-free arm: power-law template on float32 nodes, agrees to 1e-9."""
    wave_in = np.float32(np.geomspace(1.0e2, 1.0e6, 300))
    ripple = 1.0 + 0.2 * np.sin(np.linspace(0.0, 9.0, wave_in.size))
    flux = np.float32(1.0e-3 * (wave_in / 1.0e4) ** -1.7 * ripple)
    err = _max_rel_err_vs_reference(_query_grid(wave_in, 2000), wave_in, flux)
    assert err < REL_TOL, f"synthetic float32-node resample off by {err:.3e} (tol {REL_TOL:.0e})"
