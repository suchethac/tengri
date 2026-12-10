# SPDX-License-Identifier: BSD-3-Clause
"""Template resampling evaluates its log-log interpolant in float64 (precision).

``resample_template`` takes the logarithm of the template nodes and of the query
points. A float32 wavelength rounds its log to about one float32 ulp, and the
bracket coordinate ``t = (log x - log x0) / h`` divides that error by the node
spacing ``h`` (about 0.0126 in log for the 1000-node astrodust grid, so a 1e-7
log error becomes about 1e-5 in ``t``). The output then moves by 1e-6 to 1e-5 with
the library version that rounds the log. Promoting the coordinates to float64 before
the log keeps the last bits of the float32 nodes from moving the SED.

Each arm is compared with a float64 reference written out in numpy from the same
float32 node values, so the test does not depend on which JAX is installed. The
astrodust arm excludes intervals with a float32 subnormal node: XLA reads those as
zero before the resampler runs, which is a storage limit and not a wavelength effect.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri._data_setup import find_data_str
from tengri.components.dust.astrodust_hd23 import load_astrodust_hd23_or_raise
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


def _bracket_in_float32_normal_range(wave_out, wave_in, flux_in):
    """True where both bracketing nodes are float32 normal (XLA flushes subnormal inputs).

    A float32 flux below about 1.2e-38 is read as zero by XLA CPU, so an interval with
    such a node is outside what any float32 flux storage can resolve. That limit is
    separate from the wavelength precision this module measures, and is excluded.
    """
    x = np.log(np.asarray(wave_in, dtype=np.float64))
    xq = np.log(np.asarray(wave_out, dtype=np.float64))
    i = np.clip(np.searchsorted(x, xq) - 1, 0, x.size - 2)
    normal = np.asarray(flux_in) >= np.finfo(np.float32).tiny
    return normal[i] & normal[i + 1]


def _max_rel_err_vs_reference(wave_out, wave_in, flux_in):
    """Largest relative error of ``resample_template`` above the peak-fraction floor."""
    got = np.asarray(
        resample_template(jnp.asarray(wave_out), jnp.asarray(wave_in), jnp.asarray(flux_in)),
        dtype=np.float64,
    )
    ref = _reference_loglog(wave_out, wave_in, flux_in)
    keep = (ref > PEAK_FRACTION * ref.max()) & _bracket_in_float32_normal_range(
        wave_out, wave_in, flux_in
    )
    assert keep.any(), "no evaluation point above the peak-fraction floor"
    return float(np.max(np.abs(got - ref)[keep] / ref[keep]))


@pytest.fixture(scope="module")
def astrodust_nodes():
    """The astrodust lgU = 1 row on the production wavelength axis (float32 nodes).

    The wavelength axis is ``wavelength_um * 1e4`` in float32, the same product
    ``astrodust_hd23.resample_lnu_on_aa_grid`` forms before it resamples.
    """
    path = find_data_str("astrodust_templates.h5")
    assert path is not None, "astrodust_templates.h5 is tracked in git and must resolve"
    tpl = load_astrodust_hd23_or_raise(path)
    row = int(np.argmin(np.abs(np.asarray(tpl.lgU) - 1.0)))
    wave_aa = np.asarray(jnp.asarray(tpl.wavelength_um) * 1.0e4)
    flux = np.asarray(tpl.L_nu_total[row])
    assert wave_aa.dtype == np.float32, "the arm exists to exercise float32 node wavelengths"
    return wave_aa, flux


def _query_grid(wave_in, n=4096):
    """Float64 query points spanning the interior of the node range."""
    lo, hi = float(np.min(wave_in)), float(np.max(wave_in))
    return np.geomspace(lo * 1.0001, hi * 0.9999, n)


def test_x64_is_on_for_the_reference_arm():
    """The float64 comparison is meaningless unless x64 is on (tests/conftest.py forces it)."""
    assert jnp.asarray(1.0).dtype == jnp.float64


def test_astrodust_float32_nodes_match_float64_reference(astrodust_nodes):
    """Production astrodust template: float32 nodes, float32 flux, agrees to 1e-9."""
    wave_aa, flux = astrodust_nodes
    err = _max_rel_err_vs_reference(_query_grid(wave_aa), wave_aa, flux)
    assert err < REL_TOL, f"astrodust float32-node resample off by {err:.3e} (tol {REL_TOL:.0e})"


def test_synthetic_float32_nodes_match_float64_reference():
    """Data-free arm: power-law template on float32 nodes, agrees to 1e-9."""
    wave_in = np.float32(np.geomspace(1.0e2, 1.0e6, 300))
    ripple = 1.0 + 0.2 * np.sin(np.linspace(0.0, 9.0, wave_in.size))
    flux = np.float32(1.0e-3 * (wave_in / 1.0e4) ** -1.7 * ripple)
    err = _max_rel_err_vs_reference(_query_grid(wave_in, 2000), wave_in, flux)
    assert err < REL_TOL, f"synthetic float32-node resample off by {err:.3e} (tol {REL_TOL:.0e})"


def test_float32_mode_is_finite_and_within_documented_accuracy(astrodust_nodes):
    """With x64 off the arithmetic stays float32: finite, and accurate to 1e-4 above 1e-2 of peak.

    Pure float32 is a supported mode (``JAX_ENABLE_X64=0``); the promotion is then a
    no-op. The astrodust flux sits below the float32 normal range (about 1e-38) for
    the tail below about 2e-3 of its peak, so that tail flushes to zero there.
    """
    import jax

    wave_aa, flux = astrodust_nodes
    query = _query_grid(wave_aa, 512)
    ref = _reference_loglog(query, wave_aa, flux)
    keep = (ref > 1.0e-2 * ref.max()) & _bracket_in_float32_normal_range(query, wave_aa, flux)
    with jax.enable_x64(False):
        got = np.asarray(
            resample_template(
                jnp.asarray(query, dtype=jnp.float32),
                jnp.asarray(wave_aa),
                jnp.asarray(flux),
            ),
            dtype=np.float64,
        )
    assert np.all(np.isfinite(got))
    assert np.any(got != 0.0), "float32 mode returned identically zero values"
    err = float(np.max(np.abs(got - ref)[keep] / ref[keep]))
    assert err < 1.0e-4, f"float32-mode resample off by {err:.3e}"
