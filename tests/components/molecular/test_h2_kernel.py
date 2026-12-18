# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the H2 rotational line kernel (#4000).

The reference values are the issue's: computed by the prototype of the kernel with
the Wan et al. (2018) and Lique (2015) rates, H/H2 as given, He 0.1 per H nucleus.
The LTE table is the analytic limit (every b_J = 1).
"""

from __future__ import annotations

from importlib.resources import as_file, files

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tengri.components.molecular.h2 import build_static, h2_log_lums, load_line_data
from tengri.config.exceptions import ParameterError

_A, _WAVE = load_line_data()
with as_file(files("tengri.data.h2_levels") / "h2_levels.h5") as _path, h5py.File(_path) as _f:
    _G = _f["g"][()].astype(float)[2:10]  # upper levels of S(0) to S(7), spin factor included
    _E = _f["E_K"][()].astype(float)[2:10]

_S12 = build_static(_A, _WAVE, rates="wan2018", k=12)
_S48 = build_static(_A, _WAVE, rates="wan2018", k=48)

#: log10 n_H2 at which every level is thermal to well below the tolerances here.
_LTE_LOG_DENSITY = 14.0


def _population_per_weight(slope, opr_frac, s=_S48):
    """N_J / (g_J N_tot) of the upper levels of S(0) to S(7), from the kernel in LTE."""
    log_l = np.asarray(h2_log_lums(0.0, slope, _LTE_LOG_DENSITY, -9.0, opr_frac, s))
    return 10.0 ** (log_l - np.asarray(s.log_per_msun)) / _G


LN10 = float(np.log(10.0))


@pytest.mark.regression_paper
def test_lte_reference_table():
    """N_J/(g_J N_tot) in LTE for slope 4.58, OPR fraction 0.49 and 1, to 1e-3 relative.

    Reference: the LTE table of issue #4000 (T^-n from 100 to 2000 K, OPR fraction below
    1000 K only). Evaluated through ``h2_log_lums`` at a density where every b_J = 1.
    """
    ref = {
        0.49: [1.017e-2, 3.368e-4, 7.042e-5, 5.928e-6, 2.233e-6, 3.663e-7, 1.429e-7, 3.600e-8],
        1.0: [6.509e-3, 4.283e-4, 4.432e-5, 7.202e-6, 1.563e-6, 4.081e-7, 1.195e-7, 3.741e-8],
    }
    for xi, values in ref.items():
        assert_allclose(_population_per_weight(4.58, xi), values, rtol=1e-3, err_msg=f"xi={xi}")


# Reference luminosity tables from the issue (log10 L [erg/s])
# log_mass=8, slope=4, opr_frac=0.5
_REF_H_RATIO_01 = {
    3: [39.849, 40.439, 40.134, 40.143, 39.351, 39.307, 38.189, 38.333],
    4: [39.854, 40.539, 40.438, 40.597, 40.099, 40.240, 39.393, 39.533],
    5: [39.854, 40.551, 40.503, 40.745, 40.410, 40.631, 40.035, 40.279],
    6: [39.854, 40.552, 40.511, 40.769, 40.481, 40.725, 40.225, 40.488],
}

_REF_NO_H = {
    3: [39.849, 40.437, 40.125, 40.089, 39.217, 38.935, 37.566, 37.020],
    4: [39.854, 40.539, 40.436, 40.582, 40.033, 40.042, 39.040, 38.773],
    5: [39.854, 40.551, 40.504, 40.743, 40.393, 40.568, 39.882, 39.940],
    6: [39.854, 40.552, 40.511, 40.769, 40.479, 40.715, 40.189, 40.407],
}

# LTE row (high-density limit with opr_frac=0.5, no H)
_REF_LTE = [39.854, 40.552, 40.512, 40.772, 40.491, 40.740, 40.261, 40.524]


@pytest.mark.regression_paper
@pytest.mark.parametrize("log_n", [3, 4, 5, 6])
def test_luminosity_table_h_ratio_01(log_n):
    """H/H2 = 0.1 luminosity table to 0.002 dex."""
    out = np.asarray(h2_log_lums(8.0, 4.0, float(log_n), -1.0, 0.5, _S12))
    ref = np.array(_REF_H_RATIO_01[log_n])
    diff = np.abs(out - ref)
    assert np.max(diff) < 0.002, f"log_n={log_n}: max diff = {np.max(diff):.6f} dex"


@pytest.mark.regression_paper
@pytest.mark.parametrize("log_n", [3, 4, 5, 6])
def test_luminosity_table_no_h(log_n):
    """No H (log_h_ratio = -9) luminosity table to 0.002 dex."""
    out = np.asarray(h2_log_lums(8.0, 4.0, float(log_n), -9.0, 0.5, _S12))
    ref = np.array(_REF_NO_H[log_n])
    diff = np.abs(out - ref)
    assert np.max(diff) < 0.002, f"log_n={log_n}: max diff = {np.max(diff):.6f} dex"


@pytest.mark.regression_paper
def test_luminosity_table_lte():
    """LTE row (high-density limit, no H, opr_frac=0.5) to 0.002 dex."""
    out = np.asarray(h2_log_lums(8.0, 4.0, 9.0, -9.0, 0.5, _S12))
    ref = np.array(_REF_LTE)
    diff = np.abs(out - ref)
    assert np.max(diff) < 0.002, f"LTE: max diff = {np.max(diff):.6f} dex"


# Derivative reference table at log n = 5.03, log H/H2 = -1
_REF_DERIV = {
    "slope": [-0.117, -0.333, -0.524, -0.716, -0.798, -0.934, -0.971, -1.030],
    "log_density": [-0.000, 0.002, 0.018, 0.054, 0.144, 0.184, 0.347, 0.399],
    "log_h_ratio": [-0.000, -0.000, -0.000, 0.004, 0.030, 0.080, 0.187, 0.289],
    "opr_frac": [-0.482, 0.349, -0.491, 0.253, -0.344, 0.093, -0.108, 0.016],
}


@pytest.mark.regression_paper
@pytest.mark.parametrize("param_name,ref_vals", list(_REF_DERIV.items()))
def test_derivatives(param_name, ref_vals):
    """Derivatives at log n = 5.03, log H/H2 = -1 to 0.002 dex."""
    params = jnp.array([8.0, 4.0, 5.03, -1.0, 0.5])
    idx = ["log_mass", "slope", "log_density", "log_h_ratio", "opr_frac"].index(param_name)

    def lum_fn(p):
        return h2_log_lums(p[0], p[1], p[2], p[3], p[4], _S12)

    # Compute gradient for each of the 8 output lines separately
    grads = []
    for j in range(8):

        def lum_j(p, j_local=j):
            return h2_log_lums(p[0], p[1], p[2], p[3], p[4], _S12)[j_local]

        grad_j = jax.grad(lum_j)(params)
        grads.append(grad_j[idx])
    grads = np.array(grads)
    ref = np.array(ref_vals)
    diff = np.abs(grads - ref)
    assert np.max(diff) < 0.002, f"d/d{param_name}: max diff = {np.max(diff):.6f} dex"


@pytest.mark.limit
def test_quadrature_convergence():
    """12 nodes per segment vs 48 nodes: difference < 1e-3 dex."""
    out12 = np.asarray(h2_log_lums(8.0, 4.0, 5.0, -1.0, 0.5, _S12))
    out48 = np.asarray(h2_log_lums(8.0, 4.0, 5.0, -1.0, 0.5, _S48))
    diff = np.abs(out12 - out48)
    assert np.max(diff) < 1e-3, f"12 vs 48 nodes: max diff = {np.max(diff):.6f} dex"


@pytest.mark.limit
def test_high_density_lte_limit():
    """log density = 8 approaches LTE (b_J = 1) to < 0.002 dex."""
    # At high density with no H, the output should approach the LTE row
    out_dense = np.asarray(h2_log_lums(8.0, 4.0, 8.0, -9.0, 1.0, _S12))
    out_lte = np.asarray(h2_log_lums(8.0, 4.0, 12.0, -9.0, 1.0, _S12))
    diff = np.abs(out_dense - out_lte)
    assert np.max(diff) < 0.002, f"n=8 vs LTE: max diff = {np.max(diff):.6f} dex"


@pytest.mark.gradient
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_gradients_finite_difference(dtype):
    """jax.grad matches central finite differences for all parameters."""
    from jax import config

    old_x64 = config.jax_enable_x64
    try:
        # First compute FD reference in float64
        config.update("jax_enable_x64", True)
        eps = 1e-5
        params64 = jnp.array([8.0, 4.0, 5.0, -1.0, 0.5], dtype=jnp.float64)

        def lum_fn64(p):
            return h2_log_lums(p[0], p[1], p[2], p[3], p[4], _S12)

        grad_fd = np.zeros((8, 5), dtype=np.float64)
        for j in range(8):

            def lum_j(p, j_local=j):
                return h2_log_lums(p[0], p[1], p[2], p[3], p[4], _S12)[j_local]

            grad_fd[j] = np.asarray(jax.grad(lum_j)(params64), dtype=np.float64)
        # FD gradient (central difference) as reference
        grad_fd_ref = np.zeros((8, 5), dtype=np.float64)
        for i in range(5):
            p_plus = params64.at[i].add(eps)
            p_minus = params64.at[i].add(-eps)
            grad_fd_ref[:, i] = (np.asarray(lum_fn64(p_plus)) - np.asarray(lum_fn64(p_minus))) / (
                2 * eps
            )

        # Now test JAX gradient in the target dtype
        config.update("jax_enable_x64", dtype == jnp.float64)
        if dtype == jnp.float32:
            s = build_static(
                _A.astype(np.float32),
                _WAVE.astype(np.float32),
                rates="wan2018",
                t_low=100.0,
                t_eq=1000.0,
                t_high=2000.0,
                k=12,
            )
        else:
            s = _S12
        params = jnp.array([8.0, 4.0, 5.0, -1.0, 0.5], dtype=dtype)

        def lum_fn(p):
            return h2_log_lums(p[0], p[1], p[2], p[3], p[4], s)

        grad_jax = np.zeros((8, 5), dtype=np.float64)
        for j in range(8):

            def lum_j(p, j_local=j):
                return h2_log_lums(p[0], p[1], p[2], p[3], p[4], s)[j_local]

            grad_jax[j] = np.asarray(jax.grad(lum_j)(params), dtype=np.float64)

        if dtype == jnp.float64:
            assert_allclose(grad_jax, grad_fd_ref, rtol=1e-4, err_msg="float64 gradient mismatch")
        else:
            # float32: finite AND non-zero, within measured float32 error
            assert np.all(np.isfinite(grad_jax)), "float32 gradient has non-finite values"
            assert np.all(np.abs(grad_jax) > 0), "float32 gradient has zero values"
            rel_err = np.abs(grad_jax - grad_fd_ref) / np.maximum(np.abs(grad_fd_ref), 1e-10)
            max_rel = np.max(rel_err)
            # Measured: 3.7e-5 against float64 finite differences.
            assert max_rel < 1e-3, f"float32 gradient error too large: {max_rel:.3e}"
    finally:
        config.update("jax_enable_x64", old_x64)


@pytest.mark.limit
def test_opr_frac_one_no_oddeven_pattern():
    """With OPR fraction 1 in LTE, ln(N_J/g_J) is smooth in E_J: no odd/even zigzag.

    A wrong spin factor or a swapped ladder shifts alternate levels by ln 3 or more,
    which the second difference sees.
    """
    log_pop = np.log(_population_per_weight(4.0, 1.0))
    slope = np.diff(log_pop) / np.diff(_E)
    assert np.all(np.diff(slope) > 0.0), "the curve must be convex in E_J (no zigzag)"
    second = np.abs(np.diff(log_pop, 2))
    assert np.max(second) < 0.5


@pytest.mark.contract
def test_unknown_rate_set_raises():
    """An unknown rate-set name raises load_h2_levels' ParameterError, which lists the sets."""
    with pytest.raises(ParameterError, match="wan2018, flower_roueff1998"):
        build_static(_A, _WAVE, rates="bad_rate")
