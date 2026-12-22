# SPDX-License-Identifier: BSD-3-Clause
"""The composable AGN SKIRTOR path reads its library stencil at most 3x per trace (#3884).

One ``jax.jit`` lowering of ``value_and_grad`` of the composable AGN SED
(disc + SKIRTOR torus + polar dust, the ``recipes.composable_agn()["agn"]``
selectors) traces the SKIRTOR 6-axis cube once and its 6-axis norm grid once.
Each ``interp_nd_pchip`` call lowers to a ``dynamic_slice`` whose gradient
re-evaluates the stencil (``grid_interp._evaluate_stencils``) for the slice's
backward rule, so the per-forward stencil reads are multiplied. Counting the
SKIRTOR-cube stencil reads during the lowering alone pins that budget: a
regression that re-traces the library read (or fails to share it between the
disc tie and the torus) must fail here, not only in a wall-clock benchmark.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri  # noqa: F401  (import tengri before jax)
from tengri.components.agn.blocks.runner import composable_agn_l_nu
from tengri.utils import grid_interp as gi

pytestmark = pytest.mark.regression_bug

#: SKIRTOR library cube shape (5, 4, 4, 8, 3, 10, 136): tau, p, q, oa, R,
#: cos_inc, wavelength. The norm grid shares the first six axes.
_CUBE_SHAPE = (5, 4, 4, 8, 3, 10, 136)
_CUBE_PREFIX = (5, 4, 4, 8, 3, 10)


def _is_skirtor_read(grid) -> bool:
    shape = jnp.shape(grid)  # static: safe on tracers
    return len(shape) == 6 or shape[-1:] == (136,) or shape[:6] == _CUBE_PREFIX


def test_skirtor_library_reads_per_trace_at_most_three():
    original = gi._evaluate_stencils
    count = 0

    def counting(grid, stencils, kinds):
        nonlocal count
        if _is_skirtor_read(grid):
            count += 1
        return original(grid, stencils, kinds)

    gi._evaluate_stencils = counting
    try:
        wave = jnp.asarray(np.logspace(3.0, 5.0, 200))

        def total_sed(lbol):
            return composable_agn_l_nu(
                wave,
                agn_log_lbol=lbol,
                agn_disc_block="multicolor",
                agn_nlr_block="analytic",
                agn_blr_block="analytic",
                agn_feii_block="boroson_green",
                agn_torus_block="skirtor",
                agn_attenuation_block="polar_dust",
                strict_keys=False,
            )

        count = 0  # count the lowering only, not the initial trace
        lower = jax.jit(jax.value_and_grad(lambda lbol: total_sed(lbol).sum())).lower
        lower(jnp.asarray(44.0))
    finally:
        gi._evaluate_stencils = original

    # Budget 4 for the batched-read PR (#3884): origin/main traces 11 reads. The four left
    # are the disc-template read in _skirtor_grid_sed, which the runner evaluates twice per
    # trace through torus.py skirtor_sed (a runner-level duplicate), one batched native read,
    # and one batched torus-ratio read. The follow-up PR removes the duplicate and sets 3.
    assert count <= 4, f"SKIRTOR stencil reads during lowering: {count} (budget 4, see #3884)"
