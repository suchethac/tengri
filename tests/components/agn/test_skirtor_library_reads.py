# SPDX-License-Identifier: BSD-3-Clause
"""The composable AGN SKIRTOR path reads its library at most 6 times per trace (#3884).

One lowering of ``value_and_grad`` of the composable AGN SED (disc, SKIRTOR torus and polar
dust) needs the library at two inclinations, the observer's and face-on, for the disc tie and
again for the torus sightline, plus two reads of the torus emission (the budget repeats it).
Tables wanted at the same inclination share one read. Each ``interp_nd_pchip`` call adds its
gathers and their backward rule to the program the compiler has to process, so a change that
reads the tables one by one must fail here, not only in a wall-clock benchmark.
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


def test_skirtor_library_reads_per_trace():
    original = gi._evaluate_stencils
    count = 0

    def counting(grid, stencils, kinds, *args):
        nonlocal count
        # Tables that share one read arrive as a tuple.
        tables = grid if isinstance(grid, tuple) else (grid,)
        count += any(_is_skirtor_read(table) for table in tables)
        return original(grid, stencils, kinds, *args)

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

    assert count == 6, f"SKIRTOR library reads during lowering: {count}, expected 6 (#3884)"
