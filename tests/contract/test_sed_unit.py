# SPDX-License-Identifier: BSD-3-Clause
"""Contracts for the internal SED unit."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.scale import SED_UNIT_LOG2, SED_UNIT_LOG10_F32, sed_unit_log10


@pytest.mark.contract
def test_unit_is_a_power_of_two():
    assert float(2**SED_UNIT_LOG2) == 2.0**100
    assert math.frexp(2.0**SED_UNIT_LOG2)[0] == 0.5
    assert pytest.approx(30.103, abs=1e-3) == SED_UNIT_LOG10_F32


@pytest.mark.contract
def test_float64_grid_gives_exactly_zero():
    grid = jnp.asarray(np.linspace(1, 2, 5), dtype=jnp.float64)
    value = sed_unit_log10(grid)
    assert value == 0.0
    assert isinstance(value, float)


@pytest.mark.contract
def test_float32_grid_gives_the_unit():
    grid = jnp.asarray(np.linspace(1, 2, 5), dtype=jnp.float32)
    assert sed_unit_log10(grid) == SED_UNIT_LOG10_F32


@pytest.mark.contract
def test_scaling_by_the_unit_is_exact():
    rng = np.random.default_rng(1388)
    scale64 = np.float64(2.0**SED_UNIT_LOG2)
    values64 = np.power(10.0, rng.uniform(-30, 40, 1000)).astype(np.float64)
    assert np.array_equal((values64 / scale64) * scale64, values64)

    scale32 = np.float32(2.0**SED_UNIT_LOG2)
    values32 = np.power(10.0, rng.uniform(-6, 30, 1000)).astype(np.float32)
    assert np.array_equal((values32 / scale32) * scale32, values32)


@pytest.mark.contract
def test_static_under_jit():
    for dtype in (jnp.float32, jnp.float64):
        grid = jnp.asarray(np.linspace(1, 2, 5), dtype=dtype)
        result = jax.jit(lambda g: g * sed_unit_log10(g))(grid)
        assert result.shape == grid.shape
        if dtype == jnp.float64:
            np.testing.assert_array_equal(result, grid * 0.0)


@pytest.mark.contract
def test_forward_state_carries_the_unit_as_static_metadata():
    """``ForwardState.sed_unit_log10`` defaults to 0.0, survives jit, and is not a traced leaf."""
    from tengri.protocols.component import ForwardState

    wave = jnp.linspace(1000.0, 2000.0, 4)
    state = ForwardState(wave=wave, sed_intrinsic=jnp.ones_like(wave))
    assert state.sed_unit_log10 == 0.0

    carried = ForwardState(wave=wave, sed_intrinsic=jnp.ones_like(wave), sed_unit_log10=30.103)
    leaves = jax.tree_util.tree_leaves(carried)
    assert all(leaf is not carried.sed_unit_log10 for leaf in leaves)
    assert len(leaves) == 2  # wave and sed_intrinsic; the unit is metadata

    out = jax.jit(lambda s: s.with_(sed_intrinsic=s.sed_intrinsic * 2.0))(carried)
    assert out.sed_unit_log10 == 30.103
    assert isinstance(out.sed_unit_log10, float)


@pytest.mark.contract
def test_force_sed_unit_overrides_the_dtype_choice_and_restores():
    from tengri.utils.scale import force_sed_unit_log10

    grid = jnp.asarray(np.linspace(1, 2, 5), dtype=jnp.float64)
    assert sed_unit_log10(grid) == 0.0
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        assert sed_unit_log10(grid) == SED_UNIT_LOG10_F32
    assert sed_unit_log10(grid) == 0.0
