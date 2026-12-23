# SPDX-License-Identifier: BSD-3-Clause
"""A shared fixture is float64 even when a float32 test is the first to request it (#4286)."""

import jax
import jax.numpy as jnp
import pytest

pytestmark = pytest.mark.contract


@pytest.fixture(scope="session")
def session_array():
    return jnp.linspace(0.0, 1.0, 4)


@pytest.fixture(scope="module")
def module_array():
    return jnp.linspace(0.0, 1.0, 4)


@pytest.fixture(scope="class")
def class_array():
    return jnp.linspace(0.0, 1.0, 4)


@pytest.fixture
def function_array():
    return jnp.linspace(0.0, 1.0, 4)


@pytest.mark.parametrize(
    ("fixture", "dtype"),
    [
        ("session_array", jnp.float64),
        ("module_array", jnp.float64),
        ("class_array", jnp.float64),
        ("function_array", jnp.float32),
    ],
)
def test_fixture_first_requested_in_float32(request, fixture, dtype):
    """Shared fixtures ignore the requesting block's precision; a function fixture follows it."""
    with jax.enable_x64(False):
        array = request.getfixturevalue(fixture)
        assert not jax.config.jax_enable_x64, "the hook must restore the test's own precision"
    assert array.dtype == dtype
