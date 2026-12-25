# SPDX-License-Identifier: BSD-3-Clause
"""``window_map`` acts on the nodes a lookup gathers and equals the same map on whole tables."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.grid_interp import library_lookup

pytestmark = pytest.mark.contract

_AXES = tuple(jnp.asarray(a) for a in ([0.0, 1.0, 2.5, 4.0, 7.0, 8.0], [3.0], [1.0, 2.0, 5.0]))
_RNG = np.random.default_rng(3)
_ONE = jnp.asarray(_RNG.uniform(0.1, 9.0, (6, 1, 3, 11)))
_TWO = jnp.asarray(_RNG.uniform(0.1, 9.0, (6, 1, 3, 11)))
#: Interior, on a node, and past each end of the first axis.
_POINTS = ((3.1, 3.0, 1.7), (4.0, 3.0, 5.0), (8.3, 3.0, 2.2), (-0.2, 3.0, 4.9))


def _log_of_choice(first):
    return lambda one, two: jnp.log(jnp.where(first, one, two))


@pytest.mark.parametrize("first", (True, False))
@pytest.mark.parametrize("point", _POINTS)
def test_window_map_equals_the_map_on_the_whole_table(point, first):
    """Value and gradient of the read; the two tables differ, so a wrong pick fails."""

    def windowed(x):
        return library_lookup(
            (_ONE, _TWO), _AXES, (x, *point[1:]), window_map=_log_of_choice(first)
        )

    def whole(x):
        return library_lookup(_log_of_choice(first)(_ONE, _TWO), _AXES, (x, *point[1:]))

    np.testing.assert_allclose(windowed(point[0]), whole(point[0]), rtol=1e-13)
    np.testing.assert_allclose(
        jax.jacfwd(windowed)(point[0]), jax.jacfwd(whole)(point[0]), rtol=1e-11
    )
    other = library_lookup(_log_of_choice(not first)(_ONE, _TWO), _AXES, point)
    assert np.max(np.abs(windowed(point[0]) - other)) > 1e-2 * np.max(np.abs(other))


def test_window_map_applies_to_a_table_with_single_node_axes_only():
    table = jnp.asarray([[2.0, 3.0]])
    read = library_lookup(table, (jnp.asarray([3.0]),), (5.0,), window_map=jnp.log)
    np.testing.assert_allclose(read, np.log([2.0, 3.0]), rtol=1e-13)


def test_window_map_is_refused_with_a_population_mask():
    axes = tuple(jnp.arange(4.0) for _ in range(3))
    with pytest.raises(ValueError, match="window_map is not available"):
        library_lookup(
            jnp.ones((4, 4, 4)),
            axes,
            (1.0, 1.0, 1.0),
            population_mask=jnp.ones((4, 4)),
            window_map=jnp.log,
        )
