# SPDX-License-Identifier: BSD-3-Clause
"""A MAP continuation round ends when the loss stops falling (#4617)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.backends import map_dispatch
from tengri.inference.lbfgs_driver import lbfgs_to_gtol

pytestmark = pytest.mark.contract

N_STEPS = 1000
GTOL = 1e-5
STIFFNESS = jnp.array([8.0e3, 5.7e3, 400.0, 12.0])


def _smooth(x):
    return 0.5 * jnp.sum(STIFFNESS * x**2) + 3.0 * x[0] * x[1] + 0.1 * x[3] ** 4


def _kinked(x):
    # The gradient along axis 0 jumps by 0.02 at the minimum, so max |grad| stays near 0.01.
    return _smooth(x) + 0.01 * jnp.abs(x[0])


def _rosenbrock(x):
    return jnp.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


def _counted(loss):
    calls = []

    def counted(x, data=None):
        jax.debug.callback(lambda: calls.append(1))
        return loss(x)

    return counted, calls


def test_round_on_a_gradient_jump_ends_long_before_the_cap():
    loss, calls = _counted(_kinked)
    x0 = jnp.array([2.0e-4, -1.0e-3, 2.0e-3, 0.05])
    x, nlp, *_ = map_dispatch._certify_map_point(
        loss, x0, scipy_success=False, n_steps=N_STEPS, gtol=GTOL
    )
    jax.effects_barrier()
    # Each iteration evaluates the loss at least once, so a run to the cap needs >= N_STEPS.
    assert len(calls) > 0
    n_calls = len(calls)
    calls.clear()
    full, value, _ = lbfgs_to_gtol(loss, x0, n_steps=N_STEPS, gtol=GTOL)
    jax.effects_barrier()
    assert len(calls) >= N_STEPS, "the case no longer reaches the cap without the stall stop"
    assert n_calls < len(calls) / 2
    assert float(nlp) - float(value) < map_dispatch.MAP_DECREMENT_BAR
    np.testing.assert_allclose(np.asarray(x), np.asarray(full), atol=1e-4)


@pytest.mark.parametrize("loss", [_smooth, _rosenbrock])
def test_a_converging_round_is_bit_identical_with_the_stall_stop(loss):
    x0 = jnp.array([-1.2, 1.0, 0.7, -0.4])
    plain = lbfgs_to_gtol(loss, x0, n_steps=N_STEPS, gtol=GTOL)
    stall = lbfgs_to_gtol(
        loss, x0, n_steps=N_STEPS, gtol=GTOL, stall=map_dispatch._MAP_CONTINUATION_STALL
    )
    np.testing.assert_array_equal(np.asarray(plain[0]), np.asarray(stall[0]))
    np.testing.assert_array_equal(np.asarray(plain[2]), np.asarray(stall[2]))
    assert float(jnp.max(jnp.abs(jax.grad(loss)(stall[0])))) < GTOL


def test_a_slow_round_that_still_improves_is_not_cut_off():
    """A soft chain needs hundreds of iterations, each gaining little."""
    window, span = map_dispatch._MAP_CONTINUATION_STALL

    def chain(x):
        return 0.01 * 0.5 * (x[0] ** 2 + jnp.sum(jnp.diff(x) ** 2))

    x0, gtol = jnp.ones(200), 1e-7
    plain, value, trace = lbfgs_to_gtol(chain, x0, n_steps=N_STEPS, gtol=gtol)
    n_done = int(jnp.argmax(trace == value))
    assert 2 * window < n_done < N_STEPS
    trace = np.asarray(trace)
    slowest = min(np.ptp(trace[i - window : i + 1]) for i in range(window, n_done))
    assert span < slowest < 20 * span, "the case no longer sits just above the stall bar"
    stall, *_ = lbfgs_to_gtol(chain, x0, n_steps=N_STEPS, gtol=gtol, stall=(window, span))
    np.testing.assert_array_equal(np.asarray(stall), np.asarray(plain))
