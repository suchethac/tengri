# SPDX-License-Identifier: BSD-3-Clause
"""The scipy MAP loss history reads the value-and-gradient program, not a value-only one.

The callback used to call the jitted value-only ``loss_fn`` once per iteration, a separate
compiled program (about 8 s cold) from the value-and-gradient program the optimizer runs. SciPy
passes the callback the objective at its iterate (``intermediate_result.fun``), so the history
is read from that value. The contract pinned here:

* the MAP callback never calls the value-only loss function;
* the loss history has one entry per iteration plus the start, and equals the value-only
  program at the same iterates to ``LOSS_RTOL``;
* the reported point and diagnostics are unchanged.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from tengri.inference.backends import map_dispatch
from tengri.inference.context import InferenceContext
from tests.contract import test_map_certificate_gate as gate

# Fixtures and helpers shared with the certificate-gate contract tests.
galaxy = gate.galaxy
_fitter = gate._fitter

pytestmark = pytest.mark.contract

#: Maximum relative difference between the loss history and the value-only program at the same
#: iterates. Measured on this fixture: 6.7e-13 (float64, scipy 1.18.1, 70 iterations); 1e-11 leaves
#: about 15x headroom over that round-off.
LOSS_RTOL = 1e-11


@pytest.fixture
def value_calls(monkeypatch, scipy_run):
    """Count value-only loss calls from the SciPy callback, not the certificate."""
    real_run = map_dispatch._run_map_scipy
    probe = SimpleNamespace(calls=[], counted=None)

    def counted(loss):
        def wrapped(params, data):
            if scipy_run.in_callback:
                probe.calls.append(1)
            return loss(params, data)

        return wrapped

    def run(context, **kwargs):
        kwargs["loss_fn"] = counted(kwargs["loss_fn"])
        return real_run(context, **kwargs)

    probe.counted = counted
    monkeypatch.setattr(map_dispatch, "_run_map_scipy", run)
    return probe


@pytest.fixture
def scipy_run(monkeypatch):
    """Record scipy's start point, every iterate its callback reports, and its result."""
    import scipy.optimize as so

    real = so.minimize
    run = SimpleNamespace(in_callback=False, forward_callback=True)

    def invoke(callback, *args):
        run.in_callback = True
        try:
            return callback(*args)
        finally:
            run.in_callback = False

    run.invoke = invoke

    def wrapped(fun, x0, *args, **kwargs):
        run.x0 = np.array(x0, dtype=np.float64)
        run.iterates = []
        callback = kwargs["callback"]

        def recording(intermediate_result):
            run.iterates.append(np.array(intermediate_result.x, dtype=np.float64))
            if run.forward_callback:
                return invoke(callback, intermediate_result)
            return None

        kwargs["callback"] = recording
        run.result = real(fun, x0, *args, **kwargs)
        return run.result

    monkeypatch.setattr(so, "minimize", wrapped)
    return run


def _unravel(fitter):
    context = InferenceContext.from_target(fitter)
    template = context.initial_params(jax.random.PRNGKey(0), init_from=None)
    return context, ravel_pytree(template)[1]


def test_map_callback_never_calls_the_value_only_loss(galaxy, value_calls, scipy_run):
    template, g = galaxy
    post = _fitter(template, g).run("map", tol=1e-3)
    assert scipy_run.iterates, "SciPy did not invoke the MAP callback"
    assert post.diagnostics["map_converged"] is True
    assert value_calls.calls == []


def test_value_only_counter_counts_a_direct_call(galaxy, value_calls, scipy_run):
    """The counter must be able to fail: one direct call on the counted loss is seen."""
    template, g = galaxy
    context = InferenceContext.from_target(_fitter(template, g))
    params = context.initial_params(jax.random.PRNGKey(0), init_from=None)
    counted_loss = value_calls.counted(context.neg_log_posterior_fn)
    counted_loss(params, context.data_args)
    assert value_calls.calls == []
    scipy_run.invoke(counted_loss, params, context.data_args)
    assert value_calls.calls == [1]


def test_loss_history_matches_value_only_program_at_each_iterate(galaxy, scipy_run):
    template, g = galaxy
    fitter = _fitter(template, g)
    post = fitter.run("map", tol=1e-3)
    context, unravel_fn = _unravel(fitter)
    iterates = [scipy_run.x0, *scipy_run.iterates]
    expected = np.array(
        [
            float(context.neg_log_posterior_fn(unravel_fn(jnp.asarray(x)), context.data_args))
            for x in iterates
        ]
    )
    history = np.asarray(post.loss_history, dtype=np.float64)
    assert history.shape == (int(scipy_run.result.nit) + 1,)
    rel = np.max(np.abs(history - expected) / np.abs(expected))
    assert rel <= LOSS_RTOL


def test_reported_point_and_diagnostics_are_unchanged(galaxy, scipy_run, value_calls):
    template, g = galaxy
    fitter = _fitter(template, g)
    post = fitter.run("map", tol=1e-3)
    context, unravel_fn = _unravel(fitter)
    loss, grad = context.grad_fn(unravel_fn(jnp.asarray(scipy_run.result.x)), context.data_args)
    diag = post.diagnostics
    assert diag["map_converged"] is True
    assert diag["n_steps"] == int(scipy_run.result.nit)
    assert diag["final_loss"] == pytest.approx(float(loss), rel=1e-12)
    grad_norm = float(jnp.linalg.norm(ravel_pytree(grad)[0]))
    assert diag["grad_norm"] == pytest.approx(grad_norm, rel=1e-12)

    scipy_run.forward_callback = False
    reference = fitter.run("map", tol=1e-3)
    jax.tree.map(np.testing.assert_array_equal, post.params, reference.params)
    assert diag == reference.diagnostics
    assert value_calls.calls == []
