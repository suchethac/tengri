# SPDX-License-Identifier: BSD-3-Clause
"""A MAP fit compiles no gradient program twice when scipy stops.

``_run_map_scipy`` has the value and gradient at scipy's stop from its own ``grad_fn``. The
cheap gate (scipy success and max |grad| < gtol) reads them, and the certificate behind the
gate does not evaluate them again. The contract pinned here:

* a converged fit that passes the cheap gate never reaches the certificate;
* the gate's diagnostics equal the gradient at scipy's returned point, computed
  independently through the fitter's own ``grad_fn``;
* the certificate traces the loss no more often than one ``stationarity`` measurement does;
* a run that stops short of convergence still reaches the certificate, and does not raise.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from jax.flatten_util import ravel_pytree

from tengri.inference.backends import map_dispatch
from tengri.inference.context import InferenceContext
from tengri.inference.map_stationarity import stationarity
from tests.contract import test_map_certificate_gate as gate

# Fixtures and helpers shared with the certificate-gate contract tests.
galaxy = gate.galaxy
certify_calls = gate.certify_calls
converging_fit = gate.converging_fit
_fitter = gate._fitter

pytestmark = pytest.mark.contract


def _counted_quadratic():
    """A fresh quadratic loss with its minimum at 1, and the list its evaluations append to."""
    calls = []

    def loss(vec):
        calls.append(1)
        return jnp.sum((vec - 1.0) ** 2)

    return loss, calls


def test_converged_fit_never_reaches_the_certificate(converging_fit, certify_calls):
    _, post, _ = converging_fit()
    assert post.diagnostics["map_converged"] is True
    assert certify_calls == []


def test_certificate_compiles_only_the_stationarity_program():
    """At a stationary point no round runs, so every trace of the loss is the measurement's."""
    minimum = jnp.ones(4)
    reference, reference_calls = _counted_quadratic()
    stationarity(reference, minimum)

    loss, calls = _counted_quadratic()
    *_, stationary, attempts, reason = map_dispatch._certify_map_point(
        loss, minimum, n_steps=1, gtol=1e-6
    )

    assert (stationary, attempts, reason) == (True, 1, None)
    assert len(reference_calls) > 0
    assert len(calls) == len(reference_calls)


def test_gate_diagnostics_match_the_gradient_at_scipy_stop(converging_fit):
    fitter, post, stop = converging_fit()

    context = InferenceContext.from_target(fitter)
    template_params = context.initial_params(jax.random.PRNGKey(0), init_from=None)
    _, unravel_fn = ravel_pytree(template_params)
    x_stop = jnp.asarray(stop.x)
    loss, grad = context.grad_fn(unravel_fn(x_stop), context.data_args)
    expected_norm = float(jnp.linalg.norm(ravel_pytree(grad)[0]))

    assert post.diagnostics["grad_norm"] == pytest.approx(expected_norm, rel=1e-6)
    assert post.diagnostics["final_loss"] == pytest.approx(float(loss), rel=1e-6)


def test_short_run_reaches_the_certificate_without_raising(galaxy, certify_calls):
    template, g = galaxy
    post = _fitter(template, g).run("map", tol=1e-12, n_steps=1)
    assert certify_calls == [1]  # scipy reports failure at maxiter, so the gate defers
    assert post.diagnostics["map_attempts"] >= 1
    assert isinstance(post.diagnostics["map_converged"], bool)
