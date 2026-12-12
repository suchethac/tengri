# SPDX-License-Identifier: BSD-3-Clause
"""The scipy MAP stop gate reuses the gradient already computed at scipy's stop.

The cheap gate (scipy success and max |grad| < gtol) used to call
``compiled_derivatives`` on the same loss, which compiled a second value-and-gradient
program (several seconds cold) to re-evaluate a point that ``_run_map_scipy`` had just
evaluated through ``grad_fn``. The contract pinned here:

* a converged fit that passes the cheap gate never calls ``compiled_derivatives``;
* the gate's diagnostics equal the gradient at scipy's returned point, computed
  independently through the fitter's own ``grad_fn``;
* a run that stops short of convergence still reaches the certificate, and does not raise.
"""

from __future__ import annotations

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
certify_calls = gate.certify_calls
_fitter = gate._fitter

pytestmark = pytest.mark.contract


@pytest.fixture
def derivative_calls(monkeypatch):
    """Count calls to ``compiled_derivatives``, leaving its behavior unchanged."""
    real = map_dispatch.compiled_derivatives
    calls = []

    def counted(loss):
        calls.append(1)
        return real(loss)

    monkeypatch.setattr(map_dispatch, "compiled_derivatives", counted)
    return calls


@pytest.fixture
def scipy_stops(monkeypatch):
    """Record the point scipy returned, leaving its result unchanged."""
    import scipy.optimize as so

    real = so.minimize
    stops = []

    def wrapped(*args, **kwargs):
        result = real(*args, **kwargs)
        stops.append(np.asarray(result.x, dtype=np.float64))
        return result

    monkeypatch.setattr(so, "minimize", wrapped)
    return stops


def test_converged_fit_does_not_build_a_second_gradient_program(galaxy, derivative_calls):
    template, g = galaxy
    post = _fitter(template, g).run("map", tol=1e-3)
    assert post.diagnostics["map_converged"] is True
    assert derivative_calls == []


def test_gate_diagnostics_match_the_gradient_at_scipy_stop(galaxy, scipy_stops):
    template, g = galaxy
    fitter = _fitter(template, g)
    post = fitter.run("map", tol=1e-3)

    context = InferenceContext.from_target(fitter)
    template_params = context.initial_params(jax.random.PRNGKey(0), init_from=None)
    _, unravel_fn = ravel_pytree(template_params)
    x_stop = jnp.asarray(scipy_stops[-1])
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
