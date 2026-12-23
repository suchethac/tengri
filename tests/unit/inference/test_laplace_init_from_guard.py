# SPDX-License-Identifier: BSD-3-Clause
"""run_laplace refuses a non-finite explicit init_from before it reaches the Hessian.

An explicit start point skips run_map, and with it the non-finite check that every MAP
result passes through (#1397). The Laplace path must apply the same check to the
unbounded point it actually uses.
"""

import jax.numpy as jnp
import pytest
from jax.flatten_util import ravel_pytree

from tengri.inference.backends import map_dispatch
from tengri.inference.context import InferenceContext


class _Spec:
    def __init__(self, n_free):
        self.n_free = n_free


class _FakeContext:
    """Minimal stand-in for what run_laplace reads off the context.

    ``log_evidence_normalization`` is the Gaussian-likelihood constant added to the
    published evidence since #3427; 0.0 keeps this guard test about ``init_from`` only.
    """

    neg_log_posterior_fn = None
    log_evidence_normalization = 0.0
    data_args = None
    grad_fn = None
    model = None
    fitter = None
    spec = _Spec(n_free=1)

    def __init__(self, unbounded):
        self._unbounded = unbounded

    def unbounded_from_posterior(self, posterior):
        return self._unbounded

    def initial_params(self, key, init_from=None):
        return self._unbounded

    def to_physical(self, params):
        return params


@pytest.fixture
def spy_laplace(monkeypatch):
    """Record calls into the Laplace solver instead of running a Hessian."""
    calls = []

    def _spy(**kwargs):
        calls.append(kwargs)
        return "laplace-result"

    import tengri.inference.backends.laplace as laplace_mod
    import tengri.inference.backends.mcmc._shared as shared_mod

    def _fake_flat_logdensity(fitter, map_params):
        """Stand-in for the flat log-posterior: flat position and its unravel."""
        flat, unravel = ravel_pytree(map_params)
        return (lambda position, data: 0.0), unravel, flat, None

    monkeypatch.setattr(laplace_mod, "run_laplace", _spy)
    monkeypatch.setattr(shared_mod, "_get_flat_logdensity", _fake_flat_logdensity)
    monkeypatch.setattr(InferenceContext, "from_target", staticmethod(lambda c: c))
    return calls


@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
def test_laplace_rejects_non_finite_init_from(spy_laplace, bad):
    """A NaN or inf coordinate in init_from raises before the Laplace solver runs."""
    ctx = _FakeContext({"sfh_dpl_alpha": jnp.array(bad), "dust_tau": jnp.array(0.5)})
    with pytest.raises(ValueError, match="sfh_dpl_alpha"):
        map_dispatch.run_laplace(ctx, key=None, init_from=object())
    assert spy_laplace == []


def test_laplace_accepts_finite_init_from(spy_laplace):
    """A finite explicit start reaches the Laplace solver unchanged."""
    point = {"sfh_dpl_alpha": jnp.array(1.0), "dust_tau": jnp.array(0.5)}
    ctx = _FakeContext(point)
    out = map_dispatch.run_laplace(ctx, key=None, init_from=object())
    assert out == "laplace-result"
    assert jnp.array_equal(spy_laplace[0]["position"], ravel_pytree(point)[0])


def test_laplace_refuses_a_model_with_no_free_parameters(monkeypatch):
    """A model with every parameter Fixed is refused by name, not by a reduction error."""
    import tengri.inference.backends.mcmc._shared as shared_mod
    from tengri.config.exceptions import ParameterError

    def _fake_flat_logdensity(fitter, map_params):
        flat, unravel = ravel_pytree(map_params)
        return (lambda position, data: 0.0), unravel, flat, None

    monkeypatch.setattr(shared_mod, "_get_flat_logdensity", _fake_flat_logdensity)
    monkeypatch.setattr(InferenceContext, "from_target", staticmethod(lambda c: c))
    ctx = _FakeContext({})
    ctx.spec = _Spec(n_free=0)
    with pytest.raises(ParameterError, match="no free parameters"):
        map_dispatch.run_laplace(ctx, key=None, init_from=object())
