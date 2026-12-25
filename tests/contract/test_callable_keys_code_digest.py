# SPDX-License-Identifier: BSD-3-Clause
"""Plain callables key by qualname plus a digest of their code (#3608).

Two ``<lambda>`` hooks (or a function redefined with a new body) share a
qualified name, so name-only keying made the second Fitter reuse the first's
compiled loss. The key now carries a stable digest of the code, defaults and
captured cells; equal definitions still share a key.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from tengri._cache_keys import baked
from tengri.inference.fitter import Fitter
from tests.contract.test_fitter_extra_log_prior import _PHOT, _build_model

pytestmark = pytest.mark.contract
_FNU = 7e-27  # erg/s/cm^2/Hz, the scale of the model


def _make(scale):
    return lambda params, state: -scale * (params["sfh_dpl_log_total_mass"] - 10.0) ** 2


def _two_fitters_on_one_model(synthetic_ssp, hook_a, hook_b):
    model, _ = _build_model(synthetic_ssp)
    data = jnp.ones(len(_PHOT.filters)) * _FNU
    noise = 0.1 * jnp.ones_like(data) * _FNU
    fa = Fitter(model, data, noise, data_type="photometry", extra_log_prior=hook_a)
    fb = Fitter(model, data, noise, data_type="photometry", extra_log_prior=hook_b)
    p = {"sfh_dpl_log_total_mass": jnp.array(0.3)}
    la = float(fa._get_or_build_loss_fn()(p, fa._data_args))
    lb = float(fb._get_or_build_loss_fn()(p, fb._data_args))
    return fa, fb, la, lb


def _lam(which):
    # Both branches return a ``_lam.<locals>.<lambda>``: same qualified name, different body.
    if which == 1:
        return lambda params, state: -1.0 * params["sfh_dpl_log_total_mass"] ** 2
    return lambda params, state: -3.0 * params["sfh_dpl_log_total_mass"] ** 2


@pytest.mark.parametrize(
    ("make_a", "make_b"),
    [
        pytest.param(lambda: _lam(1), lambda: _lam(2), id="different-bodies"),
        pytest.param(lambda: _make(1.0), lambda: _make(3.0), id="different-closure-values"),
    ],
)
def test_second_hook_does_not_reuse_first_compiled_loss(synthetic_ssp, make_a, make_b):
    fa, fb, la, lb = _two_fitters_on_one_model(synthetic_ssp, make_a(), make_b())
    assert fa._engine_cache_key() != fb._engine_cache_key()
    assert la != lb


def test_identical_separately_defined_functions_share_a_key():
    f = lambda params, state: -(params["x"] ** 2) + 1.0  # noqa: E731
    g = lambda params, state: -(params["x"] ** 2) + 1.0  # noqa: E731

    assert baked(f) == baked(g)


def test_default_and_nested_code_changes_move_the_key():
    def with_default(x, k=1.0):
        return x * k

    def other_default(x, k=2.0):
        return x * k

    def nested_a(x):
        return (lambda y: y + 1)(x)

    nested_b = nested_a.__class__(
        nested_a.__code__.replace(
            co_consts=tuple(
                c.replace(co_consts=(None, 2)) if hasattr(c, "co_code") else c
                for c in nested_a.__code__.co_consts
            )
        ),
        nested_a.__globals__,
        nested_a.__name__,
    )

    assert baked(with_default) != baked(other_default)
    assert baked(nested_a) != baked(nested_b)
