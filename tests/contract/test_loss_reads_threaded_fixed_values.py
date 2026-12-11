# SPDX-License-Identifier: BSD-3-Clause
"""The loss reads its fixed values from the jit argument, not from a baked closure.

``build_loss_fn`` used to take ``fitter._fixed_values`` from its closure. Every fixed
value (the redshift included) then entered the compiled objective as an XLA constant,
and XLA constant-folded the wavelength grid built from it in every program. The
threaded copy in ``data_args["_jit_inputs"]["fixed_values"]`` is the same dict as a
runtime input. These tests pin three things: the threaded route reproduces the closure
route, a change of the threaded redshift reaches the loss, and a model without the
threaded copy (or with a key mismatch) keeps the closure route.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.inference.fitter import Fitter
from tengri.inference.loss_functions import build_loss_fn
from tengri.observation.photometry import FilterCurve

pytestmark = pytest.mark.contract


def _tophat(center, frac=0.16, n=40):
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


_PHOT = Photometry(filters=tuple(_tophat(c) for c in (3500.0, 4800.0, 6200.0)))


def _fitter(ssp, redshift):
    """Photometry fitter on the synthetic wide SSP with a Fixed redshift."""
    model = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=_PHOT),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(redshift),
    )
    data = jnp.ones(len(_PHOT.filters))
    return Fitter(model, data, 0.1 * jnp.ones_like(data), data_type="photometry")


def _without_threading(data_args):
    """The same data arguments with no threaded fixed values (the closure route)."""
    return {k: v for k, v in data_args.items() if k != "_jit_inputs"}


def _with_threaded_redshift(data_args, redshift):
    """The same data arguments with the threaded fixed redshift replaced."""
    jit_inputs = data_args["_jit_inputs"]
    fixed = {**jit_inputs["fixed_values"], "redshift": redshift}
    return {**data_args, "_jit_inputs": {**jit_inputs, "fixed_values": fixed}}


def test_threaded_route_matches_closure_route(synthetic_ssp_wide):
    """(a) Value and gradient are identical with and without the threaded fixed values."""
    fitter = _fitter(synthetic_ssp_wide, 0.5)
    init = fitter._initialize_unbounded(jax.random.PRNGKey(0))
    value_and_grad = jax.jit(jax.value_and_grad(build_loss_fn(fitter)))

    v_thr, g_thr = value_and_grad(init, fitter._data_args)
    v_clo, g_clo = value_and_grad(init, _without_threading(fitter._data_args))

    np.testing.assert_array_equal(np.asarray(v_thr), np.asarray(v_clo))
    for name in g_thr:
        np.testing.assert_array_equal(np.asarray(g_thr[name]), np.asarray(g_clo[name]))


def test_threaded_redshift_reaches_the_loss(synthetic_ssp_wide):
    """(b) The same compiled loss, fed a different threaded redshift, gives a different value.

    The value at 0.05 must equal the closure route of a fitter whose model is at 0.05.
    """
    fitter_05 = _fitter(synthetic_ssp_wide, 0.05)
    init = fitter_05._initialize_unbounded(jax.random.PRNGKey(0))
    loss_fn = jax.jit(build_loss_fn(fitter_05))
    args_05 = fitter_05._data_args
    args_06 = _with_threaded_redshift(args_05, 0.06)

    v_05 = float(loss_fn(init, args_05))
    v_06 = float(loss_fn(init, args_06))
    assert v_05 != v_06, "threaded redshift does not reach the loss (closure constant wins)"

    closure_05 = _fitter(synthetic_ssp_wide, 0.05)
    v_closure_05 = float(
        build_loss_fn(closure_05)(init, _without_threading(closure_05._data_args))
    )
    np.testing.assert_allclose(v_05, v_closure_05, rtol=1e-12)


def test_fallback_route_without_threaded_values_is_unchanged(synthetic_ssp_wide):
    """(c) No threaded copy, or a threaded copy with other keys, takes the closure route."""
    fitter = _fitter(synthetic_ssp_wide, 0.5)
    init = fitter._initialize_unbounded(jax.random.PRNGKey(0))
    loss_fn = build_loss_fn(fitter)
    reference = float(loss_fn(init, _without_threading(fitter._data_args)))
    assert np.isfinite(reference)

    jit_inputs = fitter._data_args["_jit_inputs"]
    missing_key = {k: v for k, v in jit_inputs["fixed_values"].items() if k != "redshift"}
    args_missing = {
        **fitter._data_args,
        "_jit_inputs": {**jit_inputs, "fixed_values": missing_key},
    }
    assert float(loss_fn(init, args_missing)) == reference
