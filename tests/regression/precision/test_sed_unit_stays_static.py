# SPDX-License-Identifier: BSD-3-Clause
"""The float32 SED unit is a static Python float everywhere (#1388).

Every ``unit == 0.0`` skip in the stage-2/3 helpers is decided at trace time, and the boundary
unscale in ``publish_physical_state`` depends on it. A unit that becomes a tracer (a pytree leaf,
or an array handed to ``ForwardState``) breaks all of them at once: float64 is no longer
bit-identical to the pre-unit arithmetic. These tests force the unit on in float64 and push the
exact route and the precomputed nebular grid route through ``jit``, ``vmap`` and ``grad``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Observation, Photometry, SEDModel, recipes
from tengri.protocols.component import ForwardState
from tengri.utils.scale import (
    SED_UNIT_LOG10_F32,
    add_sed_unit,
    force_sed_unit_log10,
    require_static_sed_unit,
    sub_sed_unit,
)

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

BANDS = ["sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2"]
LINES = np.array([6562.8, 5006.8])


def _build(grid):
    recipe = recipes.star_forming_photometry()
    if grid:
        recipe["redshift"] = 0.1  # the per-age nebular grid refuses a free redshift
        recipe["approx"] = None
    model = SEDModel.build(
        ssp_data=tengri.load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **recipe,
    )
    if grid:
        model.enable_fast_nebular(LINES, n_grid=4)
    params = {
        k: jnp.asarray(float(v))
        for k, v in dict(model.spec.sample(jax.random.PRNGKey(0))).items()
        if k in model.spec.free_params
    }
    return model, params


@pytest.mark.parametrize("grid", [False, True], ids=["exact", "nebular_grid"])
def test_the_unit_stays_a_python_float_through_jit_vmap_and_grad(grid):
    jax.clear_caches()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        model, params = _build(grid)
        if grid:  # not vacuous: the chain really serves the nebular grid
            assert any(
                getattr(c, "grid_table", None) is not None for c in model._cached_component_chain
            )
        state = jax.jit(model._predict_state_scaled)(params)
        # A leaf would come back as an array; metadata comes back as the very float it went in as.
        assert type(state.sed_unit_log10) is float
        assert state.sed_unit_log10 == SED_UNIT_LOG10_F32
        phot = jax.jit(model.predict_photometry)(params)
        batch = {k: jnp.stack([v, v * 1.0001]) for k, v in params.items()}
        phot_batch = jax.vmap(model.predict_photometry)(batch)
        sed_batch = jax.vmap(lambda p: model._predict_state_scaled(p).sed_intrinsic)(batch)
        grads = jax.grad(lambda p: jnp.sum(model.predict_photometry(p)))(params)
    for value in (phot, phot_batch, sed_batch):
        assert np.all(np.isfinite(np.asarray(value)))
        assert np.any(np.asarray(value) != 0)
    assert all(np.isfinite(float(g)) for g in grads.values())
    assert any(float(g) != 0.0 for g in grads.values())


def test_a_traced_unit_is_refused_at_trace_time():
    with pytest.raises(TypeError, match="static Python float"):
        jax.jit(lambda u: add_sed_unit(1.0, u))(30.1)
    with pytest.raises(TypeError, match="static Python float"):
        jax.jit(lambda u: sub_sed_unit(1.0, u))(30.1)
    with pytest.raises(TypeError, match="static Python float"):
        require_static_sed_unit(jnp.asarray(30.1))
    with pytest.raises(TypeError, match="static Python float"):
        require_static_sed_unit(np.asarray(30.1))


def test_a_state_cannot_be_built_with_an_array_unit():
    wave = jnp.linspace(1000.0, 2000.0, 4)
    with pytest.raises(TypeError, match="static Python float"):
        ForwardState(wave=wave, sed_unit_log10=jnp.asarray(30.1))
    state = ForwardState(wave=wave, sed_unit_log10=30.1)
    with pytest.raises(TypeError, match="static Python float"):
        state.with_(sed_unit_log10=jnp.asarray(30.1))
    assert require_static_sed_unit(0.0) == 0.0
    assert require_static_sed_unit(np.float32(1.5)) == 1.5
