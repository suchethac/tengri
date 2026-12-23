# SPDX-License-Identifier: BSD-3-Clause
"""A cached template model evaluates arrays of the current precision (#3095)."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.host_array import model_per_precision

pytestmark = pytest.mark.regression_bug


@pytest.mark.parametrize("first_x64", [True, False])
def test_the_model_is_built_once_per_precision(first_x64):
    built = []

    @model_per_precision
    def factory(scale):
        built.append(bool(jax.config.jax_enable_x64))
        table = jnp.asarray([1.0, 2.0]) * scale

        def model(x, offset=0.0):
            """Doc."""
            return table, x + offset

        model.dust_emission_red_end = "stamp"
        return model

    with jax.enable_x64(first_x64):
        model = factory(3.0)
    for x64 in (first_x64, not first_x64, first_x64, not first_x64):
        with jax.enable_x64(x64):
            table, _ = model(1.0)
            jitted, _ = jax.jit(model)(1.0)
        expected = jnp.float64 if x64 else jnp.float32
        assert table.dtype == expected
        assert jitted.dtype == expected
        assert not isinstance(table, jax.core.Tracer)
        assert table.tolist() == [3.0, 6.0]
    assert built == [first_x64, not first_x64]
    assert model.dust_emission_red_end == "stamp"
    assert model.__doc__ == "Doc."
    assert list(inspect.signature(model).parameters) == ["x", "offset"]


def test_a_first_call_in_the_other_precision_inside_a_trace_keeps_no_tracer():
    @model_per_precision
    def factory():
        table = jnp.asarray([1.0, 2.0])
        return lambda x: table * x

    with jax.enable_x64(True):
        model = factory()
    with jax.enable_x64(False):
        assert jax.jit(model)(2.0).dtype == jnp.float32
        assert model(2.0).tolist() == [2.0, 4.0]


def test_traced_templates_still_reach_the_factory():
    @model_per_precision
    def factory(templates):
        scaled = templates["a"] * 2.0
        return lambda x: scaled * x

    value = jax.jit(lambda a: factory({"a": a})(3.0))(jnp.asarray(1.0))
    assert float(value) == 6.0


@pytest.mark.parametrize(
    "name",
    [
        "dale2014",
        "draine_li2007",
        "draine_li2014",
        "schreiber2016",
        "schreiber2018",
        "themis",
        "bosa",
        "dh02_ce01",
        "astrodust",
    ],
)
def test_a_registry_dust_model_called_directly_follows_the_precision(name):
    from tengri.components.dust.emission import DUST_EMISSION_MODELS

    wave = np.geomspace(5e4, 5e6, 64)
    required = {"log_L_ir": 43.0} if name == "dh02_ce01" else {}

    def trace(x64):
        with jax.enable_x64(x64):
            dtype = jnp.float64 if x64 else jnp.float32
            grid, l_ir = jnp.asarray(wave, dtype=dtype), jnp.asarray(1.0, dtype=dtype)
            try:
                DUST_EMISSION_MODELS[name](grid, l_ir, **required)  # resolves a lazy registry slot
            except FileNotFoundError as exc:
                pytest.skip(f"a data grid is not on disk: {str(exc).splitlines()[0]}")
            model = DUST_EMISSION_MODELS[name]
            closed = jax.make_jaxpr(lambda lum: model(grid, lum, **required))(l_ir)
            return {v.aval.dtype for v in closed.jaxpr.constvars}, closed.out_avals[0].dtype

    constants, out = trace(True)
    assert np.dtype("float64") in constants and out == np.float64
    constants, out = trace(False)
    assert np.dtype("float64") not in constants, f"{name}: float64 tables in a float32 trace"
    assert out == np.float32
