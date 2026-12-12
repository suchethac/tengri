# SPDX-License-Identifier: BSD-3-Clause
"""The catalog engine passes the shared SSP grid and templates as jit arguments.

``build_catalog_mcmc_engine`` serves every galaxy of a catalog from one compiled
program. Its shared inputs (the SSP grid, template data, fixed values, all under
``data_args["_jit_inputs"]``) are identical for every galaxy. Closure-capturing
them embeds the arrays in the executable: on a large SSP cube the executable
grows past the 2 GB protobuf limit, so the persistent compile cache cannot store
it and every process recompiles (#3192). These tests pin the seam:

1. The traced program holds no constant as large as the SSP grid. The shared
   pytree enters as an argument, and the per-galaxy arrays stay per galaxy.
2. Passing the shared arrays as arguments leaves the log-density bit-identical.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

pytestmark = pytest.mark.contract

_PROBE_SEED = 7


def _build_model(synthetic_ssp, simple_observation):
    from tengri import Fixed, Parameters, SEDModel, Uniform

    spec = Parameters(
        sfh_dpl_log_total_mass=Uniform(7.0, 12.5),
        sfh_dpl_alpha=Fixed(2.0),
        sfh_dpl_age_gyr=Fixed(5.0),
        sfh_dpl_beta=Fixed(2.0),
        sfh_dpl_tau_gyr=Fixed(3.0),
        met_logzsol=Fixed(0.0),
        dust_tau_bc=Fixed(0.3),
        dust_tau_diff=Fixed(0.2),
        redshift=Fixed(0.1),
        mean_sfh_type="dpl",
    )
    return SEDModel(spec, synthetic_ssp, observation=simple_observation)


@pytest.fixture
def catalog_engine_inputs(synthetic_ssp, simple_observation):
    """A template fitter, one galaxy's arrays, the shared pytree and the SSP grid."""
    from tengri import Fitter

    model = _build_model(synthetic_ssp, simple_observation)
    params = dict(model.spec.sample(jax.random.PRNGKey(_PROBE_SEED)))
    flux = model.predict_photometry(params)
    noise = jnp.abs(flux) * 0.02
    fitter = Fitter(model, flux, noise, data_type="photometry")
    init_flat = ravel_pytree(fitter._initialize_unbounded(jax.random.PRNGKey(0)))[0]
    galaxy = (
        init_flat,
        jax.random.PRNGKey(3),
        flux,
        noise,
        jnp.ones_like(flux),
        jnp.asarray(0.1),
        None,
        None,
    )
    return fitter, galaxy, fitter._data_args, synthetic_ssp


def test_engine_program_holds_no_shared_array_as_a_constant(catalog_engine_inputs):
    """No constant in the traced sampler is as large as the SSP flux cube.

    The SSP cube is the largest shared array; a constant that size is the 2 GB
    executable of #3192 in miniature.
    """
    from tengri.inference.backends.mcmc.catalog import build_catalog_mcmc_engine

    fitter, galaxy, shared, ssp = catalog_engine_inputs
    run_one, _ = build_catalog_mcmc_engine(fitter, "nuts", n_warmup=5, n_burnin=2, n_samples=4)

    def program(*args):
        return run_one(*args[:8], args[8])

    jaxpr = jax.make_jaxpr(program)(*galaxy, shared)
    ssp_nbytes = np.asarray(ssp.ssp_flux).nbytes
    big = [int(np.asarray(c).nbytes) for c in jaxpr.consts if np.asarray(c).nbytes >= ssp_nbytes]
    assert big == [], f"constants at or above the SSP cube size ({ssp_nbytes} B): {big}"


#: Relative bound on the closure path against the argument path, at each probe draw.
_CLOSURE_RTOL = 1e-13
#: Probe draws: the initial position is drawn from these keys with the model built once.
_DRAW_SEEDS = range(8)


def test_log_density_is_bit_identical_with_shared_arrays_as_arguments(catalog_engine_inputs):
    """Passing the shared tables as arguments leaves the log-density unchanged.

    The argument path is compared exactly with the eager evaluation, which takes the
    same tables as its argument. The closure path embeds the tables as constants, and
    XLA folds those differently: a compiler rounding difference, not a change of value,
    so it is bounded in relative terms rather than pinned. Over the eight draws below,
    the closure path differs from the argument path by at most 1.0e-15 relative under
    jax 0.12.1 on macOS (median 2.6e-16) and 1.9e-16 under 0.11.1. Over 20 draws (seeds
    0 to 19) the largest difference is 9.3e-15 under 0.12.1 and 1.6e-13 under 0.11.1, the
    latter at seed 11, which is outside these eight draws. The bound is 1e-13 relative.
    No frozen constant is recorded: its value depends on the platform's libm and BLAS,
    and a pin recorded on one machine failed on the CI runners.
    """
    from tengri.inference.backends.mcmc._shared import _get_flat_logdensity

    fitter, _galaxy, _shared, _ssp = catalog_engine_inputs
    for seed in _DRAW_SEEDS:
        init_params = fitter._initialize_unbounded(jax.random.PRNGKey(seed))
        log_post, _unravel, _init, template = _get_flat_logdensity(fitter, init_params)
        init_flat = ravel_pytree(init_params)[0]
        eager_value = float(log_post(init_flat, template))
        argument_value = float(jax.jit(log_post)(init_flat, template))
        closure = jax.jit(lambda x, f=log_post, t=template: f(x, t))
        closure_value = float(closure(init_flat))
        assert np.isfinite(argument_value), seed
        assert argument_value == eager_value, seed
        np.testing.assert_allclose(
            closure_value, argument_value, rtol=_CLOSURE_RTOL, atol=0.0, err_msg=f"seed {seed}"
        )


def _all_consts(jaxpr) -> list:
    """Every constant of ``jaxpr`` and of the jaxprs nested in its equations."""
    found = list(jaxpr.consts)
    for eqn in jaxpr.jaxpr.eqns:
        for value in eqn.params.values():
            for item in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(item, "jaxpr") and hasattr(item, "consts"):
                    found.extend(_all_consts(item))
                elif hasattr(item, "eqns"):
                    found.extend(_all_consts(jax.core.ClosedJaxpr(item, ())))
    return found


def test_jitted_map_program_holds_no_shared_array_as_a_constant(
    catalog_engine_inputs, monkeypatch
):
    """The program ``map_with_shared`` hands to ``jax.jit`` embeds no SSP-sized constant.

    The wrapper's jitted function and its call arguments are recorded, then traced
    with ``make_jaxpr`` including the nested ``lax.map`` body. A wrapper that closes
    over ``shared`` instead of taking it as an input leaves the SSP cube in the
    constants.
    """
    from tengri.inference.backends.mcmc import catalog
    from tengri.inference.backends.mcmc.catalog import build_catalog_mcmc_engine, map_with_shared

    fitter, galaxy, shared, ssp = catalog_engine_inputs
    run_one, _ = build_catalog_mcmc_engine(fitter, "nuts", n_warmup=5, n_burnin=2, n_samples=4)
    xs = jax.tree_util.tree_map(lambda leaf: jnp.stack([leaf, leaf]), galaxy)
    recorded = {}
    real_jit = jax.jit

    def recording_jit(fn, *args, **kwargs):
        compiled = real_jit(fn, *args, **kwargs)

        def call(*call_args):
            # ``jax.jit`` is patched process-wide, so JAX's own jitted helpers run during
            # the map's trace are routed here too. Keep only the outermost call, the
            # first one: its arguments are concrete, while the inner calls receive tracers
            # that escape the trace, and which inner call comes last depends on JAX's
            # warm caches (so the test passed locally and failed on a cold CI worker).
            recorded.setdefault("fn", fn)
            recorded.setdefault("args", call_args)
            return compiled(*call_args)

        return call

    monkeypatch.setattr(catalog.jax, "jit", recording_jit)
    map_with_shared(run_one, xs, shared, batch_size=2)
    monkeypatch.undo()

    # The jitted map is the inner ``mapped`` of ``_mapped_program`` (cached per fn and
    # batch_size) or of ``map_with_shared``; the name is not the contract, the recording is.
    assert recorded["fn"].__qualname__.endswith(".<locals>.mapped"), recorded["fn"].__qualname__
    jaxpr = jax.make_jaxpr(recorded["fn"])(*recorded["args"])
    ssp_nbytes = np.asarray(ssp.ssp_flux).nbytes
    big = [
        int(np.asarray(c).nbytes) for c in _all_consts(jaxpr) if np.asarray(c).nbytes >= ssp_nbytes
    ]
    assert big == [], f"constants at or above the SSP cube size ({ssp_nbytes} B): {big}"
