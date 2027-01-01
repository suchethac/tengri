# SPDX-License-Identifier: BSD-3-Clause
"""A deleted model leaves memory together with the sampler programs compiled for it (#4488).

The samplers' programs used to sit in module-level caches keyed on the model's log density,
so every model ever fit stayed in memory with its tables. The tests hold weak references:
memory use of the process would also change with the allocator.
"""

from __future__ import annotations

import functools
import gc
import warnings
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Fitter, Fixed, ForwardModel, Parameters, SEDModel, Uniform
from tengri.inference.backends.mcmc import _shared
from tengri.inference.backends.vi.gaussian import _whitened_2arg, fit_gaussian_vi
from tengri.inference.jit_engine import clear_shared_caches
from tengri.inference.owned_programs import jit_owned, memo_owned

pytestmark = pytest.mark.contract

LAYOUTS = [
    ("mcmc_nuts", {"chain_parallel": "sequential"}),
    ("mcmc_nuts", {"chain_parallel": "vmap"}),
    ("mcmc_nuts", {"chain_parallel": "pmap"}),
    ("mcmc_hmc", {"chain_method": "vmap"}),
    ("mcmc_hmc", {"chain_method": "parallel"}),
]
CHAINS = {"n_warmup": 10, "n_burnin": 0, "n_chains": 2}
VARIATIONAL = ("vi_meanfield", "vi_fullrank")
layouts = pytest.mark.parametrize(
    ("method", "run"), LAYOUTS, ids=lambda v: v if isinstance(v, str) else next(iter(v.values()))
)


@pytest.fixture
def fit_and_delete(synthetic_ssp, simple_observation, monkeypatch):
    """Return a function that builds, fits and deletes a model and returns weak references."""
    densities = []
    real = _shared._get_flat_logdensity

    def recording(*args):
        out = real(*args)
        densities.append(weakref.ref(out[0]))
        return out

    # Every backend binds the helper by name at import.
    for name in ("nuts", "hmc"):
        module = __import__(f"tengri.inference.backends.mcmc.{name}", fromlist=[name])
        monkeypatch.setattr(module, "_get_flat_logdensity", recording)
    # The variational fit imports it when it runs.
    monkeypatch.setattr(_shared, "_get_flat_logdensity", recording)

    def run_one(method, run, tau_bc=0.3):
        if {"pmap", "parallel"} & set(run.values()) and jax.device_count() < 2:
            pytest.skip("one device; TENGRI_HOST_DEVICES=2 enables this layout")
        spec = Parameters(
            sfh_dpl_log_total_mass=Uniform(7.0, 12.5),
            sfh_dpl_alpha=Fixed(2.0),
            sfh_dpl_age_gyr=Fixed(5.0),
            sfh_dpl_beta=Fixed(2.0),
            sfh_dpl_tau_gyr=Fixed(3.0),
            met_logzsol=Fixed(1.0),
            dust_tau_bc=Fixed(tau_bc),
            dust_tau_diff=Uniform(0.0, 1.0),
            redshift=Fixed(0.1),
            mean_sfh_type="dpl",
        )
        sed = SEDModel(spec, synthetic_ssp, observation=simple_observation)
        model = ForwardModel.build(sed=sed)
        truth = {"sfh_dpl_log_total_mass": jnp.array(10.0), "dust_tau_diff": jnp.array(0.4)}
        flux = np.asarray(model.predict_photometry(truth))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Fitter(model, flux, 0.05 * flux).run(
                method,
                key=jax.random.PRNGKey(3),
                n_samples=5,
                verbose=False,
                **({} if method in VARIATIONAL else CHAINS),
                **run,
            )
        assert densities, "the sampler did not ask for its log density: nothing is tested"
        return weakref.ref(model), weakref.ref(sed), densities.pop()

    return run_one


def _alive(refs):
    gc.collect()
    return [type(ref()).__name__ for ref in refs if ref() is not None]


@layouts
def test_no_sampler_program_keeps_a_deleted_model(fit_and_delete, method, run):
    """Without tengri's bounded shared caches nothing else refers to the model."""
    refs = fit_and_delete(method, run)
    clear_shared_caches(drop_xla=False)
    assert _alive(refs) == []


@pytest.mark.vi
@pytest.mark.parametrize("method", VARIATIONAL)
@pytest.mark.parametrize("precondition", [0.0, 1.0], ids=["plain", "whitened"])
def test_no_variational_program_keeps_a_deleted_model(fit_and_delete, method, precondition):
    """Same for a variational fit, with and without the whitened log density (#4499)."""
    refs = fit_and_delete(method, {"n_steps": 20, "precondition": precondition})
    clear_shared_caches(drop_xla=False)
    assert _alive(refs) == []


@layouts
def test_gc_releases_every_deleted_model(fit_and_delete, method, run):
    refs = fit_and_delete(method, run)
    tengri.gc()
    assert _alive(refs) == []


def test_refits_of_a_rebuilt_model_do_not_accumulate(fit_and_delete):
    """The shared caches may keep the first model of a structure, and none built after it."""
    tengri.gc()
    models = [fit_and_delete(*LAYOUTS[0])[0] for _ in range(3)]
    gc.collect()
    assert [ref() is not None for ref in models[1:]] == [False, False]


def _new_density(scale):
    def log_density(x, data):
        return -0.5 * scale * jnp.sum((x - data) ** 2)

    return log_density


def test_a_program_belongs_to_one_log_density():
    """Each log density and static value gets its own program, reused for new data."""

    @jit_owned(1, static_argnums=(2,))
    def value(x, log_density, power, data=1.0):
        return log_density(x, data) * power

    one, two = _new_density(1.0), _new_density(2.0)
    x = jnp.array([3.0, 5.0])
    assert float(value(x, one, 1)) == -10.0
    assert float(value(x, two, 1)) == -20.0
    assert float(value(x, one, 3)) == -30.0
    n_traces = value._cache_size()
    assert n_traces == 3
    assert float(value(x, one, 1, data=3.0)) == -2.0
    assert float(value(x=x, log_density=two, power=1)) == -20.0
    assert value._cache_size() == n_traces


def test_wrong_calls_raise_like_the_plain_function():
    @jit_owned(0)
    def value(log_density, x):
        return log_density(x, 0.0)

    with pytest.raises(TypeError, match="missing a required argument"):
        value(_new_density(1.0))


def test_a_log_density_is_freed_with_its_programs():
    """Neither a compiled program nor a memoized helper keeps its owner."""

    @jit_owned(0)
    def value(log_density, x):
        return log_density(x, 0.0)

    @memo_owned(1)
    def shifted(offset, log_density):
        return lambda x, data: log_density(x, data) + offset

    density = _new_density(1.0)
    helper = shifted(2.0, density)
    assert shifted(2.0, density) is helper
    assert shifted(3.0, density) is not helper
    assert float(value(helper, jnp.ones(2))) == 1.0
    refs = [weakref.ref(density), weakref.ref(helper)]
    del density, helper
    assert _alive(refs) == []


def test_the_reference_check_sees_a_module_level_cache():
    """The same check reports an owner held by a static argument of a plain ``jax.jit``."""
    value = functools.partial(jax.jit, static_argnums=(0,))(lambda f, x: f(x, 0.0))
    density = _new_density(1.0)
    value(density, jnp.ones(2))
    ref = weakref.ref(density)
    del density
    assert _alive([ref]) == ["function"]


@pytest.fixture(params=["jit_owned", "memo_owned"])
def evaluate(request):
    """Return a function of ``(density, x)`` whose programs are stored on the density."""
    decorator = {"jit_owned": jit_owned(0), "memo_owned": memo_owned()}[request.param]

    @decorator
    def evaluate(density, x):
        return density(x)

    return evaluate


def test_bound_methods_of_two_instances_do_not_share_programs(evaluate):
    """A bound method shows the attributes of its class's function, common to all instances."""

    class Density:
        def __init__(self, center):
            self.center = center

        def log_density(self, x):
            return -((x - self.center) ** 2)

    first, second = Density(0.0), Density(3.0)
    values = [float(evaluate(d.log_density, 1.0)) for d in (first, second, first)]
    assert values == [-1.0, -4.0, -1.0]


def _doubled(fn):
    return functools.wraps(fn)(lambda x: 2.0 * fn(x))


@pytest.mark.parametrize(
    ("transform", "expected"), [(_doubled, 18.0), (jax.grad, 6.0), (jax.jit, 9.0)]
)
def test_a_wrapped_function_does_not_inherit_programs(evaluate, transform, expected):
    """``functools.wraps`` and the JAX transforms copy the attributes of what they wrap."""

    def square(x):
        return x**2

    assert float(evaluate(square, 3.0)) == 9.0
    wrapped = transform(square)
    assert float(evaluate(wrapped, 3.0)) == expected
    assert float(evaluate(square, 3.0)) == 9.0


def test_a_wrapped_function_keeps_its_own_programs():
    """The second call of a wrapped function compiles nothing new."""

    @jit_owned(0)
    def evaluate(density, x):
        return density(x)

    def square(x):
        return x**2

    evaluate(square, 3.0)
    wrapped = jax.grad(square)
    sizes = []
    for _ in range(2):
        evaluate(wrapped, 3.0)
        sizes.append(evaluate._cache_size())
    assert sizes == [2, 2]


@pytest.mark.vi
@pytest.mark.parametrize("family", ["meanfield", "fullrank"])
def test_a_vi_fit_releases_its_log_density(family):
    """The ELBO optimizer's programs are stored on the log density and go with it."""

    def log_density(x, data):
        return -0.5 * jnp.sum((x - data) ** 2)

    samples, info = fit_gaussian_vi(
        jax.random.PRNGKey(0),
        log_density,
        jnp.array([1.0, -1.0]),
        jnp.zeros(2),
        family=family,
        n_steps=30,
        n_samples=4,
        n_mc_samples=2,
    )
    assert np.all(np.isfinite(np.asarray(samples)))
    assert info["n_nonfinite_elbo"] == 0
    ref = weakref.ref(log_density)
    del log_density
    assert _alive([ref]) == []


def test_whitened_log_density_is_one_function_per_log_density():
    """A refit of one log density gets the function object its programs were compiled for."""

    def log_density(x, data):
        return -0.5 * jnp.sum((x - data) ** 2)

    whitened = _whitened_2arg(log_density)
    assert _whitened_2arg(log_density) is whitened
    refs = [weakref.ref(log_density), weakref.ref(whitened)]
    del log_density, whitened
    assert _alive(refs) == []
