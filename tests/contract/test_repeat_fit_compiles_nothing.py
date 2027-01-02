# SPDX-License-Identifier: BSD-3-Clause
"""A second fit of one model reuses every compiled program and still sees its own data (#4472).

The start of the chains used to be compiled with the data baked in, so each fit of a
catalog compiled it again and kept the old copy. The programs are now shared between fits,
so a setting that is still baked in must select another program: the second test changes
one between two fits and compares the draws with those of a fresh model.
"""

from __future__ import annotations

import collections
import contextlib
import warnings
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import compiler

from tengri import Fitter, Fixed, ForwardModel, Parameters, SEDModel, Uniform
from tengri.inference.likelihoods.protocol import StudentTLikelihood

pytestmark = pytest.mark.contract

UNVALIDATED = {"allow_unvalidated": True}  # the sampler runs only when asked for by this flag


@pytest.fixture
def build(synthetic_ssp, simple_observation):
    """Return a function that builds a new two-parameter model, and its noisy photometry."""

    def new_model():
        spec = Parameters(
            sfh_dpl_log_total_mass=Uniform(7.0, 12.5),
            sfh_dpl_alpha=Fixed(2.0),
            sfh_dpl_age_gyr=Fixed(5.0),
            sfh_dpl_beta=Fixed(2.0),
            sfh_dpl_tau_gyr=Fixed(3.0),
            met_logzsol=Fixed(1.0),
            dust_tau_bc=Fixed(0.3),
            dust_tau_diff=Uniform(0.0, 1.0),
            redshift=Fixed(0.1),
            mean_sfh_type="dpl",
        )
        return ForwardModel.build(
            sed=SEDModel(spec, synthetic_ssp, observation=simple_observation)
        )

    truth = {"sfh_dpl_log_total_mass": jnp.array(10.0), "dust_tau_diff": jnp.array(0.4)}
    flux = np.asarray(new_model().predict_photometry(truth))
    rng = np.random.default_rng(0)
    data = [(flux * (1 + s * rng.normal(size=flux.shape)), s * flux) for s in (0.05, 0.08)]
    return new_model, data


def _draws(model, data, method="mcmc_nuts", run=None, **options):
    run = {"chain_parallel": "sequential"} if run is None else run
    budget = {"n_warmup": 40, "n_burnin": 0, "n_samples": 20, "n_chains": 2} | run
    budget = {name: value for name, value in budget.items() if value is not None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = Fitter(model, *data, **options).run(
            method,
            key=jax.random.PRNGKey(3),
            verbose=False,
            **budget,
        )
    return {name: np.asarray(value) for name, value in result.samples.items()}


@contextlib.contextmanager
def _counted_compiles():
    compiled = collections.Counter()
    real = compiler.compile_or_get_cached

    def counting(backend, computation, *args, **kwargs):
        compiled[str(computation.operation.attributes["sym_name"])] += 1
        return real(backend, computation, *args, **kwargs)

    with mock.patch.object(compiler, "compile_or_get_cached", counting):
        yield compiled


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


def _differ(a, b):
    return any(not np.array_equal(a[name], b[name]) for name in a.keys() & b.keys())


@pytest.mark.parametrize(
    ("method", "run"),
    [
        ("mcmc_nuts", {"chain_parallel": "sequential"}),
        ("mcmc_nuts", {"chain_parallel": "vmap"}),
        ("mcmc_nuts", {"chain_parallel": "pmap"}),
        ("mcmc_hmc", {"chain_method": "vmap"}),
        ("mcmc_hmc", {"chain_method": "parallel"}),
        ("mcmc_dynamic_hmc", {"chain_parallel": "sequential"}),
        ("mcmc_dynamic_hmc", {"chain_parallel": "vmap"}),
        ("mcmc_dynamic_hmc", {"chain_parallel": "pmap"}),
        ("mcmc_ghmc", UNVALIDATED),
        ("mcmc_mclmc", UNVALIDATED | {"n_burnin": None}),
        ("mcmc_mclmc", UNVALIDATED | {"n_burnin": None, "n_chains": 1}),
        ("mcmc_adjusted_mclmc", {"n_burnin": None}),
        ("mcmc_adjusted_mclmc", {"n_burnin": None, "n_chains": 1}),
    ],
    ids=lambda v: (
        v if isinstance(v, str) else "-".join(f"{k}={x}" for k, x in v.items()) or "default"
    ),
)
def test_a_refit_with_new_data_compiles_nothing(build, method, run):
    if {"pmap", "parallel"} & set(run.values()) and jax.device_count() < 2:
        pytest.skip("one device; TENGRI_HOST_DEVICES=2 enables this layout")
    new_model, (first, second) = build
    model = new_model()
    # MCLMC needs two sampled parameters, so the mass is sampled and not profiled out.
    options = {"profile_mass": False} if "mclmc" in method else {}
    old = _draws(model, first, method, run, **options)

    with _counted_compiles() as compiled:
        new = _draws(model, second, method, run, **options)
    assert not compiled, dict(compiled)
    assert _differ(old, new)
    _assert_same(new, _draws(new_model(), second, method, run, **options))


def test_a_map_refit_of_another_length_compiles_nothing(build):
    """The loss history is stored without compiling a program for its length."""
    new_model, (first, second) = build
    model = new_model()

    def fit(data, n_steps):
        return Fitter(model, *data).run(
            "map", key=jax.random.PRNGKey(3), verbose=False, n_steps=n_steps
        )

    old = fit(first, 2)
    with _counted_compiles() as compiled:
        new = fit(second, 3)
    assert len(new.loss_history) != len(old.loss_history), "both fits ran the same length"
    assert not compiled, dict(compiled)


@pytest.mark.parametrize(
    "changed",
    [
        {"data_mask": "last band an upper limit"},
        {"profile_mass": False},
        {"likelihood": "Student-t"},
    ],
    ids=lambda c: next(iter(c)),
)
def test_a_refit_with_a_changed_setting_matches_a_fresh_model(build, changed):
    new_model, (first, data) = build
    before = {"profile_mass": True} if "profile_mass" in changed else {}
    if "data_mask" in changed:
        changed = {"data_mask": 1 * (np.arange(len(data[0])) == len(data[0]) - 1)}
    if "likelihood" in changed:
        changed = {"likelihood": StudentTLikelihood(*map(jnp.asarray, data), dof=2.0)}
    model = new_model()
    old = _draws(model, first, **before)
    new = _draws(model, data, **changed)
    assert _differ(old, new)
    _assert_same(new, _draws(new_model(), data, **changed))
