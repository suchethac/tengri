# SPDX-License-Identifier: BSD-3-Clause
"""NUTS gradient diagnostics count the burn-in steps.

``run_nuts`` slices the burn-in off the leapfrog counts before summing them, so
``n_grad_sample`` never included those gradients. The single-chain path now
reports them as ``n_grad_burnin`` and adds them to ``n_grad_total``. This pins:

* ``n_grad_total == n_grad_adapt + n_grad_burnin + n_grad_sample`` for one chain,
* every burn-in step costs at least one gradient, so ``n_grad_burnin >= n_burnin``,
* with no burn-in the count is zero, and two chains each count their own burn-in,
* the kept draws are unchanged by the counting (a second identical call returns
  the same values).

Runs on the synthetic wide SSP + tophat filters, as in
test_batch_mcmc_kernel_reuse.py.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.inference.fitter import Fitter
from tengri.observation.photometry import FilterCurve

pytestmark = pytest.mark.contract

_NUTS_KW = dict(n_warmup=15, n_samples=12, verbose=False)


def _tophat(center, frac=0.16, n=40):
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


@pytest.fixture(scope="module")
def fitter(synthetic_ssp_wide):
    obs = Observation(
        photometry=Photometry(filters=tuple(_tophat(c) for c in (3500.0, 4800.0, 6200.0)))
    )
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8.0, 12.0)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": Uniform(0.0, 1.0),
        },
        neb={"type": "none"},
        redshift=Fixed(0.5),
    )
    rng = np.random.default_rng(0)
    truth = {"sfh_dpl_log_total_mass": 10.0, "dust_tau_bc": 0.3}
    flux = np.asarray(model.predict_photometry(truth)) * rng.normal(1.0, 0.1, size=3)
    return Fitter(model, jnp.asarray(flux), jnp.asarray(0.1 * flux), data_type="photometry")


def _run(fitter, n_burnin):
    return fitter.run(
        method="mcmc_nuts",
        key=jax.random.PRNGKey(0),
        n_burnin=n_burnin,
        **_NUTS_KW,
    )


def test_gradient_total_includes_burnin(fitter):
    d = _run(fitter, n_burnin=5).diagnostics
    assert d["n_grad_total"] == d["n_grad_adapt"] + d["n_grad_burnin"] + d["n_grad_sample"]
    assert d["n_grad_burnin"] >= 5, d["n_grad_burnin"]


def test_multichain_gradient_total_includes_burnin(fitter):
    d = fitter.run(
        method="mcmc_nuts", key=jax.random.PRNGKey(0), n_burnin=5, n_chains=2, **_NUTS_KW
    ).diagnostics
    assert d["n_grad_total"] == d["n_grad_adapt"] + d["n_grad_burnin"] + d["n_grad_sample"]
    assert d["n_grad_burnin"] >= 2 * 5, d["n_grad_burnin"]


def test_no_burnin_means_no_burnin_gradients(fitter):
    d = _run(fitter, n_burnin=0).diagnostics
    assert d["n_grad_burnin"] == 0


def test_kept_draws_are_unchanged_by_the_count(fitter):
    first = _run(fitter, n_burnin=5)
    second = _run(fitter, n_burnin=5)
    for a, b in zip(
        jax.tree_util.tree_leaves(first.samples), jax.tree_util.tree_leaves(second.samples)
    ):
        assert np.shape(a) == np.shape(b)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
