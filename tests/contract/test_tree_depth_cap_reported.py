# SPDX-License-Identifier: BSD-3-Clause
"""Shared-driver reporting for capped NUTS trees."""

import jax
import jax.numpy as jnp
import pytest

from tengri.inference.sampling.driver import run_sampler
from tengri.inference.sampling.target import FlatTarget, LatentLayout

pytestmark = pytest.mark.contract


def _target():
    scale = jnp.array([0.01, 0.1, 1.0, 10.0])

    def logdensity(x, _args):
        return -0.5 * jnp.sum((x / scale) ** 2)

    return FlatTarget(logdensity, LatentLayout.vector(4), jnp.ones(4), {})


def test_nuts_reports_cap_and_hmc_does_not():
    common = dict(
        key=jax.random.PRNGKey(42),
        n_warmup=30,
        n_burnin=0,
        n_samples=40,
        max_num_doublings=1,
        health_warnings=False,
    )
    nuts = run_sampler("mcmc_nuts", _target(), **common)
    assert nuts.diagnostics["frac_max_depth"] > 0.5
    assert any("tree depth at the cap" in p for p in nuts.diagnostics["convergence_problems"])

    hmc = run_sampler("mcmc_hmc", _target(), **common)
    assert "frac_max_depth" not in hmc.diagnostics
