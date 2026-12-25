# SPDX-License-Identifier: BSD-3-Clause
"""Shared-driver reporting for capped NUTS trees."""

import jax
import jax.numpy as jnp
import pytest

from tengri.inference.sampling.driver import run_sampler
from tengri.inference.sampling.target import FlatTarget, LatentLayout
from tests._shared_mocks import mock_photometry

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
    assert len(nuts.diagnostics["ebfmi_per_chain"]) == 1
    assert nuts.diagnostics["ebfmi_min"] > 0

    hmc = run_sampler("mcmc_hmc", _target(), **common)
    assert "frac_max_depth" not in hmc.diagnostics


def test_catalog_nuts_reports_cap(synthetic_ssp_wide, simple_observation):
    from tengri import DEFAULT, FREE, Catalog, Fixed, ForwardModel, SEDModel, WavePrecomp

    sed = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=simple_observation,
        sfh={"type": "dpl", "all_params": FREE},
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 0.5,
        },
        neb={"type": "none"},
        redshift=Fixed(DEFAULT),
        approx=WavePrecomp(catalog_z_range=(0.01, 2.0)),
    )
    fwd = ForwardModel.build(sed=sed, observation=simple_observation)
    flux, noise = mock_photometry(fwd, (1, 3))
    table = {
        **{f"band_{i}": flux[:, i] for i in range(3)},
        **{f"band_{i}_err": noise[:, i] for i in range(3)},
    }
    cat = Catalog(fwd, table, flux_unit="cgs_fnu")
    common = dict(
        key=jax.random.PRNGKey(42),
        n_warmup=30,
        n_burnin=0,
        n_samples=40,
        max_num_doublings=1,
    )
    nuts = cat.fit(method="mcmc_nuts", **common)
    diagnostics = nuts[0].diagnostics
    assert diagnostics["frac_max_depth"] > 0.5
    assert diagnostics["max_num_doublings"] == 1
    assert any("tree depth at the cap" in p for p in diagnostics["convergence_problems"])

    hmc = cat.fit(method="mcmc_hmc", **common)
    assert "frac_max_depth" not in hmc[0].diagnostics
