# SPDX-License-Identifier: BSD-3-Clause
"""NUTS reports trees saturated at the depth cap, before and after sampling.

A posterior with an unidentified parameter adapts a tiny step size, and every
trajectory then runs to the depth cap. That run is valid but costs hours, so the
backend warns early on the first block and the end-of-run check names it.
"""

from __future__ import annotations

import types
import warnings

import jax.numpy as jnp
import pytest

from tengri.config.exceptions import NUTSTreeDepthWarning
from tengri.inference.backends.mcmc.nuts import _first_block_saturation_check
from tengri.inference.sampler_health import check_sampler_convergence

pytestmark = [pytest.mark.contract, pytest.mark.regression_bug]


def _posterior(frac_max_depth: float):
    diagnostics = {"n_chains": 4, "frac_max_depth": frac_max_depth}
    return types.SimpleNamespace(samples={}, free_names=None, params=None, diagnostics=diagnostics)


def test_late_check_names_saturated_trees():
    with pytest.warns(RuntimeWarning, match="tree depth at the cap on 97%"):
        out = check_sampler_convergence(_posterior(0.97), backend="mcmc_nuts")
    assert "tree depth" in out.diagnostics["convergence_warning"]


def test_late_check_silent_when_trees_are_not_saturated():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = check_sampler_convergence(_posterior(0.0), backend="mcmc_nuts")
    assert out.diagnostics["convergence_warning"] is None


def test_early_hook_warns_once_with_step_size_and_cost():
    hook = _first_block_saturation_check(0.0015, n_chains=4, n_samples=1000, cap=10)
    block = (None, None, jnp.full((4, 128), 10), None, None)
    with pytest.warns(NUTSTreeDepthWarning, match="0.0015") as record:
        hook(block)
    assert len(record) == 1
    assert f"{4 * 1000 * 2**10:,} gradients" in str(record[0].message)


def test_early_hook_silent_below_threshold():
    hook = _first_block_saturation_check(0.1, n_chains=4, n_samples=1000, cap=10)
    block = (None, None, jnp.full((4, 128), 3), None, None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", NUTSTreeDepthWarning)
        hook(block)
