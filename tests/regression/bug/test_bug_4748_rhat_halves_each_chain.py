# SPDX-License-Identifier: BSD-3-Clause
"""``Posterior.rhat()`` halves every chain, so chains that drift together do not pass (#4748)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.analysis.diagnostics.autocorrelation import check_chain_length, split_rhat
from tengri.inference.posterior import Posterior
from tengri.inference.sampler_health import _worst_rhat

pytestmark = pytest.mark.regression_bug

N_DRAW = 1000
N_CHAINS = 4


def _independent():
    return np.random.default_rng(0).normal(size=(N_CHAINS, N_DRAW))


def _drifting():
    return _independent() + np.linspace(0.0, 3.5, N_DRAW)


def _posterior(chains, **diagnostics):
    return Posterior(
        samples={"a": jnp.asarray(chains.reshape(-1))},
        params={"a": 0.0},
        method="test",
        wall_time_s=1.0,
        diagnostics={"n_chains": len(chains), "n_samples": chains.shape[1], **diagnostics},
    )


def test_a_shared_drift_is_reported():
    assert split_rhat(_drifting()) < 1.01  # whole chains agree with each other
    assert _posterior(_drifting()).rhat()["a"] > 1.2


def test_independent_chains_pass():
    assert _posterior(_independent()).rhat()["a"] < 1.01


def test_the_value_matches_the_end_of_fit_warning():
    chains = _drifting()
    worst, _ = _worst_rhat({"a": chains.reshape(-1)}, N_CHAINS)
    assert _posterior(chains).rhat()["a"] == pytest.approx(worst, rel=1e-12)


def test_one_chain_keeps_its_split_half_value():
    chain = _drifting()[:1]
    assert _posterior(chain).rhat()["a"] == pytest.approx(split_rhat(chain[0]), rel=1e-12)


def test_particle_populations_are_compared_whole():
    chains = _drifting()
    smc = _posterior(chains, min_ancestor_ess=900.0, n_particles=N_DRAW)
    assert smc.rhat()["a"] == pytest.approx(split_rhat(chains), rel=1e-12)


def test_check_chain_length_names_a_shared_drift():
    report = check_chain_length({"a": _drifting()}, verbose=False)
    assert any("R-hat" in text for text in report["warnings"])
    assert not any(
        "R-hat" in text
        for text in check_chain_length({"a": _independent()}, verbose=False)["warnings"]
    )
