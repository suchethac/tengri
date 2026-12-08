# SPDX-License-Identifier: BSD-3-Clause
"""Posterior diagnostics must see the chains of a multi-chain run, not one long chain.

Samples from a multi-chain run are stored chain-major and flattened to ``(n_chains * n_draws,)``.
A diagnostic that reads that flat array as one chain splits it in half, so two chains sitting in
two modes can look converged (#3615).
"""

from __future__ import annotations

import sys
import types

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.analysis.diagnostics.autocorrelation import (
    effective_sample_size as flat_ess,
    rhat as flat_rhat,
)
from tengri.inference.catalog_convergence import galaxy_health
from tengri.inference.posterior import Posterior

pytestmark = pytest.mark.unit

N_DRAW = 300


def _two_mode_posterior(n_chains: int, diagnostics_extra: dict | None = None) -> Posterior:
    """Chains alternate between two modes (means 0 and 3); column ``b`` is a well-mixed control."""
    rng = np.random.default_rng(0)
    means = np.array([0.0, 3.0] * (n_chains // 2))
    chains = rng.normal(size=(n_chains, N_DRAW)) + means[:, None]
    diagnostics = {"n_chains": n_chains, "n_samples": N_DRAW, "n_divergent": 0}
    diagnostics.update(diagnostics_extra or {})
    return Posterior(
        samples={
            "a": jnp.asarray(chains.reshape(-1)),
            "b": jnp.asarray(rng.normal(size=n_chains * N_DRAW)),
        },
        params={"a": 0.0, "b": 0.0},
        method="NUTS (BlackJAX)",
        wall_time_s=1.0,
        diagnostics=diagnostics,
    )


@pytest.mark.parametrize("n_chains", [2, 4])
class TestMultiChainDiagnostics:
    def test_rhat_sees_between_chain_disagreement(self, n_chains):
        rh = _two_mode_posterior(n_chains).rhat()
        assert rh["a"] > 1.5

    def test_galaxy_health_does_not_call_two_mode_chains_converged(self, n_chains):
        assert galaxy_health(_two_mode_posterior(n_chains)).verdict != "converged"

    def test_check_convergence_flags_the_two_mode_parameter(self, n_chains):
        conv = _two_mode_posterior(n_chains).check_convergence(verbose=False)
        assert not conv["all_converged"]
        assert any(w.startswith("a:") for w in conv["warnings"])

    def test_to_arviz_keeps_chain_and_draw_dims(self, n_chains, monkeypatch):
        # arviz is not a test dependency here: stub ``from_dict`` and check the
        # (chain, draw) layout that is handed to it.
        fake = types.ModuleType("arviz")
        fake.from_dict = lambda posterior: posterior
        monkeypatch.setitem(sys.modules, "arviz", fake)
        posterior = _two_mode_posterior(n_chains).to_arviz()
        assert posterior["a"].shape == (n_chains, N_DRAW)


class TestSingleChainUnchanged:
    def test_rhat_and_ess_match_flat_single_chain_values(self):
        rng = np.random.default_rng(1)
        flat = rng.normal(size=N_DRAW)
        p = Posterior(
            samples={"x": jnp.asarray(flat)},
            params={"x": 0.0},
            method="NUTS (BlackJAX)",
            wall_time_s=1.0,
            diagnostics={"n_samples": N_DRAW},
        )
        assert p.rhat()["x"] == pytest.approx(flat_rhat({"x": flat})["x"])
        assert p.effective_sample_size()["x"] == pytest.approx(flat_ess({"x": flat})["x"]["ess"])

    def test_n_chains_one_matches_absent(self):
        rng = np.random.default_rng(2)
        flat = rng.normal(size=N_DRAW)
        base = {"samples": {"x": jnp.asarray(flat)}, "params": {"x": 0.0}}
        absent = Posterior(method="NUTS", wall_time_s=1.0, diagnostics={}, **base)
        one = Posterior(method="NUTS", wall_time_s=1.0, diagnostics={"n_chains": 1}, **base)
        assert absent.rhat() == one.rhat()
        assert absent.effective_sample_size() == one.effective_sample_size()
