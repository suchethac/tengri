# SPDX-License-Identifier: BSD-3-Clause
"""A MAP galaxy is judged by its own ``converged`` flag, not by the sampler path.

A MAP posterior has ``samples=None`` and diagnostics
``{"converged": bool, "map_reason": ..., "final_loss": ...}``. Split R-hat and
ESS are undefined for it, so the sample path cannot classify it; before #3744
it fell through and was reported as "frozen", ignoring its own flag. These
tests pin that a sample-less point fit recording ``converged`` is counted
converged or unconverged from that flag, while any posterior WITH samples keeps
the existing R-hat/ESS/frozen verdicts even if it also carries the key.
"""

from __future__ import annotations

import numpy as np
import pytest

from tengri.inference.catalog_convergence import galaxy_health
from tengri.inference.catalog_fitter import CatalogPosterior
from tengri.inference.posterior import Posterior

pytestmark = pytest.mark.contract


def _map_posterior(*, converged, map_reason=None):
    diag = {"converged": converged, "grad_norm": 1e-9, "final_loss": 3.0}
    if map_reason is not None:
        diag["map_reason"] = map_reason
    return Posterior(
        samples=None,
        params={"a": 0.1},
        method="MAP (lbfgs)",
        wall_time_s=0.0,
        diagnostics=diag,
    )


def _posterior(samples, *, n_divergent=0, n_chains=1, extra_diag=None):
    n_flat = len(next(iter(samples.values())))
    diag = {
        "n_divergent": n_divergent,
        "n_samples": n_flat // n_chains,
        "n_chains": n_chains,
    }
    if extra_diag:
        diag.update(extra_diag)
    return Posterior(
        samples={k: np.asarray(v) for k, v in samples.items()},
        params={k: float(np.mean(v)) for k, v in samples.items()},
        method="test",
        wall_time_s=0.0,
        diagnostics=diag,
    )


class TestTheMAPBranch:
    def test_a_converged_map_fit_is_converged(self):
        health = galaxy_health(_map_posterior(converged=True, map_reason="stationary"))
        assert health.verdict == "converged"
        assert health.reason is None
        assert health.max_rhat is None and health.min_ess is None

    def test_a_failed_map_fit_is_unconverged_with_its_reason(self):
        health = galaxy_health(_map_posterior(converged=False, map_reason="max iterations"))
        assert health.verdict == "unconverged"
        assert "max iterations" in health.reason


class TestSampledPosteriorsAreUnchanged:
    def test_the_converged_key_does_not_change_a_sampled_verdict(self):
        rng = np.random.default_rng(0)
        samples = {"a": rng.normal(size=400), "b": rng.normal(size=400)}
        plain = galaxy_health(_posterior(samples))
        flagged = galaxy_health(_posterior(samples, extra_diag={"converged": True}))
        assert flagged == plain

    def test_the_flag_does_not_rescue_a_frozen_sampled_fit(self):
        rng = np.random.default_rng(0)
        post = _posterior(
            {"a": rng.normal(size=1200)}, n_divergent=1200, extra_diag={"converged": True}
        )
        assert galaxy_health(post).verdict == "frozen"


class TestThroughTheCatalog:
    def test_convergence_counts_map_galaxies_by_their_flag(self):
        cp = CatalogPosterior(
            posteriors=[
                _map_posterior(converged=True, map_reason="stationary"),
                _map_posterior(converged=False, map_reason="max iterations"),
            ],
            method="MAP (lbfgs)",
            n_galaxies=2,
        )
        report = cp.convergence()
        assert report.n_converged == 1
        assert report.n_unconverged == 1
        assert report.n_frozen == 0
