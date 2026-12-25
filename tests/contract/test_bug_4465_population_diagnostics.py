# SPDX-License-Identifier: BSD-3-Clause
"""Convergence checks on a population fit look at every galaxy (#4465).

``rhat()`` mixed galaxies with draws, the other checks left per-galaxy parameters
out, and ``check_convergence()`` reported convergence after checking nothing.
"""

from __future__ import annotations

import re

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.config.exceptions import FrozenMovingChainWarning
from tengri.inference.posterior import Posterior

pytestmark = pytest.mark.contract

_N_DRAW = 400
_N_GAL = 3
_KEYS = {"alpha[0]", "alpha[1]", "alpha[2]", "tau"}


def _chains():
    """Two chains of a per-galaxy ``alpha`` and a shared ``tau``; galaxy 1 is unmixed."""
    rng = np.random.default_rng(0)
    alpha = rng.normal(size=(2, _N_DRAW, _N_GAL))
    alpha[1, :, 1] += 20.0
    return {"alpha": alpha, "tau": rng.normal(size=(2, _N_DRAW))}


def _posterior(chains, **diagnostics):
    samples = {k: jnp.asarray(v.reshape(-1, *v.shape[2:])) for k, v in chains.items()}
    return Posterior(
        samples=samples,
        params={k: v[0] for k, v in samples.items()},
        method="NUTS (BlackJAX)",
        wall_time_s=1.0,
        diagnostics={"n_chains": 2, "n_samples": _N_DRAW, **diagnostics},
    )


@pytest.mark.parametrize(
    "method", ["stats", "rhat", "effective_sample_size", "autocorrelation_time"]
)
def test_every_galaxy_is_reported_by_name(method):
    assert set(getattr(_posterior(_chains()), method)()) == _KEYS


def test_statistics_are_each_galaxys_own():
    chains = _chains()
    stats = _posterior(chains).stats()
    for g in range(_N_GAL):
        alone = _posterior({"alpha": chains["alpha"][..., g]}).stats()["alpha"]
        assert stats[f"alpha[{g}]"] == alone


def test_rhat_singles_out_the_unmixed_galaxy():
    chains = _chains()
    rhat = _posterior(chains).rhat()
    for g in range(_N_GAL):
        alone = _posterior({"alpha": chains["alpha"][..., g]}).rhat()["alpha"]
        assert rhat[f"alpha[{g}]"] == pytest.approx(alone, rel=1e-12)
    assert {name for name, value in rhat.items() if value > 1.1} == {"alpha[1]"}


def test_nothing_checked_is_not_convergence():
    report = _posterior({"alpha": np.ones((2, _N_DRAW, _N_GAL))}).check_convergence(verbose=False)
    assert report["all_converged"] is False
    assert report["warnings"]


def test_chains_stuck_apart_in_one_galaxy_are_named():
    chains = _chains()
    chains["alpha"][0, :, 1] *= 1e-3
    chains["alpha"][1, :, 1] = 20.0 + 1e-3 * (chains["alpha"][1, :, 1] - 20.0)
    with pytest.warns(FrozenMovingChainWarning, match=re.escape("alpha[1]")) as caught:
        _posterior(chains, n_divergent=0)
    assert "alpha[0]" not in str(caught[0].message)
    assert "alpha[2]" not in str(caught[0].message)
