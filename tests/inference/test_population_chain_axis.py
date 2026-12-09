# SPDX-License-Identifier: BSD-3-Clause
"""The flat population seam keeps the chain axis and every chain's evidence (#3639).

The shared hyperparameter block is ``(n_chains, n_draws)``, so R-hat and ESS are pooled per
chain and a chain offset from the others is seen. The driver adds the Gaussian normalization
the data term omits to every published ``log_evidence``, and keeps one value per chain.

The seam test replaces only the problem build and the sampler call with a fake of the same
shape, so the reshape, diagnostics and posterior assembly run unchanged on known draws.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri.inference._hierarchical_flat as flat
from tengri.analysis.diagnostics.autocorrelation import effective_sample_size_by_chain
from tengri.inference.sampling.driver import SamplerResult, run_sampler
from tengri.inference.sampling.target import FlatTarget, LatentLayout

pytestmark = pytest.mark.contract

_N_CHAINS = 4
_N_DRAWS = 500
_SIGMA_NOISE = 0.3


def _fake_draws() -> np.ndarray:
    """Four chains of two parameters; chain 1 is offset by 1 sd in the first column."""
    rng = np.random.default_rng(1)
    offsets = np.array([0.0, 1.0, 0.0, 0.0])
    first = offsets[:, None] + rng.standard_normal((_N_CHAINS, _N_DRAWS))
    second = 50.0 + rng.standard_normal((_N_CHAINS, _N_DRAWS))
    return np.stack([first, second], axis=-1)


def _fake_problem():
    return SimpleNamespace(
        n_dim=2,
        init_flat=jnp.zeros(2),
        layout=None,
        data_args=(),
        extract_shared=lambda x: x,
        log_prob_with_data=lambda x, args: 0.0,
        log_likelihood_with_data=None,
        field_centering=1.0,
        log_normalization=0.0,
    )


def test_flat_seam_keeps_chain_axis_and_pools_by_chain(monkeypatch) -> None:
    draws = _fake_draws()
    monkeypatch.setattr(flat, "build_flat_problem", lambda fitter, **kw: _fake_problem())
    monkeypatch.setattr(
        flat,
        "run_sampler",
        lambda method, target, **kw: SamplerResult(
            draws=jnp.asarray(draws), divergent=None, diagnostics={}
        ),
    )

    post = flat.run_flat_sampler(
        SimpleNamespace(n_galaxies=2), "mcmc_nuts", key=jax.random.PRNGKey(0), verbose=False
    )

    sigma = np.asarray(post.shared_samples["psd_sigma"])
    assert sigma.shape == (_N_CHAINS, _N_DRAWS)
    shared = post.population_diagnostics()["shared"]["psd_sigma"]
    assert shared["rhat"] > 1.01
    by_chain = effective_sample_size_by_chain({"psd_sigma": sigma})["psd_sigma"]["ess"]
    assert shared["ess"] == pytest.approx(by_chain, rel=1e-6)


def _toy_target(log_normalization: float) -> FlatTarget:
    """A 2-D unit-prior target whose likelihood is an isotropic Gaussian of width ``_SIGMA``."""

    def likelihood(x, args=None):
        return -0.5 * jnp.sum((x - 0.5) ** 2) / _SIGMA_NOISE**2

    def logdensity(x, args=None):
        return likelihood(x) - 0.5 * jnp.sum(x**2)

    return FlatTarget(
        logdensity=logdensity,
        layout=LatentLayout.vector(2),
        init=jnp.zeros(2),
        log_likelihood=likelihood,
        log_normalization=log_normalization,
    )


_SETTINGS = {
    "nss": {"nss_n_live": 60, "nss_max_iterations": 2000},
    "mcmc_smc": {"smc_n_particles": 200},
    "hmc_is": {"n_warmup": 100, "n_burnin": 50, "n_samples": 100, "is_n_draws": 500},
}


@pytest.mark.parametrize("method", sorted(_SETTINGS))
def test_driver_evidence_includes_gaussian_normalization(method) -> None:
    """The offset is exactly ``-sum(ln(sigma sqrt(2 pi)))``, the constant the data term omits."""
    offset = -2.0 * np.log(_SIGMA_NOISE * np.sqrt(2.0 * np.pi))
    key = jax.random.PRNGKey(3)
    kwargs = {"n_chains": 2, "metric": "diag", "verbose": False, **_SETTINGS[method]}
    bare = run_sampler(method, _toy_target(0.0), key=key, **kwargs)
    normed = run_sampler(method, _toy_target(offset), key=key, **kwargs)

    if method == "hmc_is":
        # One importance estimate over the pooled chains, not one per chain.
        assert normed.diagnostics["log_evidence"] == pytest.approx(
            bare.diagnostics["log_evidence"] + offset, abs=1e-4
        )
        return
    # Per-chain evidence is kept as a list, one value per chain.
    got = np.asarray(normed.diagnostics["log_evidence"])
    base = np.asarray(bare.diagnostics["log_evidence"])
    assert got.shape == (2,)
    np.testing.assert_allclose(got - base, offset, atol=1e-4)
