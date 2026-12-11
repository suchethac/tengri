# SPDX-License-Identifier: BSD-3-Clause
"""The opt-in Hessian warmup seed cuts NUTS warmup gradients without biasing the draws.

Window adaptation runs on a 6-D correlated Gaussian started at its mode, through
``adapt_chain`` directly so no SED model is needed. The default config must stay the
unseeded program; the seeded config must spend fewer warmup gradients, adapt a metric
that matches the true covariance, support a diagonal metric, and sample the target scale.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.backends.mcmc.chain_program import (
    HESSIAN_WARMUP_SEED,
    NUTS,
    NUTSConfig,
    adapt_chain,
    bind_logdensity,
    nuts_adaptation,
    sample_chain,
)

pytestmark = pytest.mark.contract

N_DIM = 6
SIGMAS = np.array([1.0, 1.0, 0.5, 0.2, 0.05, 0.02])
MAX_DOUBLINGS = 8
N_WARMUP = 150
N_DRAWS = 500


def _rotation() -> np.ndarray:
    """Return a fixed random orthogonal matrix, so the target is correlated."""
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(N_DIM, N_DIM)))
    return q


ROTATION = _rotation()
COVARIANCE = ROTATION @ np.diag(SIGMAS**2) @ ROTATION.T
# The rotation mixes the eigen-stds into the coordinate axes, so the marginals differ.
MARGINAL_STD = np.sqrt(np.diag(COVARIANCE))
PRECISION = jnp.asarray(ROTATION @ np.diag(SIGMAS**-2) @ ROTATION.T)
INIT_FLAT = jnp.zeros(N_DIM)


def _target(position, data_args):
    """Zero-mean Gaussian log density with precision ``data_args``."""
    return -0.5 * position @ data_args @ position


def _config(use_dense: bool = True, warmup_seed: str | None = None) -> NUTSConfig:
    """Return the NUTS statics of the test, with the given metric and seed."""
    return NUTSConfig(
        max_doublings=MAX_DOUBLINGS,
        use_dense=use_dense,
        target_accept_rate=0.85,
        warmup_seed=warmup_seed,
    )


def _adapt(cfg: NUTSConfig, n_warmup: int = N_WARMUP):
    """Adapt the chain from the mode with a fixed key; return ``(params, divergent, n_grad)``."""
    return adapt_chain(
        NUTS,
        nuts_adaptation(False),
        INIT_FLAT,
        jax.random.PRNGKey(0),
        _target,
        PRECISION,
        n_warmup,
        cfg,
    )


@pytest.fixture(scope="module")
def unseeded():
    """Adaptation of the default config, shared by the tests that compare against it."""
    return _adapt(_config())


@pytest.fixture(scope="module")
def seeded():
    """Adaptation of the Hessian-seeded dense config, shared by the tests that use it."""
    return _adapt(_config(warmup_seed=HESSIAN_WARMUP_SEED))


@pytest.fixture(scope="module")
def seeded_long():
    """Seeded adaptation at the production warmup of 300 steps, for the metric check."""
    return _adapt(_config(warmup_seed=HESSIAN_WARMUP_SEED), n_warmup=300)


def test_default_config_equals_explicit_none():
    """The default config and one with ``warmup_seed=None`` are equal and hash equal."""
    default = NUTSConfig(max_doublings=MAX_DOUBLINGS, use_dense=True, target_accept_rate=0.85)
    explicit = _config(warmup_seed=None)
    assert default == explicit
    assert hash(default) == hash(explicit)
    assert default != _config(warmup_seed=HESSIAN_WARMUP_SEED)


def test_unknown_warmup_seed_is_refused():
    """A seed other than None or "hessian" raises before any adaptation compiles."""
    with pytest.raises(ValueError, match="unknown warmup_seed"):
        _config(warmup_seed="bogus")


def test_default_path_is_unchanged(unseeded):
    """An explicit ``warmup_seed=None`` gives the same adaptation as the default config."""
    explicit = _adapt(_config(warmup_seed=None))
    np.testing.assert_array_equal(np.asarray(explicit[0][1]), np.asarray(unseeded[0][1]))
    assert float(explicit[0][0]) == float(unseeded[0][0])
    assert int(explicit[2]) == int(unseeded[2])


def test_seed_cuts_warmup_gradients(unseeded, seeded):
    """The seeded warmup spends at least 1.5x fewer leapfrog steps than the unseeded one.

    Measured at 150 warmup steps on this key: 11,362 unseeded against 1,054 seeded (10.8x).
    """
    n_unseeded = int(unseeded[2])
    n_seeded = int(seeded[2])
    assert n_unseeded >= 1.5 * n_seeded, f"unseeded {n_unseeded} vs seeded {n_seeded}"


def test_seeded_metric_matches_true_covariance(seeded_long):
    """Every eigenvalue of the adapted inverse mass matrix is within a factor 2 of the truth.

    Measured at 300 warmup steps over four keys: eigenvalue ratios 0.65 to 1.29. At 150
    steps the range widens to 0.32 to 1.30, so the check runs at the production warmup.
    """
    adapted = np.asarray(seeded_long[0][1])
    ratio = np.linalg.eigvalsh(adapted) / np.linalg.eigvalsh(COVARIANCE)
    assert np.all((ratio > 0.5) & (ratio < 2.0)), f"eigenvalue ratios {ratio}"


def test_diagonal_seed_returns_vector():
    """A diagonal seeded warmup returns a one-dimensional inverse mass matrix."""
    params, _, _ = _adapt(_config(use_dense=False, warmup_seed=HESSIAN_WARMUP_SEED))
    inverse_mass = np.asarray(params[1])
    assert inverse_mass.shape == (N_DIM,)
    assert np.all(np.isfinite(inverse_mass)) and np.all(inverse_mass > 0)


def test_seeded_draws_recover_target_scale(seeded):
    """Sampling 500 draws after the seeded adaptation recovers every std within 15 percent.

    Measured at 150 warmup steps: the largest relative error is 12.4 percent.
    """
    cfg = _config(warmup_seed=HESSIAN_WARMUP_SEED)
    ld = bind_logdensity(_target, PRECISION)
    state = NUTS.init(INIT_FLAT, ld, None, cfg)
    keys = jax.random.split(jax.random.PRNGKey(1), N_DRAWS)
    draws = sample_chain(NUTS, state, keys, _target, PRECISION, seeded[0], cfg.sampling())
    std = np.asarray(draws.position).std(axis=0, ddof=1)
    rel = std / MARGINAL_STD - 1.0
    assert np.all(np.abs(rel) < 0.15), f"relative std errors {rel}"
