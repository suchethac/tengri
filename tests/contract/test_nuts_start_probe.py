# SPDX-License-Identifier: BSD-3-Clause
"""No multi-chain NUTS chain freezes at an overdispersed start.

Issue #3616 / PR #4050: the chains share one step size, adapted near the MAP. A start two
posterior widths out can sit where the density is far steeper, so every step from it is
rejected and the chain stays there for the whole run. ``settle_starts`` probes each start
with one leapfrog step and halves its offset until a step is accepted.
"""

from __future__ import annotations

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.backends.mcmc._shared import _chain_inputs, _vmap_chains
from tengri.inference.sampling.chains import settle_starts

pytestmark = pytest.mark.contract

_STEP = 0.3
_WALL = 1e4
_KEY = jax.random.PRNGKey(3)
_CENTER = jnp.zeros(2)
_NEAR = jnp.array([0.5, -0.8])
_STEEP = jnp.array([4.0, 4.0])
_METRICS = {"diagonal": jnp.ones(2), "dense": jnp.array([[1.0, 0.3], [0.3, 1.0]])}


def _walled(x, wall):
    """Standard normal inside ``|x| < 3``, a stiff quadratic wall outside."""
    return -0.5 * jnp.sum(x**2) - wall * jnp.sum(jnp.maximum(jnp.abs(x) - 3.0, 0.0) ** 2)


def _settle(starts, metric="diagonal", log_density=_walled, center=_CENTER):
    return settle_starts(log_density, _WALL, center, starts, _KEY, _STEP, _METRICS[metric])


def _nuts_positions(start, metric, n=50):
    kernel = blackjax.mcmc.nuts.build_kernel()

    def ld(x):
        return _walled(x, _WALL)

    def step(state, key):
        state, _ = kernel(key, state, ld, _STEP, _METRICS[metric])
        return state, state.position

    state = blackjax.mcmc.nuts.init(start, ld)
    return np.asarray(jax.lax.scan(step, state, jax.random.split(_KEY, n))[1])


@pytest.mark.parametrize("metric", list(_METRICS))
def test_a_steep_start_freezes_a_chain_and_its_settled_start_does_not(metric):
    """The failure itself: 50 NUTS draws from the raw start never move."""
    assert np.all(_nuts_positions(_STEEP, metric) == np.asarray(_STEEP))
    settled = _settle(_STEEP[None], metric)[0]
    assert len(np.unique(_nuts_positions(settled, metric)[:, 0])) > 25


@pytest.mark.parametrize("metric", list(_METRICS))
def test_only_the_steep_start_moves_and_by_halves(metric):
    """A start a chain can move from is returned bit-identical; the other is halved."""
    near, steep = np.asarray(_settle(jnp.stack([_NEAR, _STEEP]), metric))
    np.testing.assert_array_equal(near, np.asarray(_NEAR))
    halvings = np.log2(np.asarray(_STEEP) / steep)
    np.testing.assert_allclose(halvings, np.round(halvings), atol=1e-6)
    assert 1 <= halvings[0] <= 3


def test_the_offset_is_halved_about_the_center():
    """With a non-zero center the settled start lies between it and the raw start."""
    center = jnp.array([1.0, -1.0])
    settled = np.asarray(_settle(_STEEP[None], center=center)[0])
    ratio = (settled - np.asarray(center)) / np.asarray(_STEEP - center)
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-6)
    assert ratio[0] in (0.5, 0.25, 0.125)


@pytest.mark.parametrize("bad", [jnp.nan, -jnp.inf])
def test_a_start_that_never_passes_becomes_the_center(bad):
    """Every halving is non-finite here, so the chain starts at the center."""

    def only_the_center(x, _):
        return jnp.where(jnp.all(x == 0.0), 0.0, bad)

    np.testing.assert_array_equal(
        np.asarray(_settle(_STEEP[None], log_density=only_the_center)[0]), np.asarray(_CENTER)
    )


@pytest.mark.parametrize(
    "scale", [1e-3, jnp.array([0.5, 2.0]), jnp.array([[1.0, 0.0], [0.4, 0.7]])]
)
def test_settling_changes_the_starts_and_no_other_draw(scale):
    """The probe key is folded off, so the init and step keys do not depend on it."""
    raw = _chain_inputs(_CENTER, _KEY, 4, 5, scale)
    seen = []

    def settle(starts, key):
        seen.append((starts, key))
        return starts + 1.0

    settled = _chain_inputs(_CENTER, _KEY, 4, 5, scale, settle)
    np.testing.assert_array_equal(np.asarray(seen[0][0]), np.asarray(raw[0]))
    np.testing.assert_array_equal(np.asarray(settled[0]), np.asarray(raw[0] + 1.0))
    for a, b in zip(raw[1:], settled[1:], strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("layout", ["vmap", "sequential"])
def test_every_layout_starts_its_chains_from_the_settled_starts(layout):
    """``settle_fn`` reaches the chain states, not only the start helper."""
    target = jnp.arange(8.0).reshape(4, 2)
    out = _vmap_chains(
        lambda p: p,
        lambda state, keys: jnp.broadcast_to(state, (keys.shape[0], 2)),
        init_flat=_CENTER,
        chain_key=_KEY,
        n_chains=4,
        n_iter=1,
        n_burnin=0,
        chain_parallel=layout,
        settle_fn=lambda starts, key: target,
    )
    np.testing.assert_array_equal(np.asarray(out), np.asarray(target))


def test_run_nuts_settles_its_starts_with_the_step_and_metric_it_samples_with(monkeypatch):
    """The fit path hands the probe the adapted parameters of its own sampling blocks."""
    import tengri.inference.backends.mcmc.nuts as nuts_backend
    from tests.contract.test_inference_cache_keys import fitter_photometry

    probed, sampled = [], []
    real_settle, real_chains = nuts_backend.settle_starts, nuts_backend._vmap_chains

    def spy_settle(*args):
        probed.append(args)
        return real_settle(*args)

    def spy_chains(*args, **kwargs):
        sampled.append(kwargs["block_args"][1])
        return real_chains(*args, **kwargs)

    monkeypatch.setattr(nuts_backend, "settle_starts", spy_settle)
    monkeypatch.setattr(nuts_backend, "_vmap_chains", spy_chains)
    fitter_photometry().run(
        "mcmc_nuts", key=jax.random.PRNGKey(0), n_warmup=60, n_samples=20, n_chains=4
    )
    assert len(probed) == len(sampled) == 1
    for got, want in zip(probed[0][-2:], sampled[0], strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
