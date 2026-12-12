# SPDX-License-Identifier: BSD-3-Clause
"""Fixed-width sampling blocks reproduce the single scan and compile once per family.

``sample_chain`` on concrete inputs runs blocks of ``SAMPLE_BLOCK_STEPS`` steps through
one compiled program with the valid length as a traced argument. These tests compare it
with the single-scan jitted route on the same keys, check that the block program is
reused across chain lengths, check that padded steps run no gradient work, and check that
the traced route under ``vmap`` is unchanged.
"""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.backends.mcmc import chain_program
from tengri.inference.backends.mcmc.chain_program import (
    HMC,
    NUTS,
    SAMPLE_BLOCK_STEPS,
    HMCConfig,
    NUTSSamplerConfig,
    _sample_scan,
    bind_logdensity,
    sample_block,
    sample_block_full,
    sample_chain,
)

pytestmark = pytest.mark.contract

N_DIM = 4
SCALES = jnp.array([1.0, 2.0, 0.5, 1.5])
STEP_SIZE = jnp.asarray(0.3)
NUTS_CFG = NUTSSamplerConfig(max_doublings=6)
HMC_CFG = HMCConfig(n_leapfrog=5, use_dense=False, target_accept_rate=0.8, step_jitter=0.2)
FAMILIES = [(NUTS, NUTS_CFG), (HMC, HMC_CFG)]


def _target(position, data_args):
    """Anisotropic Gaussian log-density, in the ``(position, data_args)`` shape."""
    return -0.5 * jnp.sum((position / data_args) ** 2)


def _start_state(program, cfg, log_density=None):
    """Return the family's initial state at a fixed start, for ``SCALES``."""
    ld = bind_logdensity(_target, SCALES) if log_density is None else log_density
    start = jnp.full((N_DIM,), 0.1)
    return program.init(start, ld, None, cfg)


def _keys(n: int, seed: int = 1):
    """Return ``n`` PRNG keys, one per step."""
    return jax.random.split(jax.random.PRNGKey(seed), n)


@pytest.mark.parametrize("program, cfg", FAMILIES, ids=["nuts", "hmc"])
@pytest.mark.parametrize("n_iter", [1, 127, 128, 129, 300])
def test_block_route_matches_single_scan_bit_for_bit(program, cfg, n_iter):
    """Concrete ``sample_chain`` equals the jitted single scan on the same keys."""
    state = _start_state(program, cfg)
    keys = _keys(n_iter)
    want = _sample_scan(program, state, keys, _target, SCALES, (STEP_SIZE, SCALES**2), cfg)
    got = sample_chain(program, state, keys, _target, SCALES, (STEP_SIZE, SCALES**2), cfg)
    np.testing.assert_array_equal(np.asarray(got.position), np.asarray(want.position))
    np.testing.assert_array_equal(np.asarray(got.divergent), np.asarray(want.divergent))
    assert got.extras.keys() == want.extras.keys()
    for name in want.extras:
        np.testing.assert_array_equal(np.asarray(got.extras[name]), np.asarray(want.extras[name]))


def test_one_block_program_serves_every_chain_length():
    """After one call, other chain lengths add no entry to either block's compile cache."""
    state = _start_state(NUTS, NUTS_CFG)
    params = (STEP_SIZE, SCALES**2)
    sample_chain(NUTS, state, _keys(129), _target, SCALES, params, NUTS_CFG)
    full_before, masked_before = sample_block_full._cache_size(), sample_block._cache_size()
    for n_iter in (1, 7, 256, 257, 300):
        sample_chain(NUTS, state, _keys(n_iter), _target, SCALES, params, NUTS_CFG)
    assert sample_block_full._cache_size() == full_before
    assert sample_block._cache_size() == masked_before


def test_full_blocks_never_call_the_masked_program(monkeypatch):
    """Exact full blocks run unmasked; only a partial final block reaches the masked program."""
    calls: list[int] = []
    masked_entry = sample_block

    def counting_block(*args, **kwargs):
        calls.append(1)
        return masked_entry(*args, **kwargs)

    monkeypatch.setattr(chain_program, "sample_block", counting_block)
    state = _start_state(HMC, HMC_CFG)
    params = (STEP_SIZE, SCALES**2)
    sample_chain(HMC, state, _keys(2 * SAMPLE_BLOCK_STEPS), _target, SCALES, params, HMC_CFG)
    assert calls == []
    sample_chain(HMC, state, _keys(2 * SAMPLE_BLOCK_STEPS + 5), _target, SCALES, params, HMC_CFG)
    assert len(calls) == 1


@pytest.mark.parametrize("program, cfg", FAMILIES, ids=["nuts", "hmc"])
def test_masked_block_adds_exactly_one_conditional(program, cfg):
    """The unmasked block has no per-step mask; the masked one adds one ``stablehlo.case``.

    The kernel has conditionals of its own (NUTS has several, HMC one), so the literal count
    of ``stablehlo.case`` is not zero. The mask is the difference: a future edit that puts
    the mask back on the full-block path makes the two counts equal and fails this test.
    """
    state = _start_state(program, cfg)
    keys = _keys(SAMPLE_BLOCK_STEPS)
    params = (STEP_SIZE, SCALES**2)
    full = sample_block_full.lower(program, state, keys, _target, SCALES, params, cfg).as_text()
    masked = sample_block.lower(
        program, state, keys, SAMPLE_BLOCK_STEPS // 2, _target, SCALES, params, cfg
    ).as_text()
    assert re.search(r"stablehlo\.if\b", full) is None
    assert len(re.findall(r"stablehlo\.case\b", masked)) == (
        len(re.findall(r"stablehlo\.case\b", full)) + 1
    )


def test_padded_steps_run_no_gradient_work():
    """Only the first ``n_valid`` steps evaluate the log density."""
    calls: list[int] = []

    def _tick(_):
        calls.append(0)

    def counted_target(position, data_args):
        jax.debug.callback(_tick, position)
        return _target(position, data_args)

    state = _start_state(HMC, HMC_CFG, bind_logdensity(counted_target, SCALES))
    params = (STEP_SIZE, SCALES**2)
    sample_chain(HMC, state, _keys(5), counted_target, SCALES, params, HMC_CFG)
    evals_short = len(calls)
    calls.clear()
    sample_chain(HMC, state, _keys(128), counted_target, SCALES, params, HMC_CFG)
    evals_full = len(calls)
    assert evals_short > 0
    assert evals_short * 10 < evals_full


@pytest.mark.parametrize("program, cfg", FAMILIES, ids=["nuts", "hmc"])
def test_vmapped_chains_match_separate_concrete_calls(program, cfg):
    """Under ``vmap`` the traced route returns what three concrete calls return."""
    n_chains, n_iter = 3, 40
    params = (STEP_SIZE, SCALES**2)
    keys = jax.random.split(jax.random.PRNGKey(3), n_chains * n_iter).reshape(n_chains, n_iter, 2)
    starts = jnp.stack([jnp.full((N_DIM,), 0.1 * (c + 1)) for c in range(n_chains)])
    ld = bind_logdensity(_target, SCALES)
    states = jax.vmap(lambda p: program.init(p, ld, None, cfg))(starts)
    got = jax.vmap(lambda s, k: sample_chain(program, s, k, _target, SCALES, params, cfg))(
        states, keys
    )
    for c in range(n_chains):
        state_c = jax.tree.map(lambda leaf, c=c: leaf[c], states)
        want = sample_chain(program, state_c, keys[c], _target, SCALES, params, cfg)
        np.testing.assert_allclose(
            np.asarray(got.position[c]), np.asarray(want.position), rtol=1e-10, atol=1e-12
        )
