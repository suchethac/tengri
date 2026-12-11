# SPDX-License-Identifier: BSD-3-Clause
"""Multi-chain NUTS runs through fixed-width blocks match the scan route and compile once.

The block form of ``_vmap_chains`` / ``_parallel_chains`` runs the chains block by block on
the host with one mapped program per model, so the draw count does not recompile it. These
tests compare it with the scan form on the same keys, check the memo reuse, and check the
burn-in leapfrog counts against the untrimmed scan.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.backends.mcmc._shared import _mapped_block, _vmap_chains
from tengri.inference.backends.mcmc.chain_program import (
    NUTS,
    NUTSSamplerConfig,
    bind_logdensity,
    sample_chain,
)
from tengri.inference.backends.mcmc.nuts import (
    _nuts_block_fn,
    _nuts_full_block_fn,
    _nuts_scan_arrays,
)

pytestmark = pytest.mark.contract

N_DIM = 4
N_CHAINS = 3
SCALES = jnp.array([1.0, 2.0, 0.5, 1.5])
STEP_SIZE = jnp.asarray(0.3)
PARAMS = (STEP_SIZE, SCALES**2)
CFG = NUTSSamplerConfig(max_doublings=6)
START = jnp.full((N_DIM,), 0.1)
KEY = jax.random.PRNGKey(5)


def _target(position, data_args):
    """Anisotropic Gaussian log-density, in the ``(position, data_args)`` shape."""
    return -0.5 * jnp.sum((position / data_args) ** 2)


def _init(p):
    return NUTS.init(p, bind_logdensity(_target, SCALES), None, CFG)


def _scan_form(state, keys):
    return _nuts_scan_arrays(sample_chain(NUTS, state, keys, _target, SCALES, PARAMS, CFG))


def _run_scan(n_iter, n_burnin, n_chains=N_CHAINS, parallel="vmap"):
    return _vmap_chains(
        _init,
        _scan_form,
        init_flat=START,
        chain_key=KEY,
        n_chains=n_chains,
        n_iter=n_iter,
        n_burnin=n_burnin,
        chain_parallel=parallel,
    )


def _run_block(n_iter, n_burnin, n_chains=N_CHAINS, parallel="vmap"):
    return _vmap_chains(
        _init,
        None,
        init_flat=START,
        chain_key=KEY,
        n_chains=n_chains,
        n_iter=n_iter,
        n_burnin=n_burnin,
        chain_parallel=parallel,
        chain_block_fn=_nuts_block_fn(_target, CFG),
        chain_full_block_fn=_nuts_full_block_fn(_target, CFG),
        block_args=(SCALES, PARAMS),
    )


@pytest.mark.parametrize(
    "n_iter, n_burnin", [(5, 0), (5, 5), (128, 0), (128, 7), (300, 0), (300, 7)]
)
def test_vmap_block_form_equals_scan_form(n_iter, n_burnin):
    """Block form returns the scan form's arrays bit for bit, same shape and order."""
    want = _run_scan(n_iter, n_burnin)
    got, _ = _run_block(n_iter, n_burnin)
    assert len(got) == len(want) == 5
    for g, w in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))


def test_changing_draw_count_compiles_nothing_new():
    """After a warm call, other iteration and burn-in counts add no compile entry."""
    _run_block(129, 0)
    mapped = _mapped_block(_nuts_block_fn(_target, CFG), "vmap", (), 2, True)
    full = _mapped_block(_nuts_full_block_fn(_target, CFG), "vmap", (), 2, False)
    sizes = (mapped._cache_size(), full._cache_size())
    _run_block(300, 0)
    _run_block(257, 7)
    assert (mapped._cache_size(), full._cache_size()) == sizes


def test_fresh_inputs_reuse_the_same_mapped_block():
    """Equal config and log density give the same block object, hence the same program."""
    first = _nuts_block_fn(_target, NUTSSamplerConfig(max_doublings=6))
    second = _nuts_block_fn(_target, NUTSSamplerConfig(max_doublings=6))
    assert first is second
    assert _mapped_block(first, "vmap", (), 2, True) is _mapped_block(second, "vmap", (), 2, True)


def test_burnin_leapfrog_counts_match_untrimmed_scan():
    """Burn-in counts equal the first ``n_burnin`` per-step counts of the untrimmed scan."""
    n_iter, n_burnin = 40, 7
    untrimmed = _run_scan(n_iter, 0)
    n_leapfrog = np.asarray(untrimmed[3]).reshape(N_CHAINS, n_iter)
    _, burnin = _run_block(n_iter, n_burnin)
    np.testing.assert_array_equal(np.asarray(burnin[3]), n_leapfrog[:, :n_burnin])
    assert int(np.sum(burnin[3])) == int(n_leapfrog[:, :n_burnin].sum())


def test_pmap_block_form_agrees_with_pmap_scan_form():
    """On two or more devices the pmap block form matches the pmap scan form per chain.

    The block and scan programs are compiled separately, so positions and energies differ
    by floating-point rounding (one ulp already at step 0; measured on 4 host devices,
    n_iter=20, n_burnin=7: max |diff| 8.9e-16 in positions, 2.7e-15 in energy). Integer
    outputs are exact. Each chain is compared with the same chain, so a chain permutation
    across devices fails the test.
    """
    n_chains, n_iter, n_burnin = 2, 20, 7
    if len(jax.devices()) < n_chains:
        pytest.skip(f"pmap route needs >= {n_chains} JAX devices; this process has 1")
    want = _run_scan(n_iter, n_burnin, n_chains=n_chains, parallel="pmap")
    got, _ = _run_block(n_iter, n_burnin, n_chains=n_chains, parallel="pmap")
    for index, (g, w) in enumerate(zip(got, want)):
        g = np.asarray(g).reshape(n_chains, n_iter - n_burnin, -1)
        w = np.asarray(w).reshape(n_chains, n_iter - n_burnin, -1)
        if index in (1, 2, 3):  # divergent flag, expansions, leapfrog counts
            np.testing.assert_array_equal(g, w)
            continue
        for chain in range(n_chains):
            # rtol 1e-10 per the plan; atol 1e-14 covers entries that sit near zero.
            np.testing.assert_allclose(g[chain], w[chain], rtol=1e-10, atol=1e-14)
