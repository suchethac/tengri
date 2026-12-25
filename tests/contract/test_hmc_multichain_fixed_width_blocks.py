# SPDX-License-Identifier: BSD-3-Clause
"""Multi-chain HMC through fixed-width blocks matches the scan route and compiles once.

``run_hmc`` with ``n_chains > 1`` runs the chains through the shared block form, as NUTS
does. These tests compare it with the single-scan form on the same keys, check that a new
draw count reuses the mapped block, and run one short ``Fitter`` fit end to end.
"""

from __future__ import annotations

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.inference.backends.mcmc._shared import _mapped_block, _parallel_chains, _vmap_chains
from tengri.inference.backends.mcmc.chain_program import HMC, HMCConfig, sample_chain
from tengri.inference.backends.mcmc.hmc import _hmc_block_fn, _hmc_full_block_fn
from tengri.inference.fitter import Fitter
from tengri.observation.photometry import FilterCurve

pytestmark = pytest.mark.contract

N_DIM = 4
N_CHAINS = 3
SCALES = jnp.array([1.0, 2.0, 0.5, 1.5])
STEP_SIZE = jnp.asarray(0.3)
PARAMS = (STEP_SIZE, SCALES**2)
CFG = HMCConfig(n_leapfrog=5, use_dense=False, target_accept_rate=0.85)
START = jnp.full((N_DIM,), 0.1)
KEY = jax.random.PRNGKey(5)


def _target(position, data_args):
    """Anisotropic Gaussian log-density, in the ``(position, data_args)`` shape."""
    return -0.5 * jnp.sum((position / data_args) ** 2)


def _init(p):
    return blackjax.mcmc.hmc.init(p, lambda q: _target(q, SCALES))


def _scan_form(state, keys):
    draws = sample_chain(HMC, state, keys, _target, SCALES, PARAMS, CFG)
    return draws.position, draws.divergent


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
        chain_block_fn=_hmc_block_fn(_target, CFG),
        chain_full_block_fn=_hmc_full_block_fn(_target, CFG),
        block_args=(SCALES, PARAMS),
    )


@pytest.mark.parametrize(
    "n_iter, n_burnin", [(5, 0), (5, 5), (128, 0), (128, 7), (300, 0), (300, 7)]
)
def test_vmap_block_form_equals_scan_form(n_iter, n_burnin):
    """Block form returns the scan form's arrays bit for bit, same shape and order."""
    want = _run_scan(n_iter, n_burnin)
    got, _ = _run_block(n_iter, n_burnin)
    assert len(got) == len(want) == 2
    for g, w in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))


def test_changing_draw_count_compiles_nothing_new():
    """After a warm call, other iteration and burn-in counts add no compile entry."""
    _run_block(129, 0)
    mapped = _mapped_block(_hmc_block_fn(_target, CFG), "vmap", (), 2, True)
    full = _mapped_block(_hmc_full_block_fn(_target, CFG), "vmap", (), 2, False)
    sizes = (mapped._cache_size(), full._cache_size())
    _run_block(300, 0)
    _run_block(257, 7)
    assert (mapped._cache_size(), full._cache_size()) == sizes


def test_pmap_block_form_agrees_with_pmap_scan_form():
    """Per-device block form matches the per-device scan form, chain by chain.

    Needs four devices (``TENGRI_HOST_DEVICES=4`` makes four host CPU devices). The two
    programs are compiled separately, so positions round differently in the last place;
    divergence flags are integers and must match exactly. Chain i is compared with chain i,
    so a chain permutation across devices fails the test.
    """
    n_chains, n_iter, n_burnin = 4, 20, 5
    if len(jax.devices()) < n_chains:
        pytest.skip(f"pmap route needs >= {n_chains} JAX devices; this process has fewer")
    want_pos, want_div = _parallel_chains(
        _init,
        _scan_form,
        init_flat=START,
        chain_key=KEY,
        n_chains=n_chains,
        n_iter=n_iter,
        n_burnin=n_burnin,
    )
    (got_pos, got_div), _ = _parallel_chains(
        _init,
        None,
        init_flat=START,
        chain_key=KEY,
        n_chains=n_chains,
        n_iter=n_iter,
        n_burnin=n_burnin,
        chain_block_fn=_hmc_block_fn(_target, CFG),
        chain_full_block_fn=_hmc_full_block_fn(_target, CFG),
        block_args=(SCALES, PARAMS),
    )
    per_chain = n_iter - n_burnin
    got_pos = np.asarray(got_pos).reshape(n_chains, per_chain, N_DIM)
    want_pos = np.asarray(want_pos).reshape(n_chains, per_chain, N_DIM)
    np.testing.assert_array_equal(
        np.asarray(got_div).reshape(n_chains, per_chain),
        np.asarray(want_div).reshape(n_chains, per_chain),
    )
    # Measured on 4 host devices (n_iter=20, n_burnin=5): max |diff| 8.9e-16 in positions
    # (max relative 4.1e-15), divergence flags exact. atol 1e-14 covers entries near zero.
    np.testing.assert_allclose(got_pos, want_pos, rtol=1e-10, atol=1e-14)


def _tophat(center, frac=0.16, n=40):
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


@pytest.fixture(scope="module")
def fitter(synthetic_ssp_wide):
    obs = Observation(
        photometry=Photometry(filters=tuple(_tophat(c) for c in (3500.0, 4800.0, 6200.0)))
    )
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8.0, 12.0)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": Uniform(0.0, 1.0),
        },
        neb={"type": "none"},
        redshift=Fixed(0.5),
    )
    rng = np.random.default_rng(0)
    truth = {"sfh_dpl_log_total_mass": 10.0, "dust_tau_bc": 0.3}
    flux = np.asarray(model.predict_photometry(truth)) * rng.normal(1.0, 0.1, size=3)
    return Fitter(model, jnp.asarray(flux), jnp.asarray(0.1 * flux), data_type="photometry")


def test_multichain_hmc_fit_returns_all_draws(fitter):
    """End to end, two chains of six draws give twelve finite draws per parameter."""
    post = fitter.run(
        method="mcmc_hmc",
        key=jax.random.PRNGKey(0),
        n_chains=2,
        n_warmup=5,
        n_burnin=2,
        n_samples=6,
        verbose=False,
    )
    leaves = jax.tree_util.tree_leaves(post.samples)
    assert leaves
    for leaf in leaves:
        assert np.shape(leaf)[0] == 12, np.shape(leaf)
        assert np.all(np.isfinite(np.asarray(leaf)))
