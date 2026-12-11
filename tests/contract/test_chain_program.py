# SPDX-License-Identifier: BSD-3-Clause
"""The adapted-chain runner reproduces the NUTS scans bit for bit.

``chain_program`` replaces the per-family scans in ``backends/mcmc/_shared.py``
with one adaptation and one sampling body. Each entry point here is compared with
a raw BlackJAX oracle on the same keys and the same statics, so a change in key
handling, scan carry or collected outputs shows up as a failed equality rather
than as a shifted posterior. The fused ``run_chain`` call is compared with
``run_chain`` directly. The compiled-program checks pin the shape of the lowered
control flow and the number of compiled entries.

The target is the anisotropic Gaussian of ``test_branch_free_samplers.py``.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from typing import NamedTuple

import blackjax
import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.config.exceptions import BackendError, DeadFitError
from tengri.inference._backend_registry import all_backends, get_backend
from tengri.inference.backends.mcmc import _shared
from tengri.inference.backends.mcmc.chain_program import (
    DUAL_AVERAGING,
    DYNAMIC_HMC,
    DYNAMIC_HMC_TUNING_LEAPFROG_STEPS,
    FIRST_ORDER,
    GHMC,
    HMC,
    MEADS,
    NUTS,
    PATHFINDER_NUTS,
    WINDOW_GHMC,
    WINDOW_HMC,
    WINDOW_NUTS,
    Draw,
    FirstOrderConfig,
    GHMCConfig,
    HMCConfig,
    NUTSConfig,
    _sample_scan,
    adapt_chain,
    bind_logdensity,
    divergence_record,
    run_chain,
    sample_block,
    sample_chain,
)
from tests._jit_parity import _noise_floor
from tests.contract.test_inference_cache_keys import fitter_photometry

pytestmark = pytest.mark.contract

#: Whole warm-up or chain comparisons that XLA on x86-64 compiles into a different program
#: from the raw oracle; the step-level and key-plumbing tests below hold on every platform.
_LAST_BIT_XFAIL = pytest.mark.xfail(
    sys.platform == "linux",
    strict=False,
    reason=(
        "x86-64 XLA fuses the runner and the raw oracle into different programs; last-bit "
        "differences flip accept and tree decisions over a chain (bit identity holds on "
        "arm64, where every step of #3292 was verified); the step-level and key-plumbing "
        "tests below hold on every platform"
    ),
)

N_DIM = 4
N_WARMUP = 30
N_ITER = 30
CFG = NUTSConfig(max_doublings=10, use_dense=False, target_accept_rate=0.8)


def _target(position, data_args):
    """Anisotropic Gaussian log-density, in the ``(position, data_args)`` shape."""
    return -0.5 * jnp.sum((position / data_args) ** 2)


def _raw_sampling_scan(state, chain_keys, scales, step_size, inv_mass):
    """Raw BlackJAX NUTS scan with fixed tuning: the oracle for ``sample_chain``."""
    kernel = blackjax.nuts.build_kernel()

    def log_density(position):
        return _target(position, scales)

    def _step(s, k):
        s, info = kernel(k, s, log_density, step_size, inv_mass, CFG.max_doublings)
        return s, (
            s.position,
            info.is_divergent,
            info.num_trajectory_expansions,
            info.num_integration_steps,
            info.energy,
        )

    _, outputs = jax.lax.scan(_step, state, chain_keys)
    return outputs


def _raw_warmup(init, warmup_key, scales, n_warmup, pathfinder):
    """Raw BlackJAX adaptation: the oracle for ``adapt_chain`` and ``run_chain``.

    Returns the adapted state, the step size, inverse mass matrix, per-step
    divergence flags and the leapfrog count summed over the adaptation.
    """

    def log_density(position):
        return _target(position, scales)

    if pathfinder:
        from blackjax.adaptation.pathfinder_adaptation import pathfinder_adaptation

        warmup = pathfinder_adaptation(
            blackjax.nuts,
            log_density,
            target_acceptance_rate=CFG.target_accept_rate,
            max_num_doublings=CFG.max_doublings,
        )
        with _shared._bounded_pathfinder_elbo_draws():
            (state, params), info = warmup.run(warmup_key, init, num_steps=n_warmup)
    else:
        warmup = blackjax.window_adaptation(
            blackjax.nuts,
            log_density,
            is_mass_matrix_diagonal=True,
            target_acceptance_rate=CFG.target_accept_rate,
            max_num_doublings=CFG.max_doublings,
        )
        (state, params), info = warmup.run(warmup_key, init, num_steps=n_warmup)
    return (
        state,
        params["step_size"],
        params["inverse_mass_matrix"],
        info.info.is_divergent,
        jnp.sum(info.info.num_integration_steps),
    )


@pytest.fixture(scope="module")
def setup():
    """Start position, warmup key, per-iteration keys and per-coordinate scales."""
    scales = jnp.asarray([10.0**i for i in range(N_DIM)])
    return (
        jnp.zeros(N_DIM),
        jax.random.PRNGKey(0),
        jax.random.split(jax.random.PRNGKey(1), N_ITER),
        scales,
    )


def test_sample_chain_matches_raw_nuts_scan(setup):
    """Sampling with fixed adaptation equals the raw BlackJAX scan, output for output."""
    init, _, keys, scales = setup
    step_size = jnp.asarray(0.5)
    inv_mass = scales**2
    state = blackjax.mcmc.nuts.init(init, lambda p: _target(p, scales))

    expected = _raw_sampling_scan(state, keys, scales, step_size, inv_mass)
    got = sample_chain(NUTS, state, keys, _target, scales, (step_size, inv_mass), CFG.sampling())
    actual = (
        got.position,
        got.divergent,
        got.extras["expansions"],
        got.extras["n_leapfrog"],
        got.extras["energy"],
    )
    assert len(actual) == len(expected)
    for want, have in zip(expected, actual, strict=True):
        assert np.array_equal(np.asarray(have), np.asarray(want))


@_LAST_BIT_XFAIL
def test_adapt_chain_matches_raw_window_adaptation(setup):
    """Window adaptation equals the raw BlackJAX adaptation: step size, mass, flags and cost."""
    init, wkey, _, scales = setup
    params, warmup_divergent, warmup_n_grad = adapt_chain(
        NUTS, WINDOW_NUTS, init, wkey, _target, scales, N_WARMUP, CFG
    )
    expected = _raw_warmup(init, wkey, scales, N_WARMUP, pathfinder=False)[1:]
    step_size, inv_mass = params
    for want, have in zip(
        expected, (step_size, inv_mass, warmup_divergent, warmup_n_grad), strict=True
    ):
        assert np.array_equal(np.asarray(have), np.asarray(want))


@_LAST_BIT_XFAIL
def test_pathfinder_adaptation_matches_raw_pathfinder(setup):
    """Pathfinder adaptation equals the raw BlackJAX Pathfinder adaptation."""
    init, wkey, _, scales = setup
    params, warmup_divergent, warmup_n_grad = adapt_chain(
        NUTS, PATHFINDER_NUTS, init, wkey, _target, scales, N_WARMUP, CFG
    )
    expected = _raw_warmup(init, wkey, scales, N_WARMUP, pathfinder=True)[1:]
    step_size, inv_mass = params
    for want, have in zip(
        expected, (step_size, inv_mass, warmup_divergent, warmup_n_grad), strict=True
    ):
        assert np.array_equal(np.asarray(have), np.asarray(want))


@_LAST_BIT_XFAIL
def test_run_chain_matches_raw_warmup_then_sampling(setup):
    """The fused program equals the raw adaptation followed by the raw scan on the same keys.

    The raw adaptation's final state is the sampling scan's start, so a wrong state
    handoff inside ``run_chain`` shows up as a failed equality.
    """
    init, wkey, keys, scales = setup
    draws, params = run_chain(
        NUTS, WINDOW_NUTS, init, wkey, None, keys, _target, scales, N_WARMUP, CFG
    )
    state, step_size, inv_mass, _, _ = _raw_warmup(init, wkey, scales, N_WARMUP, pathfinder=False)
    expected = _raw_sampling_scan(state, keys, scales, step_size, inv_mass)
    actual = (
        draws.position,
        draws.divergent,
        draws.extras["expansions"],
        draws.extras["n_leapfrog"],
        draws.extras["energy"],
    )
    for want, have in zip(expected, actual, strict=True):
        assert np.array_equal(np.asarray(have), np.asarray(want))
    for want, have in zip((step_size, inv_mass), params, strict=True):
        assert np.array_equal(np.asarray(have), np.asarray(want))


def test_sampling_scan_ignores_the_adaptation_only_statics(setup):
    """Two sampling configs that differ only in target acceptance share one compiled block."""
    init, _, keys, scales = setup
    step_size = jnp.asarray(0.5)
    inv_mass = scales**2
    state = blackjax.mcmc.nuts.init(init, lambda p: _target(p, scales))
    tuned = NUTSConfig(max_doublings=10, use_dense=False, target_accept_rate=0.8)
    retargeted = NUTSConfig(max_doublings=10, use_dense=False, target_accept_rate=0.9)

    sample_chain(NUTS, state, keys, _target, scales, (step_size, inv_mass), tuned.sampling())
    size_before = sample_block._cache_size()
    sample_chain(NUTS, state, keys, _target, scales, (step_size, inv_mass), retargeted.sampling())
    assert sample_block._cache_size() == size_before


def test_sample_and_run_lower_to_the_same_control_flow(setup):
    """The single sampling scan lowers to the same while ops and lines as the raw scan."""
    init, _, keys, scales = setup
    step_size = jnp.asarray(0.5)
    inv_mass = scales**2
    state = blackjax.mcmc.nuts.init(init, lambda p: _target(p, scales))

    ours = _sample_scan.lower(
        NUTS, state, keys, _target, scales, (step_size, inv_mass), CFG.sampling()
    )
    theirs = jax.jit(_raw_sampling_scan).lower(state, keys, scales, step_size, inv_mass)
    ours_text = ours.as_text()
    theirs_text = theirs.as_text()
    assert ours_text.count("stablehlo.while") == theirs_text.count("stablehlo.while")
    assert len(ours_text.splitlines()) == len(theirs_text.splitlines())


def test_run_chain_does_not_recompile_for_new_keys(setup):
    """Repeated calls with the same statics and new keys reuse one compiled entry."""
    init, wkey, keys, scales = setup
    run_chain(NUTS, WINDOW_NUTS, init, wkey, None, keys, _target, scales, N_WARMUP, CFG)
    size_after_first = run_chain._cache_size()
    for seed in (2, 3):
        new_keys = jax.random.split(jax.random.PRNGKey(seed), N_ITER)
        run_chain(NUTS, WINDOW_NUTS, init, wkey, None, new_keys, _target, scales, N_WARMUP, CFG)
    assert run_chain._cache_size() == size_after_first


def test_divergence_record_reduces_the_mask_once():
    """No flags give no record; flags give the count and the mask."""
    assert divergence_record(None) == {}
    mask = jnp.asarray([False, True, False, True])
    record = divergence_record(mask)
    assert int(record["n_divergent"]) == 2
    assert np.array_equal(np.asarray(record["divergent_mask"]), np.asarray(mask))


HMC_LEAPFROG = 10
# step_jitter=0: the parity tests compare the program with the raw BlackJAX kernel.
HMC_CFG = HMCConfig(
    n_leapfrog=HMC_LEAPFROG, use_dense=False, target_accept_rate=0.85, step_jitter=0.0
)


def _raw_hmc_sampling_scan(state, chain_keys, scales, step_size, inv_mass):
    """Raw BlackJAX HMC scan with fixed tuning: the oracle for ``sample_chain(HMC)``."""
    kernel = blackjax.mcmc.hmc.build_kernel()

    def log_density(position):
        return _target(position, scales)

    def _step(s, k):
        s, info = kernel(k, s, log_density, step_size, inv_mass, HMC_LEAPFROG)
        return s, (s.position, info.is_divergent)

    _, outputs = jax.lax.scan(_step, state, chain_keys)
    return outputs


def _raw_hmc_warmup(init, warmup_key, scales, n_warmup):
    """Raw BlackJAX HMC window adaptation: the oracle for ``adapt_chain(HMC, ...)``."""

    def log_density(position):
        return _target(position, scales)

    warmup = blackjax.window_adaptation(
        blackjax.hmc,
        log_density,
        is_mass_matrix_diagonal=True,
        target_acceptance_rate=HMC_CFG.target_accept_rate,
        num_integration_steps=HMC_LEAPFROG,
    )
    (state, params), info = warmup.run(warmup_key, init, num_steps=n_warmup)
    return (
        state,
        params["step_size"],
        params["inverse_mass_matrix"],
        info.info.is_divergent,
    )


def test_hmc_sample_chain_matches_raw_hmc_scan(setup):
    """Sampling HMC with fixed adaptation equals the raw BlackJAX scan, output for output."""
    init, _, keys, scales = setup
    step_size = jnp.asarray(0.5)
    inv_mass = scales**2
    state = blackjax.mcmc.hmc.init(init, lambda p: _target(p, scales))

    expected = _raw_hmc_sampling_scan(state, keys, scales, step_size, inv_mass)
    got = sample_chain(HMC, state, keys, _target, scales, (step_size, inv_mass), HMC_CFG)
    actual = (got.position, got.divergent)
    assert len(actual) == len(expected)
    for want, have in zip(expected, actual, strict=True):
        assert np.array_equal(np.asarray(have), np.asarray(want))


@_LAST_BIT_XFAIL
def test_hmc_adapt_chain_matches_raw_window_adaptation(setup):
    """HMC window adaptation equals the raw BlackJAX adaptation: step, mass and flags."""
    init, wkey, _keys, scales = setup
    _, step_size, inv_mass, divergent = _raw_hmc_warmup(init, wkey, scales, N_WARMUP)
    (got_step, got_mass), got_divergent, _ = adapt_chain(
        HMC, WINDOW_HMC(HMC_LEAPFROG, True), init, wkey, _target, scales, N_WARMUP, HMC_CFG
    )
    assert np.array_equal(np.asarray(got_step), np.asarray(step_size))
    assert np.array_equal(np.asarray(got_mass), np.asarray(inv_mass))
    assert np.array_equal(np.asarray(got_divergent), np.asarray(divergent))


@_LAST_BIT_XFAIL
def test_hmc_run_chain_matches_raw_warmup_then_sampling(setup):
    """Fused HMC equals the raw adaptation followed by the raw scan, on the same keys."""
    init, wkey, keys, scales = setup
    state, step_size, inv_mass, _ = _raw_hmc_warmup(init, wkey, scales, N_WARMUP)
    expected = _raw_hmc_sampling_scan(state, keys, scales, step_size, inv_mass)

    draws, (got_step, got_mass) = run_chain(
        HMC,
        WINDOW_HMC(HMC_LEAPFROG, True),
        init,
        wkey,
        None,
        keys,
        _target,
        scales,
        N_WARMUP,
        HMC_CFG,
    )
    assert np.array_equal(np.asarray(got_step), np.asarray(step_size))
    assert np.array_equal(np.asarray(got_mass), np.asarray(inv_mass))
    actual = (draws.position, draws.divergent)
    for want, have in zip(expected, actual, strict=True):
        assert np.array_equal(np.asarray(have), np.asarray(want))


def test_hmc_adaptation_rule_refuses_an_unresolved_dense_policy():
    """The registered HMC rule takes a decided mass policy, never the auto ``None``."""
    from tengri.inference._backend_registry import get_backend

    entry = get_backend("mcmc_hmc")
    with pytest.raises(ValueError, match="resolve_dense_mass_gate"):
        entry.adaptation_for({"dense_mass_matrix": None})
    dense = entry.adaptation_for({"dense_mass_matrix": True, "n_leapfrog_steps": 7})
    diagonal = entry.adaptation_for({"dense_mass_matrix": False, "n_leapfrog_steps": 7})
    assert dense.name != diagonal.name


def _raw_dynamic_hmc_scan(state, chain_keys, scales, step_size, inv_mass):
    """Raw BlackJAX dynamic HMC scan with fixed tuning: the oracle for ``sample_chain``."""
    kernel = blackjax.mcmc.dynamic_hmc.build_kernel()

    def log_density(position):
        return _target(position, scales)

    def _step(s, k):
        s, info = kernel(k, s, log_density, step_size, inv_mass)
        return s, (s.position, info.is_divergent)

    _, outputs = jax.lax.scan(_step, state, chain_keys)
    return outputs


def _raw_dynamic_hmc_state(init, init_key, scales):
    """Raw BlackJAX dynamic HMC state at ``init``, built from ``init_key``."""

    def log_density(position):
        return _target(position, scales)

    return blackjax.mcmc.dynamic_hmc.init(init, log_density, init_key)


def test_dynamic_hmc_sample_chain_matches_raw_scan(setup):
    """Sampling dynamic HMC from a fresh state equals the raw BlackJAX scan, output for output."""
    init, _, keys, scales = setup
    step_size = jnp.asarray(0.5)
    inv_mass = scales**2
    state = _raw_dynamic_hmc_state(init, jax.random.PRNGKey(7), scales)

    expected = _raw_dynamic_hmc_scan(state, keys, scales, step_size, inv_mass)
    got = sample_chain(DYNAMIC_HMC, state, keys, _target, scales, (step_size, inv_mass), None)
    actual = (got.position, got.divergent)
    for want, have in zip(expected, actual, strict=True):
        assert np.array_equal(np.asarray(have), np.asarray(want))


@_LAST_BIT_XFAIL
def test_dynamic_hmc_run_chain_matches_raw_warmup_then_sampling(setup):
    """Fused dynamic HMC equals HMC warmup, then a raw dynamic state built from the init key."""
    init, wkey, keys, scales = setup
    init_key = jax.random.PRNGKey(7)
    _, step_size, inv_mass, _ = _raw_hmc_warmup(init, wkey, scales, N_WARMUP)
    state = _raw_dynamic_hmc_state(init, init_key, scales)
    expected = _raw_dynamic_hmc_scan(state, keys, scales, step_size, inv_mass)

    draws, (got_step, got_mass) = run_chain(
        DYNAMIC_HMC,
        WINDOW_HMC(HMC_LEAPFROG, True),
        init,
        wkey,
        init_key,
        keys,
        _target,
        scales,
        N_WARMUP,
        HMC_CFG,
    )
    assert np.array_equal(np.asarray(got_step), np.asarray(step_size))
    assert np.array_equal(np.asarray(got_mass), np.asarray(inv_mass))
    actual = (draws.position, draws.divergent)
    for want, have in zip(expected, actual, strict=True):
        assert np.array_equal(np.asarray(have), np.asarray(want))


def test_dynamic_hmc_adaptation_rule_refuses_an_unresolved_dense_policy():
    """The registered dynamic HMC rule takes a decided mass policy, never the auto ``None``."""
    from tengri.inference._backend_registry import get_backend

    entry = get_backend("mcmc_dynamic_hmc")
    assert entry.chain_program is DYNAMIC_HMC
    with pytest.raises(ValueError, match="resolve_dense_mass_gate"):
        entry.adaptation_for({"dense_mass_matrix": None})
    dense = entry.adaptation_for({"dense_mass_matrix": True})
    diagonal = entry.adaptation_for({"dense_mass_matrix": False})
    assert dense.name != diagonal.name


GHMC_ALPHA = 0.8
GHMC_DELTA = 0.65
GHMC_CFG = GHMCConfig(alpha=GHMC_ALPHA, delta=GHMC_DELTA, target_accept_rate=0.85)
MEADS_CFG = GHMCConfig(alpha=None, delta=None, n_ensemble=16, n_folds=4, jitter_scale=0.5)
MEADS_WARMUP = 100
MEADS_CHAINS = 2
MEADS_ITER = 100
#: Mildly anisotropic target: at the setup fixture's 10^i scales MEADS' step collapses to
#: ~0.009, every proposal diverges and no chain moves, so it cannot test the sampler.
MEADS_SCALES = jnp.asarray([1.0, 1.5, 2.0, 2.5])


def _raw_ghmc_sampling_scan(state, chain_keys, scales, step_size, inv_mass):
    """Raw BlackJAX GHMC scan with static alpha and delta: the oracle for sample_chain."""
    kernel = blackjax.mcmc.ghmc.build_kernel()

    def log_density(position):
        return _target(position, scales)

    def _step(s, k):
        s, info = kernel(k, s, log_density, step_size, inv_mass, GHMC_ALPHA, GHMC_DELTA)
        return s, (s.position, info.is_divergent)

    _, outputs = jax.lax.scan(_step, state, chain_keys)
    return outputs


def _raw_ghmc_init(init, init_key, scales):
    """Raw BlackJAX GHMC state at ``init``: the oracle for ``GHMC.init``."""

    def log_density(position):
        return _target(position, scales)

    return blackjax.mcmc.ghmc.init(position=init, logdensity_fn=log_density, rng_key=init_key)


def test_ghmc_sample_chain_matches_raw_ghmc_scan(setup):
    """Sampling GHMC with fixed tuning equals the raw BlackJAX scan, output for output."""
    init, _, keys, scales = setup
    step_size = jnp.asarray(0.2)
    inv_mass = 1.0 / scales**2
    state = _raw_ghmc_init(init, jax.random.PRNGKey(7), scales)

    expected = _raw_ghmc_sampling_scan(state, keys, scales, step_size, inv_mass)
    assert np.any(np.asarray(expected[0]) != np.asarray(init)), "the chain must move"
    got = sample_chain(GHMC, state, keys, _target, scales, (step_size, inv_mass), GHMC_CFG)
    actual = (got.position, got.divergent)
    for want, have in zip(expected, actual, strict=True):
        assert np.array_equal(np.asarray(have), np.asarray(want))


@_LAST_BIT_XFAIL
def test_ghmc_run_chain_window_matches_raw_warmup_then_sampling(setup):
    """Fused GHMC with window tuning equals the raw HMC window warmup then the raw scan."""
    init, wkey, keys, scales = setup
    ghmc_key = jax.random.PRNGKey(7)
    _, step_size, inv_mass, _ = _raw_hmc_warmup(init, wkey, scales, N_WARMUP)
    momentum_scale = jnp.sqrt(inv_mass)
    state = _raw_ghmc_init(init, ghmc_key, scales)
    expected = _raw_ghmc_sampling_scan(state, keys, scales, step_size, momentum_scale)

    draws, (got_step, got_mass) = run_chain(
        GHMC,
        WINDOW_GHMC,
        init,
        wkey,
        ghmc_key,
        keys,
        _target,
        scales,
        N_WARMUP,
        GHMC_CFG,
    )
    assert np.array_equal(np.asarray(got_step), np.asarray(step_size))
    assert np.array_equal(np.asarray(got_mass), np.asarray(momentum_scale))
    actual = (draws.position, draws.divergent)
    for want, have in zip(expected, actual, strict=True):
        assert np.array_equal(np.asarray(have), np.asarray(want))


#: Known per-coordinate variances of the diagonal Gaussian behind the GHMC hand-off test.
_GHMC_HANDOFF_VARIANCE = jnp.asarray([0.04, 1.0, 25.0])


def _diagonal_gaussian(position, variance):
    """Log density of a zero-mean Gaussian with per-coordinate ``variance``."""
    return -0.5 * jnp.sum(position**2 / variance)


def _kernel_inverse_mass(momentum_scale):
    """Inverse mass that BlackJAX's GHMC metric implies for ``momentum_scale``.

    Read from the momentum the kernel's own metric helper samples: a momentum of
    covariance ``1 / m`` is the inverse mass ``m``.
    """
    from blackjax.mcmc.ghmc import _metric_from_momentum_inverse_scale

    metric = _metric_from_momentum_inverse_scale(momentum_scale)
    keys = jax.random.split(jax.random.PRNGKey(3), 20_000)
    momenta = jax.vmap(lambda k: metric.sample_momentum(k, jnp.zeros(momentum_scale.shape[0])))(
        keys
    )
    return 1.0 / np.var(np.asarray(momenta), axis=0)


def test_window_ghmc_hands_the_kernel_the_adapted_variance_as_inverse_mass():
    """The GHMC kernel from window tuning has the variance the runner handed it as inverse mass.

    The runner's returned parameters carry the momentum inverse scale, so the variance it
    handed is that scale squared. The kernel's effective inverse mass must equal that
    variance to 8 percent (Monte Carlo error of 20,000 momentum draws is about 1 percent per
    coordinate). Comparing the kernel with the runner's own output alone would pass when the
    square root is dropped, since the kernel would then square the variance on both sides,
    so the handed variance is also checked against the known variance of the Gaussian: a
    variance squared misses it by a factor of the variance on the coordinates here.
    """
    init = jnp.zeros(3)
    warmup_key = jax.random.PRNGKey(0)
    params, _, _ = adapt_chain(
        GHMC,
        WINDOW_GHMC,
        init,
        warmup_key,
        _diagonal_gaussian,
        _GHMC_HANDOFF_VARIANCE,
        1000,
        GHMC_CFG,
    )
    handed_variance = np.asarray(params[1]) ** 2
    kernel_inverse_mass = _kernel_inverse_mass(params[1])
    assert kernel_inverse_mass == pytest.approx(handed_variance, rel=0.08)
    assert handed_variance == pytest.approx(np.asarray(_GHMC_HANDOFF_VARIANCE), rel=0.5)


def _raw_meads_chains(init, warmup_key, scales, chain_keys):
    """Raw BlackJAX MEADS over a jittered ensemble, then vmapped GHMC scans from its first states.

    The oracle for ``run_chain(GHMC, MEADS, ...)``: it reproduces the key split of the
    ensemble dispersion and the adaptation, and the start from the first ``n_chains``
    warmed states, with alpha and delta taken from the adaptation.
    """
    from blackjax.adaptation.base import get_filter_adapt_info_fn

    def log_density(position):
        return _target(position, scales)

    jitter_key, adapt_key = jax.random.split(warmup_key)
    ensemble = init[None, :] + _shared._MEADS_JITTER_SCALE * jax.random.normal(
        jitter_key, (MEADS_CFG.n_ensemble, N_DIM), dtype=init.dtype
    )
    warmup = blackjax.meads_adaptation(
        log_density,
        num_chains=MEADS_CFG.n_ensemble,
        num_folds=MEADS_CFG.n_folds,
        adaptation_info_fn=get_filter_adapt_info_fn(),
    )
    (last_states, parameters), _ = warmup.run(adapt_key, ensemble, num_steps=MEADS_WARMUP)
    n_chains = chain_keys.shape[0]
    states = jax.tree.map(lambda leaf: leaf[:n_chains], last_states)
    kernel = blackjax.mcmc.ghmc.build_kernel()

    def _chain(state, keys):
        def _step(s, k):
            s, info = kernel(
                k,
                s,
                log_density,
                parameters["step_size"],
                parameters["momentum_inverse_scale"],
                parameters["alpha"],
                parameters["delta"],
            )
            return s, (s.position, info.is_divergent)

        return jax.lax.scan(_step, state, keys)[1]

    positions, divergent = jax.vmap(_chain)(states, chain_keys)
    return positions, divergent, parameters


def test_ghmc_run_chain_meads_matches_raw_ensemble_program(setup):
    """Fused GHMC under MEADS equals the raw ensemble program, output for output.

    The regime must move: most proposals accepted and every chain away from its start,
    so a kernel that swaps alpha and delta changes the draws and fails this test.
    """
    init, wkey, _, _ = setup
    scales = MEADS_SCALES
    chain_keys = jax.random.split(jax.random.PRNGKey(1), MEADS_CHAINS * MEADS_ITER)
    chain_keys = chain_keys.reshape(MEADS_CHAINS, MEADS_ITER, 2)
    positions, divergent, parameters = _raw_meads_chains(init, wkey, scales, chain_keys)

    draws, tuned = run_chain(
        GHMC,
        MEADS,
        init,
        wkey,
        None,
        chain_keys,
        _target,
        scales,
        MEADS_WARMUP,
        MEADS_CFG,
    )
    assert float(np.asarray(draws.divergent).mean()) < 0.5
    assert float(np.asarray(draws.position).std(axis=1).min()) > 1e-3
    assert np.array_equal(np.asarray(draws.position), np.asarray(positions))
    assert np.array_equal(np.asarray(draws.divergent), np.asarray(divergent))
    assert np.array_equal(np.asarray(tuned[0]), np.asarray(parameters["step_size"]))
    assert np.array_equal(np.asarray(tuned[1]), np.asarray(parameters["momentum_inverse_scale"]))
    assert np.array_equal(np.asarray(tuned[2]), np.asarray(parameters["alpha"]))
    assert np.array_equal(np.asarray(tuned[3]), np.asarray(parameters["delta"]))


def test_ghmc_meads_pinned_alpha_and_delta_replace_the_adapted_values(setup):
    """A pinned alpha and delta are the values the sampler and the diagnostics report."""
    init, wkey, keys, scales = setup
    chain_keys = keys[: MEADS_CHAINS * 10].reshape(MEADS_CHAINS, 10, 2)
    pinned = GHMCConfig(alpha=GHMC_ALPHA, delta=GHMC_DELTA, n_ensemble=8, n_folds=4)
    _, tuned = run_chain(
        GHMC, MEADS, init, wkey, None, chain_keys, _target, scales, MEADS_WARMUP, pinned
    )
    assert float(tuned[2]) == pytest.approx(GHMC_ALPHA)
    assert float(tuned[3]) == pytest.approx(GHMC_DELTA)


def test_ghmc_refuses_a_dense_metric():
    """GHMC's momentum generator is diagonal, so a dense request is refused by name."""
    with pytest.raises(ValueError, match="use_dense=True"):
        GHMCConfig(alpha=0.8, delta=0.65, use_dense=True)


def test_ghmc_adaptation_rule_is_meads_for_every_mass_policy():
    """The registered GHMC rule always runs MEADS: its mass policy is inert."""
    from tengri.inference._backend_registry import get_backend

    entry = get_backend("mcmc_ghmc")
    assert entry.chain_program is GHMC
    assert entry.adaptation_for({"dense_mass_matrix": None}) is MEADS
    assert entry.adaptation_for({"dense_mass_matrix": True}) is MEADS


def test_run_chain_refuses_the_meads_ensemble_for_a_non_ghmc_program(setup):
    """The MEADS ensemble state feeds GHMC only; any other program is refused by name."""
    init, wkey, _, scales = setup
    chain_keys = jnp.zeros((2, 4, 2), dtype=jnp.uint32)
    with pytest.raises(ValueError, match="runs only with GHMC, not hmc"):
        run_chain(HMC, MEADS, init, wkey, None, chain_keys, _target, scales, 4, MEADS_CFG)


FIRST_ORDER_TARGET = 0.574
FIRST_ORDER_START = 0.1
FIRST_ORDER_CFG = {
    proposal: FirstOrderConfig(proposal=proposal, target_accept_rate=FIRST_ORDER_TARGET)
    for proposal in ("mala", "barker")
}


def _raw_first_order_kernel(proposal):
    """Raw BlackJAX Barker or MALA kernel with the step size as the only tuned input."""
    if proposal == "barker":
        base = blackjax.mcmc.barker.build_kernel()
        return lambda k, s, ld, step_size: base(k, s, ld, step_size, None)
    base = blackjax.mcmc.mala.build_kernel()
    return lambda k, s, ld, step_size: base(k, s, ld, step_size)


def _raw_first_order_state(proposal, init, scales):
    """Raw BlackJAX Barker or MALA state at ``init``."""
    module = blackjax.mcmc.barker if proposal == "barker" else blackjax.mcmc.mala
    return module.init(init, lambda p: _target(p, scales))


def _raw_first_order_warmup(init, warmup_key, scales, n_warmup, proposal):
    """Raw dual-averaging step-size warmup: the oracle for ``run_chain(FIRST_ORDER, ...)``."""
    from blackjax.adaptation.step_size import dual_averaging_adaptation

    kernel = _raw_first_order_kernel(proposal)

    def log_density(position):
        return _target(position, scales)

    da_init, da_update, da_final = dual_averaging_adaptation(FIRST_ORDER_TARGET)
    state = _raw_first_order_state(proposal, init, scales)
    warmup_keys = jax.random.split(warmup_key, n_warmup)

    def _step(carry, k):
        s, da = carry
        s, info = kernel(k, s, log_density, jnp.exp(da.log_step_size))
        return (s, da_update(da, info.acceptance_rate)), None

    (state, da), _ = jax.lax.scan(_step, (state, da_init(FIRST_ORDER_START)), warmup_keys)
    return state, da_final(da)


def _raw_first_order_sampling_scan(state, chain_keys, scales, step_size, proposal):
    """Raw BlackJAX sampling scan at a fixed step: the oracle for ``sample_chain(FIRST_ORDER)``."""
    kernel = _raw_first_order_kernel(proposal)

    def log_density(position):
        return _target(position, scales)

    def _step(s, k):
        s, info = kernel(k, s, log_density, step_size)
        return s, (s.position, info.acceptance_rate)

    _, outputs = jax.lax.scan(_step, state, chain_keys)
    return outputs


@pytest.mark.parametrize("proposal", ["mala", "barker"])
def test_first_order_sample_chain_matches_raw_scan(setup, proposal):
    """Sampling a first-order chain at a fixed step equals the raw BlackJAX scan."""
    init, _, keys, scales = setup
    step_size = jnp.asarray(0.05)
    cfg = FIRST_ORDER_CFG[proposal]
    state = FIRST_ORDER.init(init, lambda p: _target(p, scales), None, cfg)

    pos_want, acc_want = _raw_first_order_sampling_scan(state, keys, scales, step_size, proposal)
    got = sample_chain(FIRST_ORDER, state, keys, _target, scales, (step_size, None), cfg)
    assert np.array_equal(np.asarray(got.position), np.asarray(pos_want))
    assert np.array_equal(np.asarray(got.extras["accept"]), np.asarray(acc_want))
    assert got.divergent is None


@pytest.mark.parametrize("proposal", ["mala", "barker"])
@_LAST_BIT_XFAIL
def test_first_order_adapt_chain_matches_raw_dual_averaging(setup, proposal):
    """Dual-averaging warmup equals the raw BlackJAX warmup: the step size, nothing else."""
    init, wkey, _keys, scales = setup
    _, want_step = _raw_first_order_warmup(init, wkey, scales, N_WARMUP, proposal)
    (got_step, got_mass), got_divergent, got_n_grad = adapt_chain(
        FIRST_ORDER,
        DUAL_AVERAGING,
        init,
        wkey,
        _target,
        scales,
        N_WARMUP,
        FIRST_ORDER_CFG[proposal],
    )
    assert np.array_equal(np.asarray(got_step), np.asarray(want_step))
    assert got_mass is None
    assert got_divergent is None and got_n_grad is None


@pytest.mark.parametrize("proposal", ["mala", "barker"])
@_LAST_BIT_XFAIL
def test_first_order_run_chain_matches_raw_warmup_then_sampling(setup, proposal):
    """Fused first-order equals the raw warmup followed by the raw scan, on the same keys.

    The sampling scan starts from the warmup's final state, as the fused scan always did.
    """
    init, wkey, keys, scales = setup
    state, want_step = _raw_first_order_warmup(init, wkey, scales, N_WARMUP, proposal)
    want_pos, want_acc = _raw_first_order_sampling_scan(state, keys, scales, want_step, proposal)

    draws, params = run_chain(
        FIRST_ORDER,
        DUAL_AVERAGING,
        init,
        wkey,
        None,
        keys,
        _target,
        scales,
        N_WARMUP,
        FIRST_ORDER_CFG[proposal],
    )
    assert np.array_equal(np.asarray(params[0]), np.asarray(want_step))
    assert np.array_equal(np.asarray(draws.position), np.asarray(want_pos))
    assert np.array_equal(np.asarray(draws.extras["accept"]), np.asarray(want_acc))


@pytest.mark.parametrize("proposal", ["mala", "barker"])
def test_first_order_oracle_runs_a_moving_regime(setup, proposal):
    """The parity oracle samples a regime where proposals are accepted and rejected.

    A parity test over a chain that never moves passes for any keys. The mean
    acceptance must sit strictly inside (0, 1) and the chain must move.
    """
    init, wkey, keys, scales = setup
    state, step_size = _raw_first_order_warmup(init, wkey, scales, N_WARMUP, proposal)
    positions, accept = _raw_first_order_sampling_scan(state, keys, scales, step_size, proposal)
    mean_accept = float(np.mean(np.asarray(accept)))
    assert 0.0 < mean_accept < 1.0, f"{proposal}: mean acceptance {mean_accept}"
    assert float(np.std(np.asarray(positions), axis=0).max()) > 1e-3


_RESOLVED_KWARGS = {
    "dense_mass_matrix": False,
    "n_leapfrog_steps": 10,
    "pathfinder_warmstart": False,
}


@pytest.mark.parametrize("path", ["run", "compile"])
def test_every_registered_chain_program_yields_an_adaptation_on_both_paths(path):
    """Every registered MCMC entry with a chain program names an adaptation on each path."""
    programs = [e for e in all_backends() if e.chain_program is not None]
    assert {e.name for e in programs} >= {
        "mcmc_nuts",
        "mcmc_hmc",
        "mcmc_dynamic_hmc",
        "mcmc_ghmc",
        "mcmc_mala",
        "mcmc_barker",
    }
    for entry in programs:
        assert entry.adaptation_for(_RESOLVED_KWARGS, path=path) is not None, entry.name


def test_ghmc_compile_warms_the_window_and_run_samples_with_meads():
    """GHMC names two adaptations, and an unknown path is refused by name."""
    entry = get_backend("mcmc_ghmc")
    assert entry.adaptation_for(_RESOLVED_KWARGS, path="run") is MEADS
    assert entry.adaptation_for(_RESOLVED_KWARGS, path="compile") is WINDOW_GHMC
    with pytest.raises(ValueError, match="path must be"):
        entry.adaptation_for(_RESOLVED_KWARGS, path="sample")


def _sampling_cache_sizes():
    """Compiled-entry counts of the adaptation, the concrete sampling block and the traced scan."""
    return (adapt_chain._cache_size(), sample_block._cache_size(), _sample_scan._cache_size())


@pytest.mark.parametrize("method", ["mcmc_nuts", "mcmc_hmc", "mcmc_dynamic_hmc", "mcmc_mala"])
def test_compile_warms_the_programs_run_then_hits(method):
    """A run() after compile() adds no adaptation or sampling compilation."""
    fitter = fitter_photometry()
    fitter.compile(
        mcmc_methods=[method],
        modes=(),
        n_warmup=20,
        n_burnin=20,
        n_mcmc_samples=20,
        verbose=False,
    )
    sizes = _sampling_cache_sizes()
    fitter.run(method, key=jax.random.PRNGKey(0), n_warmup=20, n_burnin=20, n_samples=20)
    assert _sampling_cache_sizes() == sizes


def test_dynamic_hmc_compile_warms_the_policy_run_adapts_under_a_dense_basis_spec(monkeypatch):
    """A compile under a dense_basis spec warms the dense metric dynamic HMC run adapts.

    ``run_dynamic_hmc`` defaults to ``dense_mass_matrix=True``; compile must resolve the
    same policy, not the NUTS/HMC ``None`` default.
    """
    from tengri.inference.backends.mcmc import nuts as nuts_backend

    monkeypatch.setattr(nuts_backend, "_spec_uses_dense_basis", lambda spec: True)
    fitter = fitter_photometry()
    fitter.compile(
        mcmc_methods=["mcmc_dynamic_hmc"],
        modes=(),
        n_warmup=20,
        n_burnin=20,
        n_mcmc_samples=20,
        verbose=False,
    )
    sizes = _sampling_cache_sizes()
    fitter.run(
        "mcmc_dynamic_hmc", key=jax.random.PRNGKey(0), n_warmup=20, n_burnin=20, n_samples=20
    )
    assert _sampling_cache_sizes() == sizes


def test_compile_refuses_a_registered_method_without_a_program_by_name():
    """A registered MCMC method with no chain program is refused by name, not warned about."""
    fitter = fitter_photometry()
    with pytest.raises(BackendError, match="mcmc_mclmc"):
        fitter._warm_mcmc_program(
            "mcmc_mclmc",
            init_flat=jnp.zeros(3),
            ld2=None,
            data_args=None,
            n_warmup=1,
            n_chain=1,
        )


# The flat seam's statics for every chain driver and name. Each row is the seam call's
# method and keyword statics, with the ``run_chain`` program, adaptation and cfg that the
# same statics must reproduce. The defaults match run_flat_sampler's; the others move one
# static off its default so the caller's kwargs are shown to reach the chain.
_FLAT_SEAM_CASES = [
    pytest.param("mcmc_nuts", {}, NUTS, WINDOW_NUTS, NUTSConfig(5, False, 0.8), False, id="nuts"),
    pytest.param(
        "pathfinder",
        {},
        NUTS,
        PATHFINDER_NUTS,
        NUTSConfig(5, False, 0.8),
        False,
        id="nuts_pathfinder",
    ),
    pytest.param("mcmc", {}, NUTS, WINDOW_NUTS, NUTSConfig(5, False, 0.8), False, id="mcmc_alias"),
    pytest.param(
        "mcmc_nuts",
        {"dense_mass_matrix": True},
        NUTS,
        WINDOW_NUTS,
        NUTSConfig(5, True, 0.8),
        False,
        id="nuts_dense",
    ),
    pytest.param(
        "mcmc_hmc", {}, HMC, WINDOW_HMC(10, True), HMCConfig(10, False, 0.8), False, id="hmc"
    ),
    pytest.param(
        "mcmc_hmc",
        {"n_leapfrog": 7},
        HMC,
        WINDOW_HMC(7, True),
        HMCConfig(7, False, 0.8),
        False,
        id="hmc_leapfrog7",
    ),
    pytest.param(
        "mcmc_dynamic_hmc",
        {},
        DYNAMIC_HMC,
        WINDOW_HMC(DYNAMIC_HMC_TUNING_LEAPFROG_STEPS, True),
        HMCConfig(DYNAMIC_HMC_TUNING_LEAPFROG_STEPS, False, 0.8),
        True,
        id="dynamic_hmc",
    ),
    pytest.param(
        "mcmc_dynamic_hmc",
        {"dense_mass_matrix": True},
        DYNAMIC_HMC,
        WINDOW_HMC(DYNAMIC_HMC_TUNING_LEAPFROG_STEPS, False),
        HMCConfig(DYNAMIC_HMC_TUNING_LEAPFROG_STEPS, True, 0.8),
        True,
        id="dynamic_hmc_dense",
    ),
    pytest.param(
        "mcmc_ghmc",
        {},
        GHMC,
        WINDOW_GHMC,
        GHMCConfig(alpha=0.8, delta=0.65, target_accept_rate=0.8),
        True,
        id="ghmc",
    ),
    pytest.param(
        "mcmc_ghmc",
        {"ghmc_alpha": 0.5, "ghmc_delta": 0.4},
        GHMC,
        WINDOW_GHMC,
        GHMCConfig(alpha=0.5, delta=0.4, target_accept_rate=0.8),
        True,
        id="ghmc_alpha05",
    ),
]

_FLAT_SEAM_BANDS = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]
_FLAT_SEAM_TRUTH = {
    "alpha": 1.5,
    "beta": 1.0,
    "log_total_mass": 10.0,
    "psd_sigma": 1.0,
    "psd_tau_myr": 50.0,
}
_FLAT_SEAM_N = (60, 10, 40)  # n_warmup, n_burnin, n_samples


def _flat_seam_factory(ssp):
    """A stochastic two-component SFH on ``ssp``: the shared PSD pair is always free."""
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform

    obs = Observation(photometry=Photometry.from_names(_FLAT_SEAM_BANDS))

    def factory(psd_sigma, psd_tau_myr):
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={
                "type": ["dpl", "field"],
                "all_params": Fixed(DEFAULT),
                "log_total_mass": Uniform(9.0, 11.0),
                "alpha": Uniform(0.5, 4.0),
                "beta": Uniform(0.3, 3.0),
                "psd_sigma": Uniform(0.1, 4.0, default=float(psd_sigma)),
                "psd_tau_myr": Uniform(1.0, 300.0, default=float(psd_tau_myr)),
            },
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            neb={"type": "none"},
            redshift=Fixed(0.05),
        )

    return factory


@pytest.fixture(scope="module")
def flat_seam_population(synthetic_ssp_wide_physical):
    """Two galaxies generated from the model at a truth point, so the posterior is proper.

    The data-term fixture (``test_data_term._population_model_factory``) starts the
    flat problem at a NaN log density on this SSP grid, and its chains never move, so
    it cannot tell one key order from another. The physical-peak SSP keeps photometry
    in float64 range, which makes the start point finite and the chains move.
    """

    factory = _flat_seam_factory(synthetic_ssp_wide_physical)
    template = factory(1.0, 50.0)
    truth = {
        name: next(v for suffix, v in _FLAT_SEAM_TRUTH.items() if name.endswith(suffix))
        for name in template.spec.free_params
    }
    flux = np.asarray(template.predict_photometry(truth))
    galaxies = [
        {"flux_obs": flux * (1.0 + 0.02 * i), "noise": np.abs(flux) * 0.05} for i in range(2)
    ]
    return factory, galaxies


@pytest.mark.parametrize("method, statics, program, adaptation, cfg, fresh_init", _FLAT_SEAM_CASES)
def test_flat_seam_draws_equal_run_chain_with_the_same_keys(
    flat_seam_population, method, statics, program, adaptation, cfg, fresh_init
):
    """The hierarchical flat seam feeds run_chain the keys and statics it always did.

    The chain must move (shared-parameter std above 1e-6) and must not be all
    divergent, so that equality is evidence about the sampler rather than about a
    frozen chain. The seam's shared draws must then equal a direct ``run_chain`` call
    with the same warmup, init and chain keys and the same statics.
    """
    from tengri.inference._hierarchical_flat import build_flat_problem, run_flat_sampler
    from tengri.inference.hierarchical import PopulationFitter

    factory, galaxies = flat_seam_population
    key = jax.random.PRNGKey(0)
    n_warmup, n_burnin, n_samples = _FLAT_SEAM_N
    fitter = PopulationFitter(factory, galaxies, _via_routing=True)
    seam = run_flat_sampler(
        fitter,
        method,
        key=key,
        n_warmup=n_warmup,
        n_burnin=n_burnin,
        n_samples=n_samples,
        allow_unvalidated=True,
        verbose=False,
        **statics,
    )
    sigma = np.asarray(seam.shared_samples["psd_sigma"])
    tau = np.asarray(seam.shared_samples["psd_tau_myr"])
    assert sigma.shape == tau.shape == (1, n_samples), sigma.shape
    sigma, tau = sigma[0], tau[0]
    assert min(sigma.std(), tau.std()) > 1e-6, "the chain did not move"
    assert seam.diagnostics["divergent"] < n_samples, "every draw diverged"

    prob = build_flat_problem(fitter, key=key, memory_mode="low", verbose=False)
    wkey, ckey = jax.random.split(jax.random.fold_in(key, 1))
    chain_keys = jax.random.split(ckey, n_burnin + n_samples)
    init_key = jax.random.fold_in(wkey, 1) if fresh_init else None
    draws, _ = run_chain(
        program,
        adaptation,
        prob.init_flat,
        wkey,
        init_key,
        chain_keys,
        prob.log_prob_with_data,
        prob.data_args,
        n_warmup,
        cfg,
    )
    shared = np.asarray(jax.vmap(prob.extract_shared)(draws.position[n_burnin:]))
    assert np.array_equal(sigma, shared[:, 0])
    assert np.array_equal(tau, shared[:, 1])
    divergent = np.asarray(draws.divergent)[n_burnin:]
    assert seam.diagnostics["divergent"] == int(np.sum(divergent))
    assert np.array_equal(seam.diagnostics["divergent_mask"], divergent)


def test_flat_seam_refuses_an_unknown_method_by_name():
    """An unknown flat method is refused by name before any problem is built."""
    from tengri.inference._hierarchical_flat import run_flat_sampler

    with pytest.raises(ValueError, match="mcmc_no_such_driver"):
        run_flat_sampler(None, "mcmc_no_such_driver", key=jax.random.PRNGKey(0))


# Platform-independent parity: one step, the key each step receives, and the state a
# sampling scan starts from. These hold on every platform because none of them compares a
# whole warm-up or chain against a separately compiled oracle.


def _raw_nuts_step(state, key, ld, params):
    """One raw BlackJAX NUTS step at the tuned step size and mass matrix."""
    step_size, inv_mass = params
    return blackjax.nuts.build_kernel()(key, state, ld, step_size, inv_mass, CFG.max_doublings)


def _raw_hmc_step(state, key, ld, params):
    """One raw BlackJAX HMC step at the tuned step size and mass matrix."""
    step_size, inv_mass = params
    return blackjax.mcmc.hmc.build_kernel()(key, state, ld, step_size, inv_mass, HMC_LEAPFROG)


def _raw_dynamic_hmc_step(state, key, ld, params):
    """One raw BlackJAX dynamic HMC step at the tuned step size and mass matrix."""
    step_size, inv_mass = params
    return blackjax.mcmc.dynamic_hmc.build_kernel()(key, state, ld, step_size, inv_mass)


def _raw_ghmc_step(state, key, ld, params):
    """One raw BlackJAX GHMC step with alpha and delta carried in the parameters."""
    step_size, momentum_scale, alpha, delta = params
    kernel = blackjax.mcmc.ghmc.build_kernel()
    return kernel(key, state, ld, step_size, momentum_scale, alpha, delta)


def _raw_first_order_step_for(proposal):
    """One raw BlackJAX Barker or MALA step at the tuned step size."""
    kernel = _raw_first_order_kernel(proposal)
    return lambda state, key, ld, params: kernel(key, state, ld, params[0])


#: Families covered by the step, key and handoff tests.
STEP_FAMILIES = ("nuts", "hmc", "dynamic_hmc", "ghmc", "mala", "barker")


def _step_family(family, scales):
    """Return ``(program, cfg, params, raw_step)`` for one family at its tuned parameters."""
    if family == "nuts":
        return NUTS, CFG, (jnp.asarray(0.5), scales**2), _raw_nuts_step
    if family == "hmc":
        return HMC, HMC_CFG, (jnp.asarray(0.5), scales**2), _raw_hmc_step
    if family == "dynamic_hmc":
        return DYNAMIC_HMC, None, (jnp.asarray(0.5), scales**2), _raw_dynamic_hmc_step
    if family == "ghmc":
        cfg = GHMCConfig(alpha=None, delta=None, target_accept_rate=0.85)
        params = (jnp.asarray(0.2), 1.0 / scales**2, GHMC_ALPHA, GHMC_DELTA)
        return GHMC, cfg, params, _raw_ghmc_step
    params = (jnp.asarray(0.05), None)
    return FIRST_ORDER, FIRST_ORDER_CFG[family], params, _raw_first_order_step_for(family)


def _recording(program):
    """Return ``program`` whose draws also carry the key and entry position of every step."""
    step, collect = program.step, program.collect

    def recording_step(kernel, state, key, ld, params, cfg):
        new_state, info = step(kernel, state, key, ld, params, cfg)
        return new_state, (info, key, state.position)

    def recording_collect(state, tagged):
        info, key, entry = tagged
        draw = collect(state, info)
        return Draw(draw.position, draw.divergent, {**draw.extras, "key": key, "entry": entry})

    return replace(program, step=recording_step, collect=recording_collect)


@pytest.mark.parametrize("family", STEP_FAMILIES)
def test_step_matches_the_raw_kernel_on_every_platform(setup, family):
    """One runner step equals one raw BlackJAX step, on the same state, key and parameters.

    A single step has no accept or tree decision that a last-bit difference can flip, except
    an accept whose uniform draw would have to land within 1e-16 of the acceptance
    probability, so the tolerance is the derived noise floor of the output and not bit
    identity.
    """
    init, _, keys, scales = setup
    program, cfg, params, raw_step = _step_family(family, scales)
    ld = bind_logdensity(_target, scales)
    state = program.init(init, ld, jax.random.PRNGKey(7), cfg)
    kernel = program.kernel(cfg)
    for key in keys[:4]:
        got_state, got_info = program.step(kernel, state, key, ld, params, cfg)
        want_state, want_info = raw_step(state, key, ld, params)
        want = program.collect(want_state, want_info)
        have = program.collect(got_state, got_info)
        chex.assert_trees_all_close(have, want, rtol=1e-12, atol=_noise_floor(want))


@pytest.mark.parametrize("family", STEP_FAMILIES)
def test_sample_chain_feeds_each_step_the_chain_key_of_its_row(setup, family):
    """Every key the sampling scan hands the sampler is the matching row of ``chain_keys``."""
    init, _, keys, scales = setup
    program, cfg, params, _ = _step_family(family, scales)
    ld = bind_logdensity(_target, scales)
    state = program.init(init, ld, jax.random.PRNGKey(7), cfg)
    draws = sample_chain(_recording(program), state, keys, _target, scales, params, cfg)
    assert np.array_equal(np.asarray(draws.extras["key"]), np.asarray(keys))


def _run_adaptation(family):
    """The warm-up strategy each family is run with in the fused-program tests."""
    if family == "nuts":
        return WINDOW_NUTS
    if family in ("hmc", "dynamic_hmc"):
        return WINDOW_HMC(HMC_LEAPFROG, True)
    if family == "ghmc":
        return WINDOW_GHMC
    return DUAL_AVERAGING


def _run_statics(family):
    """The statics a fused run takes: the HMC or GHMC statics for those families."""
    if family == "dynamic_hmc":
        return HMC_CFG
    if family == "ghmc":
        return GHMC_CFG
    return _step_family(family, jnp.ones(N_DIM))[1]


@pytest.mark.parametrize("family", STEP_FAMILIES)
def test_run_chain_feeds_each_sampling_step_the_chain_key_of_its_row(setup, family):
    """The fused program hands its sampling half the chain keys row for row, not re-split."""
    init, wkey, keys, scales = setup
    program, _, _, _ = _step_family(family, scales)
    cfg = _run_statics(family)
    draws, _ = run_chain(
        _recording(program),
        _run_adaptation(family),
        init,
        wkey,
        jax.random.PRNGKey(7),
        keys,
        _target,
        scales,
        N_WARMUP,
        cfg,
    )
    assert np.array_equal(np.asarray(draws.extras["key"]), np.asarray(keys))


@pytest.mark.parametrize("family", ["dynamic_hmc", "ghmc"])
def test_fresh_start_families_sample_from_their_initialized_state(setup, family):
    """Families that re-initialize start sampling at the start position, exactly."""
    init, wkey, keys, scales = setup
    program, _, _, _ = _step_family(family, scales)
    cfg = _run_statics(family)
    draws, _ = run_chain(
        _recording(program),
        _run_adaptation(family),
        init,
        wkey,
        jax.random.PRNGKey(7),
        keys,
        _target,
        scales,
        N_WARMUP,
        cfg,
    )
    entry = np.asarray(draws.extras["entry"])
    assert np.array_equal(entry[0], np.asarray(init))


@pytest.mark.parametrize("family", ["nuts", "hmc", "mala", "barker"])
def test_warm_started_families_sample_from_the_warmup_state(setup, family):
    """Families that continue from warm-up start where warm-up left the chain, not at the start.

    Each step must enter from the position the previous step produced, which holds exactly
    within one scan. The first entry differs from the start position, since warm-up moved
    the chain.
    """
    init, wkey, keys, scales = setup
    program, _, _, _ = _step_family(family, scales)
    cfg = _run_statics(family)
    draws, _ = run_chain(
        _recording(program),
        _run_adaptation(family),
        init,
        wkey,
        None,
        keys,
        _target,
        scales,
        N_WARMUP,
        cfg,
    )
    entry = np.asarray(draws.extras["entry"])
    position = np.asarray(draws.position)
    assert not np.array_equal(entry[0], np.asarray(init))
    assert np.array_equal(entry[1:], position[:-1])


class _StubInfo(NamedTuple):
    """Stub first-order info: the two leaves the wrapper and the collector read."""

    acceptance_rate: jax.Array
    is_accepted: jax.Array


def _stub_kernel(bad_key):
    """Stub kernel that moves by 0.5 and reports a NaN acceptance on ``bad_key`` only."""

    def kernel(key, state, logdensity_fn, step_size):
        acc = jnp.where(jnp.all(key == bad_key), jnp.nan, 0.6)
        return state._replace(position=state.position + 0.5), _StubInfo(acc, jnp.asarray(True))

    return kernel


def test_non_finite_acceptance_keeps_the_state_and_zeroes_the_info(setup):
    """A NaN-acceptance step returns the incoming state and a finite rejection (#3317)."""
    init, wkey, _, scales = setup
    keys = jax.random.split(wkey, 4)
    kernel = _shared._reject_non_finite_acceptance(_stub_kernel(keys[2]))

    def _step(s, k):
        s2, info = kernel(k, s, lambda p: _target(p, scales), 0.1)
        return s2, (s2.position, info.acceptance_rate, info.is_accepted)

    _, (pos, acc, took) = jax.lax.scan(_step, _raw_first_order_state("barker", init, scales), keys)
    pos, acc, took = np.asarray(pos), np.asarray(acc), np.asarray(took)
    assert np.array_equal(pos[2], pos[1])
    assert not np.array_equal(pos[3], pos[2])
    assert np.all(np.isfinite(acc))
    assert acc[2] == 0.0 and not took[2]
    assert np.all(acc[[0, 1, 3]] == 0.6)


def test_dual_averaging_stays_finite_past_a_non_finite_acceptance(setup, monkeypatch):
    """One NaN acceptance in warmup leaves the adapted step size finite (#3317)."""
    init, wkey, keys, scales = setup
    bad_key = jax.random.split(wkey, N_WARMUP)[3]
    monkeypatch.setattr(
        _shared,
        "_get_first_order_kernel",
        lambda proposal: _shared._reject_non_finite_acceptance(_stub_kernel(bad_key)),
    )
    jax.clear_caches()
    _, params = run_chain(
        FIRST_ORDER,
        DUAL_AVERAGING,
        init,
        wkey,
        None,
        keys,
        _target,
        scales,
        N_WARMUP,
        FIRST_ORDER_CFG["barker"],
    )
    assert np.isfinite(float(params[0]))


def test_refuse_dead_warmup_raises_on_a_non_finite_step_size():
    """A NaN adapted step size is a dead warmup, named by backend, and never cached (#3317)."""
    with pytest.raises(DeadFitError, match=r"Barker warmup ended dead.*non-finite"):
        _shared.refuse_dead_warmup(
            None, sampler="Barker", step_size=float("nan"), n_warmup=20, n_samples=20
        )
    _shared.refuse_dead_warmup(None, sampler="Barker", step_size=0.5, n_warmup=20, n_samples=20)
