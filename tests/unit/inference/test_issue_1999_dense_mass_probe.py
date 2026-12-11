# SPDX-License-Identifier: BSD-3-Clause
"""Regression tests for issue #1999: dense mass matrix step size stability.

The dense_mass_matrix option in window_adaptation can return a step size ~6x
above the stability limit, causing all proposals to diverge. This test suite
validates the post-adaptation probe and stabilization mechanism.

The probe runs the sampler's own step through ``chain_program.sample_chain``, so
these tests replace that entry with a fixed divergence pattern (the probe's
arithmetic and key count are what is under test) and script the probe verdicts
for the backoff logic.

Taxonomy: regression_bug (dense-mass-matrix step-size divergence freeze)
"""

import itertools
import logging
from collections.abc import Callable, Iterable
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.backends.mcmc._shared import (
    STABILITY_PROBE_DIVERGENCE_THRESHOLD,
    STABILITY_PROBE_LENGTH,
    STABILITY_PROBE_MAX_BACKOFFS,
    _get_nuts_kernel,
    _probe_divergence_fraction,
    _stabilize_dense_mass_step,
)

logger = logging.getLogger(__name__)

_SAMPLE_CHAIN = "tengri.inference.backends.mcmc.chain_program.sample_chain"
_PROBE = "tengri.inference.backends.mcmc._shared._probe_divergence_fraction"


def _simple_logdensity(p, d):
    """Simple log density for testing."""
    return jnp.sum(p**2)


def _fake_sampler(monkeypatch, pattern: Callable[[int], np.ndarray]) -> list[int]:
    """Replace ``sample_chain``: draws flagged divergent by ``pattern(n_steps)``.

    Returns the list of key counts the probe asked the sampler for.
    """
    seen: list[int] = []

    def fake_sample_chain(program, state, chain_keys, ld2, data_args, params, cfg):
        n_steps = chain_keys.shape[0]
        seen.append(n_steps)
        return SimpleNamespace(divergent=jnp.asarray(pattern(n_steps)))

    monkeypatch.setattr(_SAMPLE_CHAIN, fake_sample_chain)
    return seen


def _scripted_probe(monkeypatch, verdicts: Iterable[float]) -> list[float]:
    """Replace the probe with scripted divergence fractions.

    Returns the step sizes the probe was asked about, in call order.
    """
    seen: list[float] = []
    pending = iter(verdicts)

    def fake_probe(
        kernel, state, logdensity_fn_2arg, data_args, step_size, inv_mass_matrix, max_doublings
    ):
        seen.append(float(step_size))
        return next(pending)

    monkeypatch.setattr(_PROBE, fake_probe)
    return seen


def _stabilize(step_size: float):
    """Run the stabilizer on a dummy state with the real NUTS kernel."""
    return _stabilize_dense_mass_step(
        _get_nuts_kernel(),
        {"position": jnp.array([0.0])},
        _simple_logdensity,
        None,
        step_size=step_size,
        inv_mass_matrix=np.array([[1.0]]),
        max_doublings=10,
        sampler_name="NUTS",
    )


class TestProbeNutsStability:
    """Unit tests for the low-level NUTS stability probe."""

    @pytest.mark.unit
    def test_probe_returns_scalar_divergence_fraction(self, monkeypatch):
        """Probe should return a scalar float in [0, 1]."""
        _fake_sampler(monkeypatch, lambda n: np.arange(n) % 4 == 0)

        div_frac = _probe_divergence_fraction(
            _get_nuts_kernel(),
            {"position": jnp.array([0.0])},
            _simple_logdensity,
            None,
            0.1,
            np.array([[1.0]]),
            10,
        )

        assert isinstance(div_frac, float)
        assert 0.0 <= div_frac <= 1.0

    @pytest.mark.unit
    def test_probe_detects_all_divergent(self, monkeypatch):
        """Probe should return ~1.0 when all trajectories diverge."""
        seen = _fake_sampler(monkeypatch, lambda n: np.ones(n, dtype=bool))

        div_frac = _probe_divergence_fraction(
            _get_nuts_kernel(),
            {"position": jnp.array([0.0])},
            _simple_logdensity,
            None,
            0.1,
            np.array([[1.0]]),
            10,
        )

        # All STABILITY_PROBE_LENGTH trajectories diverge
        assert seen == [STABILITY_PROBE_LENGTH]
        assert div_frac > 0.99

    @pytest.mark.unit
    def test_probe_detects_no_divergence(self, monkeypatch):
        """Probe should return ~0.0 when no trajectories diverge."""
        seen = _fake_sampler(monkeypatch, lambda n: np.zeros(n, dtype=bool))

        div_frac = _probe_divergence_fraction(
            _get_nuts_kernel(),
            {"position": jnp.array([0.0])},
            _simple_logdensity,
            None,
            0.1,
            np.array([[1.0]]),
            10,
        )

        assert seen == [STABILITY_PROBE_LENGTH]
        assert div_frac < 0.01


class TestStabilizeDenseMassStep:
    """Unit tests for step size stabilization."""

    @pytest.mark.unit
    def test_healthy_step_unchanged(self, monkeypatch):
        """Healthy step should return unchanged with zero backoffs."""
        seen = _scripted_probe(monkeypatch, [0.0])

        stabilized_step, backoff_count = _stabilize(0.1)

        assert seen == [pytest.approx(0.1)]
        assert float(stabilized_step) == pytest.approx(0.1, rel=1e-6)
        assert backoff_count == 0

    @pytest.mark.unit
    def test_unstable_step_backoff_count(self, monkeypatch):
        """Each unstable probe halves the step once; the first stable probe stops it."""
        seen = _scripted_probe(monkeypatch, [1.0, 1.0, 0.0])

        stabilized_step, backoff_count = _stabilize(0.1)

        assert backoff_count == 2
        assert seen == [pytest.approx(0.1), pytest.approx(0.05), pytest.approx(0.025)]
        assert float(stabilized_step) == pytest.approx(0.025, rel=1e-6)

    @pytest.mark.unit
    def test_always_divergent_maxes_out_backoffs(self, monkeypatch):
        """Always-divergent step should reach max backoff count."""
        _scripted_probe(monkeypatch, itertools.repeat(1.0))

        stabilized_step, backoff_count = _stabilize(0.1)

        # Should max out at STABILITY_PROBE_MAX_BACKOFFS = 8
        assert backoff_count == STABILITY_PROBE_MAX_BACKOFFS
        # Step should be 0.1 / 2^8 = 0.1 / 256
        expected_min_step = 0.1 / (2**STABILITY_PROBE_MAX_BACKOFFS)
        assert float(stabilized_step) == pytest.approx(expected_min_step, rel=1e-6)

    @pytest.mark.unit
    def test_stabilization_returns_tuple(self, monkeypatch):
        """_stabilize_dense_mass_step should return (step_size, backoff_count)."""
        _scripted_probe(monkeypatch, [0.0])

        result = _stabilize(0.1)

        assert isinstance(result, tuple)
        assert len(result) == 2
        step_size, backoff_count = result
        assert isinstance(step_size, (float, jnp.ndarray))
        assert isinstance(backoff_count, int)


#: Standard deviations of the analytic target: the stiffest direction (sigma 0.01) has
#: precision 1e4, so the leapfrog stability limit with an identity mass matrix is ~0.02.
_STIFF_SIGMAS = jnp.asarray([1.0, 1.0, 0.1, 0.01])


def _stiff_gaussian_logdensity(position, data_args):
    """Anisotropic Gaussian log density, in the ``(position, data_args)`` shape of the probe."""
    return -0.5 * jnp.sum((position / data_args) ** 2)


def _real_nuts_probe_state():
    """The state nuts.py passes the probe: ``blackjax.nuts.init`` at the start position."""
    import blackjax

    return blackjax.nuts.init(jnp.zeros(4), lambda p: _stiff_gaussian_logdensity(p, _STIFF_SIGMAS))


class TestRealNutsProbe:
    """The probe and stabilizer on the real BlackJAX NUTS kernel, no monkeypatching."""

    @pytest.mark.unit
    def test_unstable_step_is_detected_and_backed_off(self):
        """A step far above the stiff limit diverges and the stabilizer shrinks it."""
        kernel = _get_nuts_kernel()
        state = _real_nuts_probe_state()
        identity = np.eye(4)

        fraction = _probe_divergence_fraction(
            kernel, state, _stiff_gaussian_logdensity, _STIFF_SIGMAS, 1.0, identity, 10
        )
        assert fraction > STABILITY_PROBE_DIVERGENCE_THRESHOLD, fraction

        step, backoff_count = _stabilize_dense_mass_step(
            kernel,
            state,
            _stiff_gaussian_logdensity,
            _STIFF_SIGMAS,
            step_size=1.0,
            inv_mass_matrix=identity,
            max_doublings=10,
            sampler_name="NUTS",
        )
        assert backoff_count >= 1
        assert float(step) < 1.0

    @pytest.mark.unit
    def test_stable_step_is_returned_unchanged(self):
        """A step well below the stiff limit does not diverge and is not backed off."""
        kernel = _get_nuts_kernel()
        state = _real_nuts_probe_state()
        identity = np.eye(4)

        fraction = _probe_divergence_fraction(
            kernel, state, _stiff_gaussian_logdensity, _STIFF_SIGMAS, 0.005, identity, 10
        )
        assert fraction < STABILITY_PROBE_DIVERGENCE_THRESHOLD, fraction

        step, backoff_count = _stabilize_dense_mass_step(
            kernel,
            state,
            _stiff_gaussian_logdensity,
            _STIFF_SIGMAS,
            step_size=0.005,
            inv_mass_matrix=identity,
            max_doublings=10,
            sampler_name="NUTS",
        )
        assert float(step) == pytest.approx(0.005, rel=1e-6)
        assert backoff_count == 0


class TestStabilizationConstants:
    """Verify the stability probe constants are sensible."""

    @pytest.mark.unit
    def test_constants_defined(self):
        """All stability constants should be defined and positive."""
        assert STABILITY_PROBE_LENGTH > 0
        assert STABILITY_PROBE_DIVERGENCE_THRESHOLD > 0.0
        assert STABILITY_PROBE_DIVERGENCE_THRESHOLD <= 1.0
        assert STABILITY_PROBE_MAX_BACKOFFS > 0

    @pytest.mark.unit
    def test_probe_length_reasonable(self):
        """Probe should test 20 trajectories (documented value)."""
        # This is a regression check on the constant;
        # tests/ should fail if this number changes.
        assert STABILITY_PROBE_LENGTH == 20

    @pytest.mark.unit
    def test_divergence_threshold_reasonable(self):
        """Threshold should trigger at >50% divergence (documented)."""
        assert STABILITY_PROBE_DIVERGENCE_THRESHOLD == 0.5

    @pytest.mark.unit
    def test_max_backoffs_reasonable(self):
        """Max backoffs should allow up to 8 halvings (documented)."""
        assert STABILITY_PROBE_MAX_BACKOFFS == 8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
