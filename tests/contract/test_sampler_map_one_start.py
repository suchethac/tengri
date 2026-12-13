# SPDX-License-Identifier: BSD-3-Clause
"""A sampler's own MAP start runs once and escalates to restarts only on a failed certificate.

``_maybe_map_init`` seeds every MCMC sampler. It runs one L-BFGS-B start and reruns the
eight-restart multistart only when that start fails its stationarity certificate
(``map_converged``). An explicit restart count passed to ``run_map`` is honored exactly.

The certificate is forced with a wrapper around the per-start optimizer, so the counts
do not depend on whether the synthetic fixture happens to converge.
"""

from __future__ import annotations

import logging

import jax
import pytest

from tengri.inference._sample_utils import _MAP_INIT_RESTARTS, _maybe_map_init
from tengri.inference.backends.map_dispatch import run_map
from tests.contract.test_inference_cache_keys import fitter_photometry

pytestmark = pytest.mark.contract

_N_STEPS = 50


def _count_starts(monkeypatch, *, certificate_passes: bool) -> list:
    """Count single-start optimizer runs and force their certificate to ``certificate_passes``."""
    from dataclasses import replace

    from tengri.inference.backends import map_dispatch

    calls: list = []
    original = map_dispatch._run_map_scipy

    def counted(*args, **kwargs):
        calls.append(True)
        result = original(*args, **kwargs)
        forced = {**result.diagnostics, "map_converged": certificate_passes}
        return replace(result, diagnostics=forced)

    monkeypatch.setattr(map_dispatch, "_run_map_scipy", counted)
    return calls


def test_passing_certificate_keeps_the_sampler_start_to_one_optimizer_run(monkeypatch, caplog):
    """A passing single start is the sampler's MAP: one optimizer run, no escalation."""
    calls = _count_starts(monkeypatch, certificate_passes=True)
    fitter = fitter_photometry()
    with caplog.at_level(logging.INFO, logger="tengri.inference._sample_utils"):
        params, _ = _maybe_map_init(fitter, jax.random.PRNGKey(0), None, False, _N_STEPS)

    assert len(calls) == 1
    assert params is not None
    assert "escalated" not in caplog.text


def test_failed_certificate_escalates_to_the_existing_restart_count(monkeypatch, caplog):
    """A failed single start reruns the same multistart with the existing restart count."""
    calls = _count_starts(monkeypatch, certificate_passes=False)
    fitter = fitter_photometry()
    with caplog.at_level(logging.INFO, logger="tengri.inference._sample_utils"):
        _maybe_map_init(fitter, jax.random.PRNGKey(0), None, False, _N_STEPS)

    assert len(calls) == 1 + _MAP_INIT_RESTARTS
    assert _MAP_INIT_RESTARTS == 8
    assert any("escalated to 8 restarts" in r.getMessage() for r in caplog.records)
    assert any("stationarity certificate" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("certificate_passes", [True, False])
def test_explicit_restart_count_is_honored_exactly(monkeypatch, certificate_passes):
    """An explicit ``n_restarts`` runs exactly that many starts, never escalated or reduced."""
    calls = _count_starts(monkeypatch, certificate_passes=certificate_passes)
    fitter = fitter_photometry()
    run_map(fitter, key=jax.random.PRNGKey(1), n_steps=_N_STEPS, n_restarts=3)

    assert len(calls) == 3
