# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Laplace approximation inference."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.fitter import Fitter
from tengri.inference.posterior import Posterior

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_SSP_FILE = _DATA_DIR / "ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
_SSP_EXISTS = _SSP_FILE.is_file()

pytestmark = [
    pytest.mark.skipif(not _SSP_EXISTS, reason="SSP data not found"),
    pytest.mark.contract,
]


@pytest.fixture(scope="session")
def fitter_and_map(dpl_model_and_mock):
    model, mock, true_params = dpl_model_and_mock
    fitter = Fitter(model, mock.flux_obs, mock.noise)
    map_result = fitter.run("map", n_steps=200, verbose=False)
    return fitter, map_result, true_params


@pytest.fixture(scope="module")
def laplace_50(fitter_and_map):
    """The 50-sample Laplace run that four evidence tests read; run once per module."""
    fitter, map_result, _ = fitter_and_map
    return fitter.run("laplace", init_from=map_result, n_samples=50, verbose=False)


class TestLaplace:
    def test_returns_posterior(self, fitter_and_map):
        fitter, map_result, _ = fitter_and_map
        result = fitter.run("laplace", init_from=map_result, n_samples=100, verbose=False)
        assert isinstance(result, Posterior)
        assert "Laplace" in result.method
        assert result.samples is not None
        assert result.wall_time_s > 0

    def test_samples_shape(self, fitter_and_map):
        fitter, map_result, _ = fitter_and_map
        n = 200
        result = fitter.run("laplace", init_from=map_result, n_samples=n, verbose=False)
        for name, arr in result.samples.items():
            assert arr.shape[0] == n, f"Expected {n} samples for {name}"

    def test_samples_centered_on_map(self, fitter_and_map):
        fitter, map_result, _ = fitter_and_map
        result = fitter.run("laplace", init_from=map_result, n_samples=2000, verbose=False)
        # Posterior mean should be close to MAP params
        for name in map_result.params:
            if name in result.params:
                map_val = float(map_result.params[name])
                laplace_mean = float(result.params[name])
                # Allow generous tolerance (5 sigma of sample std)
                sample_std = float(jnp.std(result.samples[name]))
                assert sample_std > 0, f"{name}: samples have no spread"
                assert abs(laplace_mean - map_val) < 5 * sample_std, (
                    f"{name}: mean {laplace_mean:.3f} far from MAP {map_val:.3f}"
                )

    def test_mean_recovers_log_total_mass(self, fitter_and_map):
        """The Laplace mean of the stellar mass lies within 4.2 posterior SD of the truth.

        Measured at n_samples=2000 on mock seeds 0, 1 and 2 and noise-free: 1.22,
        1.20 and 1.41 SD (noise-free 1.41). The bound is 3x the largest measured
        deviation, rounded to 4.2 SD.
        """
        fitter, map_result, truth = fitter_and_map
        result = fitter.run("laplace", init_from=map_result, n_samples=2000, verbose=False)
        name = "sfh_dpl_log_total_mass"
        sd = float(jnp.std(result.samples[name]))
        dev = float(result.params[name]) - truth[name]
        assert abs(dev) < 4.2 * sd, f"{name}: mean off truth by {dev / sd:.2f} SD"

    def test_log_evidence(self, laplace_50):
        result = laplace_50
        assert "log_evidence" in result.diagnostics
        assert np.isfinite(result.diagnostics["log_evidence"])

    def test_eigenvalue_diagnostics(self, laplace_50):
        result = laplace_50
        assert "eigenvalues" in result.diagnostics
        eigs = result.diagnostics["eigenvalues"]
        assert jnp.all(eigs > 0), "All eigenvalues should be positive"
        assert "condition_number" in result.diagnostics

    def test_auto_runs_map(self, fitter_and_map):
        fitter, _, _ = fitter_and_map
        # No init_from — should auto-run MAP internally
        result = fitter.run("laplace", n_samples=50, n_map_steps=50, verbose=False)
        assert isinstance(result, Posterior)
        assert result.samples is not None

    def test_posterior_log_evidence_populated(self, laplace_50):
        """Posterior.log_evidence should be populated and finite."""
        result = laplace_50
        assert result.log_evidence is not None
        assert np.isfinite(result.log_evidence)

    def test_posterior_log_evidence_equals_diagnostics(self, laplace_50):
        """Posterior.log_evidence should match diagnostics['log_evidence']."""
        result = laplace_50
        assert result.log_evidence is not None
        assert "log_evidence" in result.diagnostics
        np.testing.assert_allclose(
            float(result.log_evidence),
            float(result.diagnostics["log_evidence"]),
            rtol=1e-10,
        )
