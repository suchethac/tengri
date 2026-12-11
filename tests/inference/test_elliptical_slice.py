# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Elliptical Slice Sampling inference."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.fitter import Fitter
from tengri.inference.posterior import Posterior
from tests._grad_parity import assert_grad_matches_fd

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_SSP_FILE = _DATA_DIR / "ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
_SSP_EXISTS = _SSP_FILE.is_file()

pytestmark = [
    pytest.mark.skipif(not _SSP_EXISTS, reason="SSP data not found"),
]


def _has_blackjax():
    try:
        import blackjax  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.fixture(scope="session")
def fitter_and_mock(dpl_model_and_mock):
    model, mock, true_params = dpl_model_and_mock
    return Fitter(model, mock.flux_obs, mock.noise), true_params


@pytest.mark.skipif(not _has_blackjax(), reason="blackjax not installed")
class TestEllipticalSlice:
    def test_returns_posterior(self, fitter_and_mock):
        fitter, _ = fitter_and_mock
        result = fitter.run(
            "mcmc_ess",
            n_samples=100,
            n_burnin=50,
            verbose=False,
        )
        assert isinstance(result, Posterior)
        assert "Elliptical Slice" in result.method
        assert result.samples is not None
        assert result.wall_time_s > 0

    def test_mean_recovers_log_total_mass(self, fitter_and_mock):
        """The ESS posterior mean of the stellar mass lies within 3.1 posterior SD of the truth.

        Measured at n_samples=200, n_burnin=50 on mock seeds 0, 1 and 2 and noise-free:
        0.85, 0.88 and 1.03 SD (noise-free 0.92). The bound is 3x the largest measured
        deviation, rounded to 3.1 SD. The chains do not mix on every parameter (R-hat
        above 1.1 is reported by the run), so this check is on the mass alone.
        """
        fitter, truth = fitter_and_mock
        result = fitter.run("mcmc_ess", n_samples=200, n_burnin=50, verbose=False)
        name = "sfh_dpl_log_total_mass"
        arr = np.asarray(result.samples[name])
        dev = float(arr.mean()) - truth[name]
        assert abs(dev) < 3.1 * float(arr.std()), (
            f"{name}: ESS mean off truth by {dev / arr.std():.2f} SD"
        )

    def test_samples_shape(self, fitter_and_mock):
        fitter, _ = fitter_and_mock
        n = 200
        result = fitter.run(
            "mcmc_ess",
            n_samples=n,
            n_burnin=50,
            verbose=False,
        )
        for name, arr in result.samples.items():
            assert arr.shape[0] == n, f"Expected {n} samples for {name}"

    def test_init_from_map(self, fitter_and_mock):
        fitter, _ = fitter_and_mock
        map_result = fitter.run("map", n_steps=100, verbose=False)
        result = fitter.run(
            "mcmc_ess",
            init_from=map_result,
            n_samples=100,
            n_burnin=50,
            verbose=False,
        )
        assert isinstance(result, Posterior)

    def test_diagnostics(self, fitter_and_mock):
        fitter, _ = fitter_and_mock
        result = fitter.run(
            "mcmc_ess",
            n_samples=50,
            n_burnin=20,
            verbose=False,
        )
        assert "n_samples" in result.diagnostics
        assert "n_burnin" in result.diagnostics
        assert "mean_subiter" in result.diagnostics


@pytest.mark.skipif(not _has_blackjax(), reason="blackjax not installed")
class TestLoglikelihoodUnbounded:
    def test_loglikelihood_unbounded_fn(self, fitter_and_mock):
        fitter, _ = fitter_and_mock
        loglik_fn = fitter._build_loglikelihood_unbounded_fn()
        init = fitter._initialize_unbounded(jax.random.PRNGKey(0))
        loglik = loglik_fn(init, fitter._data_args)
        assert jnp.isfinite(loglik)
        assert loglik <= 0, "Log-likelihood should be non-positive for chi² model"

    def test_loglikelihood_gradient_finite(self, fitter_and_mock):
        fitter, _ = fitter_and_mock
        loglik_fn = fitter._build_loglikelihood_unbounded_fn()
        data_args = fitter._data_args
        init = fitter._initialize_unbounded(jax.random.PRNGKey(0))
        grad = assert_grad_matches_fd(lambda p: loglik_fn(p, data_args), init)
        for name, g in grad.items():
            assert jnp.all(jnp.isfinite(g)), f"Non-finite gradient for {name}"
            assert jnp.any(g != 0.0), (
                "`g` is identically zero — finite is not enough, "
                "a value that has collapsed to zero is as unusable as a NaN one (#2100)"
            )
