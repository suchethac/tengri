# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the Fitter class."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.forward.sed_model import SEDModel
from tengri.inference.fitter import Fitter
from tengri.inference.posterior import Posterior
from tengri.parameters.parameters import Parameters
from tengri.parameters.priors import Gaussian
from tests._grad_parity import assert_grad_matches_fd

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_SSP_FILE = _DATA_DIR / "ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
_SSP_EXISTS = _SSP_FILE.is_file()

pytestmark = [
    pytest.mark.skipif(not _SSP_EXISTS, reason="SSP data not found"),
    pytest.mark.contract,
]


class TestFitterConstruction:
    def test_creates(self, dpl_model_and_mock):
        model, mock, _ = dpl_model_and_mock
        fitter = Fitter(model, mock.flux_obs, mock.noise)
        assert fitter.data_type == "photometry"

    def test_free_names(self, dpl_model_and_mock):
        model, mock, _ = dpl_model_and_mock
        fitter = Fitter(model, mock.flux_obs, mock.noise)
        assert "sfh_dpl_alpha" in fitter._free_names
        assert "dust_slope" not in fitter._free_names  # fixed


class TestLossFunction:
    def test_loss_finite(self, dpl_model_and_mock):
        model, mock, _ = dpl_model_and_mock
        fitter = Fitter(model, mock.flux_obs, mock.noise)
        loss_fn = fitter._build_loss_fn()
        init = fitter._initialize_unbounded(jax.random.PRNGKey(0))
        loss = loss_fn(init, fitter._data_args)
        assert jnp.isfinite(loss)

    def test_loss_gradient_finite(self, dpl_model_and_mock):
        model, mock, _ = dpl_model_and_mock
        fitter = Fitter(model, mock.flux_obs, mock.noise)
        loss_fn = fitter._build_loss_fn()
        data_args = fitter._data_args
        init = fitter._initialize_unbounded(jax.random.PRNGKey(0))
        grad = assert_grad_matches_fd(lambda p: loss_fn(p, data_args), init)
        for name, g in grad.items():
            assert jnp.all(jnp.isfinite(g)), f"Non-finite gradient for {name}"
            assert jnp.any(g != 0.0), (
                "`g` is identically zero — finite is not enough, "
                "a value that has collapsed to zero is as unusable as a NaN one (#2100)"
            )


class TestMAP:
    def test_returns_posterior(self, dpl_model_and_mock):
        model, mock, _ = dpl_model_and_mock
        fitter = Fitter(model, mock.flux_obs, mock.noise)
        result = fitter.run("map", n_steps=50, verbose=False)
        assert isinstance(result, Posterior)
        assert "MAP" in result.method
        assert result.samples is None
        assert result.loss_history is not None

    def test_loss_decreases(self, dpl_model_and_mock):
        model, mock, _ = dpl_model_and_mock
        fitter = Fitter(model, mock.flux_obs, mock.noise)
        result = fitter.run("map", n_steps=200, verbose=False)
        loss = np.array(result.loss_history)
        assert loss[-1] < loss[0], "Loss should decrease"

    def test_init_from_posterior(self, dpl_model_and_mock):
        model, mock, _ = dpl_model_and_mock
        fitter = Fitter(model, mock.flux_obs, mock.noise)
        result1 = fitter.run("map", n_steps=100, verbose=False)
        result2 = fitter.run("map", n_steps=50, init_from=result1, verbose=False)
        assert isinstance(result2, Posterior)
        # A warm start begins below the cold start loss; an ignored init would not.
        assert result2.loss_history[0] < result1.loss_history[0]

    def test_map_recovers_log_total_mass(self, dpl_model_and_mock):
        """The MAP stellar mass lands within 0.3 dex of the truth (20 SNR photometry).

        Measured at n_steps=200 on mock seeds 0, 1 and 2: -0.085, -0.086 and
        -0.115 dex (noise-free: -0.114). The bound is the 0.3 dex cap; 3x the
        largest deviation (0.35 dex) would be looser.
        """
        model, mock, truth = dpl_model_and_mock
        fitter = Fitter(model, mock.flux_obs, mock.noise)
        result = fitter.run("map", n_steps=200, verbose=False)
        name = "sfh_dpl_log_total_mass"
        assert abs(float(result.params[name]) - truth[name]) < 0.3, (
            f"MAP {name} = {float(result.params[name]):.3f}, truth {truth[name]}"
        )


class TestGaussianPrior:
    def test_gaussian_prior_applied(self, ssp_data_wne, sdss_filters):
        ssp = ssp_data_wne
        filters = sdss_filters

        spec = Parameters(
            met_logzsol=Gaussian(-0.3, 0.1, lo=-2.0, hi=0.2),
            redshift=0.1,
            stochastic=False,
            mean_sfh_type=["dpl", "field"],
        )
        model = SEDModel(spec, ssp, filters=filters)
        params = spec.sample(jax.random.PRNGKey(0))
        mock = model.mock(params, snr=20.0, key=jax.random.PRNGKey(1))

        fitter = Fitter(model, mock.flux_obs, mock.noise)
        loss_fn = fitter._build_loss_fn()
        init = fitter._initialize_unbounded(jax.random.PRNGKey(2))
        loss = loss_fn(init, fitter._data_args)
        assert jnp.isfinite(loss)
