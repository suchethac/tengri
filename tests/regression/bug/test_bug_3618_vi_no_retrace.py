# SPDX-License-Identifier: BSD-3-Clause
"""#3618: a second galaxy on the same model must not recompile the Gaussian VI fit.

``fit_gaussian_vi`` jitted a closure built per fit, and the preconditioned density was a
new closure per fit, so every galaxy paid the full XLA compile. The log-density now takes
its data (and the whitening matrix) as traced arguments and the jit is keyed on the
cached density object.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Fitter
from tengri.inference.backends.vi import gaussian
from tengri.inference.backends.vi.gaussian import fit_gaussian_vi

from .test_bug_2667_2668_vi_censoring_and_likelihood_cache import _build_model

pytestmark = [pytest.mark.regression_bug, pytest.mark.vi]

_KEY = jax.random.PRNGKey(3)
_FIT = dict(n_steps=15, n_samples=8)


@pytest.mark.parametrize("family", ["fullrank", "meanfield"])
def test_fit_gaussian_vi_traces_logdensity_once_across_data(family):
    traces = []

    def logdensity(x, data):
        traces.append(1)
        return -0.5 * jnp.sum((x - data) ** 2)

    first, _ = fit_gaussian_vi(_KEY, logdensity, jnp.ones(2), jnp.zeros(2), family=family, **_FIT)
    n_after_first = len(traces)
    second, _ = fit_gaussian_vi(
        _KEY, logdensity, 2 * jnp.ones(2), jnp.zeros(2), family=family, **_FIT
    )
    assert len(traces) == n_after_first, "second data set retraced the VI fit"
    assert not np.allclose(first, second)


@pytest.mark.parametrize("precondition", [False, True])
def test_vi_fitter_second_galaxy_adds_no_trace_and_matches_fresh_fit(precondition):
    ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")
    model = _build_model(ssp)
    pred = np.asarray(model.predict_photometry({"sfh_dpl_log_total_mass": 10.5}))

    def fitter(m, scale):
        return Fitter(m, data=pred * scale, noise=0.05 * pred, data_type="photometry")

    def run(f):
        return f.run("vi_fullrank", key=_KEY, verbose=False, precondition=precondition, **_FIT)

    first = run(fitter(model, 1.0))
    size = gaussian._optimize._cache_size()
    second = run(fitter(model, 1.1))
    assert gaussian._optimize._cache_size() == size, "second galaxy recompiled the VI fit"
    fresh = run(fitter(_build_model(ssp), 1.1))
    for name in second.params:
        np.testing.assert_allclose(
            np.asarray(second.params[name]), np.asarray(fresh.params[name]), rtol=1e-12, atol=0
        )
    first_mean = np.mean(np.asarray(first.params["sfh_dpl_log_total_mass"]))
    assert not np.allclose(
        first_mean, np.mean(np.asarray(second.params["sfh_dpl_log_total_mass"]))
    )


@pytest.mark.parametrize("method", ["vi_fullrank", "vi_meanfield"])
def test_shared_driver_vi_fits_with_finite_draws(method, monkeypatch):
    from tests.contract.test_sampler_sweep import _run_hierarchical

    chains, _ = _run_hierarchical(method, 1, "diag", monkeypatch)
    assert np.all(np.isfinite(chains[0]))
