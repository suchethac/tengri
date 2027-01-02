# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for issue #3162 — build_logprior_fn refuses a stochastic spec.

Bug: build_logprior_fn returned 0.0 silently when fitter.spec.stochastic was
true, dropping the GP-field latent prior (psd_xi) from the physical-space log
prior without any notice. Evidence and nested sampling then targeted the wrong
posterior.

Guard: build_logprior_fn raises ConfigError naming psd_xi for a stochastic
spec, and still builds (zero prior for no free params) for a parametric spec.
"""

from types import SimpleNamespace

import pytest

from tengri import Parameters
from tengri.config.exceptions import ConfigError
from tengri.inference.loss_functions import build_logprior_fn

pytestmark = [pytest.mark.regression_bug]


def _make_fitter(stochastic: bool) -> SimpleNamespace:
    return SimpleNamespace(
        spec=Parameters(stochastic=stochastic, mean_sfh_type=["dpl", "field"]),
        _free_names=[],
        _extra_log_prior=None,
        _bounds={},
    )


def test_stochastic_spec_is_refused():
    """Stochastic spec raises ConfigError naming psd_xi instead of 0.0."""
    fitter = _make_fitter(stochastic=True)
    with pytest.raises(ConfigError, match="psd_xi"):
        build_logprior_fn(fitter)


def test_parametric_spec_still_builds():
    """Parametric spec builds; log prior of no free params is 0.0."""
    fitter = _make_fitter(stochastic=False)
    fn = build_logprior_fn(fitter)
    assert float(fn({})) == 0.0
