# SPDX-License-Identifier: BSD-3-Clause
"""Regression coverage for #3643: swallowed errors in prior_predictive and catalog_summary."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import ClassVar

import jax.numpy as jnp
import pytest

from tengri.forward.convenience import catalog_summary, prior_predictive

pytestmark = pytest.mark.regression_bug


class _FailingPredictiveModel:
    filter_waves = jnp.array([1.0])
    spec = SimpleNamespace(sample_batch=lambda key, n: {"x": jnp.zeros(n)})

    def predict_sfh(self, params):
        return jnp.ones(1)

    def predict_photometry(self, params):
        raise ValueError("refused fixed parameter")


class _BrokenPosterior:
    samples = None
    params: ClassVar[dict[str, float]] = {"x": 1.0}
    diagnostics: ClassVar[dict[str, float]] = {}
    _model = object()

    @property
    def derived(self):
        raise RuntimeError("precompute range exceeded")


def test_prior_predictive_propagates_photometry_error():
    """#3643: a photometry failure must not be represented as missing filters."""
    with pytest.raises(ValueError, match="refused fixed parameter"):
        prior_predictive(_FailingPredictiveModel(), n=1, chunk_size=1)


def test_catalog_summary_warns_when_derived_values_fail():
    """#3643: omitted derived values identify the affected galaxy in a warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = catalog_summary([_BrokenPosterior()])
    assert any("galaxy 0" in str(item.message) for item in caught)
    assert "x_p50" in summary
