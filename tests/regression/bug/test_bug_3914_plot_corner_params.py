# SPDX-License-Identifier: BSD-3-Clause
"""Explicit corner-plot parameters are the complete requested panel set (#3914).

A parameter list may name scalar posterior samples or posterior properties. Explicit
requests must not acquire default derived panels, and failed requested-property or
truth calculations must remain visible to the caller.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

from tengri.inference.posterior import Posterior

pytestmark = pytest.mark.regression_bug

matplotlib.use("Agg")


class _Model:
    available_properties = ("stellar_mass", "sfr_100myr", "sfr_10myr")

    def __init__(self, property_error=None, truth_error=None):
        self.property_error = property_error
        self.truth_error = truth_error

    def predict_properties(self, params, properties, **kwargs):
        if self.property_error is not None:
            raise self.property_error
        values = {
            "stellar_mass": params["a"] + 10.0,
            "sfr_100myr": params["a"] + 1.0,
            "sfr_10myr": params["a"] + 2.0,
        }
        return {name: values[name] for name in properties}

    def _predict_derived(self, truths):
        if self.truth_error is not None:
            raise self.truth_error
        return {"stellar_mass": 10.0}


def _posterior(model=None):
    post = Posterior(
        samples={"a": np.arange(8.0), "b": np.arange(8.0) + 2.0},
        params={},
        method="mcmc_nuts",
        wall_time_s=0.0,
        diagnostics={},
        _model=model,
    )
    return post


def test_explicit_sample_names_make_exactly_the_requested_grid():
    fig = _posterior(_Model()).plot_corner(params=["a", "b"])
    assert len(fig.axes) == 4
    assert [ax.get_xlabel() for ax in fig.axes if ax.get_xlabel()] == ["a", "b"]


def test_explicit_posterior_property_is_plotted_without_extra_panels():
    fig = _posterior(_Model()).plot_corner(params=["stellar_mass"])
    assert len(fig.axes) == 1
    assert fig.axes[0].get_xlabel() == r"$\log\,M_*$"


def test_requested_property_failure_raises_with_its_name():
    post = _posterior(_Model(property_error=RuntimeError("property calculation broke")))
    with pytest.raises(RuntimeError, match="stellar_mass"):
        post.plot_corner(params=["stellar_mass"])


def test_truth_failure_warns_with_the_property_name():
    with pytest.warns(UserWarning, match="stellar_mass"):
        _posterior(_Model(truth_error=RuntimeError("truth calculation broke"))).plot_corner(
            params=["stellar_mass"], truths={"a": 1.0}
        )


def test_default_parameters_keep_the_three_derived_panels():
    fig = _posterior(_Model()).plot_corner()
    assert len(fig.axes) == 25
    labels = [ax.get_xlabel() for ax in fig.axes]
    assert r"$\log\,M_*$" in labels
    assert r"$\log\,$SFR$_{100}$" in labels
    assert r"$\log\,$SFR$_{10}$" in labels
