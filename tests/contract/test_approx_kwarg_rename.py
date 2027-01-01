# SPDX-License-Identifier: BSD-3-Clause
"""The call-time precompute flag is spelled ``approx=``; ``fast=`` is removed.

Until 2026-08 the runtime flag was ``fast=`` while the object it selects is
installed as ``SEDModel.build(..., approx=WavePrecomp(...))`` — one mechanism
under two names. The old spelling was removed before v0.1.0; every surface now
rejects it with a plain ``TypeError`` from Python's keyword binding.
"""

from __future__ import annotations

import inspect

import pytest

from tengri.forward.prediction import Prediction
from tengri.forward.sed_model import SEDModel
from tengri.inference.posterior import Posterior

pytestmark = pytest.mark.contract


# Every surface that takes the call-time precompute flag, and the class it
# lives on. Adding a surface without adding it here is the failure mode this
# list exists to catch.
FLAG_SURFACES = [
    (Prediction, "photometry"),
    (Prediction, "magnitudes"),
    (Prediction, "spectrum"),
    (Posterior, "observables"),
    (Posterior, "spectra"),
    (SEDModel, "predict_spectral_indices"),
    (SEDModel, "measure_line_fluxes"),
]


@pytest.mark.parametrize(
    ("cls", "method"), FLAG_SURFACES, ids=[f"{c.__name__}.{m}" for c, m in FLAG_SURFACES]
)
def test_surface_takes_approx_with_dropped_fast(cls, method):
    """``approx`` remains, defaults to exact, and ``fast`` is gone."""
    sig = inspect.signature(getattr(cls, method))
    assert "approx" in sig.parameters, f"{cls.__name__}.{method} lost `approx=`"
    assert "fast" not in sig.parameters, (
        f"{cls.__name__}.{method} still accepts the removed `fast=` spelling"
    )
    assert sig.parameters["approx"].default is False, "the default must be the exact path"
