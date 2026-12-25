# SPDX-License-Identifier: BSD-3-Clause
"""Contract: the emission-line treatment is set on the observation, not on the fitter."""

import inspect
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from tengri import Fitter, LineTreatment, Observation, Spectroscopy
from tengri.inference.data_term import DataTermOptions, resolve_data_term_options

pytestmark = pytest.mark.contract


@pytest.mark.parametrize("name", ["eline_marginalize", "eline_prior_type"])
def test_fitter_takes_no_line_argument(name):
    assert name not in inspect.signature(Fitter.__init__).parameters


@pytest.mark.parametrize(
    ("treatment", "marginalize", "prior_type"),
    [
        (LineTreatment(mode="marginalized", prior_type="model"), True, "model"),
        (LineTreatment(mode="marginalized"), True, "flat"),
        (LineTreatment(), False, "flat"),
    ],
)
def test_the_data_term_reads_the_observation(treatment, marginalize, prior_type):
    obs = Observation(
        spectroscopy=Spectroscopy(wave_obs=jnp.linspace(4800.0, 6800.0, 200), resolution=2000.0),
        line_treatment=treatment,
    )
    resolved = resolve_data_term_options(
        SimpleNamespace(observation=obs), DataTermOptions(data_type="spectroscopy")
    )
    assert resolved.options.eline_marginalize is marginalize
    assert resolved.options.eline_prior_type == prior_type
