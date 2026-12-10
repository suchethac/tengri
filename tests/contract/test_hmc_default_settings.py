# SPDX-License-Identifier: BSD-3-Clause
"""The single-fit ``mcmc_hmc`` runner defaults to the measured setting.

Issue #3714: six sampler seeds on the README quick start model (8 free
parameters) gave min ESS 572 to 784 and split R-hat <= 1.005 at
``n_warmup=1000``, ``n_leapfrog_steps=20``, ``n_samples=2000`` on the dense
metric. The old defaults (300 warmup, 10 leapfrog steps) gave min ESS 4 to 183.
The leapfrog count the adaptation rule reads must match the signature, so the
two cannot drift apart.
"""

import inspect

import pytest

from tengri.inference import _registration
from tengri.inference.backends.mcmc.hmc import run_hmc

pytestmark = pytest.mark.contract


def _default(name):
    return inspect.signature(run_hmc).parameters[name].default


def test_hmc_runner_defaults_are_the_measured_setting():
    assert _default("n_warmup") == 1000
    assert _default("n_leapfrog_steps") == 20
    assert _default("n_samples") == 2000
    assert _default("n_chains") == 1
    assert _default("n_burnin") == 100
    assert _default("target_accept_rate") == 0.85
    assert _default("dense_mass_matrix") is None
    assert _default("precondition") is None


def test_adaptation_leapfrog_default_follows_the_runner_signature():
    assert _default("n_leapfrog_steps") == _registration._HMC_DEFAULT_LEAPFROG_STEPS
