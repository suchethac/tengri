# SPDX-License-Identifier: BSD-3-Clause
"""Names a user needs are in a public namespace and in its ``__all__`` (#3547)."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.contract


@pytest.mark.parametrize(
    ("namespace", "name", "defined_in"),
    [
        ("tengri.parameters", "Distribution", "tengri.parameters.priors"),
        ("tengri.units", "L_SUN", "tengri.utils.physics_constants"),
        ("tengri.plot", "sweep_parameter", "tengri.analysis.plotting.sed"),
        ("tengri.observation", "default_line_defs", "tengri.observation.line_measurement"),
        ("tengri.observation", "aperture_fraction", "tengri.observation.fiber_aperture"),
        ("tengri", "Posterior", "tengri.inference.posterior"),
        ("tengri", "load_filter", "tengri.observation.filters"),
    ],
)
def test_name_is_public(namespace, name, defined_in):
    module = importlib.import_module(namespace)
    assert name in module.__all__
    assert getattr(module, name) is getattr(importlib.import_module(defined_in), name)


def test_importing_tengri_does_not_import_matplotlib():
    code = "import sys, tengri; sys.exit('matplotlib' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)
