# SPDX-License-Identifier: BSD-3-Clause
r"""Regression: the retired ``line_precompute`` module stays retired (#3627).

The module was never wired into the forward (its own docstring said so) and its
SFH-independence claim no longer holds under the per-age Cue default (#3573).
The one private helper the live grid builders imported from it,
``_log10_four_pi_dl2``, moved into ``nebular_grid_precompute`` on top of
``tengri.utils.scale.log10_four_pi_dl2``; these tests pin that the move kept
the value and that nothing imports the deleted module again.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular import nebular_grid_per_age, nebular_grid_precompute
from tengri.cosmology import luminosity_distance
from tengri.utils.scale import log10_four_pi_dl2

pytestmark = pytest.mark.regression_bug

_SRC = pathlib.Path(__file__).resolve().parents[3] / "src" / "tengri"


def test_line_precompute_module_is_gone():
    assert importlib.util.find_spec("tengri.components.nebular.line_precompute") is None


def test_no_src_module_imports_line_precompute():
    offenders = []
    for path in sorted(_SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                hits = [node.module or ""]
            elif isinstance(node, ast.Import):
                hits = [alias.name for alias in node.names]
            else:
                continue
            if any(name.rsplit(".", 1)[-1] == "line_precompute" for name in hits):
                offenders.append(f"{path.relative_to(_SRC)}:{node.lineno}")
    assert not offenders, f"src/ still imports the retired module: {offenders}"


@pytest.mark.parametrize("z", [0.01, 0.1, 1.0, 3.0])
def test_relocated_divisor_helper_keeps_its_value(z):
    got = nebular_grid_precompute._log10_four_pi_dl2(z)
    want = log10_four_pi_dl2(jnp.asarray(luminosity_distance(jnp.asarray(z))).reshape(()))
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12)


def test_per_age_shares_the_relocated_helper():
    assert nebular_grid_per_age._log10_four_pi_dl2 is nebular_grid_precompute._log10_four_pi_dl2
