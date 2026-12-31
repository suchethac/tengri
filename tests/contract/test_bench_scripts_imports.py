# SPDX-License-Identifier: BSD-3-Clause
"""Every name a benchmark script imports from tengri exists, also inside functions (#4550)."""

import ast
import importlib
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract

_SCRIPTS = sorted((Path(__file__).parents[2] / "bench" / "scripts").glob("*.py"))


def _missing_names(path):
    """``module.name`` for each import from tengri in ``path`` that does not resolve."""
    missing = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            wanted = [(a.name, None) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            wanted = [(node.module, a.name) for a in node.names]
        else:
            continue
        for module, name in wanted:
            if module.split(".")[0] != "tengri":
                continue
            try:
                found = importlib.import_module(module)
                if name is not None and not hasattr(found, name):
                    importlib.import_module(f"{module}.{name}")
            except ModuleNotFoundError as exc:
                missing.append(f"line {node.lineno}: {module}.{name} ({exc})")
    return missing


def test_the_scripts_are_found():
    assert _SCRIPTS


@pytest.mark.parametrize("path", _SCRIPTS, ids=lambda p: p.stem)
def test_imports_from_tengri_resolve(path):
    assert not _missing_names(path)


@pytest.mark.parametrize("path", _SCRIPTS, ids=lambda p: p.stem)
def test_no_path_into_bench_data(path):
    """The grids are in ``data/`` at the repository root; ``bench/data`` does not exist."""
    assert not re.search(r'(parents\[1\]|parent\.parent)\s*/\s*"data"', path.read_text())
