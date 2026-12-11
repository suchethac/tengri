# SPDX-License-Identifier: BSD-3-Clause
"""Docstring examples in touched modules import names that exist (#3452).

Also guards the removed-API stand-in: doctest collection of the package must
not raise, and probing a stand-in for ``__wrapped__`` must raise AttributeError
(not ImportError), since ``inspect`` and ``doctest`` probe dunders.
"""

from __future__ import annotations

import ast
import doctest
import importlib
import json
import os
import subprocess
import sys

import pytest

import tengri

pytestmark = pytest.mark.contract

TOUCHED_MODULES = (
    "tengri.analysis.mock",
    "tengri.profiling",
    "tengri.cosmology",
    "tengri.units",
    "tengri.observation.noise",
    "tengri.observation.observables",
    "tengri.config.settings",
    "tengri._data_setup",
    "tengri.components.agn.blocks._protocol",
    "tengri.inference.catalog",
    "tengri.citations.bibliography",
    "tengri.parameters.parameters",
    "tengri.components.stellar.sps.dsps_wrapper",
)


def _resolves(module_name: str, name: str) -> bool:
    module = importlib.import_module(module_name)
    if hasattr(module, name):
        return True
    try:
        importlib.import_module(f"{module_name}.{name}")
    except ImportError:
        return False
    return True


def _broken_tengri_imports(module_name: str) -> list[str]:
    broken = []
    module = importlib.import_module(module_name)
    for test in doctest.DocTestFinder().find(module):
        for example in test.examples:
            try:
                tree = ast.parse(example.source)
            except SyntaxError:
                continue  # fragments are checked by the doctest runner, not here
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.module:
                    continue
                if node.module.split(".")[0] != "tengri":
                    continue
                for alias in node.names:
                    if not _resolves(node.module, alias.name):
                        broken.append(f"{test.name}: from {node.module} import {alias.name}")
    return broken


@pytest.mark.parametrize("module_name", TOUCHED_MODULES)
def test_docstring_tengri_imports_resolve(module_name):
    assert _broken_tengri_imports(module_name) == []


#: Runs one module's docstring examples in a fresh interpreter, then prints the AGN block
#: names the run added to ``AGN_BLOCKS`` (a JSON list) and the failure count. An example may
#: mutate process-wide state, so the registry is compared before and after within the run.
_RUN_DOCTESTS = """
import doctest, importlib, json, sys
from tengri.components.agn.blocks._protocol import AGN_BLOCKS

def _block_names():
    return {(cat, name) for cat, blocks in AGN_BLOCKS.items() for name in blocks}

before = _block_names()
module = importlib.import_module(sys.argv[1])
runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
for test in doctest.DocTestFinder().find(module):
    runner.run(test, out=lambda _text: None)
print(json.dumps(sorted(f"{cat}/{name}" for cat, name in _block_names() - before)))
print(runner.failures)
"""

#: Blocks each module's examples are meant to register. ``register_agn_block``'s example in
#: ``_protocol`` registers ``torus/example_torus`` on purpose; any other added block is a leak.
_EXPECTED_BLOCK_LEAKS = {"tengri.components.agn.blocks._protocol": ["torus/example_torus"]}


@pytest.mark.parametrize("module_name", TOUCHED_MODULES)
def test_docstring_examples_pass(module_name):
    from tengri.components.agn.blocks._protocol import AGN_BLOCKS

    before = {cat: set(blocks) for cat, blocks in AGN_BLOCKS.items()}
    out = subprocess.run(
        [sys.executable, "-c", _RUN_DOCTESTS, module_name],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    # #3452: run in-process, the torus example leaked into AGN_BLOCKS of later tests.
    after = {cat: set(blocks) for cat, blocks in AGN_BLOCKS.items()}
    assert after == before, f"{module_name}: this process's AGN_BLOCKS changed (#3452 leak)"
    assert out.returncode == 0, f"{module_name}: doctest runner crashed\n{out.stderr[-2000:]}"
    lines = out.stdout.strip().splitlines()
    failures = int(lines[-1])
    assert failures == 0, f"{failures} failing docstring example(s) in {module_name}"
    leaked = json.loads(lines[-2])
    expected = _EXPECTED_BLOCK_LEAKS.get(module_name, [])
    assert leaked == expected, f"{module_name}: AGN_BLOCKS changed by the examples: {leaked}"


def test_package_doctest_collection_does_not_raise():
    doctest.DocTestFinder().find(tengri)


def test_removed_api_standin_probe_for_wrapped_is_attribute_error():
    with pytest.raises(AttributeError):
        _ = tengri.KernelStrategy.__wrapped__
