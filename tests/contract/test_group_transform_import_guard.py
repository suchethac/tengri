# SPDX-License-Identifier: BSD-3-Clause
"""Guard: the latent/physical API lives only in group_transforms.py and stellar/sfh/.

No module under src/tengri outside src/tengri/parameters/group_transforms.py and
src/tengri/components/stellar/sfh/ may define or call a function whose name starts
with ``physical_params_from_latents`` or import from a module whose name starts
with ``tengri.components.stellar.sfh._latent_``. On this branch no such modules
exist, so the tree scan passes trivially; a self-test with a synthetic source
string proves the checker can fail.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract

SRC = Path(__file__).resolve().parent.parent.parent / "src" / "tengri"
ALLOWED_RELATIVE = "parameters/group_transforms.py"
ALLOWED_PREFIX = "components/stellar/sfh/"

LATENT_FN_PREFIX = "physical_params_from_latents"
LATENT_IMPORT_PREFIX = "tengri.components.stellar.sfh._latent_"


def _callee_name(node: ast.AST) -> str | None:
    """The bare name of a call target, or None when it cannot be resolved statically."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def find_violations(source: str) -> list[tuple[int, str]]:
    """Flags physical_params_from_latents* defs/calls and _latent_ module imports."""
    flags: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith(LATENT_FN_PREFIX):
                flags.append((node.lineno, f"defines {node.name}"))
        elif isinstance(node, ast.Call):
            name = _callee_name(node.func)
            if name is not None and name.startswith(LATENT_FN_PREFIX):
                flags.append((node.lineno, f"calls {name}"))
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None and node.module.startswith(LATENT_IMPORT_PREFIX):
                flags.append((node.lineno, f"imports from {node.module}"))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(LATENT_IMPORT_PREFIX):
                    flags.append((node.lineno, f"imports {alias.name}"))
    return flags


def scan_tree() -> list[tuple[str, int, str]]:
    """Every violation under src/tengri outside the two allowed locations."""
    violations: list[tuple[str, int, str]] = []
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        if relative == ALLOWED_RELATIVE or relative.startswith(ALLOWED_PREFIX):
            continue
        for lineno, message in find_violations(path.read_text(encoding="utf-8")):
            violations.append((relative, lineno, message))
    return violations


def test_no_latent_api_outside_allowed_modules():
    """Real tree: no violations outside group_transforms.py and stellar/sfh/."""
    assert scan_tree() == [], scan_tree()


def test_guard_reports_synthetic_violations():
    """Self-test: a synthetic forbidden import/call/def is flagged by the checker."""
    source = (
        "from tengri.components.stellar.sfh._latent_secret import helper\n"
        "\n"
        "def physical_params_from_latents(x):\n"
        "    return helper(x)\n"
        "\n"
        "physical_params_from_latents(1)\n"
    )
    messages = {message for _line, message in find_violations(source)}
    assert any(message.startswith("imports from") for message in messages)
    assert any(message.startswith("defines") for message in messages)
    assert any(message.startswith("calls") for message in messages)
