# SPDX-License-Identifier: BSD-3-Clause
"""#2265: every ``DEFAULT_*`` constant the AGN parameter module exports reads its declaration.

A constant is a name for a declared default, so it must equal the declaration it names.
``tools/check_literal_param_defaults.py`` checks that call sites read such a name rather
than a numeral; this file checks the names themselves.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from tengri.components.agn import _params
from tengri.protocols.component import declared_default

pytestmark = pytest.mark.contract


#: Marks a constant read off the opening-angle table rather than a declaration.
_OPENING_PREFIX = "opening-angle table:"


def _constant_declarations() -> dict[str, str | None]:
    """Every module-level ``DEFAULT_*`` assignment -> the declared name it reads, or ``None``.

    Every assignment is kept, whatever its shape, so a constant edited into an expression
    (not a bare ``declared_default(...)`` call) is still tested and fails by name.
    """
    tree = ast.parse(Path(_params.__file__).read_text())
    found: dict[str, str | None] = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target = node.targets[0]
        if not (isinstance(target, ast.Name) and target.id.startswith("DEFAULT_")):
            continue
        found[target.id] = None
        for sub in ast.walk(node.value):
            # An opening-angle default is owned by the opening-angle table (D16).
            if isinstance(sub, ast.Name) and sub.id == "HIDDEN_MASK_THETA_DEFAULT":
                found[target.id] = f"{_OPENING_PREFIX}hidden"
                break
            if (
                isinstance(sub, ast.Subscript)
                and getattr(sub.value, "id", None) == "OPENING_ANGLE"
                and isinstance(sub.slice, ast.Constant)
            ):
                found[target.id] = f"{_OPENING_PREFIX}{sub.slice.value}"
                break
            if (
                isinstance(sub, ast.Call)
                and getattr(sub.func, "id", None) == "declared_default"
                and len(sub.args) == 2
                and isinstance(sub.args[1], ast.Constant)
                and isinstance(sub.args[1].value, str)
            ):
                found[target.id] = sub.args[1].value
                break
    return found


_DECLARATIONS = _constant_declarations()

#: Constants defined as a function of their declared default rather than equal to it:
#: the internal cos i is the cosine of the public viewing angle agn_inc_deg (D16).
_DERIVED = {"DEFAULT_AGN_COS_INC": lambda deg: math.cos(math.radians(deg))}


def test_every_exported_default_constant_is_declared_by_declared_default():
    exported = {name for name in _params.__all__ if name.startswith("DEFAULT_")}
    assert exported == set(_DECLARATIONS)


def _opening_table_default(source: str) -> float:
    """The internal default the opening-angle table gives one torus (or the hidden mask)."""
    from tengri.parameters.opening_angle import HIDDEN_MASK_THETA_DEFAULT, OPENING_ANGLE

    key = source.removeprefix(_OPENING_PREFIX)
    if key == "hidden":
        return HIDDEN_MASK_THETA_DEFAULT
    spec = OPENING_ANGLE[key]
    return spec.to_internal(spec.default)


@pytest.mark.parametrize("constant", sorted(_DECLARATIONS))
def test_default_constant_equals_its_declaration(constant):
    declared_name = _DECLARATIONS[constant]
    assert declared_name is not None, f"{constant} is not a declared_default(...) read"
    if declared_name.startswith(_OPENING_PREFIX):
        assert getattr(_params, constant) == _opening_table_default(declared_name)
        return
    derive = _DERIVED.get(constant, lambda value: value)
    assert getattr(_params, constant) == derive(declared_default(_params.PARAMS, declared_name))
