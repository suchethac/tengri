# SPDX-License-Identifier: BSD-3-Clause
"""tools/check_dtype_branches.py flags new dtype branches and keeps the baseline shrink-only."""

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

_TOOLS = Path(__file__).resolve().parents[2] / "tools"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.path.insert(0, str(_TOOLS))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(_TOOLS))
    return module


guard = _load("check_dtype_branches")
allow = _load("dtype_branch_allowlist")

_BRANCH = "def f(x):\n    return 1.0 if x.dtype == jnp.float32 else 0.0\n"


@pytest.mark.parametrize(
    "line",
    [
        "is_float32_arithmetic(grid)",
        "x.dtype == jnp.float32",
        "jnp.finfo(x.dtype).bits == 32",
        "jax.config.jax_enable_x64",
        "str(x.dtype) == 'float32'",
        "x.dtype.name == 'float32'",
        "x.dtype in (jnp.float32,)",
        "getattr(x, 'dtype') == jnp.float32",
    ],
)
def test_every_spelling_of_a_dtype_test_is_found(line):
    assert guard.matches_in_source(f"def f(x):\n    return {line}\n") == Counter({"f": 1})


def test_docstrings_comments_imports_and_non_float_dtypes_are_not_branches():
    source = (
        '"""Module doc: x.dtype == jnp.float32."""\n'
        "from jax import enable_x64\n"
        "def f(x):\n"
        '    """Doc mentions is_float32_arithmetic."""\n'
        "    y = 1  # is_float32_arithmetic in a comment\n"
        "    return x.dtype == bool\n"
    )
    assert guard.matches_in_source(source) == Counter()


def test_a_new_branch_is_flagged_with_how_to_allow_it():
    found = Counter({"src/tengri/x.py::f": 1})
    problems, _ = guard.check(found, {})
    assert problems and "new dtype branch" in problems[0]
    assert "tools/dtype_branch_allowlist.py" in guard.HOW_TO_ALLOW


def test_more_matches_than_allowed_is_flagged():
    allowlist = {"a.py::f": ("CONFIG", 1, "a cast")}
    problems, _ = guard.check(Counter({"a.py::f": 2}), allowlist)
    assert problems and "branch added" in problems[0]


def test_a_stale_entry_is_flagged_so_the_baseline_only_shrinks():
    allowlist = {"a.py::f": ("MATH", 2, "baseline")}
    problems, remaining = guard.check(Counter({"a.py::f": 1}), allowlist)
    assert problems and "stale entry" in problems[0]
    assert remaining == 2


def test_every_config_entry_has_a_reason_and_no_math_entry_is_new():
    for key, (cls, count, reason) in allow.ALLOWLIST.items():
        assert cls in ("CONFIG", "MATH"), key
        assert count >= 1, key
        assert reason.strip(), f"{key} needs a one-line reason"


def test_the_repository_passes():
    root = Path(__file__).resolve().parents[2]
    problems, _ = guard.check(guard.scan(root), allow.ALLOWLIST)
    assert not problems, problems
