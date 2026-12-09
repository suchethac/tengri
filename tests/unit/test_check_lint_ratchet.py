# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the pyright baseline write guard in tools/check_lint_ratchet.py."""

import importlib.util
import pathlib
import sys

import pytest

_TOOL = pathlib.Path(__file__).resolve().parents[2] / "tools" / "check_lint_ratchet.py"
_SPEC = importlib.util.spec_from_file_location("check_lint_ratchet", _TOOL)
assert _SPEC is not None and _SPEC.loader is not None
ratchet = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ratchet)

_A = ("pyright", "a.py")
_B = ("pyright", "b.py")


@pytest.mark.parametrize(
    ("platform", "counts", "status"),
    [
        ("darwin", {_A: 1, _B: 3}, 2),  # lowered count
        ("darwin", {_A: 2}, 2),  # dropped line
        ("darwin", {_A: 3, _B: 3}, 0),  # raised count
        ("darwin", {_A: 2, _B: 3, ("pyright", "c.py"): 1}, 0),  # added line
        ("linux", {_A: 1}, 0),  # Linux may lower and drop
    ],
)
def test_pyright_baseline_write_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    platform: str,
    counts: dict,
    status: int,
) -> None:
    path = tmp_path / "baseline.txt"
    path.write_text(ratchet._format_pyright_baseline({_A: 2, _B: 3}))
    monkeypatch.setattr(sys, "platform", platform)
    assert ratchet._write_pyright_baseline(counts, path) == status
    assert (path.read_text() == ratchet._format_pyright_baseline(counts)) == (status == 0)
