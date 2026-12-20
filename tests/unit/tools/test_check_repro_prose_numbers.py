# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``tools/check_repro_prose_numbers.py``.

Guards both polarities: a stale prose quote must be reported, and numbers
that are printed (exactly or to the quoted rounding) must not be. The tests
use synthetic notebooks so the verdict depends on the detector and not on
whatever the committed pages happen to contain today.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[3] / "tools" / "check_repro_prose_numbers.py"
_spec = importlib.util.spec_from_file_location("check_repro_prose_numbers", _TOOL)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

pytestmark = pytest.mark.contract


def _write_notebook(tmp_path: Path, markdown: str, output: str) -> Path:
    """Write a minimal notebook with one markdown cell and one code output."""
    cells = [
        {
            "cell_type": "markdown",
            "source": [markdown],
            "metadata": {},
        },
        {
            "cell_type": "code",
            "source": ["print('" + output + "')"],
            "metadata": {},
            "execution_count": 1,
            "outputs": [{"output_type": "stream", "name": "stdout", "text": [output]}],
        },
    ]
    path = tmp_path / "01_demo.ipynb"
    path.write_text(json.dumps({"cells": cells, "metadata": {}}), encoding="utf-8")
    return path


def test_stale_quote_is_reported(tmp_path):
    """A ratio absent from every output is a violation."""
    path = _write_notebook(tmp_path, "the measured ratio is 9.8765×\n", "ratio 1.2345")
    assert [v["number"] for v in mod.check_notebook(path, "demo")] == ["9.8765"]


def test_exact_quote_passes(tmp_path):
    """The same digit string in an output clears the quote."""
    path = _write_notebook(tmp_path, "the measured ratio is 1.2345×\n", "ratio 1.2345")
    assert mod.check_notebook(path, "demo") == []


def test_rounded_quote_passes(tmp_path):
    """An output rounded to the quote's precision clears the quote."""
    path = _write_notebook(tmp_path, "the measured ratio is 1.234×\n", "ratio 1.2345")
    assert mod.check_notebook(path, "demo") == []


def test_range_quotes_both_ends(tmp_path):
    """A range ending in one multiplication sign quotes both endpoints."""
    path = _write_notebook(tmp_path, "the span is 0.9–1.1×\n", "ratio 1.1")
    assert [v["number"] for v in mod.check_notebook(path, "demo")] == ["0.9"]


def test_allowlisted_number_passes(tmp_path, monkeypatch):
    """A number that is a setting rather than an output can be allowlisted."""
    path = _write_notebook(tmp_path, "the fixed setting is 9.8765×\n", "ratio 1.2345")
    monkeypatch.setitem(mod.ALLOWLIST, "demo", {"9.8765"})
    assert mod.check_notebook(path, "demo") == []
