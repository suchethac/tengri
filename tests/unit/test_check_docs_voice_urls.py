# SPDX-License-Identifier: BSD-3-Clause
"""Regression tests for URL handling in the documentation voice guard."""

import importlib.util
import sys
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "check_docs_voice.py"
_spec = importlib.util.spec_from_file_location("check_docs_voice", _TOOL)
mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mod
_spec.loader.exec_module(mod)


@pytest.mark.parametrize(
    "url",
    [
        "See https://doi.org/10.1088/0004-637X/784/1/83",
        "https://doi.org/10.1111/j.1365-2966.2011.19775.x",
    ],
)
def test_doi_hyphen_is_not_a_range(url):
    assert mod._check_notation_canon(url) == []


@pytest.mark.parametrize(
    "url",
    [
        "See https://doi.org/10.1088/0004-637X/784/1/83",
        "https://doi.org/10.1111/j.1365-2966.2011.19775.x",
    ],
)
def test_fixer_leaves_links_alone(url):
    assert mod._fix_notation_canon(url) == url


def test_range_beside_a_link_is_still_flagged():
    text = "the 16-84% interval, https://doi.org/10.1088/0004-637X/784/1/83"
    assert mod._check_notation_canon(text)
    assert mod._fix_notation_canon(text) == (
        "the 16–84% interval, https://doi.org/10.1088/0004-637X/784/1/83"
    )
