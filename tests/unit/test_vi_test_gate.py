# SPDX-License-Identifier: BSD-3-Clause
"""VI test exclusion remains consistent across automated pytest entry points."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[2]
_VI_MARKER = (
    "vi: fits or samples with variational inference; excluded from every automated run "
    "until after publication (owner, 2026-12-16), run by hand with -m vi"
)


def test_vi_marker_is_registered_and_default_addopts_exclude_it() -> None:
    config = tomllib.loads((_REPO / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]
    assert _VI_MARKER in config["markers"]
    assert "not vi" in config["addopts"]


def test_automated_workflow_and_splitter_selectors_exclude_vi() -> None:
    paths = [
        *_REPO.joinpath(".github/workflows").glob("*.yml"),
        _REPO / "tools/ci_split_paths.py",
    ]
    selectors = []
    for path in paths:
        for line in path.read_text().splitlines():
            if "-m " not in line or ("pytest" not in line and "addopts=" not in line):
                continue
            for selector in re.findall(r"-m\s+(['\"])(.*?)\1", line):
                expression = selector[1].strip()
                if expression:
                    selectors.append((str(path.relative_to(_REPO)), expression))
    assert selectors
    missing = [(path, expression) for path, expression in selectors if "vi" not in expression]
    assert not missing, f"automated pytest selectors must exclude VI: {missing}"
