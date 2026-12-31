# SPDX-License-Identifier: BSD-3-Clause
"""The sdist ships every package-data file that MANIFEST.in globally excludes.

MANIFEST.in ``global-exclude``s ``*.h5`` and ``*.npz``, so each package-data
entry with one of those suffixes needs its own ``include`` line in MANIFEST.in,
or the wheel built from the sdist lacks the file.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract

ROOT = Path(__file__).parents[2]


def test_excluded_package_data_is_re_included_in_manifest():
    manifest = (ROOT / "MANIFEST.in").read_text()
    lines = manifest.splitlines()
    excluded = re.findall(r"^global-exclude \*\.(\S+)$", manifest, re.MULTILINE)
    with (ROOT / "pyproject.toml").open("rb") as f:
        package_data = tomllib.load(f)["tool"]["setuptools"]["package-data"]

    checked = 0
    missing = []
    for package, patterns in package_data.items():
        for pattern in patterns:
            if not any(pattern.endswith("." + ext) for ext in excluded):
                continue
            checked += 1
            line = f"include src/{package.replace('.', '/')}/{pattern}"
            if line not in lines:
                missing.append(line)

    assert not missing, "MANIFEST.in lacks these re-include lines:\n" + "\n".join(missing)
    assert checked >= 3, f"only {checked} excluded package-data entries were checked"
