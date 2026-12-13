# SPDX-License-Identifier: BSD-3-Clause
"""Every SSPData flux replacement goes through ``with_flux``, which clears the stored slopes."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.contract

_ROOT = Path(__file__).resolve().parents[2]
_BARE = "._replace(" + "ssp_flux="


def test_no_bare_ssp_flux_replace():
    offenders = []
    for folder in ("src", "tests"):
        for path in (_ROOT / folder).rglob("*.py"):
            if path.name == "test_no_bare_ssp_flux_replace.py":
                continue
            if _BARE in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(_ROOT)))
    assert not offenders, f"use with_flux(...) instead of _replace(ssp_flux=...): {offenders}"
