# SPDX-License-Identifier: BSD-3-Clause
"""Reject known incorrect citation DOIs in source metadata."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.contract

WRONG_DOIS = (
    "10.1051/0004-6361:20078829",
    "10.3847/1538-4357/aaf563",
    "10.3847/1538-4357/ac1aa7",
    "10.3847/1538-4357/ac3aca",
    "10.1086/174330",
    "10.1086/174348",
    "10.1086/162686",
    "10.1086/191679",
    "10.1086/320360",
    "10.1086/506270",
    "10.1086/510378",
    "10.1051/0004-6361/201628997",
    "10.1051/0004-6361/202140810",
    "10.1086/130714",
    "10.1051/0004-6361:20053936",
    "10.1007/s11222-013-9409-1",
    "10.1093/mnras/stad3891",
    "10.3847/1538-4357/aad235",
    "10.3847/1538-4357/ac062c",
    "10.1088/0004-637X/745/2/181",
    "10.1086/512090",
)


@pytest.mark.parametrize("doi", WRONG_DOIS)
def test_wrong_doi_is_absent_from_source(doi: str) -> None:
    src = Path(__file__).parents[2] / "src"
    occurrences = [
        str(path.relative_to(src))
        for path in (*src.rglob("*.py"), *src.rglob("*.bib"))
        if doi.casefold() in path.read_text(encoding="utf-8").casefold()
    ]
    assert not occurrences, f"{doi} remains in src/: {occurrences}"
