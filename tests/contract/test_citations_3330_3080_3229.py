# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for the citation fixes in #3330, #3080 and #3229.

#3330: Lopez+24 (adaf_lopez2024 disc / lopez24 X-ray corona) cites A&A 692, A209,
doi 10.1051/0004-6361/202450510, arXiv:2404.16938 everywhere in src/.
#3080: the conroy2010 dust law cites Conroy, Schiminovich & Blanton 2010,
ApJ 718, 184 -- not Conroy, White & Gunn 2010, ApJ 708, 58.
#3229: the smc headline label reads "SMC (Pei 1992)" and smc/lmc resolve to Pei 1992,
not Gordon et al. 2003.

Citation strings are read from the live registries, not from file text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tengri.citations.registry import REGISTRY
from tengri.components.agn.blocks._protocol import AGN_BLOCK_META
from tengri.components.dust.laws._registry import DUST_LAWS

pytestmark = pytest.mark.contract

SRC = Path(__file__).resolve().parent.parent.parent / "src"


def _src_texts() -> dict[Path, str]:
    return {path: path.read_text(encoding="utf-8") for path in sorted(SRC.rglob("*.py"))}


def test_no_src_file_cites_the_wrong_lopez_volume() -> None:
    """#3330: no "691, A163" (the fabricated Lopez+24 volume/page) anywhere in src/."""
    for path, text in _src_texts().items():
        assert "691, A163" not in text, f"{path} still cites the wrong Lopez+24 volume/page"


def test_no_src_file_cites_conroy_white_gunn_for_conroy2010() -> None:
    """#3080: a file that names conroy2010 must not also carry ApJ 708, 58."""
    for path, text in _src_texts().items():
        if "conroy2010" in text:
            assert "708, 58" not in text, (
                f"{path} still cites Conroy, White & Gunn 2010 next to conroy2010"
            )


def test_no_src_file_labels_smc_gordon2003() -> None:
    """#3229: the smc headline label is "SMC (Pei 1992)", not "SMC (Gordon+2003)"."""
    for path, text in _src_texts().items():
        assert "SMC (Gordon+2003)" not in text, f"{path} still labels the smc law Gordon+2003"
    registry = (SRC / "tengri" / "components" / "dust" / "laws" / "_registry.py").read_text(
        encoding="utf-8"
    )
    assert "SMC (Pei 1992)" in registry


def test_conroy2010_registry_citation_contains_volume_718() -> None:
    """#3080: the live conroy2010 law citation names ApJ 718, 184."""
    assert "718" in DUST_LAWS["conroy2010"].citation, DUST_LAWS["conroy2010"].citation


def test_sm_registry_citation_names_pei() -> None:
    """#3229: the live smc law citation names Pei 1992."""
    assert "Pei" in DUST_LAWS["smc"].citation, DUST_LAWS["smc"].citation


def test_adaf_lopez2024_block_citation_contains_volume_692() -> None:
    """#3330: the live adaf_lopez2024 block citation names A&A 692, A209."""
    assert "692" in AGN_BLOCK_META[("disc", "adaf_lopez2024")]["citation"]


def test_lopez2024_is_in_the_live_bib_registry() -> None:
    """#3330: the Lopez+24 paper has a curated references.bib entry."""
    cit = REGISTRY["lopez2024"]
    assert "10.1051/0004-6361/202450510" in cit.doi
    assert "2404.16938" in (cit.arxiv or "")
