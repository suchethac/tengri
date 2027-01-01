# SPDX-License-Identifier: BSD-3-Clause
"""The published AGN backend table lists every registered backend under its node."""

import re
from pathlib import Path

import pytest

from tengri import builders

pytestmark = pytest.mark.contract

PAGE = Path(__file__).resolve().parents[2] / "docs" / "model_reference" / "agn.md"
NODES = {
    "disc": "Disc",
    "torus": "Torus",
    "nlr": "NLR",
    "blr": "BLR",
    "feii": "Fe II, Balmer",
    "atten": "Attenuation",
}


def _rows_by_node(text):
    """Backend names per node; a blank first cell continues the node above."""
    table = text.split("(tab-agn-backends)=", 1)[1].split("\n: ", 1)[0]
    rows, node = {}, None
    for line in table.splitlines():
        match = re.match(r"\|([^|]*)\|\s*`([^`]+)`\s*\|", line)
        if match:
            node = match[1].replace("\u00a0", " ").strip() or node
            rows.setdefault(node, []).append(match[2])
    return rows


@pytest.mark.parametrize("axis", builders.agn.available_axes())
def test_backend_table_matches_registry(axis):
    listed = _rows_by_node(PAGE.read_text(encoding="utf-8"))[NODES[axis]]
    registered = set(builders.agn.available_axes()[axis]) - {"none"}
    assert sorted(listed) == sorted(registered)
