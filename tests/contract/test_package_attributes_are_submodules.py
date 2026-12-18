# SPDX-License-Identifier: BSD-3-Clause
"""No package attribute may shadow its own submodule.

``getattr(parent, leaf)`` must be ``sys.modules[parent.leaf]`` for every
submodule, so that ``import parent.leaf as x`` resolves by attribute lookup
to the real module. A re-exported function or instance bound over the
subpackage name breaks every dotted import into that subpackage.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys

import pytest

import tengri

pytestmark = pytest.mark.contract


def _iter_submodules(top):
    """Yield (parent_module, leaf_name, full_name) for each submodule of top."""
    prefix = top.__name__ + "."
    for info in pkgutil.walk_packages(top.__path__, prefix=prefix):
        full = info.name
        parent_name, _, leaf = full.rpartition(".")
        parent = importlib.import_module(parent_name)
        yield parent, leaf, full


@pytest.mark.contract
def test_package_attributes_are_submodules():
    bad = []
    for parent, leaf, full in _iter_submodules(tengri):
        if hasattr(parent, leaf):
            real = sys.modules[full]
            if getattr(parent, leaf) is not real:
                bad.append(full)
    bad.sort()
    assert not bad, "package attribute shadows its submodule: " + ", ".join(bad)
