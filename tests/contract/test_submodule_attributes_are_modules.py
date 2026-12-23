# SPDX-License-Identifier: BSD-3-Clause
"""Every importable tengri submodule remains addressable as its module."""

import importlib
import pkgutil
import sys

import pytest

pytestmark = pytest.mark.contract


def test_submodule_attributes_are_modules():
    """A package attribute naming a child module must refer to that module."""
    import tengri

    for info in pkgutil.walk_packages(tengri.__path__, prefix="tengri."):
        name = info.name
        importlib.import_module(name)
        parent_name, _, leaf = name.rpartition(".")
        parent = importlib.import_module(parent_name)
        assert getattr(parent, leaf) is sys.modules[name], name
