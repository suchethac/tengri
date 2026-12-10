# SPDX-License-Identifier: BSD-3-Clause
import importlib
import types


def test_grahsp_submodule_import_by_dotted_alias():
    lines = importlib.import_module("tengri.components.agn.grahsp.lines")
    import tengri.components.agn.grahsp.lines as alias

    assert alias is lines


def test_agn_grahsp_attribute_is_the_subpackage():
    import tengri.components.agn.grahsp as grahsp_pkg

    assert isinstance(grahsp_pkg, types.ModuleType)
    assert hasattr(grahsp_pkg, "__path__")
