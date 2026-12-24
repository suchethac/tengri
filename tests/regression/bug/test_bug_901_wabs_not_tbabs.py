# SPDX-License-Identifier: BSD-3-Clause
"""Regression tests for issue #901: tbabs is actually wabs (Morrison & McCammon 1983).

The function once called tbabs_transmission implements the Morrison & McCammon (1983) wabs
cross-section, not the Wilms+2000 tbabs cross-section. This test ensures
tbabs_transmission has been removed.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.regression_bug


def test_wabs_transmission_importable():
    """wabs_transmission can be imported from xray module."""
    from tengri.components.xray.xray import wabs_transmission

    assert callable(wabs_transmission)


def test_tbabs_transmission_is_removed():
    """The misnamed function is gone from the package and from its module."""
    import tengri.components.xray as package
    import tengri.components.xray.xray as module

    for namespace in (package, module):
        assert hasattr(namespace, "wabs_transmission")
        assert not hasattr(namespace, "tbabs_transmission")


def test_xray_log_nh_registry_description_mentions_wabs():
    """The xray_log_nh parameter description in registry mentions wabs convention."""
    from tengri.components.xray._params import PARAMS

    # Find the xray_log_nh parameter declaration
    xray_log_nh_decl = None
    for param in PARAMS:
        if param.name == "xray_log_nh":
            xray_log_nh_decl = param
            break

    assert xray_log_nh_decl is not None, "xray_log_nh not found in xray PARAMS"

    # Check that the description mentions wabs
    description = xray_log_nh_decl.description
    assert "wabs" in description.lower(), (
        f"xray_log_nh description should mention 'wabs': {description}"
    )
