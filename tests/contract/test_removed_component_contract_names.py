# SPDX-License-Identifier: BSD-3-Clause
"""A component that still uses a removed contract-method name is refused, never ignored."""

import pytest

from tengri.forward.orchestrator import validate_pipeline
from tengri.protocols import ComponentIOError

pytestmark = pytest.mark.contract


@pytest.mark.parametrize(
    ("removed", "name"),
    [
        ("publishes", "outputs"),
        ("requires", "inputs"),
        ("requires_optional", "optional_inputs"),
    ],
)
def test_removed_contract_method_names_its_replacement(removed, name):
    old = type("OldComponent", (), {removed: lambda self: ()})()
    with pytest.raises(ComponentIOError, match=rf"{removed}\(\).*renamed to {name}\(\)"):
        validate_pipeline([old])
    validate_pipeline([type("NewComponent", (), {name: lambda self: ()})()])
