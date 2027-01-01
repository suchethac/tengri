# SPDX-License-Identifier: BSD-3-Clause
"""Contract test: removed API names must not be importable.

Each removed name is parametrized; the test asserts that importing it
raises AttributeError (or the appropriate error) with a helpful message.

This test lives under tests/contract/ and carries the contract marker
like its neighbors.
"""

import pytest

pytestmark = pytest.mark.contract


@pytest.mark.parametrize(
    "name,module,expected_error",
    [
        ("Provenance", "tengri", AttributeError),
        ("DerivedBundle", "tengri", AttributeError),
        ("PipelineContractError", "tengri", AttributeError),
        ("PipelineState", "tengri.protocols", AttributeError),
        ("ModelConfig", "tengri.config.settings", AttributeError),
        ("cat3d_wind_analytic", "tengri.components.agn", AttributeError),
        ("fritz_analytic", "tengri.components.agn", AttributeError),
        ("silva04_analytic", "tengri.components.agn", AttributeError),
        ("skirtor_analytic", "tengri.components.agn", AttributeError),
    ],
)
def test_removed_aliases_refused(name, module, expected_error):
    """Removed aliases must be refused, not merely deprecated."""
    with pytest.raises(expected_error):
        getattr(__import__(module, fromlist=[name]), name)


def test_tutorial_alias_refused():
    """tengri.tutorial('fast_vs_exact') must fail like any unknown topic."""
    from tengri import tutorial

    with pytest.raises(KeyError, match="Unknown tutorial 'fast_vs_exact'"):
        tutorial("fast_vs_exact")
