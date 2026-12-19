# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for issue #2361, scoped to the surviving NUTS backend."""

import pytest

pytestmark = pytest.mark.regression_bug


def test_nuts_short_doc_no_pmapped_claims():
    """Assert mcmc_nuts's short_doc does not falsely claim pmapped chains."""
    from tengri.inference._backend_registry import get_backend

    short_doc = get_backend("mcmc_nuts").short_doc
    assert "pmapped chains by default" not in short_doc
