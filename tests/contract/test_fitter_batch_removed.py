# SPDX-License-Identifier: BSD-3-Clause
"""The removed single-galaxy fitter batch method points users to CatalogFitter."""

import pytest

from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.contract


def test_fitter_has_no_fit_batch_method():
    assert hasattr(Fitter, "fit_batch") is False
    with pytest.raises(AttributeError):
        (lambda: Fitter.fit_batch)()
