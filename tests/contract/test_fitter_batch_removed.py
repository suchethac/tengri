# SPDX-License-Identifier: BSD-3-Clause
"""The removed single-galaxy fitter batch method points users to CatalogFitter."""

import pytest

from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.contract


def test_fit_batch_is_removed_everywhere():
    import tengri
    from tengri import SEDModel
    from tengri.forward import convenience

    assert hasattr(Fitter, "fit_batch") is False
    assert hasattr(SEDModel, "fit_batch") is False
    assert hasattr(tengri, "fit_batch") is False
    assert hasattr(convenience, "fit_batch") is False

    with pytest.raises(AttributeError):
        (lambda: Fitter.fit_batch)()
