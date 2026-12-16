# SPDX-License-Identifier: BSD-3-Clause
"""#3742: catalog line errors obey the same final-array validity rule as bands."""

from types import SimpleNamespace

import numpy as np
import pytest

from tengri.inference.catalog_ingest import ingest_catalog

pytestmark = pytest.mark.regression_bug


@pytest.mark.parametrize("error", [0.0, -0.1])
def test_present_line_with_non_positive_error_refuses_under_error_policy(error):
    """A present line needs positive uncertainty, matching the band ingestion contract."""
    with pytest.raises(ValueError, match="Non-positive error with finite flux"):
        _ingest(error, missing="error")


@pytest.mark.parametrize("error", [0.0, -0.1])
def test_present_line_with_non_positive_error_is_zeroed_under_mask_policy(error):
    """Masking a line with invalid uncertainty stores the absent zero representation."""
    result = _ingest(error, missing="mask")

    np.testing.assert_array_equal(result.line_flux_obs, [[0.0]])
    np.testing.assert_array_equal(result.line_flux_err, [[0.0]])


def _ingest(line_error, *, missing):
    return ingest_catalog(
        {"g": [1.0], "g_err": [0.1], "line": [2.0], "line_err": [line_error]},
        photometry=SimpleNamespace(names=("g",), n_filters=1),
        flux_unit="cgs_fnu",
        line_cols=["line"],
        line_err_cols=["line_err"],
        missing=missing,
    )
