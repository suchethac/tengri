# SPDX-License-Identifier: BSD-3-Clause
import pytest

from tengri import Parameters


@pytest.mark.regression_bug
def test_parameters_rejects_retired_eline_mode() -> None:
    """Parameters accepts only the legal ELINE_MODES; the retired "fixed" mode raises (#3613)."""
    # "fixed" should now be rejected
    with pytest.raises(ValueError) as excinfo:
        Parameters(eline_mode="fixed", mean_sfh_type=["dpl", "field"])
    assert "marginalized" in str(excinfo.value)

    # "marginalized" should still be accepted
    Parameters(eline_mode="marginalized", mean_sfh_type=["dpl", "field"])
