# SPDX-License-Identifier: BSD-3-Clause
"""An SSP library is always named by the caller: no call picks a grid silently (#4720)."""

import pytest

import tengri
from tengri import _data_setup
from tengri.config.exceptions import ParameterError

pytestmark = pytest.mark.contract


@pytest.mark.parametrize(
    "call",
    [
        lambda: tengri.load_ssp(),
        lambda: tengri.load_ssp(None),
        lambda: tengri.load_ssp(download=True),
        lambda: tengri.download_ssp(),
        lambda: tengri.download_ssp(None),
    ],
    ids=["load", "load_none", "load_download", "download", "download_none"],
)
def test_unnamed_grid_raises_before_any_fetch(call, monkeypatch):
    def no_fetch(*args, **kwargs):
        pytest.fail("an unnamed call reached the download")

    monkeypatch.setattr(_data_setup, "_fetch_ssp_file", no_fetch)
    with pytest.raises(ParameterError) as err:
        call()
    message = str(err.value)
    assert "mist_c3k_hr_chabrier_wNE" in message
    assert "list_known_ssps" in message


def test_every_grid_the_message_names_is_in_the_catalog():
    assert set(_data_setup._SSP_NAME_EXAMPLES) <= set(tengri.list_known_ssps().names())
