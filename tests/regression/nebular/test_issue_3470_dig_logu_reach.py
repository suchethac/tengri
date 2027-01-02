# SPDX-License-Identifier: BSD-3-Clause
"""#3470 item 2: the DIG ionization parameter can leave the backend's table.

The DIG component is evaluated at ``neb_logU + neb_dig_delta_logU``. Each parameter sits inside
its own support, so the one-parameter checks pass, while the sum reaches below the table's
``neb_logU`` axis ([-4, -1] on the CLOUDY grid), where the lookup clips and the gradient is
exactly zero. With ``logU ~ U(-4, -1)`` and ``delta ~ U(-4, 0)`` 62 % of the joint prior lies
below the table (measured 2026-12-21). An explicit configuration is refused at build; the free
defaults warn with that share. Cue holds and flags its own query (#3683) and is exempt.
"""

from __future__ import annotations

import warnings

import pytest

from tengri.components.grid_support import dig_logu_below_fraction
from tengri.config.exceptions import GridSupportWarning, ParameterError
from tengri.parameters import FREE, Fixed, Uniform, parse_groups
from tests._cloudy_grid import write_synthetic_cloudy_grid

pytestmark = pytest.mark.regression_bug


@pytest.fixture(autouse=True, scope="module")
def _cloudy_grid_on_the_data_path(tmp_path_factory):
    """A synthetic CLOUDY grid on the data path, with the real grids' log U hull (-4 to -1).

    The reach check reads the default grid's log U axis ([-4, -1] on every shipped grid), and
    CI has no cloudy_grid_*.h5, so the grid is written here in the real layout.
    """
    data_dir = tmp_path_factory.mktemp("cloudy_data")
    write_synthetic_cloudy_grid(
        data_dir / "cloudy_grid_mist.h5", log_u_axis=(-4.0, -3.0, -2.0, -1.0)
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TENGRI_DATA_DIR", str(data_dir))
        yield


def _build(neb):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = parse_groups(sfh={"type": "dpl"}, neb=neb, redshift=0.1)
    return spec, [w for w in caught if issubclass(w.category, GridSupportWarning)]


def _dig_messages(caught):
    return [str(w.message) for w in caught if "neb_dig_delta_logU" in str(w.message)]


def test_joint_share_below_the_table_is_62_percent():
    share = dig_logu_below_fraction((-4.0, -1.0), (-4.0, 0.0), -4.0)
    assert share == pytest.approx(0.625, abs=2e-3)


def test_explicit_wide_delta_is_refused_on_a_grid_backend():
    neb = {
        "type": "cloudy",
        "dig_frac": Uniform(0.0, 1.0),
        "dig_delta_logU": Uniform(-4.0, 0.0),
        "logU": Uniform(-4.0, -1.0),
    }
    with pytest.raises(ParameterError, match="neb_dig_delta_logU"):
        _build(neb)


def test_free_defaults_warn_with_the_share():
    _, caught = _build({"type": "cloudy", "all_params": FREE, "dig_frac": FREE})
    messages = _dig_messages(caught)
    assert len(messages) == 1
    assert "62%" in messages[0]
    assert "-8" in messages[0]


def test_a_delta_that_stays_in_the_table_is_silent():
    neb = {
        "type": "cloudy",
        "dig_frac": Uniform(0.0, 1.0),
        "dig_delta_logU": Uniform(-1.0, 0.0),
        "logU": Uniform(-3.0, -1.0),
    }
    spec, caught = _build(neb)
    assert _dig_messages(caught) == []
    assert spec._distributions["neb_dig_delta_logU"].bounds == pytest.approx((-1.0, 0.0))


def test_dig_off_is_never_checked():
    neb = {
        "type": "cloudy",
        "dig_frac": Fixed(0.0),
        "dig_delta_logU": Uniform(-4.0, 0.0),
        "logU": Uniform(-4.0, -1.0),
    }
    _, caught = _build(neb)
    assert _dig_messages(caught) == []


def test_cue_is_exempt():
    neb = {
        "type": "cue",
        "ionizing_combine": "per_age",
        "dig_frac": Uniform(0.0, 1.0),
        "dig_delta_logU": Uniform(-4.0, 0.0),
        "logU": Uniform(-4.0, -1.0),
    }
    _, caught = _build(neb)
    assert _dig_messages(caught) == []
