# SPDX-License-Identifier: BSD-3-Clause
"""The README quickstart's fit runs on the tables its engagement report names.

The nebular table stopped serving the quickstart fit when the default SSP grid changed
(#3483, 2026-11-16) and no test noticed for 25 days: the fit still ran, at the exact
path's cost (222 M FLOPs per gradient against 32 M the commit before). This file builds
the quickstart from the README's own listing, so there is one copy of it, and asserts
the state of every mechanism ``engagement_reports`` states for the fitter.

The listing is run up to, not including, ``fitter.run(...)``, through the helpers of
``tools/check_build_listings.py``; ``download_ssp()`` is replaced by the path of the
default grid in ``data/``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from tests._data_skip import requires_cue_weights

pytestmark = pytest.mark.contract

README = Path(__file__).resolve().parents[2] / "README.md"
DEFAULT_SSP = "ssp_mist_c3k_hr_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
#: Every decline the quickstart's model records on main (2026-12-11). Four say the recipe
#: has no such component or table (no composable AGN or shock, a nebular backend that is
#: not the CLOUDY grid, a fixed dust-emission shape); ``approx.feature_precomp`` is #3573.
RECORDED_DECLINES = {
    "agn.band_table",
    "approx.feature_precomp",
    "dust_emission.emission_shape_table",
    "nebular.band_table",
    "shock.band_table",
}


def _quickstart_listing() -> str:
    """The one README listing that builds the recipe model and constructs a ``Fitter``."""
    from tools.check_build_listings import listings_in_text

    codes = [
        listing.code
        for listing in listings_in_text(README.read_text(), ".md")
        if "star_forming_photometry" in listing.code and "Fitter(" in listing.code
    ]
    assert len(codes) == 1, f"expected one quickstart listing in README.md, found {len(codes)}"
    return codes[0]


@pytest.fixture(scope="module")
def quickstart_report():
    from tools.check_build_listings import build_prefix

    from tengri._data_setup import find_data
    from tengri.forward.precompute_report import engagement_reports

    ssp_path = find_data(DEFAULT_SSP)
    if ssp_path is None:
        pytest.skip(f"needs the default SSP grid {DEFAULT_SSP}")
    namespace: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # An absolute path survives the helper's join with its own data directory.
        listing = build_prefix(_quickstart_listing(), str(ssp_path))
        exec(compile(listing, "README.md", "exec"), namespace)
    assert "fitter" in namespace, "the README quickstart no longer binds `fitter` before it runs"
    return engagement_reports(namespace["fitter"])[0]


@requires_cue_weights
def test_quickstart_engagement_is_the_recorded_state(quickstart_report):
    """The band tables and recorded declines; the nebular table is the next test.

    The energy-balance field is not asserted: read through a ``Fitter`` it is
    ``never_attempted`` whatever the model does, so an assertion on it could not fail.
    """
    report = quickstart_report
    assert report.dust_band_response.state == "engaged", report.dust_band_response
    assert report.emitter_term_responses == {}, report.emitter_term_responses
    # A new key here is a table that stopped serving the quickstart; a missing one is a
    # table that started to, and the set is then updated with it.
    assert {key for key, _ in report.declines} == RECORDED_DECLINES, report.declines


@requires_cue_weights
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "#3573: on the default grid FeaturePrecomp declines the quickstart (the OIII_5007 "
        "per-photon luminosity departs from the constant-SFR stand-in history, #3526), so "
        "the fit evaluates the nebular lines on the exact path. The change that serves "
        "the quickstart from the table removes this mark."
    ),
)
def test_quickstart_nebular_table_is_engaged(quickstart_report):
    state = quickstart_report.feature_precomp
    assert state.state == "engaged", state
