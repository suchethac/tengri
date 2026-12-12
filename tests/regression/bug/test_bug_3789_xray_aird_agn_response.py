# SPDX-License-Identifier: BSD-3-Clause
"""Issue #3789: ``xray_aird`` reads an AGN UV luminosity no AGN publishes.

``XRayAirdSEDComponent.predict`` feeds the AGN corona from ``L_2500_30deg``
(the SKIRTOR key). The composable AGN publishes ``L_2500_intrinsic`` instead,
and the ``simple`` X-ray component reads that key first. So with a composable
AGN the corona input is always zero and the AGN never reaches the X-ray band
(measured: ``xray_aird`` component X-ray band unchanged when ``agn_log_lbol``
moves 12.5 -> 13.5; ``simple`` responds).

The test is fix-agnostic. It asserts that every AGN UV luminosity the aird
component reads is one the composable AGN publishes. It passes if the aird
component reads the intrinsic key, or if it stops reading an AGN UV key
(an XRB-only aird). It is xfail until the owner settles which one is intended.
"""

import pytest

from tengri.components.agn.component import AGNSEDComponent
from tengri.components.xray.xray_model import XRayAirdSEDComponent

pytestmark = pytest.mark.regression_bug

#: AGN UV luminosity keys a component can read for the X-ray corona.
_AGN_UV_KEYS = frozenset({"L_2500_intrinsic", "L_2500_30deg"})


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#3789: xray_aird reads L_2500_30deg, which the composable AGN does not "
        "publish (it publishes L_2500_intrinsic). Physics/design choice pending: "
        "wire the intrinsic key, or drop the corona reads from xray_aird."
    ),
)
def test_aird_agn_uv_input_is_published_by_composable_agn():
    """Every AGN UV key xray_aird reads must be one the composable AGN publishes."""
    aird_reads = {k.name for k in XRayAirdSEDComponent().optional_inputs()} & _AGN_UV_KEYS
    agn_publishes = {k.name for k in AGNSEDComponent().outputs()}
    unpublished = aird_reads - agn_publishes
    assert not unpublished, (
        f"xray_aird reads {sorted(unpublished)}, which the composable AGN never "
        f"publishes (it publishes {sorted(agn_publishes & _AGN_UV_KEYS)}); the AGN "
        "corona is therefore always zero."
    )
