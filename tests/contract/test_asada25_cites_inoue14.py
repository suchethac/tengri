# SPDX-License-Identifier: BSD-3-Clause
"""``cite_components`` lists both papers behind the ``asada25`` IGM curve (#4521).

The ``asada25`` curve is the Inoue+2014 mean IGM plus the Asada+2025
proximate-CGM damping wing, so a model that uses it must cite Inoue+2014 as
well as Asada+2025.  The registration's ``citation=`` string is derived from
``IGM_CITATIONS["asada25"]`` (``inoue2014``, ``asada2025``) -- the one source
of truth for which papers the model rests on -- instead of being written as a
third independent copy of the text.
"""

from __future__ import annotations

import pytest

from tengri import FREE, Fixed, Observation, Photometry, SEDModel, cite_components
from tengri.citations import cite
from tengri.citations.associations import IGM_CITATIONS

pytestmark = pytest.mark.contract


def test_asada25_cites_inoue14_as_well_as_asada25(synthetic_ssp_wide):
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=obs,
        sfh={"type": "dpl", "all_params": FREE},
        neb={"type": "none"},
        redshift=Fixed(3.0),
        igm={"type": "asada25"},
    )
    rows = cite_components(model)
    igm_rows = [row for row in rows if row["component"] == "igm"]
    assert igm_rows, f"no igm row in cite_components output: {rows}"
    assert igm_rows[0]["name"] == "asada25", igm_rows[0]
    # Both papers the curve is built on must be named in the citation.
    for key in IGM_CITATIONS["asada25"]:
        assert cite(key).short in igm_rows[0]["citation"], (
            key,
            igm_rows[0]["citation"],
        )
