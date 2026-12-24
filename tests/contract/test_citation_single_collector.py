# SPDX-License-Identifier: BSD-3-Clause
"""The two citation entry points return one list (issue 4548)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tengri import FREE, Fixed, Observation, Photometry, SEDModel
from tengri.citations import Bibliography, collect_citations
from tengri.citations.associations import (
    AGN_DISC_CITATIONS,
    AGN_TORUS_CITATIONS,
    IGM_CITATIONS,
)
from tengri.citations.collect import _keys_from_live_registry

pytestmark = pytest.mark.contract


def test_both_entry_points_cite_the_agn_and_igm_of_one_model(ssp_data_fsps):
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    model = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=obs,
        sfh={"type": "dpl", "all_params": FREE},
        redshift=Fixed(3.0),
        igm={},
        agn={
            "type": "composable",
            "disc": {"type": "kubota_done"},
            "torus": {"type": "skirtor"},
        },
    )
    spec = model.spec
    assert spec.apply_igm
    expected = {
        *AGN_DISC_CITATIONS[spec.agn_disc_block],
        *AGN_TORUS_CITATIONS[spec.agn_torus_block],
        *IGM_CITATIONS[spec.igm_model],
    }
    assert len(expected) >= 3

    from_bibliography = Bibliography.from_object(model).keys
    assert all(isinstance(key, str) for key in from_bibliography)
    assert set(from_bibliography) == {c.key for c in collect_citations(model)}
    assert expected <= set(from_bibliography)


def test_an_unlisted_shock_model_cites_nothing():
    model = SimpleNamespace(_uses_shock=True, spec=SimpleNamespace(shock_model="not_a_grid"))
    with_shock = _keys_from_live_registry(model)
    model._uses_shock = False
    assert with_shock == _keys_from_live_registry(model)
