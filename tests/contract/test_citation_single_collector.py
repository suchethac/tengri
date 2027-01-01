# SPDX-License-Identifier: BSD-3-Clause
"""The two citation entry points return one list (issue 4548)."""

from __future__ import annotations

import pytest

from tengri import (
    FREE,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    list_agn_blocks,
    list_shock_models,
)
from tengri.citations import Bibliography, cite, collect_citations
from tengri.citations.associations import (
    AGN_DISC_CITATIONS,
    AGN_TORUS_CITATIONS,
    IGM_CITATIONS,
    SHOCK_CITATIONS,
)

pytestmark = pytest.mark.contract


def _menu(category):
    if category == "shock":
        return list_shock_models()
    return [row for row in list_agn_blocks() if row["category"] == category]


@pytest.mark.parametrize(
    ("category", "table"),
    [("disc", AGN_DISC_CITATIONS), ("torus", AGN_TORUS_CITATIONS), ("shock", SHOCK_CITATIONS)],
)
def test_every_menu_entry_with_a_paper_has_citation_keys(category, table):
    rows = [row for row in _menu(category) if row["name"] != "none"]
    assert rows
    for row in rows:
        keys = table[row["name"]]
        assert bool(keys) == bool(row["citation"]), (row["name"], keys, row["citation"])
        for key in keys:
            cite(key)


def test_both_entry_points_cite_the_agn_and_igm_of_one_model(ssp_data_fsps):
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    model = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=obs,
        sfh={"type": "dpl", "all_params": FREE},
        redshift=Fixed(3.0),
        igm={"type": "asada25"},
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


def test_a_configuration_object_cites_its_dust_emission_and_agn_blocks():
    from tengri.config.settings import AGNConfig, DustConfig, SEDModelConfig

    config = SEDModelConfig(
        dust=DustConfig(law_bc="calzetti", emission="dale2014"),
        agn_config=AGNConfig(disc="kubota_done", torus="skirtor"),
    )
    keys = {c.key for c in collect_citations(config)}
    assert set(Bibliography.from_object(config).keys) == keys
    assert {"dale2014", "kubota_done2018", "skirtor"} <= keys


def test_the_mappings_shock_cites_both_papers_its_menu_names():
    assert sorted(cite(key).year for key in SHOCK_CITATIONS["mappings"]) == [2008, 2017]
