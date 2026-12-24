# SPDX-License-Identifier: BSD-3-Clause
"""Contract: every model choice triggers its citation on a *live* SEDModel.

Regression for the #938 audit. ``collect_citations`` must surface the right
paper for each configurable component of a live ``SEDModel`` — not only the
categories the config-based path covered. That path is effectively dead for a
SEDModel (``_find_model_config`` returns ``None``), so the nebular backend and
the X-ray / radio / shock components silently produced **no** citation until
they were mapped in ``_keys_from_live_registry``.

Data-gated (needs a real SSP grid); skips in CI.
"""

from __future__ import annotations

import pytest

from tengri import DEFAULT, FREE, Fixed, Observation, Photometry, SEDModel, builders
from tengri.citations import collect_citations

pytestmark = pytest.mark.contract


def _citation_keys(model) -> set[str]:
    return {c.key for c in collect_citations(model)}


def _build(ssp, **extra):
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))
    kwargs = dict(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "dpl", "all_params": FREE},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        redshift=Fixed(0.1),
    )
    kwargs.update(extra)
    return SEDModel.build(**kwargs)


@pytest.mark.parametrize(
    "extra, expected",
    [
        ({"neb": {"type": "cue", "all_params": Fixed(DEFAULT)}}, "cue"),
        (
            {
                "neb": {"type": "none"},
                "radio": {"sf": {"type": "bell2003"}, "agn": {"type": "powerlaw"}},
            },
            "condon1992",
        ),
        ({"neb": {"type": "none"}, "shock": {"type": "mappings"}}, "mappings"),
        (
            {
                "neb": {"type": "none"},
                # No 'all_params' on the disc block itself: only a disc's
                # presence (for the corona) matters here. #2187 dropped it on
                # the claim that a disc wildcard covers zero parameters and
                # raises; under per-sub-block declared-reads scoping
                # "agn.disc" owns real parameters, so the wildcard is merely
                # unnecessary here, not refused.
                "agn": {
                    "type": "composable",
                    "disc": builders.agn.disc.multicolor(),
                },
                "xray": {"type": "simple"},
            },
            "lehmer2016",
        ),
    ],
    ids=["nebular_cue", "radio_condon92", "shock_mappings", "xray_simple"],
)
def test_component_triggers_citation(ssp_data_fsps, extra, expected):
    keys = _citation_keys(_build(ssp_data_fsps, **extra))
    assert expected in keys, f"{expected!r} not triggered on live SEDModel; got {sorted(keys)}"


# ── Molecular H2 ──────────────────────────────────────────────────────────

#: The keys ``molecular={'h2': {'type': 'powerlaw'}}`` owes regardless of the
#: rate set: the Togi & Smith (2016) power-law model, the always-loaded level
#: data (energies, Einstein A, H2-He and H2-H rates) and the Gordon+2023
#: silicate screen curve.
H2_ALWAYS = {
    "togi2016",
    "flower1998",
    "lique2015",
    "dabrowski1984",
    "wolniewicz1998",
    "gordon2023_g23",
}

#: Both rate-set key groups, so a test can assert the *other* set is absent.
H2_RATE_KEYS = {"wan2018", "flower_roueff1998", "flower_roueff1999"}


@pytest.mark.parametrize(
    "rates, expected_rate_keys",
    [
        (None, {"wan2018"}),
        ("wan2018", {"wan2018"}),
        ("flower_roueff1998", {"flower_roueff1998", "flower_roueff1999"}),
    ],
    ids=["rates_default", "rates_wan2018", "rates_flower_roueff1998"],
)
def test_h2_on_cites_its_papers(ssp_data_fsps, rates, expected_rate_keys):
    """H2 on: the always-on keys plus exactly the selected rate set's papers.

    ``rates`` defaults to ``wan2018`` in the grammar, so the typeless-rates
    case and the explicit one must agree. The rate set not selected must stay
    out: citing the Flower & Roueff pair for a Wan+2018 build mis-attributes
    the collision rates the level file actually read.
    """
    h2_block = {"type": "powerlaw"}
    if rates is not None:
        h2_block["rates"] = rates
    keys = _citation_keys(_build(ssp_data_fsps, molecular={"h2": h2_block}))
    missing = (H2_ALWAYS | expected_rate_keys) - keys
    assert not missing, f"H2 on with rates={rates!r} did not cite {sorted(missing)}"
    unwanted = H2_RATE_KEYS - expected_rate_keys
    assert not (unwanted & keys), (
        f"H2 on with rates={rates!r} cited the other rate set {sorted(unwanted & keys)}"
    )


@pytest.mark.parametrize(
    "extra",
    [{}, {"molecular": {"h2": {"type": "none"}}}],
    ids=["group_omitted", "h2_type_none"],
)
def test_h2_off_cites_no_h2_paper(ssp_data_fsps, extra):
    """H2 off (group omitted or ``type: 'none'``): not one H2 key may appear.

    ``spec.h2_rates`` keeps its ``'wan2018'`` default while the component is
    off, so a gate-blind read would credit Togi & Smith to a stellar-only fit
    -- the same trap ``radio_sfr_mode``/``xray_model`` defaults set elsewhere
    in this file.
    """
    keys = _citation_keys(_build(ssp_data_fsps, **extra))
    leaked = (H2_ALWAYS | H2_RATE_KEYS) & keys
    assert not leaked, f"H2 is off but these keys were cited anyway: {sorted(leaked)}"


def test_igm_and_ssp_baseline_citations(ssp_data_fsps):
    """A requested IGM plus a real SSP cites the IGM model and the SSP provenance.

    ``igm={}`` rather than nothing: activation is derived from the group, so an
    omitted group runs no IGM and owes no IGM paper. A typeless group still
    picks a model (inoue14) and therefore still owes one -- that is the shape
    where an uncited default can hide, and the one worth pinning here.
    """
    keys = _citation_keys(_build(ssp_data_fsps, neb={"type": "none"}, igm={}))
    assert "inoue2014" in keys  # the model the typeless group selects
    assert "fsps" in keys  # SSP provenance
