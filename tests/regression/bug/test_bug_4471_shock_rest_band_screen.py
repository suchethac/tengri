# SPDX-License-Identifier: BSD-3-Clause
"""Rest-frame bands read from the precomputed table carry the exact dust screen (#4471).

Shock light was screened at one wavelength per band, and by birth cloud and diffuse dust
together under ``two_component`` whatever ``shock_screen`` asked for. An AGN behind
``agn_screen`` was not screened at all.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel

pytestmark = pytest.mark.regression_bug

BANDS = ("sdss_g", "sdss_r", "sdss_i")

DUST = {
    "single_component": {
        "type": "single_component",
        "law": "calzetti",
        "tau_v": 1.5,
        "other_params": Fixed(DEFAULT),
    },
    "two_component": {
        "type": "two_component",
        "law": "calzetti",
        "tau_bc": 0.5,
        "tau_diff": 1.0,
        "other_params": Fixed(DEFAULT),
    },
}

SHOCK = {
    "type": "mappings",
    "norm": "lhalpha",
    "log_lhalpha": Fixed(43.0),
    "other_params": Fixed(DEFAULT),
}


@functools.cache
def _ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier")


def _build(dust, *, shock, neb="none", approx=None):
    groups = {"shock": SHOCK} if shock else {}
    neb_group = {"type": neb}
    if neb == "cue":
        neb_group |= {"ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)}
    return SEDModel.build(
        ssp_data=_ssp(),
        observation=Observation(photometry=Photometry.from_names(list(BANDS))),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        neb=neb_group,
        dust_attenuation=DUST[dust],
        redshift=Fixed(0.1),
        approx=approx,
        **groups,
    )


def _shock_light(dust, neb, *, table):
    """Rest-frame band fluxes the shock adds to an otherwise identical model."""
    approx = tengri.WavePrecomp() if table else None
    # The jitted projector is the one that reads the table.
    fluxes = [
        np.asarray(
            (m.predict_observables_jit if table else m.predict_observables)({}).phot_rest_fnu
        )
        for m in (_build(dust, shock=s, neb=neb, approx=approx) for s in (True, False))
    ]
    return fluxes[0] - fluxes[1]


@pytest.mark.parametrize("dust", DUST.keys())
@pytest.mark.parametrize("neb", ("none", "cue"))
def test_the_table_screens_rest_band_shock_light_as_the_exact_path_does(dust, neb):
    exact = _shock_light(dust, neb, table=False)
    assert np.all(exact > 0.0)
    np.testing.assert_allclose(_shock_light(dust, neb, table=True), exact, rtol=1e-4)


@pytest.mark.parametrize("screen", ["none", "diffuse", "birth_cloud"])
def test_the_table_screens_a_rest_band_agn_as_the_exact_path_does(screen):
    def rest(approx):
        model = SEDModel.build(
            ssp_data=_ssp(),
            observation=Observation(photometry=Photometry.from_names(list(BANDS))),
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
            neb={"type": "none"},
            dust_attenuation={**DUST["two_component"], "agn_screen": screen},
            agn={
                "type": "composable",
                "norm": "independent",
                "disc": {"type": "multicolor", "all_params": Fixed(DEFAULT)},
                "log_lbol": Fixed(12.5),
                "other_params": Fixed(DEFAULT),
            },
            redshift=Fixed(0.1),
            approx=approx,
        )
        predict = model.predict_observables_jit if approx else model.predict_observables
        return np.asarray(predict({}).phot_rest_fnu)

    np.testing.assert_allclose(rest(tengri.WavePrecomp()), rest(None), rtol=3e-4)
