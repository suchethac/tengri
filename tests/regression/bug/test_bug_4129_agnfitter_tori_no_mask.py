# SPDX-License-Identifier: BSD-3-Clause
"""The AGNfitter-rX library tori take no gray Type-1/2 mask; their disc reddening is free (#4129).

Owner ruling 2026-12-21. AGNfitter-rX models the total as SB + BB + GA + TO and obscures the
disc (BBB) only through its own EBVbbb; the torus inclination and opening angle select the
torus template and never multiply the disc or the lines. tengri applied a hidden 30 deg gray
mask to these six tori, which removed 99.8 % of the disc and broad lines at i = 70 deg (measured
on skirtor_agnfitter: disc 8.873e40 with the mask against 4.9345e43 without). Now the disc follows
its own geometry at every inclination, and ``agn_ebv_disc`` (the EBVbbb analog) is free unless
the caller sets it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, SEDModel, Uniform
from tengri.components.agn.blocks._consumes import AGN_BLOCK_CONSUMES
from tengri.parameters.groups import parse_groups
from tengri.parameters.opening_angle import LIBRARY_GEOMETRY_TORI

pytestmark = pytest.mark.regression_bug

_TORI = (
    "skirtor_agnfitter",
    "skirtor_agnfitter_1p",
    "skirtor_agnfitter_2p",
    "nenkova_agnfitter",
    "nenkova_agnfitter_2p",
    "nenkova_agnfitter_3p",
)
_NU_HZ_PER_AA = 2.99792458e18


@pytest.fixture(scope="module")
def ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier")


def _disc_power(ssp, torus, inc_deg):
    """Frequency-integrated disc luminosity [erg/s] seen at ``inc_deg``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SEDModel.build(
            ssp_data=ssp,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.01),
            agn={
                "type": "composable",
                "disc": {"type": "multicolor"},
                "torus": {"type": torus},
                "nlr": {"type": "none"},
                "blr": {"type": "none"},
                "log_lbol": Fixed(11.0),
                "inc_deg": Fixed(inc_deg),
                "all_params": Fixed(DEFAULT),
            },
        )
        state = model.predict_state({})
    wave = np.asarray(state.wave, dtype=float)
    l_nu = np.asarray(state.derived["sed_agn_disc"], dtype=float)
    nu = _NU_HZ_PER_AA / wave
    order = np.argsort(nu)
    return float(np.trapezoid(l_nu[order], nu[order]))


def test_the_six_library_tori_are_the_exempt_set():
    assert set(_TORI) == LIBRARY_GEOMETRY_TORI


@pytest.mark.parametrize("torus", _TORI)
def test_a_type2_sightline_keeps_the_disc_its_geometry_gives(ssp, torus):
    """At 70 deg the disc follows its own cos i law; the old mask kept 0.0018 of it."""
    ratio = _disc_power(ssp, torus, 70.0) / _disc_power(ssp, torus, 10.0)
    geometric = np.cos(np.radians(70.0)) / np.cos(np.radians(10.0))
    assert ratio == pytest.approx(geometric, rel=1e-3), (
        f"{torus}: disc(70)/disc(10) = {ratio:.4g}, the disc's own geometry gives "
        f"{geometric:.4g}; a gray Type-1/2 mask is still dimming it."
    )


@pytest.mark.parametrize("torus", _TORI)
def test_the_mask_angle_is_not_read(torus):
    assert "agn_theta_torus" not in AGN_BLOCK_CONSUMES[("torus", torus)]


def _spec(torus, disc_extra=None, agn_extra=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parse_groups(
            sfh={"type": "dpl"},
            agn={
                "type": "composable",
                "disc": {"type": "multicolor", **(disc_extra or {})},
                "torus": {"type": torus},
                **(agn_extra or {}),
            },
            redshift=Fixed(0.1),
        )


@pytest.mark.parametrize("torus", _TORI)
def test_disc_reddening_is_free_by_default_for_a_library_torus(torus):
    spec = _spec(torus)
    assert "agn_ebv_disc" in spec.free_params
    dist = spec.get_distribution("agn_ebv_disc")
    assert isinstance(dist, Uniform) and dist.bounds == (0.0, 1.0)
    assert spec._group_provenance["agn_ebv_disc"] == "registry_default_library_free"


def test_a_stated_disc_reddening_is_kept_as_given():
    assert _spec("skirtor_agnfitter", disc_extra={"ebv_disc": 0.2}).get_distribution(
        "agn_ebv_disc"
    ) == Fixed(0.2)
    pinned = _spec("skirtor_agnfitter", agn_extra={"all_params": Fixed(DEFAULT)})
    assert "agn_ebv_disc" not in pinned.free_params


def test_a_torus_outside_the_library_set_keeps_the_fixed_default():
    spec = _spec("skirtor")
    assert "agn_ebv_disc" not in spec.free_params
    assert spec._group_provenance["agn_ebv_disc"] == "registry_default"
