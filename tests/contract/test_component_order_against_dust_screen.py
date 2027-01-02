# SPDX-License-Identifier: BSD-3-Clause
"""Order of light-source components relative to the dust screen."""

import warnings
from functools import cache

import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel
from tengri.components.sed_model_component import _REGISTRY

warnings.filterwarnings("ignore")

F = Fixed(DEFAULT)

pytestmark = pytest.mark.contract

OBS = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_i"]))
SFH = {"type": "delayed", "all_params": F}

DUST = {
    "two_component": {"type": "two_component", "law": "calzetti", "other_params": F},
    "single_component": {
        "type": "single_component",
        "law": "calzetti",
        "other_params": F,
    },
    "wg00": {"type": "wg00", "other_params": F},
    "age_binned": {
        "type": "age_binned",
        "screens": [{"law": "calzetti", "window_log_yr": (0.0, 11.0)}],
    },
}

DUST_NAME = {
    "two_component": "dust",
    "single_component": "dust_attenuation",
    "wg00": "wg00_attenuation",
    "age_binned": "dust",
}

SCREENED = {
    "nebular": {"neb": {"type": "cue", "ionizing_combine": "per_age", "other_params": F}},
    "shock": {
        "neb": {"type": "none"},
        "shock": {
            "type": "mappings",
            "norm": "lhalpha",
            "log_lhalpha": Fixed(43.0),
            "other_params": F,
        },
    },
}

SOURCE_SETTINGS = {
    "nebular": SCREENED["nebular"],
    "shock": SCREENED["shock"],
    "agn": {
        "neb": {"type": "none"},
        "agn": {
            "type": "composable",
            "disc": {"type": "skirtor"},
            "torus": {"type": "skirtor"},
            "nlr": {"type": "none"},
            "other_params": F,
        },
    },
    "xray_aird": {
        "neb": {"type": "none"},
        "xray": {"type": "xray_aird", "other_params": F},
    },
    "radio": {
        "neb": {"type": "none"},
        "radio": {"agn": {"type": "powerlaw"}, "sf": {"type": "bell2003"}, "other_params": F},
    },
    "molecular": {"neb": {"type": "none"}, "molecular": {"h2": {"type": "powerlaw"}}},
    "igm": {"neb": {"type": "none"}, "igm": {"type": "inoue14"}},
}

OUTSIDE = {
    "dust_emission": "the re-emitted light needs the absorbed luminosity",
    "agn": "has its own torus and polar-dust screens",
    "xray_aird": "X-ray absorption is by gas column, not this dust law",
    "radio": "dust is transparent at radio wavelengths",
    "molecular": "the H2 lines carry their own silicate screen",
    "igm": "lies outside the galaxy",
}

OUTSIDE_ORDER = ("agn", "xray_aird", "radio", "molecular", "igm")

# Registered models that never run as a chain component of their own next to the screen.
IN_DUST_EMISSION = "runs as the dust_emission component"
IN_AGN = "a block of the agn component"
IN_XRAY = "an X-ray model, outside the screen like xray_aird"
IN_RADIO = "a radio model, outside the screen like radio"
NOT_ITS_OWN_COMPONENT = {
    "astrodust": IN_DUST_EMISSION,
    "bosa": IN_DUST_EMISSION,
    "casey2012": IN_DUST_EMISSION,
    "dale2014": IN_DUST_EMISSION,
    "dale2014_cigale": IN_DUST_EMISSION,
    "dh02_ce01": IN_DUST_EMISSION,
    "draine2021_pah_ir": IN_DUST_EMISSION,
    "draine_li2007": IN_DUST_EMISSION,
    "draine_li2014": IN_DUST_EMISSION,
    "energy_balance_split": IN_DUST_EMISSION,
    "graybody": IN_DUST_EMISSION,
    "modified_blackbody": IN_DUST_EMISSION,
    "pah_drude": IN_DUST_EMISSION,
    "schreiber2016": IN_DUST_EMISSION,
    "schreiber2018": IN_DUST_EMISSION,
    "themis": IN_DUST_EMISSION,
    "cat3d_wind": IN_AGN,
    "kd18_disc": IN_AGN,
    "powerlaw_disc": IN_AGN,
    "silva04": IN_AGN,
    "skirtor": IN_AGN,
    "agn_xray_corona": IN_XRAY,
    "xray": IN_XRAY,
    "radio_dpl": IN_RADIO,
    "radio_powerlaw": IN_RADIO,
    "fsps_shell": "rescales the stellar templates before any screen",
}

ALL_SOURCES = tuple(sorted(set(SCREENED) | set(OUTSIDE_ORDER)))

_ALLOWED = set(SCREENED) | set(OUTSIDE) | set(DUST_NAME.values()) | {"stellar"}


@cache
def _ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier")


@cache
def chain_names(dust, source):
    emission = {"type": "dl07" if source == "radio" else "dale2014", "other_params": F}
    kwargs = {
        "ssp_data": _ssp(),
        "observation": OBS,
        "sfh": SFH,
        "dust_attenuation": DUST[dust],
        "dust_emission": emission,
        "redshift": Fixed(0.1),
    }
    kwargs.update(SOURCE_SETTINGS[source])
    model = SEDModel.build(**kwargs)
    return tuple(component.name for component in model._build_component_chain())


@pytest.mark.parametrize("dust", sorted(DUST))
@pytest.mark.parametrize("source", sorted(SCREENED))
def test_screened_sources_run_before_the_dust(dust, source):
    names = chain_names(dust, source)
    assert names.index(source) < names.index(DUST_NAME[dust])


@pytest.mark.parametrize("dust", sorted(DUST))
@pytest.mark.parametrize("source", OUTSIDE_ORDER)
def test_sources_outside_the_screen_run_after_the_dust(dust, source):
    names = chain_names(dust, source)
    dust_name = DUST_NAME[dust]
    assert source in names, f"{source!r} missing from chain for dust {dust!r}: {names}"
    assert names.index(source) > names.index(dust_name)
    assert "dust_emission" in names, (
        f"dust_emission missing from chain for dust {dust!r}, source {source!r}: {names}"
    )
    assert names.index("dust_emission") > names.index(dust_name)


@pytest.mark.parametrize("dust", sorted(DUST))
@pytest.mark.parametrize("source", ALL_SOURCES)
def test_every_chain_component_has_a_decision(dust, source):
    names = chain_names(dust, source)
    for name in names:
        assert name in _ALLOWED, (
            f"decide whether {name!r} belongs behind the dust screen and add it"
            " to SCREENED or OUTSIDE"
        )


def test_registered_models_are_classified():
    """A stale entry fails; a model nobody has placed yet only warns."""
    decided = set(DUST) | set(SCREENED) | set(OUTSIDE) | set(NOT_ITS_OWN_COMPONENT)
    undecided = sorted(set(_REGISTRY) - decided)
    if undecided:
        warnings.warn(
            f"decide whether {undecided} belong behind the dust screen and add them to"
            " SCREENED, OUTSIDE or NOT_ITS_OWN_COMPONENT",
            stacklevel=1,
        )
    assert decided - {"dust_emission"} <= set(_REGISTRY)
