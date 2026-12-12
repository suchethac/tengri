# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Suchetha Cooray
"""Contract: the flat radio and X-ray wildcard scope equals the parameters the cell reads.

The read sets below were MEASURED (2026-12-11, ``measure.py`` in the fix-3750 job
directory): each parameter is given an explicit prior on the pre-fix source, which
accepts every name, and the rest-frame SED is perturbed at 0.5x and 1.5x. A parameter
is read when that moves the SED by more than 1e-12 relative. The same cells are then
checked against the scope the emitter and resolver use (:func:`_spec_variant_scopes`).

Why the measurement is not repeated here: on the current grammar an out-of-scope
parameter cannot be built free (the flat ``Parameters(...)`` form refuses it too,
because it validates against the same declared set), and a fixed one cannot be
overridden in ``predict`` (#2296). So "moves the prediction" is only observable on
the pre-fix source, and the table is the recorded result. The live direction
(in scope implies the prediction moves) stays in
``test_wildcard_scope_is_variant_aware.py``.

Parse-only: no SSP is built, so this runs in the fast tier.
"""

from __future__ import annotations

import warnings

import pytest

from tengri import DEFAULT, FREE, Fixed, Uniform
from tengri.config.exceptions import ParameterError
from tengri.parameters.groups import _partition_by_group, _spec_variant_scopes, parse_groups

pytestmark = pytest.mark.contract

#: The composable AGN with a disc and torus that the measured AGN cells used.
AGN = {
    "type": "composable",
    "all_params": Fixed(DEFAULT),
    "log_lbol": Fixed(13.0),
    "disc": {"type": "multicolor"},
    "torus": {"type": "skirtor"},
}

RADIO_ALL = frozenset({"radio_q_ir", "radio_alpha_sf", "radio_T_e", "radio_alpha_ff"})
RADIO_FREEFREE = frozenset({"radio_T_e", "radio_alpha_ff"})
XRAY_BINARY = frozenset({"xray_gamma_hmxb", "xray_gamma_lmxb", "xray_det_hmxb", "xray_det_lmxb"})
XRAY_SIMPLE_AGN = XRAY_BINARY | {
    "xray_E_cut",
    "xray_log_nh",
    "xray_gamma_agn",
    "xray_a1",
    "xray_a2",
    "xray_delta_alpha_ox",
}

#: (label, groups, expected flat-radio read set, expected xray read set).
#: The flat radio expectation is empty when the cell has no radio group.
CELLS = [
    (
        "R bell2003, free-free on (default)",
        {"radio": {"sf": {"type": "bell2003"}, "agn": {"type": "none"}, "all_params": FREE}},
        RADIO_ALL,
        frozenset(),
    ),
    (
        "R bell2003, free-free off",
        {
            "radio": {
                "sf": {"type": "bell2003", "freefree": False},
                "agn": {"type": "none"},
                "all_params": FREE,
            }
        },
        frozenset({"radio_q_ir", "radio_alpha_sf"}),
        frozenset(),
    ),
    (
        "R bell2003_split (free-free forced off)",
        {"radio": {"sf": {"type": "bell2003_split"}, "agn": {"type": "none"}, "all_params": FREE}},
        frozenset({"radio_q_ir"}),
        frozenset(),
    ),
    (
        "R delvecchio2021, free-free on (default)",
        {
            "radio": {
                "sf": {"type": "delvecchio2021"},
                "agn": {"type": "none"},
                "all_params": FREE,
            }
        },
        RADIO_FREEFREE,
        frozenset(),
    ),
    (
        "R delvecchio2021, free-free off",
        {
            "radio": {
                "sf": {"type": "delvecchio2021", "freefree": False},
                "agn": {"type": "none"},
                "all_params": FREE,
            }
        },
        frozenset(),
        frozenset(),
    ),
    (
        "R mccheyne2022, free-free on (default)",
        {"radio": {"sf": {"type": "mccheyne2022"}, "agn": {"type": "none"}, "all_params": FREE}},
        RADIO_FREEFREE,
        frozenset(),
    ),
    (
        "R mccheyne2022, free-free off",
        {
            "radio": {
                "sf": {"type": "mccheyne2022", "freefree": False},
                "agn": {"type": "none"},
                "all_params": FREE,
            }
        },
        frozenset(),
        frozenset(),
    ),
    (
        "R sf none with powerlaw AGN radio, free-free on (default), AGN present",
        {
            "radio": {"sf": {"type": "none"}, "agn": {"type": "powerlaw"}, "all_params": FREE},
            "agn": AGN,
        },
        RADIO_FREEFREE,
        frozenset(),
    ),
    (
        "R sf none with powerlaw AGN radio, free-free on (default), no AGN",
        {"radio": {"sf": {"type": "none"}, "agn": {"type": "powerlaw"}, "all_params": FREE}},
        RADIO_FREEFREE,
        frozenset(),
    ),
    (
        "X simple, AGN present",
        {"xray": {"type": "simple", "all_params": FREE}, "agn": AGN},
        frozenset(),
        XRAY_SIMPLE_AGN,
    ),
    (
        "X simple, no AGN",
        {"xray": {"type": "simple", "all_params": FREE}},
        frozenset(),
        XRAY_BINARY,
    ),
    (
        "X xray_aird, AGN present",
        {"xray": {"type": "xray_aird", "all_params": FREE}, "agn": AGN},
        frozenset(),
        # EXPECTED-VALUE CHANGE (#3789), needs owner approval: the corona is wired, so
        # gamma_agn and log_nh are read with an AGN present.
        XRAY_BINARY | {"xray_gamma_agn", "xray_log_nh"},
    ),
    (
        "X xray_aird, no AGN",
        {"xray": {"type": "xray_aird", "all_params": FREE}},
        frozenset(),
        XRAY_BINARY,
    ),
    (
        "X agn_xray_corona, no AGN (nothing is read)",
        {"xray": {"type": "agn_xray_corona", "all_params": FREE}},
        frozenset(),
        frozenset(),
    ),
]


def _scopes(groups: dict) -> tuple[frozenset, frozenset]:
    """The flat radio and X-ray wildcard scopes of a build, as the emitter computes them."""
    kwargs = dict(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=Fixed(0.1),
        _allow_empty_wildcard=True,
        **groups,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = parse_groups(**kwargs)
    partition = _partition_by_group(
        spec.all_params,
        spec.dust_emission is not None,
        agn_flat=getattr(spec, "agn_model", None) not in (None, "composable"),
    )
    scopes = _spec_variant_scopes(spec, partition)
    return frozenset(scopes.get("radio") or ()), frozenset(scopes.get("xray") or ())


@pytest.mark.parametrize(
    ("label", "groups", "radio_reads", "xray_reads"),
    CELLS,
    ids=[c[0] for c in CELLS],
)
def test_wildcard_scope_equals_the_measured_read_set(label, groups, radio_reads, xray_reads):
    """Scope == read set, both directions, for every measured cell."""
    radio_scope, xray_scope = _scopes(groups)
    assert radio_scope == radio_reads, (
        f"{label}: flat radio scope {sorted(radio_scope)} != measured reads {sorted(radio_reads)}"
    )
    assert xray_scope == xray_reads, (
        f"{label}: X-ray scope {sorted(xray_scope)} != measured reads {sorted(xray_reads)}"
    )


def test_xray_aird_explicit_log_nh_without_an_agn_is_refused():
    """The registered-type path must not re-admit a name the variant scope excludes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ParameterError, match="log_nh") as exc_info:
            parse_groups(
                sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
                neb={"type": "none"},
                redshift=Fixed(0.1),
                xray={"type": "xray_aird", "log_nh": Uniform(20.0, 26.0)},
            )
    assert "AGN" in str(exc_info.value)


def test_pinned_radio_reads_say_they_are_already_set():
    """All of bell2003's reads pinned, free-free off: the refusal says they are set, not unread."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ParameterError, match="already set explicitly") as exc_info:
            parse_groups(
                sfh={"type": "const", "all_params": FREE},
                redshift=Fixed(0.0),
                radio={
                    "sf": {"type": "bell2003", "freefree": False},
                    "agn": {"type": "none"},
                    "q_ir": Fixed(2.5),
                    "alpha_sf": Fixed(0.8),
                    "all_params": FREE,
                },
            )
    assert "radio_q_ir" in str(exc_info.value)
    assert "reads none" not in str(exc_info.value)
