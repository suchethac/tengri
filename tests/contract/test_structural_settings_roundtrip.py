# SPDX-License-Identifier: BSD-3-Clause
"""Contract: every structural group setting survives ``to_groups()``.

``parse_groups`` accepts a set of non-parameter *structural* keys per group
(``_GROUP_STRUCTURAL_KEYS``) — the SFH→SSP kernel, the AGN normalization
policy, the WG00 screen selectors, the MW foreground screen. ``to_groups()``
is advertised as their inverse.

It was not. The emit side was hand-written per group and covered only three
of the eight, so the rest were accepted, stored on the spec, and then silently
dropped on the next round-trip:

* ``sfh['age_kernel']='dsps'`` reverted to the ``'cic'`` default — a 43% shift
  in the ``sfh_*_age_gyr`` gradient (#964);
* ``agn['norm']='independent'`` reverted to ``'cigale_joint'`` — energy-
  conserving AGN bookkeeping silently swapped back in (#556);
* ``igm['patchy']=True`` was worse than lost: the patchy *parameters* were
  emitted while the toggle that legalizes them was not, so re-parsing raised
  ``Unknown key 'bubble_mpc' in group 'igm'``;
* the WG00 ``dust_curve`` / ``geometry`` / ``structure`` selectors and the
  whole ``foreground`` group had no emit path at all.

The docstring's "roundtrip guarantee" is scoped to *free/fixed partitions and
distributions*, which is exactly why this class survived: the guarantee was
true as written, and structural settings were simply outside it.

The last test is the load-bearing one. The per-key sweep below proves the keys
that exist today round-trip; ``test_every_structural_key_has_a_roundtrip_rule``
proves the *next* key cannot be added without one.
"""

import numpy as np
import pytest

from tengri import DEFAULT, Fixed
from tengri.parameters.groups import (
    _GROUP_STRUCTURAL_KEYS,
    _STRUCTURAL_ROUNDTRIP,
    parse_groups,
)

pytestmark = pytest.mark.contract


#: (id, parse_groups kwargs, spec attribute, expected value).
#:
#: Each case sets one structural key to a legal NON-default value. A case whose
#: value equals the default would pass vacuously — the emit rule is
#: "emit when it differs from the default", so a default-valued case exercises
#: nothing.
#:
#: ``foreground['law']`` is absent for that reason and not by oversight:
#: ``_VALID_FOREGROUND_LAWS`` holds exactly one law today, so no non-default
#: value exists to move it to. Its rule is still covered declaratively by
#: :func:`test_every_structural_key_has_a_roundtrip_rule`, and a second law
#: can be swept here the day one is registered.
CASES = [
    (
        "sfh.age_kernel",
        dict(sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "age_kernel": "dsps"}),
        "age_kernel",
        "dsps",
    ),
    (
        "sfh.field_centering",
        dict(sfh={"type": ["dpl", "field"], "all_params": Fixed(DEFAULT), "field_centering": 0.5}),
        "field_centering",
        0.5,
    ),
    (
        # Eight edges, not any five: ``continuity`` declares six ratio
        # parameters and derives its bin count from the edges, so a shorter
        # array leaves declared ratios with no bin (#1975).
        "sfh.bin_edges_gyr",
        dict(
            sfh={
                "type": "continuity",
                "all_params": Fixed(DEFAULT),
                "bin_edges_gyr": [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 6.0, 13.0],
            }
        ),
        "bin_edges_gyr",
        [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 6.0, 13.0],
    ),
    (
        "stellar.met_mode",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            met={"type": "chem_evol", "all_params": Fixed(DEFAULT)},
        ),
        "met_mode",
        "chem_evol",
    ),
    (
        "dust_attenuation.infer_t_birth",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "infer_t_birth": True,
            },
        ),
        "dust_infer_t_birth",
        True,
    ),
    (
        "dust_attenuation.dust_curve",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "wg00", "all_params": Fixed(DEFAULT), "dust_curve": "smc"},
        ),
        "dust_wg00_curve",
        "smc",
    ),
    (
        "dust_attenuation.geometry",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "wg00", "all_params": Fixed(DEFAULT), "geometry": "dusty"},
        ),
        "dust_wg00_geometry",
        "dusty",
    ),
    (
        "dust_attenuation.structure",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "wg00", "all_params": Fixed(DEFAULT), "structure": "clumpy"},
        ),
        "dust_wg00_structure",
        "clumpy",
    ),
    (
        # False, not True: True is the default since #2239, so pinning it
        # here would compare default == default and test nothing (a case a
        # mutation deleting the grammar forwarding entirely cannot catch).
        # False is the meaningful, now-explicit opt-out.
        "neb.full_catalog",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={"type": "cue", "all_params": Fixed(DEFAULT), "full_catalog": False},
        ),
        "cue_full_catalog",
        False,
    ),
    (
        # 1e8 yr is the former hard cut; the default is 'all', so a default-valued
        # case would compare default == default and pass vacuously.
        "neb.lyc_max_age_yr",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={"type": "cue", "all_params": Fixed(DEFAULT), "lyc_max_age_yr": 1.0e8},
        ),
        "cue_lyc_max_age_yr",
        1.0e8,
    ),
    (
        "neb.ionizing_combine",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={"type": "cue", "all_params": Fixed(DEFAULT), "ionizing_combine": "per_age"},
        ),
        "cue_ionizing_combine",
        "per_age",
    ),
    (
        "shock.norm",
        dict(sfh={"type": "dpl", "all_params": Fixed(DEFAULT)}, shock={"norm": "lhalpha"}),
        "shock_norm",
        "lhalpha",
    ),
    (
        "shock.abundance",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)}, shock={"abundance": "twice_solar"}
        ),
        "shock_abundance",
        "twice_solar",
    ),
    (
        "radio.sf.ir_window",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            radio={"sf": {"type": "bell2003", "ir_window": "tir"}},
        ),
        "radio_ir_window",
        "tir",
    ),
    (
        "igm.patchy",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            igm={"type": "inoue", "patchy": True},
        ),
        "igm_patchy",
        True,
    ),
    (
        "dust_emission.cmb",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_emission={"type": "schreiber2016", "all_params": Fixed(DEFAULT), "cmb": True},
        ),
        "dust_ir_cmb",
        True,
    ),
    (
        "agn.norm",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            agn={"type": "composable", "all_params": Fixed(DEFAULT), "norm": "independent"},
        ),
        "agn_norm",
        "independent",
    ),
    (
        "dust_attenuation.screens",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "age_binned",
                "screens": [
                    {"law": "calzetti", "window_log_yr": (None, 7.0)},
                    {"law": "cardelli", "window_log_yr": (8.0, None)},
                ],
                "all_params": Fixed(DEFAULT),
            },
        ),
        "dust_screens",
        (("calzetti", None, 7.0), ("cardelli", 8.0, None)),
    ),
    (
        "foreground.ebmv_mw",
        dict(sfh={"type": "dpl", "all_params": Fixed(DEFAULT)}, foreground={"ebmv_mw": 0.07}),
        "foreground_ebmv_mw",
        0.07,
    ),
    (
        "foreground.rv",
        dict(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            foreground={"ebmv_mw": 0.07, "rv": 2.9},
        ),
        "foreground_rv",
        2.9,
    ),
]


def _with_redshift(kwargs: dict) -> dict:
    """Supply the now-required redshift without overriding a case that sets one.

    ``redshift`` FIRST so a case carrying its own wins. The reverse order would
    silently replace the value under test with 0.1 -- and a case whose subject
    IS the redshift would then pass while testing nothing. Splat position is the
    whole mechanism here, not a style choice.
    """
    return {"redshift": Fixed(0.1), **kwargs}


def _same(a, b) -> bool:
    """Value equality that tolerates array-valued settings (bin_edges_gyr)."""
    if isinstance(a, (list, tuple)) or hasattr(a, "shape"):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


@pytest.mark.parametrize("case_id, kwargs, attr, expected", CASES, ids=[c[0] for c in CASES])
class TestStructuralSettingsSurviveRoundtrip:
    def test_parse_stores_the_setting(self, case_id, kwargs, attr, expected):
        """Guard the fixture: a case that never set the value proves nothing.

        If the grammar stops routing a key to this attribute, the round-trip
        test below would compare ``default == default`` and pass vacuously.
        """
        spec = parse_groups(**_with_redshift(kwargs))
        assert _same(getattr(spec, attr, None), expected), (
            f"{case_id}: parse_groups did not store the value — the round-trip "
            f"assertion below would be vacuous"
        )

    def test_setting_survives_to_groups(self, case_id, kwargs, attr, expected):
        spec = parse_groups(**_with_redshift(kwargs))
        rebuilt = parse_groups(**spec.to_groups())
        assert _same(getattr(rebuilt, attr, None), expected), (
            f"{case_id}: to_groups() dropped the setting — it silently reverted "
            f"to {getattr(rebuilt, attr, None)!r} instead of {expected!r}"
        )


def test_patchy_igm_reparses_instead_of_raising():
    """#964's sharpest edge: the emitted dict was not merely lossy, it was invalid.

    Patchy reionization publishes ``bubble_mpc`` / ``x_HI`` into the ``igm``
    group, but those keys are only legal when ``patchy`` is on. Emitting the
    parameters without the toggle produced a dict that ``parse_groups``
    rejected outright.
    """
    spec = parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        igm={"type": "inoue", "patchy": True},
        redshift=Fixed(0.1),
    )
    groups = spec.to_groups()
    assert groups["igm"].get("patchy") is True, (
        f"the toggle that legalizes the patchy params is missing: {groups['igm']}"
    )
    parse_groups(**groups)  # must not raise


def test_default_spec_grows_no_spurious_groups():
    """Emitting only non-defaults keeps the round-trip dict quiet.

    An always-emit rule would force ``foreground={...}`` and ``met={...}``
    onto every spec, which breaks call sites that diff to_groups() output.
    """
    groups = parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)}, redshift=Fixed(0.1)
    ).to_groups()
    assert "foreground" not in groups
    assert "age_kernel" not in groups.get("sfh", {})
    assert "met_mode" not in groups.get("stellar", {})


def test_every_structural_key_has_a_roundtrip_rule():
    """The anti-drift guard: a new structural key must declare how it returns.

    ``_GROUP_STRUCTURAL_KEYS`` says what ``parse_groups`` *accepts*;
    ``_STRUCTURAL_ROUNDTRIP`` says how ``to_groups()`` gives it *back*. When
    those two were independent descriptions of one set they drifted, and five
    of eight groups lost their settings. This asserts every accepted key is
    accounted for by exactly one mechanism.
    """
    # Handled by _extract_group_type and the wildcard analyzer, not the table.
    # 'all_params' is the user-facing wildcard spelling; '*' is what the
    # normalizer rewrites it to internally; 'other_params' is the exact
    # synonym _GROUP_STRUCTURAL_KEYS unions in alongside 'all_params' (see
    # groups.py). All three are accepted by the analyzer, so none needs a
    # round-trip rule of its own.
    meta_keys = {"type", "*", "all_params", "other_params"}
    # Dust attenuation laws stay hand-written in _add_structural_settings:
    # law/law_bc/law_diff are an explicit XOR (never a default comparison:
    # the emit collapses to shared 'law' when both screens agree, else the
    # law_bc/law_diff pair), the per-component overrides live in a flattened
    # dict, and two booleans are stored as a float cutoff.
    hand_written = {
        "law",  # dust.law (single/two_component); agn.atten law (smc_prevot)
        "law_bc",
        "law_diff",
        "law_neb",
        # agn.atten polar_law is a second spelling of agn.polar_law (one stored
        # agn_polar_law); the table rule on 'agn' emits it back, and emitting it
        # from the sub-block too would write the same setting twice.
        "polar_law",
        "lyman_cutoff",
        "lyc_reprocessed_by",
        "lyc_in_energy_balance",
        "lyc_escape_geometry",
        # young/old split: static settings emitted back by the dust round-trip rule
        "t_birth_yr",
        "transition_width_dex",
        "infer_t_birth",  # opt-in inferred split (#2904), same dust rule
        # age_binned screens: stored as (law, lo, hi) tuples, emitted back as the
        # {'law', 'window_log_yr'} dicts the grammar takes.
        "screens",
        # a PARAMETER (dust_eta_balance) reachable as a dust_emission grammar key,
        # emitted by the parameter walk rather than by a structural rule
        "eta_balance",
        # Same case: a PARAMETER (dust_log_L_ir), the total dust IR budget
        # override (#2187-series), reachable as a dust_emission grammar key.
        "log_L_ir",
        # sfh.coordinates is not stored: it is derived from the young-fraction SFH
        # type (continuity_young_fraction), so _add_structural_settings emits it.
        "coordinates",
    } | {
        f"{stem}_{comp}"
        for stem in ("slope", "bump_strength", "delta", "Rv")
        for comp in ("bc", "diff", "neb")
    }

    missing: list[str] = []
    for group, keys in _GROUP_STRUCTURAL_KEYS.items():
        covered = {e.key for e in _STRUCTURAL_ROUNDTRIP.get(group, ())}
        for key in keys:
            if key in meta_keys or key in covered:
                continue
            # A key naming a nested group (dust.emission, agn.torus, igm.dla)
            # is emitted by the per-group walk, not by a structural rule.
            if f"{group}.{key}" in _GROUP_STRUCTURAL_KEYS:
                continue
            if group in ("dust_attenuation", "dust_emission", "agn.atten", "sfh") and (
                key in hand_written
            ):
                continue
            missing.append(f"{group}.{key}")

    assert not missing, (
        "structural keys parse_groups accepts but to_groups() has no rule for: "
        f"{sorted(missing)}. Add an entry to _STRUCTURAL_ROUNDTRIP (or, if the "
        "emit is genuinely not a default comparison, to the hand-written set in "
        "_add_structural_settings and to this test's allowlist)."
    )


def test_roundtrip_table_targets_real_attributes():
    """Every table entry must name an attribute Parameters actually has.

    A typo'd attribute (``dust_geometry`` for ``dust_wg00_geometry``) reads as
    the default forever, so the key would silently never emit — the same
    failure the table exists to prevent, one layer down.
    """
    # A Cue spec: cue_ionizing_combine exists only on Cue specs.
    spec = parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        neb={"type": "cue"},
        redshift=Fixed(0.1),
    )
    unknown = [
        f"{group}.{entry.key} -> {entry.attr}"
        for group, entries in _STRUCTURAL_ROUNDTRIP.items()
        for entry in entries
        if not hasattr(spec, entry.attr)
    ]
    assert not unknown, f"_STRUCTURAL_ROUNDTRIP names nonexistent attributes: {unknown}"
