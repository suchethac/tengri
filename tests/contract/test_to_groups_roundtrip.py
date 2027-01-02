# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Parameters.to_groups() roundtrip.

Verifies that Parameters.to_groups() correctly inverts parse_groups(),
preserving all parameter distributions and structural choices.
"""

from __future__ import annotations

import warnings

import pytest

pytestmark = pytest.mark.contract
from tengri import builders
from tengri.config.exceptions import ConfigError
from tengri.forward.sed_model import _met_scatter_declared
from tengri.parameters import DEFAULT, FREE, Fixed, Uniform, parse_groups
from tengri.parameters.groups import _OPTIONAL_NEB_PARAM_NAMES
from tengri.parameters.parameters import Parameters


def test_roundtrip_with_nebular_off():
    """Regression: to_groups must emit 'none' (not 'off') for disabled nebular.

    spec.nebular_mode returns 'off' when the nebular backend is disabled, but
    the parser's _VALID_NEBULAR_TYPES uses 'none'. Without translation, the
    round-trip would error: ``Unknown nebular type 'off'``.
    """
    orig = parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
    )
    assert orig.nebular_mode == "off"
    groups = orig.to_groups()
    neb = groups.get("neb", None)
    assert neb is not None, "probe setup failed: the nebular group is absent"
    assert neb.get("type") == "none", f"Expected 'none', got {neb.get('type')!r}"
    # Round-trip must not raise
    rebuilt = parse_groups(**groups)
    assert rebuilt.nebular_mode == "off"


class TestToGroupsBasic:
    """Basic structure and shape tests for to_groups()."""

    def test_to_groups_returns_dict(self):
        """to_groups() returns a dict."""
        spec = parse_groups(
            sfh={"type": "dpl", "all_params": FREE},
            redshift=Fixed(0.1),
        )
        result = spec.to_groups()
        assert isinstance(result, dict)

    def test_to_groups_contains_sfh_group(self):
        """to_groups() includes 'sfh' key when SFH is configured."""
        spec = parse_groups(
            sfh={"type": "dpl", "all_params": FREE},
            redshift=Fixed(0.1),
        )
        result = spec.to_groups()
        assert "sfh" in result
        assert isinstance(result["sfh"], dict)

    def test_to_groups_contains_redshift_toplevel(self):
        """to_groups() includes 'redshift' at top level."""
        spec = parse_groups(
            sfh={"type": "dpl", "all_params": FREE},
            redshift=Fixed(0.1),
        )
        result = spec.to_groups()
        assert "redshift" in result

    def test_to_groups_sfh_has_type_key(self):
        """to_groups() includes 'type' key in SFH group."""
        spec = parse_groups(
            sfh={"type": "dpl", "all_params": FREE},
            redshift=Fixed(0.1),
        )
        result = spec.to_groups()
        assert "type" in result["sfh"]
        assert result["sfh"]["type"] == "dpl"

    def test_to_groups_dust_nested_structure(self):
        """to_groups() preserves nested dust.emission subgroup structure."""
        spec = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
        )
        result = spec.to_groups()
        assert "dust_attenuation" in result
        # emission is a peer group now, not a sub-block of dust
        assert "emission" not in result["dust_attenuation"]
        assert result["dust_emission"]["type"] == "dale2014"


class TestToGroupsRoundtrip:
    """Roundtrip tests: from_groups -> to_groups -> from_groups."""

    def test_round_trip_minimal_dpl(self):
        """Minimal DPL model roundtrips with identical free/fixed sets."""
        original = parse_groups(
            sfh={"type": "dpl", "all_params": FREE},
            redshift=Fixed(0.1),
        )
        roundtripped = parse_groups(**original.to_groups())

        # Free and fixed sets must be identical
        assert set(original.free_params) == set(roundtripped.free_params)
        assert set(original.fixed_params) == set(roundtripped.fixed_params)

        # Each distribution must match
        for name in original.free_params:
            orig_dist = original.get_distribution(name)
            round_dist = roundtripped.get_distribution(name)
            assert orig_dist == round_dist, f"Mismatch for {name}: {orig_dist} vs {round_dist}"

        for name in original.fixed_params:
            orig_dist = original.get_distribution(name)
            round_dist = roundtripped.get_distribution(name)
            assert orig_dist == round_dist, f"Mismatch for {name}: {orig_dist} vs {round_dist}"

    def test_round_trip_with_explicit_override(self):
        """Explicit per-param overrides survive roundtrip."""
        original = parse_groups(
            sfh={"type": "dpl", "all_params": FREE, "beta": Uniform(1, 3)},
            redshift=Fixed(0.05),
        )
        roundtripped = parse_groups(**original.to_groups())

        assert original.free_params == roundtripped.free_params
        assert original.fixed_params == roundtripped.fixed_params

        # Beta override should survive
        orig_beta = original.get_distribution("sfh_dpl_beta")
        round_beta = roundtripped.get_distribution("sfh_dpl_beta")
        assert orig_beta == round_beta

    def test_round_trip_with_dust_emission(self):
        """Nested dust.emission sub-block roundtrips."""
        original = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_bc": 0.5,
                # Fixed(DEFAULT), not FREE: FREE frees nothing on dale2014 and is now
                # refused. The round-trip property under test is unaffected.
            },
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
        )
        roundtripped = parse_groups(**original.to_groups())

        assert original.free_params == roundtripped.free_params
        assert original.fixed_params == roundtripped.fixed_params

        # Check a dust emission param survived
        orig_umin = original.get_distribution("dust_umin")
        round_umin = roundtripped.get_distribution("dust_umin")
        assert orig_umin == round_umin

    def test_round_trip_with_agn_composable(self):
        """AGN composable with sub-blocks roundtrips."""
        pytest.importorskip("grahsp", minversion=None)  # Skip if not available

        original = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "law": "power_law",
                "type": "two_component",
                "all_params": Fixed(DEFAULT),
            },
            agn={
                "type": "composable",
                "disc": {"type": "powerlaw", "all_params": FREE},
                "torus": {"type": "simple", "all_params": Fixed(DEFAULT)},
                "nlr": {"type": "analytic"},
                "blr": {"type": "none"},
            },
            redshift=Fixed(0.1),
        )
        roundtripped = parse_groups(**original.to_groups())

        assert original.free_params == roundtripped.free_params
        assert original.fixed_params == roundtripped.fixed_params

    def test_round_trip_with_sfh_composition(self):
        """SFH composition (list of types) roundtrips."""
        original = parse_groups(
            sfh={
                "type": ["dpl", "field"],
                "all_params": FREE,
            },
            redshift=Fixed(0.1),
        )
        roundtripped = parse_groups(**original.to_groups())

        assert original.free_params == roundtripped.free_params
        assert original.fixed_params == roundtripped.fixed_params

    def test_round_trip_mixed_free_fixed(self):
        """Mixed free and fixed params roundtrip.

        ``redshift=FREE`` genuinely frees redshift (#2187 owner reversal):
        ``redshift`` declares a default ``free_prior=Uniform(0.0, 20.0)``
        (``tengri.parameters._shared.PARAMS``), so ``FREE`` lands on that
        interval rather than raising. ``to_groups()`` emits the *resolved*
        distribution, not the ``FREE`` sentinel (``get_distribution`` at the
        emitter, ``groups.py``), so the round-tripped spec is built from
        ``redshift=Uniform(0.0, 20.0)`` explicitly -- the two specs still
        agree on the concrete distribution either way.
        """
        original = parse_groups(
            sfh={"type": "dpl", "alpha": FREE, "beta": Uniform(0.5, 2.0), "tau_gyr": Fixed(1.0)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_bc": Uniform(0, 1),
            },
            redshift=FREE,
        )
        assert "redshift" in original.free_params
        assert original.get_distribution("redshift") == Uniform(0.0, 20.0)

        roundtripped = parse_groups(**original.to_groups())

        assert original.free_params == roundtripped.free_params
        assert original.fixed_params == roundtripped.fixed_params
        assert "redshift" in roundtripped.free_params
        assert roundtripped.get_distribution("redshift") == Uniform(0.0, 20.0)

        for name in original.all_params:
            orig_dist = original.get_distribution(name)
            round_dist = roundtripped.get_distribution(name)
            assert orig_dist == round_dist, f"Mismatch for {name}"


class TestToGroupsWildcardCollapse:
    """Test wildcard collapsing logic."""

    def test_to_groups_omits_wildcard_expanded_params(self):
        """When 'all_params': FREE was used, those params should NOT appear explicitly (#1796).

        Metallicities have their own group, so the SFH wildcard can collapse
        independently while the metallicity group's fixed parameters are explicit.
        """
        original = parse_groups(
            sfh={"type": "dpl", "all_params": FREE},
            redshift=Fixed(0.1),
        )
        result = original.to_groups()

        sfh_dict = result["sfh"]
        met_dict = result["met"]
        assert "type" in sfh_dict
        assert sfh_dict["all_params"] is FREE
        assert "alpha" not in sfh_dict
        assert met_dict["type"] == "delta"
        assert met_dict["all_params"].is_fixed

    def test_to_groups_preserves_user_overrides(self):
        """Explicit per-param overrides are preserved in the output dict."""
        original = parse_groups(
            sfh={"type": "dpl", "all_params": FREE, "beta": Uniform(1, 3)},
            redshift=Fixed(0.1),
        )
        result = original.to_groups()

        sfh_dict = result["sfh"]
        # 'beta' was explicitly overridden, so it should be in the dict
        assert "beta" in sfh_dict
        assert sfh_dict["beta"] == Uniform(1, 3)

    def test_to_groups_no_wildcard_all_explicit(self):
        """When no wildcard was used, all params are explicit."""
        original = parse_groups(
            sfh={
                "type": "dpl",
                "alpha": FREE,
                "beta": Uniform(1, 3),
                "tau_gyr": Fixed(2.0),
                "log_total_mass": Uniform(8, 12),
            },
            redshift=Fixed(0.1),
        )
        result = original.to_groups()

        sfh_dict = result["sfh"]
        # DPL and metallicity parameters are emitted under their owning groups.
        # The formation anchor (#514) is held as a fraction of age(z) (#2748):
        # the spec carries ``age_frac`` alone, and its absolute ``age_gyr`` twin
        # is only present when the user names it.
        dpl_keys = {"alpha", "beta", "tau_gyr", "age_frac", "log_total_mass"}
        # ``logzsol_scatter`` is withheld while undeclared: an emitted default
        # would be read back as a declared scatter and change the metallicity
        # read, so the round-trip would not reproduce the original model.
        expected_keys = {"type"} | dpl_keys
        assert set(sfh_dict.keys()) == expected_keys
        met_dict = result["met"]
        assert met_dict["type"] == "delta"
        assert {"logzsol", "alpha_fe"} <= set(met_dict)

    def test_declared_scatter_still_round_trips(self):
        """A scatter the user declares is emitted, so the reparse keeps the declaration."""
        original = parse_groups(
            sfh={"type": "dpl", "logzsol_scatter": Fixed(0.2)},
            redshift=Fixed(0.1),
        )
        met_dict = original.to_groups()["met"]
        assert "logzsol_scatter" in met_dict


class TestToGroupsFlatBuilt:
    """Test to_groups on Parameters built via flat kwargs (no provenance)."""

    def test_to_groups_flat_built_has_no_wildcard(self):
        """Parameters built via flat kwargs have no wildcard, all params explicit."""
        spec = Parameters(
            mean_sfh_type="dpl",
            sfh_dpl_alpha=Uniform(0.5, 3.0),
            sfh_dpl_beta=Uniform(0.3, 2.0),
            sfh_dpl_tau_gyr=Uniform(0.5, 10.0),
            sfh_dpl_log_total_mass=Uniform(8, 12),
            dust_tau_bc=Uniform(0, 4),
            dust_tau_diff=Uniform(0, 3),
            redshift=Fixed(0.1),
        )
        result = spec.to_groups()

        # Should have sfh, dust, redshift
        assert "sfh" in result
        assert "dust_attenuation" in result
        assert "redshift" in result

        # SFH should have type and all params explicit (no wildcard)
        sfh_dict = result["sfh"]
        assert sfh_dict["type"] == "dpl"
        assert "alpha" in sfh_dict
        assert "beta" in sfh_dict
        assert "tau_gyr" in sfh_dict
        assert "log_total_mass" in sfh_dict
        assert "*" not in sfh_dict, "No wildcard should be present"
        assert "all_params" not in sfh_dict, "No wildcard should be present"

    def test_round_trip_flat_built(self):
        """Flat-built Parameters roundtrip correctly."""
        original = Parameters(
            mean_sfh_type="dpl",
            sfh_dpl_alpha=Uniform(0.5, 3.0),
            sfh_dpl_beta=Uniform(0.3, 2.0),
            sfh_dpl_tau_gyr=Uniform(0.5, 10.0),
            sfh_dpl_log_total_mass=Uniform(8, 12),
            dust_tau_bc=Uniform(0, 2),
            redshift=Fixed(0.1),
        )
        roundtripped = parse_groups(**original.to_groups())

        assert original.free_params == roundtripped.free_params
        assert original.fixed_params == roundtripped.fixed_params

    def test_flat_default_spec_round_trips_its_scatter_read(self):
        """An untouched flat-spec scatter default is not read back as a declaration.

        The flat spec lists every parameter explicitly but never names the scatter,
        so the reparsed spec must read the metallicity node-exactly, as the original
        does, and the scatter must not appear in any emitted group.
        """
        original = Parameters(
            mean_sfh_type="dpl",
            sfh_dpl_alpha=Uniform(0.5, 3.0),
            sfh_dpl_beta=Uniform(0.3, 2.0),
            sfh_dpl_tau_gyr=Uniform(0.5, 10.0),
            sfh_dpl_log_total_mass=Uniform(8, 12),
            redshift=Fixed(0.1),
        )
        assert not _met_scatter_declared(original)
        groups = original.to_groups()
        reparsed = parse_groups(**groups)

        assert _met_scatter_declared(reparsed) == _met_scatter_declared(original)
        for group in groups.values():
            if isinstance(group, dict):
                assert "logzsol_scatter" not in group


class TestToGroupsStructuralSettings:
    """Test that structural settings are preserved in to_groups output."""

    def test_to_groups_preserves_dust_law(self):
        """Differing per-screen laws are preserved as the law_bc/law_diff pair."""
        original = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law_bc": "kriek_conroy",
                "law_diff": "smc",
                "all_params": Fixed(DEFAULT),
            },
            redshift=Fixed(0.1),
        )
        result = original.to_groups()

        assert result["dust_attenuation"]["law_bc"] == "kriek_conroy"
        assert result["dust_attenuation"]["law_diff"] == "smc"

    def test_to_groups_collapses_shared_dust_law(self):
        """Equal per-screen laws round-trip as the shared 'law' key."""
        original = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "kriek_conroy",
                "all_params": Fixed(DEFAULT),
            },
            redshift=Fixed(0.1),
        )
        result = original.to_groups()

        assert result["dust_attenuation"]["law"] == "kriek_conroy"
        assert "law_bc" not in result["dust_attenuation"]

    def test_to_groups_preserves_dust_emission_type(self):
        """dust_emission type is preserved."""
        original = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "law": "power_law",
                "type": "two_component",
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
        )
        result = original.to_groups()

        assert result["dust_emission"]["type"] == "dale2014"

    def test_to_groups_preserves_nebular_type(self):
        """nebular type is preserved."""
        original = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
        )
        result = original.to_groups()

        assert result["neb"]["type"] == "cue"

    def test_to_groups_preserves_igm_being_off(self):
        """The off state survives the round-trip -- through the group, not a flag.

        This used to assert ``result["apply_igm"] is False``. The emitter did
        emit that key, and it is now the one key its own parser refuses, so
        every round-trip raised on the way back in. Activation lives on the igm
        group, so the durable assertion is that reparsing the emitted dict
        gives back a model with IGM off -- which holds whether the group comes
        back as ``type: "none"`` or is omitted entirely, those now meaning the
        same thing.
        """
        original = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
            igm={"type": "none"},
        )
        result = original.to_groups()

        assert "apply_igm" not in result, "the retired switch must not be emitted"
        assert parse_groups(**result).apply_igm is False

    @pytest.mark.parametrize(
        "igm",
        [
            {"type": "none"},
            {"type": "none", "dla": {"all_params": Fixed(DEFAULT)}},
            {"type": "none", "dla": {"log_n_hi": Fixed(20.5)}},
            {"type": "asada25"},
            {"type": "asada25", "patchy": True},
            {"type": "asada25", "patchy": True, "dla": {"log_n_hi": Fixed(20.5)}},
            {"type": "madau", "dla": {"log_n_hi": Fixed(20.5)}},
        ],
        ids=["off", "off+dla", "off+dla-value", "asada25", "patchy", "patchy+dla", "madau+dla"],
    )
    def test_to_groups_keeps_the_igm_model_beside_an_absorber(self, igm):
        """The ``igm`` group comes back with its model name, whatever else it holds."""
        original = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)}, redshift=Fixed(7.0), igm=igm
        )
        groups = original.to_groups()
        rebuilt = parse_groups(**groups)

        assert groups["igm"]["type"] == igm["type"]
        assert rebuilt.apply_igm is original.apply_igm is (igm["type"] != "none")
        for name in ("igm_model", "igm_patchy", "dla"):
            assert getattr(rebuilt, name) == getattr(original, name), name
        assert rebuilt.fixed_params == original.fixed_params

    def test_to_groups_preserves_sfh_composition(self):
        """SFH composition list is preserved."""
        original = parse_groups(
            sfh={"type": ["dpl", "field"], "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
        )
        result = original.to_groups()

        assert result["sfh"]["type"] == ["dpl", "field"]


class TestToGroupsEdgeCases:
    """Edge cases and special scenarios."""

    def test_to_groups_with_none_nebular(self):
        """to_groups works with nebular disabled (type='none')."""
        original = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={"type": "none"},
            redshift=Fixed(0.1),
        )
        result = original.to_groups()

        # When nebular is 'none', it's internally 'off'. Roundtrip should work.
        roundtripped = parse_groups(**result)
        assert roundtripped.nebular_mode == "off"
        assert original.nebular_mode == roundtripped.nebular_mode


class TestWildcardEmissionIdempotence:
    """to_groups()'s output survives a full re-parse, across a spec that mixes
    wildcard-free, wildcard-fixed, and explicit-override groups.

    Exercises every top-level group the emitter touches (sfh, met,
    dust_attenuation, dust_emission, neb, igm, agn) in one spec, so a
    per-group wildcard-spelling regression (wrong key, wrong position) would
    show up as a free/fixed-set or distribution mismatch here.
    """

    def _build_mixed_spec(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return parse_groups(
                sfh={"type": "dpl", "all_params": FREE, "beta": Uniform(1, 3)},
                met={"type": "delta", "all_params": Fixed(DEFAULT), "logzsol": Uniform(-2, 0.2)},
                dust_attenuation={
                    "type": "two_component",
                    "law": "calzetti",
                    "all_params": FREE,
                },
                dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
                neb={"type": "cue", "ionizing_combine": "per_age", "all_params": FREE},
                igm={"type": "inoue14", "all_params": Fixed(DEFAULT)},
                # 'composable', not the removed toy model 'simple': a block name
                # at the agn top level is refused at build time (R37). The
                # wildcard-plus-override shape the roundtrip tests is unchanged.
                agn={
                    "type": "composable",
                    "all_params": Fixed(DEFAULT),
                    "log_lbol": Uniform(9, 13),
                },
                redshift=Fixed(0.5),
            )

    def test_idempotent_roundtrip_reproduces_free_and_fixed(self):
        """``parse_groups(**to_groups())`` reproduces identical free/fixed sets
        and identical resolved distributions for every declared parameter."""
        original = self._build_mixed_spec()
        groups = original.to_groups()
        idem_kwargs = {g: (dict(v) if isinstance(v, dict) else v) for g, v in groups.items()}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            roundtripped = parse_groups(**idem_kwargs)

        assert roundtripped.free_params == original.free_params
        assert roundtripped.fixed_params == original.fixed_params
        for name in original.all_params:
            orig_dist = original.get_distribution(name)
            round_dist = roundtripped.get_distribution(name)
            assert orig_dist == round_dist, f"Mismatch for {name}: {orig_dist} vs {round_dist}"

    def test_idempotent_roundtrip_is_stable_under_a_second_pass(self):
        """Re-emitting and re-parsing a second time changes nothing further."""
        original = self._build_mixed_spec()
        groups = original.to_groups()
        idem_kwargs = {g: (dict(v) if isinstance(v, dict) else v) for g, v in groups.items()}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            once = parse_groups(**idem_kwargs)
            groups_again = once.to_groups()
            idem_kwargs_again = {
                g: (dict(v) if isinstance(v, dict) else v) for g, v in groups_again.items()
            }
            twice = parse_groups(**idem_kwargs_again)

        assert once.free_params == twice.free_params
        assert once.fixed_params == twice.fixed_params
        assert groups_again == groups


class TestWildcardSpellingConvention:
    """Pins the grammar's emission convention itself (not just one emitter).

    ``'all_params'`` when the wildcard is a group's only parameter directive
    (nothing else survived collapsing); ``'other_params'``, placed LAST,
    when explicit per-param entries coexist beside it. Both keys stay exact
    synonyms on input -- this convention governs only what emitters produce.
    """

    def test_collapsed_sole_directive_emits_all_params(self):
        """A group with nothing to collapse around genuinely reduces to the
        sole-directive spelling: 'type' + 'all_params', nothing else."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec = parse_groups(
                sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
                redshift=Fixed(0.1),
            )
        result = spec.to_groups()
        assert result["sfh"] == {"type": "dpl", "all_params": Fixed(DEFAULT)}

    def test_explicit_overrides_emit_other_params_last(self):
        """A group whose wildcard coexists with explicit per-param overrides
        spells the wildcard 'other_params' and emits it as the LAST key.

        The explicit entry is a real one (``tau_bc``). It used to be implicit:
        a bare ``{'law': 'calzetti', 'all_params': FREE}`` emitted ``Rv``,
        ``slope``, ``delta`` and ``bump_strength`` as explicit overrides,
        because the FREE wildcard is variant-scoped and Calzetti reads none of
        the four, so they fell out of the wildcard tag and into the override
        list. That made this test's premise -- "explicit per-param entries
        coexist" -- true by accident, and the dict it asserted on was one the
        parser now refuses: the four are foreign keys under Calzetti and are no
        longer emitted at all.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec = parse_groups(
                sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
                redshift=Fixed(0.05),
                dust_attenuation={
                    "type": "two_component",
                    "law": "calzetti",
                    "all_params": FREE,
                    "tau_bc": Fixed(0.4),
                },
            )
        result = spec.to_groups()
        dust_dict = result["dust_attenuation"]
        assert list(dust_dict.keys())[-1] == "other_params"
        assert dust_dict["other_params"] is FREE
        assert "all_params" not in dust_dict
        # At least one genuine per-param entry precedes the wildcard.
        assert set(dust_dict) - {"type", "law", "other_params"}

    def test_builder_sole_directive_emits_all_params(self):
        """``builders.sfh.dpl()`` with no per-param overrides: sole-directive
        'all_params'."""
        assert builders.sfh.dpl() == {"type": "dpl", "all_params": Fixed(DEFAULT)}

    def test_builder_with_override_emits_other_params_last(self):
        """``builders.sfh.dpl(beta=...)``: the per-param entry comes first,
        'other_params' last."""
        result = builders.sfh.dpl(beta=Uniform(1, 3))
        assert result == {"type": "dpl", "beta": Uniform(1, 3), "other_params": Fixed(DEFAULT)}
        assert list(result.keys()) == ["type", "beta", "other_params"]


#: Every onset family whose absolute-Gyr timing has a ``*_frac`` twin (#2748):
#: (SFH type, short onset stem). The stem is the public name without its ``sfh_<type>_``.
_ONSET_FRAC_FAMILIES = (
    ("lnorm", "age"),
    ("dpl_lookback", "age"),
    ("const", "start"),
    ("exp", "start"),
    ("dexp", "start"),
    ("declining_exp", "age"),
    ("trunc_exp", "age"),
    ("delayed", "age"),
    ("const_exp", "age"),
    ("sfh2exp", "age"),
    ("delayed_bq", "age_main"),
    ("periodic", "age"),
    ("psb", "age"),
    ("tsnorm", "peak_lbt"),
    ("snorm", "peak_lbt"),
    ("snorm_burst", "peak_lbt"),
    ("tsnorm_burst", "peak_lbt"),
    ("norm", "peak_lbt"),
)


class TestOnsetFracRoundTrip:
    """Each onset family's ``*_frac`` round-trips alone, or its ``*_gyr`` does (#2748)."""

    @pytest.mark.parametrize(("family", "stem"), _ONSET_FRAC_FAMILIES)
    def test_frac_round_trips_alone_and_gyr_round_trips_alone(self, family, stem):
        frac_only = parse_groups(
            sfh={"type": family, f"{stem}_frac": Fixed(0.5)},
            redshift=Fixed(0.1),
        ).to_groups()["sfh"]
        assert float(frac_only[f"{stem}_frac"].value) == 0.5
        assert f"{stem}_gyr" not in frac_only
        gyr_only = parse_groups(
            sfh={"type": family, f"{stem}_gyr": Fixed(5.0)},
            redshift=Fixed(0.1),
        ).to_groups()["sfh"]
        assert float(gyr_only[f"{stem}_gyr"].value) == 5.0
        assert f"{stem}_frac" not in gyr_only

    @pytest.mark.parametrize(("family", "stem"), _ONSET_FRAC_FAMILIES)
    def test_naming_both_names_is_refused(self, family, stem):
        with pytest.raises(ConfigError, match="not both"):
            parse_groups(
                sfh={
                    "type": family,
                    f"{stem}_gyr": Fixed(5.0),
                    f"{stem}_frac": Fixed(0.5),
                },
                redshift=Fixed(0.1),
            )


class TestPsbQuenchFracRoundTrip:
    """Each PSB quench time's ``*_frac`` round-trips alone, beside its partner (#2748)."""

    @pytest.mark.parametrize("family", ["psb_suess2022", "psb_flex"])
    def test_tlast_and_tflex_fracs_round_trip_alone(self, family):
        sfh_dict = parse_groups(
            sfh={
                "type": family,
                "tlast_frac": Fixed(0.05),
                "tflex_frac": Fixed(0.2),
            },
            redshift=Fixed(0.1),
        ).to_groups()["sfh"]
        for stem, value in (("tlast", 0.05), ("tflex", 0.2)):
            assert float(sfh_dict[f"{stem}_frac"].value) == value
            assert f"{stem}_gyr" not in sfh_dict


class TestOptionalCueParameterRoundTrip:
    """Cue's optional gas and ionizing-spectrum knobs keep the one name the parser accepts."""

    @pytest.mark.parametrize("name", sorted(_OPTIONAL_NEB_PARAM_NAMES))
    @pytest.mark.parametrize("prior", [Fixed(1.25), Uniform(1.0, 1.5)], ids=["fixed", "free"])
    def test_optional_cue_parameter_round_trips(self, name, prior):
        spec = parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={
                "type": "cue",
                "ionizing_combine": "per_age",
                "all_params": Fixed(DEFAULT),
                name: prior,
            },
            redshift=Fixed(0.1),
        )
        rebuilt = parse_groups(**spec.to_groups())
        assert rebuilt._distributions[name] == prior
        assert (name in rebuilt.free_params) == isinstance(prior, Uniform)
