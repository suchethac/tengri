# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Suchetha Cooray
"""Contract: a dust group rejects per-parameter keys its selected variant never reads.

``sfh`` and ``igm`` have always raised on a foreign per-parameter key
(``sfh={'type': 'delayed', 'umin': ...}`` is an "Unknown key"). The two dust
groups did not, because their parameter partition is the *union* over every
variant they can dispatch to: ``dust_emission`` owns 22 names across nine IR
engines, ``dust_attenuation`` the curve-shape modifiers of 22 attenuation laws.
So ``dust_emission={'type': 'casey2012', 'umin': Fixed(2.0)}`` — ``umin`` is
Draine & Li's — built without a word, and the resolver wrote a parameter no
component consults.

Measured before the guard: all four of the reproductions below built cleanly
with ``free_params == []``. A silently ignored knob is either a flat direction
explored at full sampler cost, or a value the author believes is pinning
something.

The accepted set is derived from :func:`~tengri.parameters.groups._wildcard_scopes`,
the same variant scoping the ``all_params`` wildcard already applies, so the
validator and the wildcard cannot disagree about which parameters a variant reads.
"""

import pytest

from tengri import DEFAULT, FREE, Fixed, SEDModel, Uniform
from tengri.config.exceptions import ParameterError
from tengri.parameters.groups import parse_groups

pytestmark = pytest.mark.contract

WILDCARD = Fixed(DEFAULT)

#: Attenuation group that reads nothing beyond the two optical depths. Calzetti
#: bakes R_V = 4.05 into the curve and takes no shape argument at all, which is
#: why ``slope`` and ``Rv`` are foreign to it.
CALZETTI = {"type": "two_component", "law": "calzetti", "all_params": WILDCARD}


def build_groups(**overrides):
    """Parse a minimal spec, with ``overrides`` replacing the dust defaults."""
    groups = {
        "sfh": {"type": "dpl", "all_params": WILDCARD},
        "dust_attenuation": dict(CALZETTI),
        "dust_emission": {"type": "dale2014", "all_params": WILDCARD},
        "redshift": Fixed(0.05),
    }
    groups.update(overrides)
    return parse_groups(**groups)


class TestForeignKeysRaise:
    """The four reproductions that built silently before the guard."""

    def test_casey2012_rejects_draine_li_umin(self):
        """``umin`` belongs to the Draine & Li grids, not the Casey MBB."""
        with pytest.raises(ParameterError) as exc_info:
            build_groups(
                dust_emission={
                    "type": "casey2012",
                    "all_params": WILDCARD,
                    "umin": Fixed(2.0),
                }
            )
        message = str(exc_info.value)
        assert "'umin'" in message
        assert "casey2012" in message
        assert "dust_emission" in message

    def test_draine_li2007_rejects_the_2014_grid_alpha(self):
        """``alpha_dl14`` is the 2014 grid's extra axis; DL07 has no such knob."""
        with pytest.raises(ParameterError) as exc_info:
            build_groups(
                dust_emission={
                    "type": "draine_li2007",
                    "all_params": WILDCARD,
                    "alpha_dl14": Fixed(2.5),
                }
            )
        message = str(exc_info.value)
        assert "'alpha_dl14'" in message
        assert "draine_li2007" in message

    def test_plain_dale2014_rejects_frac_agn(self):
        """``frac_agn`` is declared by ``dale2014_cigale`` only (#2244): the plain
        engine's shipped grid has no QSO template, so the key was silently inert
        there before the engine scoping and is refused loudly after it."""
        with pytest.raises(ParameterError) as exc_info:
            build_groups(
                dust_emission={
                    "type": "dale2014",
                    "all_params": WILDCARD,
                    "frac_agn": Fixed(0.3),
                }
            )
        message = str(exc_info.value)
        assert "'frac_agn'" in message
        assert "dale2014" in message

    def test_calzetti_rejects_slope(self):
        """``slope`` is read by ``power_law`` / ``conroy2010``, never by Calzetti."""
        with pytest.raises(ParameterError) as exc_info:
            build_groups(
                dust_attenuation={
                    "type": "two_component",
                    "law": "calzetti",
                    "all_params": WILDCARD,
                    "slope": Fixed(-0.5),
                }
            )
        message = str(exc_info.value)
        assert "'slope'" in message
        assert "calzetti" in message
        assert "dust_attenuation" in message

    def test_calzetti_rejects_rv(self):
        """Calzetti bakes R_V = 4.05 in; ``Rv`` is Cardelli's / Conroy's."""
        with pytest.raises(ParameterError) as exc_info:
            build_groups(
                dust_attenuation={
                    "type": "two_component",
                    "law": "calzetti",
                    "all_params": WILDCARD,
                    "Rv": Fixed(4.0),
                }
            )
        message = str(exc_info.value)
        assert "'Rv'" in message
        assert "calzetti" in message


class TestErrorMessageContent:
    """The message names the variant, the key, the alternatives, and the wildcard."""

    @pytest.fixture
    def message(self):
        with pytest.raises(ParameterError) as exc_info:
            build_groups(
                dust_emission={
                    "type": "casey2012",
                    "all_params": WILDCARD,
                    "umin": Fixed(2.0),
                }
            )
        return str(exc_info.value)

    def test_names_the_group(self, message):
        assert "dust_emission" in message

    def test_names_the_selected_type(self, message):
        assert "casey2012" in message

    def test_names_the_offending_key(self, message):
        assert "'umin'" in message

    def test_lists_what_the_type_does_accept(self, message):
        # casey2012 declares T / beta_ir / alpha_mir; eta_balance is group-shared.
        for accepted in ("T", "beta_ir", "alpha_mir", "eta_balance"):
            assert accepted in message

    def test_mentions_both_wildcard_spellings(self, message):
        assert "all_params" in message
        assert "other_params" in message

    def test_is_a_value_error(self, message):
        """``ParameterError`` subclasses ``ValueError``, so ``except ValueError`` catches it."""
        assert issubclass(ParameterError, ValueError)

    def test_attenuation_message_names_the_law(self):
        with pytest.raises(ParameterError) as exc_info:
            build_groups(
                dust_attenuation={
                    "type": "two_component",
                    "law": "calzetti",
                    "all_params": WILDCARD,
                    "Rv": Fixed(4.0),
                }
            )
        message = str(exc_info.value)
        assert "two_component" in message
        assert "calzetti" in message

    def test_attenuation_message_names_both_screens_when_they_differ(self):
        with pytest.raises(ParameterError) as exc_info:
            build_groups(
                dust_attenuation={
                    "type": "two_component",
                    "law_bc": "calzetti",
                    "law_diff": "smc",
                    "all_params": WILDCARD,
                    "Rv": Fixed(4.0),
                }
            )
        message = str(exc_info.value)
        assert "law_bc='calzetti'" in message
        assert "law_diff='smc'" in message


class TestAcceptedListLawScopesPerScreenNames:
    """The "this variant accepts:" list law-scopes the 12 per-screen names
    (#2428), the way :func:`_reject_per_screen_keys_no_law_reads` already
    does -- so a name this list advertises as accepted is never one that
    then still raises when actually written.

    Before this fix, the list re-admitted all 12 per-screen names (``Rv_bc``,
    ``delta_diff``, ``bump_strength_neb``, ...) regardless of which law each
    screen selected, because they are ``_GROUP_STRUCTURAL_KEYS``
    "group-level knobs" independent of the law-scoping the four SHARED
    stems (``slope``, ``Rv``, ``delta``, ``bump_strength``) already got.
    ``power_law`` reads only ``slope`` -- of the 12 per-screen names, only
    ``slope_bc``/``slope_diff``/``slope_neb`` should ever appear.
    """

    def test_stray_key_under_power_law(self):
        """``Rv`` is foreign to ``power_law``; the advertised list must name
        only the per-screen names ``power_law`` actually reads."""
        with pytest.raises(ParameterError) as exc_info:
            build_groups(
                dust_attenuation={
                    "type": "two_component",
                    "law": "power_law",
                    "all_params": WILDCARD,
                    "Rv": Fixed(3.5),
                }
            )
        message = str(exc_info.value)

        # power_law reads its opt-in UV bump, so the bump names are accepted here
        # (the wildcard leaves them out, but naming one explicitly is allowed).
        for accepted in (
            "slope_bc",
            "slope_diff",
            "slope_neb",
            "bump_strength_bc",
            "bump_strength_diff",
            "bump_strength_neb",
        ):
            assert accepted in message, f"{accepted!r} should be listed as accepted: {message}"

        for foreign in (
            "Rv_bc",
            "Rv_diff",
            "Rv_neb",
            "delta_bc",
            "delta_diff",
            "delta_neb",
        ):
            assert foreign not in message, (
                f"{foreign!r} is not read by power_law and must not be advertised "
                f"as accepted: {message}"
            )


class TestAcceptedListScopesPerScreenNamesByType:
    """The "Valid structural keys" list drops the 12 per-screen names on
    ``single_component`` (#2428), where they are not even declared
    (``ATTENUATION_TWO_COMPONENT_ONLY``) -- an "Unknown key" this same
    message reports for any of them. Before this fix the list was drawn from
    the unconditional base set (``_GROUP_STRUCTURAL_KEYS``), so an unrelated
    typo under ``single_component`` advertised e.g. ``slope_bc`` as valid,
    and writing it then raised (a different message) instead.
    """

    def test_single_component_omits_per_screen_names(self):
        with pytest.raises(ValueError) as exc_info:
            build_groups(
                dust_attenuation={
                    "type": "single_component",
                    "law": "power_law",
                    "all_params": WILDCARD,
                    "bogus_key": Fixed(1.0),
                }
            )
        message = str(exc_info.value)
        for name in (
            "slope_bc",
            "slope_diff",
            "slope_neb",
            "Rv_bc",
            "Rv_diff",
            "Rv_neb",
            "delta_bc",
            "delta_diff",
            "delta_neb",
            "bump_strength_bc",
            "bump_strength_diff",
            "bump_strength_neb",
        ):
            assert name not in message, (
                f"{name!r} is not declared under single_component and must not be "
                f"advertised as a valid structural key: {message}"
            )

    def test_two_component_still_lists_per_screen_names(self):
        with pytest.raises(ValueError) as exc_info:
            build_groups(
                dust_attenuation={
                    "type": "two_component",
                    "law": "power_law",
                    "all_params": WILDCARD,
                    "bogus_key": Fixed(1.0),
                }
            )
        message = str(exc_info.value)
        assert "slope_bc" in message
        assert "slope_diff" in message
        assert "slope_neb" in message


class TestOwnParametersAccepted:
    """A variant's own declared parameters stay accepted."""

    @pytest.mark.parametrize(
        ("emission_type", "params"),
        [
            ("casey2012", {"alpha_mir": Uniform(1.0, 3.0), "T": Fixed(40.0)}),
            ("casey2012", {"beta_ir": Fixed(1.6)}),
            ("modified_blackbody", {"epsilon_mbb": Fixed(1e-2)}),
            ("draine_li2014", {"alpha_dl14": Fixed(2.5), "umin": Fixed(2.0)}),
            ("draine_li2007", {"umin": Fixed(2.0), "qpah": Fixed(3.0)}),
            ("dale2014", {"alpha_dale": Fixed(2.0)}),
            ("dale2014_cigale", {"alpha_dale": Fixed(2.0), "frac_agn": Fixed(0.0)}),
            ("themis", {"qhac": Fixed(0.1), "gamma_dl": Fixed(0.05)}),
        ],
    )
    def test_emission_type_accepts_its_own(self, emission_type, params):
        spec = build_groups(
            dust_emission={"type": emission_type, "all_params": WILDCARD, **params}
        )
        fixed = spec.get_fixed_values()
        for name, prior in params.items():
            if isinstance(prior, Fixed):
                assert fixed[f"dust_{name}"] == prior.value
            else:
                assert f"dust_{name}" in spec.free_params

    def test_calzetti_accepts_the_optical_depths(self):
        spec = build_groups(
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": WILDCARD,
                "tau_bc": Uniform(0.0, 2.0),
                "tau_diff": Uniform(0.0, 4.0),
            }
        )
        assert "dust_tau_bc" in spec.free_params
        assert "dust_tau_diff" in spec.free_params

    def test_two_component_per_screen_laws_accept_the_pair(self):
        """``law_bc`` + ``law_diff`` with both optical depths, the documented form."""
        spec = build_groups(
            dust_attenuation={
                "type": "two_component",
                "law_bc": "calzetti",
                "law_diff": "power_law",
                "all_params": WILDCARD,
                "tau_bc": Uniform(0.0, 2.0),
                "tau_diff": Uniform(0.0, 4.0),
            }
        )
        assert "dust_tau_bc" in spec.free_params
        assert "dust_tau_diff" in spec.free_params

    def test_a_shape_param_read_by_either_screen_is_accepted(self):
        """``slope`` is live as soon as one screen names a law that reads it."""
        spec = build_groups(
            dust_attenuation={
                "type": "two_component",
                "law_bc": "calzetti",
                "law_diff": "power_law",
                "all_params": WILDCARD,
                "tau_bc": Fixed(0.5),
                "tau_diff": Fixed(0.3),
                "slope": Fixed(-0.7),
            }
        )
        assert spec.get_fixed_values()["dust_slope"] == -0.7

    @pytest.mark.parametrize(
        ("law", "param"),
        [
            ("cardelli", "Rv"),
            ("power_law", "slope"),
            ("noll09", "delta"),
            ("noll09", "bump_strength"),
            ("kriek_conroy", "delta"),
        ],
    )
    def test_a_law_accepts_the_shape_param_it_names(self, law, param):
        spec = build_groups(
            dust_attenuation={
                "type": "two_component",
                "law": law,
                "all_params": WILDCARD,
                param: Fixed(1.0),
            }
        )
        assert spec.get_fixed_values()[f"dust_{param}"] == 1.0


class TestGroupSharedKnobs:
    """``eta_balance`` is the emission group's own knob, not any engine's."""

    @pytest.mark.parametrize(
        "emission_type", ["casey2012", "dale2014", "draine_li2007", "themis", "pah_drude"]
    )
    def test_eta_balance_accepted_on_every_engine(self, emission_type):
        spec = build_groups(
            dust_emission={
                "type": emission_type,
                "all_params": WILDCARD,
                "eta_balance": Fixed(1.0),
            }
        )
        assert spec.get_fixed_values()["dust_eta_balance"] == 1.0

    def test_full_name_spelling_of_the_shared_knob(self):
        spec = build_groups(
            dust_emission={
                "type": "casey2012",
                "all_params": WILDCARD,
                "dust_eta_balance": Fixed(1.0),
            }
        )
        assert spec.get_fixed_values()["dust_eta_balance"] == 1.0

    def test_a_declaration_free_engine_still_rejects_a_foreign_key(self):
        """``pah_drude`` is a pure template shape; every per-parameter key is foreign."""
        with pytest.raises(ParameterError, match="pah_drude"):
            build_groups(
                dust_emission={
                    "type": "pah_drude",
                    "all_params": WILDCARD,
                    "umin": Fixed(2.0),
                }
            )

    @pytest.mark.parametrize(
        "emission_type", ["casey2012", "dale2014", "draine_li2007", "themis", "pah_drude"]
    )
    def test_log_l_ir_accepted_on_every_engine(self, emission_type):
        """``log_L_ir`` (total dust IR budget override) is a group-level knob too."""
        spec = build_groups(
            dust_emission={
                "type": emission_type,
                "all_params": WILDCARD,
                "log_L_ir": Fixed(11.0),
            }
        )
        assert spec is not None
        assert spec.get_fixed_values()["dust_log_L_ir"] == 11.0

    def test_full_name_spelling_of_the_log_l_ir_knob(self):
        spec = build_groups(
            dust_emission={
                "type": "casey2012",
                "all_params": WILDCARD,
                "dust_log_L_ir": Fixed(11.0),
            }
        )
        assert spec.get_fixed_values()["dust_log_L_ir"] == 11.0

    def test_log_l_ir_wildcard_never_frees_it(self):
        """``all_params: FREE`` must not free ``dust_log_L_ir`` -- it has no free_prior."""
        spec = build_groups(dust_emission={"type": "dale2014", "all_params": FREE})
        assert "dust_log_L_ir" not in spec.free_params

    def test_log_l_ir_free_without_explicit_prior_raises(self):
        with pytest.raises(ParameterError, match="dust_log_L_ir"):
            build_groups(
                dust_emission={
                    "type": "dale2014",
                    "all_params": WILDCARD,
                    "log_L_ir": FREE,
                }
            )


class TestAliasTypes:
    """Grammar aliases resolve to their canonical class before the check."""

    def test_mbb_accepts_the_canonical_parameters(self):
        spec = build_groups(
            dust_emission={
                "type": "mbb",
                "all_params": WILDCARD,
                "epsilon_mbb": Fixed(1e-2),
                "beta_ir": Fixed(1.8),
            }
        )
        assert spec.get_fixed_values()["dust_epsilon_mbb"] == 1e-2
        assert spec.get_fixed_values()["dust_beta_ir"] == 1.8

    def test_dl14_accepts_the_canonical_parameters(self):
        spec = build_groups(
            dust_emission={
                "type": "dl14",
                "all_params": WILDCARD,
                "alpha_dl14": Fixed(2.5),
                "umin": Fixed(2.0),
            }
        )
        assert spec.get_fixed_values()["dust_alpha_dl14"] == 2.5
        assert spec.get_fixed_values()["dust_umin"] == 2.0

    def test_dl07_alias_rejects_the_2014_axis(self):
        """The alias must narrow like its canonical name, not fall back to the union."""
        with pytest.raises(ParameterError, match="alpha_dl14"):
            build_groups(
                dust_emission={
                    "type": "dl07",
                    "all_params": WILDCARD,
                    "alpha_dl14": Fixed(2.5),
                }
            )

    def test_mbb_alias_rejects_a_draine_li_key(self):
        with pytest.raises(ParameterError, match="'umin'"):
            build_groups(dust_emission={"type": "mbb", "all_params": WILDCARD, "umin": Fixed(2.0)})


class TestFullNameSpelling:
    """Short and fully prefixed spellings follow the same rule."""

    def test_full_name_of_an_own_parameter_is_accepted(self):
        spec = build_groups(
            dust_emission={
                "type": "casey2012",
                "all_params": WILDCARD,
                "dust_alpha_mir": Uniform(1.0, 3.0),
            }
        )
        assert "dust_alpha_mir" in spec.free_params

    def test_full_name_of_a_foreign_emission_parameter_is_rejected(self):
        with pytest.raises(ParameterError, match="'dust_umin'"):
            build_groups(
                dust_emission={
                    "type": "casey2012",
                    "all_params": WILDCARD,
                    "dust_umin": Fixed(2.0),
                }
            )

    def test_full_name_of_a_foreign_attenuation_parameter_is_rejected(self):
        # Full spellings normalize to short stem before validation, so message
        # names 'Rv'.
        with pytest.raises(ParameterError, match="'Rv'"):
            build_groups(
                dust_attenuation={
                    "type": "two_component",
                    "law": "calzetti",
                    "all_params": WILDCARD,
                    "dust_Rv": Fixed(4.0),
                }
            )

    def test_full_name_of_an_own_attenuation_parameter_is_accepted(self):
        spec = build_groups(
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": WILDCARD,
                "dust_tau_bc": Uniform(0.0, 2.0),
                "dust_tau_diff": Uniform(0.0, 4.0),
            }
        )
        assert "dust_tau_bc" in spec.free_params


class TestAstrodustRefusesQpah:
    """The shipped astrodust grid has one fiducial size distribution, no qPAH axis.

    ``dust_qpah`` is therefore not a parameter the astrodust variant reads: a set
    value, a FREE prior and the ``all_params`` wildcard must all leave it out.
    """

    def test_fixed_qpah_is_refused(self):
        with pytest.raises(ParameterError) as exc_info:
            build_groups(
                dust_emission={"type": "astrodust", "all_params": WILDCARD, "qpah": Fixed(2.5)}
            )
        message = str(exc_info.value)
        assert "'qpah'" in message
        assert "astrodust" in message

    def test_free_qpah_is_refused(self):
        with pytest.raises(ParameterError):
            build_groups(dust_emission={"type": "astrodust", "all_params": WILDCARD, "qpah": FREE})

    def test_all_params_free_does_not_free_qpah(self):
        spec = build_groups(dust_emission={"type": "astrodust", "all_params": FREE})
        assert not [p for p in spec.free_params if "qpah" in p]
        assert "dust_lgU" in spec.free_params


class TestWildcardOnlyBuildsUnaffected:
    """A group with no per-parameter key at all is untouched by the guard."""

    @pytest.mark.parametrize(
        "emission_type",
        ["casey2012", "dale2014", "draine_li2007", "draine_li2014", "themis", "mbb"],
    )
    def test_emission_wildcard_only(self, emission_type):
        build_groups(dust_emission={"type": emission_type, "all_params": WILDCARD})

    @pytest.mark.parametrize("law", ["calzetti", "power_law", "cardelli", "noll09", "smc"])
    def test_attenuation_wildcard_only(self, law):
        spec = build_groups(
            dust_attenuation={"type": "two_component", "law": law, "all_params": WILDCARD}
        )

    def test_wg00_wildcard_only(self):
        build_groups(dust_attenuation={"type": "wg00", "all_params": WILDCARD})

    def test_no_emission_group_at_all(self):
        spec = parse_groups(
            sfh={"type": "dpl", "all_params": WILDCARD},
            dust_attenuation=dict(CALZETTI),
            redshift=Fixed(0.05),
        )

    def test_other_params_synonym_only(self):
        spec = build_groups(dust_emission={"type": "casey2012", "other_params": WILDCARD})
        reference = build_groups(dust_emission={"type": "casey2012", "all_params": WILDCARD})
        assert spec.free_params == reference.free_params
        assert spec.get_fixed_values() == reference.get_fixed_values()

    def test_free_wildcard_only(self):
        spec = build_groups(dust_emission={"type": "themis", "all_params": FREE})
        assert {"dust_qhac", "dust_gamma_dl"} <= set(spec.free_params)


class TestUnknownKeysKeepTheirOwnMessage:
    """A key no variant of the group declares is a typo, not a foreign parameter."""

    def test_typo_gets_the_did_you_mean_message(self):
        with pytest.raises(ValueError, match="Unknown key 'tau_qpah'") as exc_info:
            build_groups(
                dust_emission={
                    "type": "casey2012",
                    "all_params": WILDCARD,
                    "tau_qpah": Fixed(1.0),
                }
            )
        assert "Did you mean" in str(exc_info.value)


class TestUserRegisteredComponent:
    """A user-registered subclass's own priors are accepted (#391 escape hatch)."""

    @pytest.fixture
    def custom_engine(self):
        import jax.numpy as jnp

        from tengri.components.dust.emission._component_base import EmissionComponent
        from tengri.components.sed_model_component import _REGISTRY

        class _TestOnlyIRDust(EmissionComponent):
            """Minimal user-registered IR emission engine."""

            name = "_test_only_ir_dust"
            T_custom = Fixed(35.0)

            def predict(self, p, sed_in, wave, **inputs):
                sed = jnp.zeros_like(wave)
                return sed_in + sed, {"sed_dust_ir": sed}

        try:
            yield _TestOnlyIRDust.name
        finally:
            _REGISTRY.pop(_TestOnlyIRDust.name, None)

    def test_own_prior_is_accepted(self, custom_engine):
        spec = build_groups(
            dust_emission={
                "type": custom_engine,
                "all_params": WILDCARD,
                "T_custom": Fixed(35.0),
            }
        )
        assert spec is not None

    def test_foreign_key_is_still_rejected(self, custom_engine):
        with pytest.raises(ParameterError, match="'umin'"):
            build_groups(
                dust_emission={
                    "type": custom_engine,
                    "all_params": WILDCARD,
                    "umin": Fixed(2.0),
                }
            )

    @pytest.fixture
    def odd_prefix_engine(self):
        """A subclass whose ``parameter_prefix`` is not one ``_extract_short_name`` knows.

        The narrowed set is built from fully prefixed names, and the short
        spelling is recovered by stripping a *known* prefix. ``oddir_`` is not
        one, so ``_name_spellings`` alone yields only ``oddir_T_custom`` and the
        bare ``T_custom`` a user would naturally write is rejected. The
        ``_short_names_for_registered_type`` union in the validator is what keeps
        it accepted; without it this component has no usable short spelling.
        """
        from typing import ClassVar

        import jax.numpy as jnp

        from tengri.components.sed_model_component import _REGISTRY, SEDModelComponent

        class _TestOnlyOddPrefixIRDust(SEDModelComponent):
            """User-registered IR engine with a non-dust parameter prefix."""

            name = "_test_only_odd_prefix_ir_dust"
            parameter_prefix = "oddir_"

            T_custom = Fixed(35.0)

            optional_inputs: ClassVar[dict[str, str]] = {"L_ir": "erg/s"}
            outputs: ClassVar[dict[str, str]] = {"sed_dust_ir": "erg/s/Hz"}

            def predict(self, p, sed_in, wave, **inputs):
                sed = jnp.zeros_like(wave)
                return sed_in + sed, {"sed_dust_ir": sed}

        try:
            yield _TestOnlyOddPrefixIRDust.name
        finally:
            _REGISTRY.pop(_TestOnlyOddPrefixIRDust.name, None)

    @pytest.mark.parametrize("spelling", ["T_custom", "oddir_T_custom"])
    def test_odd_prefix_component_keeps_both_spellings(self, odd_prefix_engine, spelling):
        spec = build_groups(
            dust_emission={
                "type": odd_prefix_engine,
                "all_params": WILDCARD,
                spelling: Fixed(35.0),
            }
        )
        assert spec is not None


class TestReachableThroughTheBuilder:
    """The guard fires on the public surface, not only on ``parse_groups``."""

    def test_sed_model_build_rejects_a_foreign_emission_key(self, ssp_data_wne):
        with pytest.raises(ParameterError, match="'umin'"):
            SEDModel.build(
                ssp_data=ssp_data_wne,
                sfh={"type": "dpl", "all_params": WILDCARD},
                dust_attenuation=dict(CALZETTI),
                dust_emission={
                    "type": "casey2012",
                    "all_params": WILDCARD,
                    "umin": Fixed(2.0),
                },
                redshift=Fixed(0.05),
            )

    def test_sed_model_build_accepts_the_engine_s_own_key(self, ssp_data_wne):
        model = SEDModel.build(
            ssp_data=ssp_data_wne,
            sfh={"type": "dpl", "all_params": WILDCARD},
            dust_attenuation=dict(CALZETTI),
            dust_emission={
                "type": "casey2012",
                "all_params": WILDCARD,
                "alpha_mir": Uniform(1.0, 3.0),
            },
            redshift=Fixed(0.05),
        )
        assert "dust_alpha_mir" in model.spec.free_params
