# SPDX-License-Identifier: BSD-3-Clause
"""Contract: the ``lyc_`` key family rename (owner ruling #2529, "one lyc_ key family").

``dust_attenuation``'s two retired boolean structural keys, ``lyc_absorb_all``
(replaced by the string ``lyc_reprocessed_by``, ``'young'``/``'all'``) and
``eb_include_lyc`` (replaced by ``lyc_in_energy_balance``, same bool), now
raise a loud rename hint at parse time (``parameters/groups.py``, the same
interception mechanism as ``_neb_fdust_retired_error``). This file is the
dedicated contract for the rename itself -- the renamed keys' physics is
already covered by ``test_energy_balance_lyc_toggle.py``,
``test_lyc_fesc_two_component.py``, ``test_bug_2439_precomp_lyc_mask.py`` and
``test_2539_fdust_energy_in_ir_budget.py``.

A third key joined the family with #2529, ``lyc_escape_geometry``
(``'screened'`` default / ``'birth_cloud_holes'`` / ``'clear'``), not a
rename of anything retired but wired through the SAME trail as the two
keys above -- :class:`TestLycEscapeGeometryKey` is this key's dedicated
contract (parse/validation/round-trip); its physics (the escape-geometry
formula itself, energy-balance and WavePrecomp parity, cross-code parity,
gradients) is covered by
``tests/regression/bug/test_2529_lyc_escape_geometry.py``.

**Old->new equivalence, "internal config mapping" chosen over a bootstrap-head
snapshot**: a genuinely pre-rename reference would need a second checkout
(``git archive <bootstrap-head> | tar -x -C <dir>``) built in its own venv so
its JAX compile cache does not collide with this one -- slow and fragile for
a contract test, and this package's pre-1.0 policy is "no shims", so the old
boolean code path no longer exists to call directly either way. Instead,
:class:`TestOldToNewInternalConfigMapping` builds a reference model through
the grammar, shallow-copies its already-correctly-resolved ``Parameters``
spec, and sets ``spec.dust_lyc_reprocessed_by``/``spec.dust_lyc_in_energy_balance``
directly -- exactly the attributes ``groups.py``'s parse populates, and
exactly what a pre-rename ``spec.dust_lyc_absorb_all``/``spec.dust_eb_include_lyc``
boolean attribute would have been named. A model built from the mutated spec
must be bit-identical to one built through the grammar with the same value:
this is precisely the translation (``_translate_dust_attenuation`` ->
``Parameters`` attribute -> ``SEDModel``/component config) the rename edited,
so a mismatch here is exactly the class of bug a rename like this can
introduce silently.

Markers
-------
- ``@pytest.mark.contract`` -- Contract test
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed

pytestmark = [pytest.mark.contract]


def _dust_attenuation(*, lyc_reprocessed_by="young", lyc_in_energy_balance=False):
    return {
        "type": "two_component",
        "law_bc": "calzetti",
        "law_diff": "calzetti",
        "tau_bc": Fixed(0.3),
        "tau_diff": Fixed(0.3),
        "all_params": Fixed(DEFAULT),
        "lyc_reprocessed_by": lyc_reprocessed_by,
        "lyc_in_energy_balance": lyc_in_energy_balance,
    }


def _build_raw(ssp, obs, dust_attenuation: dict):
    """Build with a caller-supplied ``dust_attenuation`` dict, verbatim.

    Used by the rename-hint and invalid-value tests, which need to write
    the retired keys (or a deliberately bad value) directly rather than
    through :func:`_dust_attenuation`'s current-grammar spelling.
    """
    return tengri.SEDModel.build(
        ssp,
        observation=obs,
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "age_gyr": Fixed(5.0),
            "log_total_mass": Fixed(10.0),
            "all_params": Fixed(DEFAULT),
        },
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "neb_fesc": Fixed(0.3),
            "neb_fdust_frac": Fixed(0.2),
            "all_params": Fixed(DEFAULT),
            # Cue counts only the ages the 'young' split removes (<= t_birth_yr = 1e7), so
            # both 'young' and 'all' are legal here; with every age counted 'young' raises.
            "lyc_max_age_yr": (
                1.0e7 if dust_attenuation.get("lyc_reprocessed_by", "young") == "young" else "all"
            ),
        },
        dust_attenuation=dust_attenuation,
        redshift=Fixed(0.0),
    )


def _build(ssp, obs, **dust_kwargs):
    return _build_raw(ssp, obs, _dust_attenuation(**dust_kwargs))


class TestOldToNewInternalConfigMapping:
    """Grammar-built vs. internal-config-mapping-built models must agree
    bit-for-bit, for every young/all x EB on/off combination. See module
    docstring for why this, not a bootstrap-head snapshot, is the chosen
    old->new equivalence check.
    """

    @pytest.mark.parametrize("lyc_reprocessed_by", ["young", "all"])
    @pytest.mark.parametrize("lyc_in_energy_balance", [False, True])
    def test_internal_attribute_matches_grammar(
        self,
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        lyc_reprocessed_by,
        lyc_in_energy_balance,
    ):
        m_grammar = _build(
            synthetic_ssp_wide,
            synthetic_tophat_obs,
            lyc_reprocessed_by=lyc_reprocessed_by,
            lyc_in_energy_balance=lyc_in_energy_balance,
        )

        # The "internal config mapping": start from a spec built via the
        # grammar's DEFAULT values, then set the renamed attributes
        # directly -- exactly the Parameters attributes groups.py's parse
        # populates -- bypassing the dust_attenuation dict entirely. A
        # shallow copy is enough (and the only option: Parameters carries a
        # mappingproxy provenance dict that copy.deepcopy cannot pickle) --
        # only the two top-level scalar attributes below are reassigned, on
        # the copy's own __dict__, never mutating anything shared with the
        # original instance.
        m_base = _build(synthetic_ssp_wide, synthetic_tophat_obs)
        spec = copy.copy(m_base.spec)
        spec.dust_lyc_reprocessed_by = lyc_reprocessed_by
        if lyc_reprocessed_by == "all":
            spec.cue_lyc_max_age_yr = "all"  # 'all' pairs with every age counted
        spec.dust_lyc_in_energy_balance = lyc_in_energy_balance
        m_mapped = tengri.SEDModel(spec, synthetic_ssp_wide, observation=synthetic_tophat_obs)

        phot_grammar = np.asarray(m_grammar.predict_photometry({}))
        phot_mapped = np.asarray(m_mapped.predict_photometry({}))
        np.testing.assert_array_equal(phot_grammar, phot_mapped)

        s_grammar = m_grammar.predict_state({})
        s_mapped = m_mapped.predict_state({})
        L_grammar = float(np.asarray(s_grammar.derived["log_L_absorbed"]))
        L_mapped = float(np.asarray(s_mapped.derived["log_L_absorbed"]))
        assert L_grammar == L_mapped, (
            f"log_L_absorbed differs between the grammar build ({L_grammar}) and "
            f"the internal-config-mapping build ({L_mapped}) at "
            f"lyc_reprocessed_by={lyc_reprocessed_by!r}, "
            f"lyc_in_energy_balance={lyc_in_energy_balance!r}"
        )


class TestRenameHints:
    """The two retired keys raise a loud, mapping-carrying error at parse
    time, intercepted before the generic did-you-mean resolver (same
    mechanism as ``_neb_fdust_retired_error``).
    """

    def test_lyc_absorb_all_false_raises_mentioning_young(
        self, synthetic_ssp_wide, synthetic_tophat_obs
    ):
        dust = _dust_attenuation()
        del dust["lyc_reprocessed_by"]
        dust["lyc_absorb_all"] = False
        with pytest.raises(ValueError, match=r"lyc_reprocessed_by.*'young'"):
            _build_raw(synthetic_ssp_wide, synthetic_tophat_obs, dust)

    def test_lyc_absorb_all_true_raises_mentioning_all(
        self, synthetic_ssp_wide, synthetic_tophat_obs
    ):
        dust = _dust_attenuation()
        del dust["lyc_reprocessed_by"]
        dust["lyc_absorb_all"] = True
        with pytest.raises(ValueError, match=r"lyc_reprocessed_by.*'all'"):
            _build_raw(synthetic_ssp_wide, synthetic_tophat_obs, dust)

    def test_eb_include_lyc_raises_mentioning_lyc_in_energy_balance(
        self, synthetic_ssp_wide, synthetic_tophat_obs
    ):
        dust = _dust_attenuation()
        del dust["lyc_in_energy_balance"]
        dust["eb_include_lyc"] = True
        with pytest.raises(ValueError, match="lyc_in_energy_balance"):
            _build_raw(synthetic_ssp_wide, synthetic_tophat_obs, dust)

    def test_hint_intercepted_before_generic_resolver(
        self, synthetic_ssp_wide, synthetic_tophat_obs
    ):
        """The hint names the replacement, not a generic 'did you mean' --
        the retirement interception in ``_check_dict_keys`` must fire before
        the difflib-based suggestion resolver reaches these keys.
        """
        dust = _dust_attenuation()
        del dust["lyc_reprocessed_by"]
        dust["lyc_absorb_all"] = True
        with pytest.raises(ValueError) as excinfo:
            _build_raw(synthetic_ssp_wide, synthetic_tophat_obs, dust)
        assert "renamed" in str(excinfo.value)
        assert "Did you mean" not in str(excinfo.value)


class TestInvalidValues:
    """Parse-time validation: an unknown ``lyc_reprocessed_by`` value lists
    the allowed values; a non-bool ``lyc_in_energy_balance`` is rejected.
    """

    def test_unknown_lyc_reprocessed_by_value_lists_allowed(
        self, synthetic_ssp_wide, synthetic_tophat_obs
    ):
        dust = _dust_attenuation()
        dust["lyc_reprocessed_by"] = "both"
        with pytest.raises(ValueError, match=r"'young'.*'all'|young.*all"):
            _build_raw(synthetic_ssp_wide, synthetic_tophat_obs, dust)

    def test_non_bool_lyc_in_energy_balance_raises(self, synthetic_ssp_wide, synthetic_tophat_obs):
        dust = _dust_attenuation()
        dust["lyc_in_energy_balance"] = 1
        with pytest.raises(ValueError, match="bool"):
            _build_raw(synthetic_ssp_wide, synthetic_tophat_obs, dust)


class TestRoundTrip:
    """``model.spec.to_groups()`` must round-trip both keys through a
    rebuild, at both non-default values, and emit neither key at the
    default (matching the existing retirement round-trip convention).
    """

    @pytest.mark.parametrize("lyc_reprocessed_by", ["young", "all"])
    @pytest.mark.parametrize("lyc_in_energy_balance", [False, True])
    def test_round_trip(
        self,
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        lyc_reprocessed_by,
        lyc_in_energy_balance,
    ):
        m = _build(
            synthetic_ssp_wide,
            synthetic_tophat_obs,
            lyc_reprocessed_by=lyc_reprocessed_by,
            lyc_in_energy_balance=lyc_in_energy_balance,
        )
        groups = m.spec.to_groups()
        atten = groups["dust_attenuation"]
        # Under Cue each legal pairing is the default for its cutoff ('young' with the 1e7
        # cut, 'all' with every age), so the key is never emitted here; the non-default
        # emission is covered with a non-Cue backend below.
        assert "lyc_reprocessed_by" not in atten
        if lyc_in_energy_balance:
            assert atten["lyc_in_energy_balance"] is True
        else:
            assert "lyc_in_energy_balance" not in atten

        m2 = tengri.SEDModel.build(synthetic_ssp_wide, observation=synthetic_tophat_obs, **groups)
        assert m2.spec.dust_lyc_reprocessed_by == lyc_reprocessed_by
        assert bool(m2.spec.dust_lyc_in_energy_balance) == lyc_in_energy_balance

        phot1 = np.asarray(m.predict_photometry({}))
        phot2 = np.asarray(m2.predict_photometry({}))
        np.testing.assert_array_equal(phot1, phot2)


class TestNonDefaultEmission:
    """The key is emitted exactly when it differs from the backend's default."""

    @staticmethod
    def _groups(neb, **dust):
        from tengri import parse_groups

        spec = parse_groups(
            redshift=Fixed(0.1),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb=neb,
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                **dust,
            },
        )
        return spec, spec.to_groups()["dust_attenuation"]

    def test_all_is_emitted_for_a_backend_whose_default_is_young(self):
        spec, atten = self._groups({"type": "ssp"}, lyc_reprocessed_by="all")
        assert atten["lyc_reprocessed_by"] == "all"
        assert spec.dust_lyc_reprocessed_by == "all"

    def test_young_with_an_every_age_cue_is_refused(self):
        from tengri.config.exceptions import ConfigError

        with pytest.raises(ConfigError, match="double-counts"):
            self._groups(
                {"type": "cue", "ionizing_combine": "per_age"}, lyc_reprocessed_by="young"
            )


class TestLycEscapeGeometryKey:
    """#2529's third ``lyc_`` key: the dedicated parse/round-trip contract,
    following exactly the pattern the two classes above use for its
    siblings. The formula itself is
    ``tests/regression/bug/test_2529_lyc_escape_geometry.py``'s job.
    """

    @staticmethod
    def _dust_attenuation(*, lyc_escape_geometry="screened"):
        return {
            "type": "two_component",
            "law_bc": "calzetti",
            "law_diff": "calzetti",
            "tau_bc": Fixed(0.3),
            "tau_diff": Fixed(0.3),
            "all_params": Fixed(DEFAULT),
            "lyc_escape_geometry": lyc_escape_geometry,
            # The hole geometry composes only with 'young', which is no longer the Cue default.
            "lyc_reprocessed_by": "young",
        }

    def _build(self, ssp, obs, lyc_escape_geometry="screened"):
        return _build_raw(
            ssp, obs, self._dust_attenuation(lyc_escape_geometry=lyc_escape_geometry)
        )

    @pytest.mark.parametrize("lyc_escape_geometry", ["birth_cloud_holes", "clear"])
    def test_internal_attribute_matches_grammar(
        self, synthetic_ssp_wide, synthetic_tophat_obs, lyc_escape_geometry
    ):
        """Same ``copy.copy(spec)`` + direct-attribute-set equivalence
        :class:`TestOldToNewInternalConfigMapping` uses for the other two
        keys, here for ``dust_lyc_escape_geometry``."""
        m_grammar = self._build(
            synthetic_ssp_wide, synthetic_tophat_obs, lyc_escape_geometry=lyc_escape_geometry
        )
        m_base = self._build(synthetic_ssp_wide, synthetic_tophat_obs)
        spec = copy.copy(m_base.spec)
        spec.dust_lyc_escape_geometry = lyc_escape_geometry
        m_mapped = tengri.SEDModel(spec, synthetic_ssp_wide, observation=synthetic_tophat_obs)

        phot_grammar = np.asarray(m_grammar.predict_photometry({}))
        phot_mapped = np.asarray(m_mapped.predict_photometry({}))
        np.testing.assert_array_equal(phot_grammar, phot_mapped)

    def test_unknown_value_lists_allowed(self, synthetic_ssp_wide, synthetic_tophat_obs):
        dust = self._dust_attenuation()
        dust["lyc_escape_geometry"] = "both"
        with pytest.raises(ValueError, match=r"screened.*birth_cloud_holes.*clear"):
            _build_raw(synthetic_ssp_wide, synthetic_tophat_obs, dust)

    @pytest.mark.parametrize("lyc_escape_geometry", ["birth_cloud_holes", "clear"])
    def test_round_trip(self, synthetic_ssp_wide, synthetic_tophat_obs, lyc_escape_geometry):
        m = self._build(
            synthetic_ssp_wide, synthetic_tophat_obs, lyc_escape_geometry=lyc_escape_geometry
        )
        groups = m.spec.to_groups()
        atten = groups["dust_attenuation"]
        assert atten["lyc_escape_geometry"] == lyc_escape_geometry

        m2 = tengri.SEDModel.build(synthetic_ssp_wide, observation=synthetic_tophat_obs, **groups)
        assert m2.spec.dust_lyc_escape_geometry == lyc_escape_geometry

        phot1 = np.asarray(m.predict_photometry({}))
        phot2 = np.asarray(m2.predict_photometry({}))
        np.testing.assert_array_equal(phot1, phot2)

    def test_default_not_emitted_in_round_trip(self, synthetic_ssp_wide, synthetic_tophat_obs):
        m = self._build(synthetic_ssp_wide, synthetic_tophat_obs, lyc_escape_geometry="screened")
        groups = m.spec.to_groups()
        assert "lyc_escape_geometry" not in groups["dust_attenuation"]
