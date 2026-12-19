# SPDX-License-Identifier: BSD-3-Clause
"""Contract test for ``tengri.describe`` multi-match semantics (D19).

``describe('cue')`` renders every match, each block labeled with its group,
and never errors on an ambiguous name. ``group=`` narrows to one group; an
unknown name or group raises ``KeyError``. A single match still returns the
plain record as before.
"""

import pytest

import tengri
from tengri.registry import _DescribeRecord, _DescribeResults

pytestmark = pytest.mark.contract


def test_describe_cue_lists_every_match_labeled_by_group():
    """``cue`` is registered as both an AGN block (NLR) and a nebular backend;
    describe with no group shows both, each self-labeled."""
    result = tengri.describe("cue")
    assert isinstance(result, _DescribeResults), f"got {type(result).__name__}"
    rendered = repr(result)
    # One block per match.
    assert rendered.count("  name       cue") == 2, rendered
    assert "nebular_backend" in rendered, rendered
    assert "agn_block" in rendered, rendered
    # Each block carries its own group label.
    assert rendered.count("  group") == 2, rendered


def test_describe_cue_group_neb_is_only_the_nebular_backend():
    result = tengri.describe("cue", group="neb")
    assert isinstance(result, _DescribeRecord)
    rendered = repr(result)
    assert "nebular_backend" in rendered, rendered
    assert "agn_block" not in rendered, rendered


def test_describe_cue_group_agn_is_only_the_nlr_block():
    result = tengri.describe("cue", group="agn")
    assert isinstance(result, _DescribeRecord)
    rendered = repr(result)
    assert "agn_block" in rendered, rendered
    assert "nlr" in rendered, rendered
    assert "nebular_backend" not in rendered, rendered


def test_describe_unknown_name_raises_keyerror():
    with pytest.raises(KeyError, match="no_such_name_xyz"):
        tengri.describe("no_such_name_xyz")


def test_describe_unknown_group_raises_keyerror_naming_valid_groups():
    with pytest.raises(KeyError) as exc:
        tengri.describe("cue", group="no_such_group")
    message = str(exc.value)
    assert "no_such_group" in message, message
    assert "cue" in message, message
    # Names at least one group that does match the name.
    assert any(group in message for group in ("nebular_backend", "agn_block", "nlr")), message


def test_describe_single_match_returns_plain_record():
    """A name registered once still returns a single record (no regression)."""
    result = tengri.describe("calzetti")
    assert isinstance(result, _DescribeRecord)
    assert "calzetti" in repr(result)


def test_removed_dust_list_laws_raises_naming_list_dust_laws():
    """``tengri.dust.list_laws`` and the attenuation re-export are gone;
    access raises TengriError naming tengri.list_dust_laws()."""
    with pytest.raises(tengri.TengriError, match="list_dust_laws"):
        tengri.dust.list_laws  # noqa: B018 — attribute access must raise
    with pytest.raises(tengri.TengriError, match="list_dust_laws"):
        tengri.dust.list_laws()
    with pytest.raises(AttributeError, match="list_dust_laws"):
        tengri.components.dust.attenuation.list_laws  # noqa: B018
    # Absent to introspection: hasattr and getattr-with-default must not raise.
    assert not hasattr(tengri.dust, "list_laws")
    assert getattr(tengri.components.dust.attenuation, "list_laws", None) is None
    # Python turns a module __getattr__ AttributeError into its generic ImportError.
    with pytest.raises(ImportError):
        from tengri.components.dust.attenuation import list_laws  # noqa: F401


def test_dust_list_laws_is_the_top_level_lister():
    rows = tengri.list_dust_laws()
    assert isinstance(rows, tengri.registry._RegistryTable)
    assert rows, "no attenuation laws"
    assert "fn" not in repr(rows)


def test_group_vocabulary_names_real_groups_and_live_kinds():
    """Every ``group=`` key is a build group of ``SEDModel.build``, and every kind it
    selects is the ``kind`` of at least one row some menu lister returns, so the
    vocabulary cannot drift from the menus it filters."""
    from tengri.parameters.groups import _GROUP_STRUCTURAL_KEYS
    from tengri.registry import _DESCRIBE_GROUP_KINDS, _every_menu_lister

    build_groups = {k for k in _GROUP_STRUCTURAL_KEYS if "." not in k}
    live_kinds = {row.get("kind") for fn in _every_menu_lister() for row in fn()}
    for group, kinds in _DESCRIBE_GROUP_KINDS.items():
        assert group in build_groups, f"{group!r} is not a SEDModel.build group"
        for kind in kinds:
            assert kind in live_kinds, f"group {group!r} selects {kind!r}, which no menu lists"


def test_string_key_on_several_matches_names_the_groups():
    """Indexing a multi-match result by field must not silently read the first match."""
    result = tengri.describe("cue")
    with pytest.raises(KeyError, match="group="):
        result["kind"]


def test_a_build_group_name_means_that_group_not_a_category():
    """``powerlaw`` is an AGN disc block and a radio AGN block (category ``agn``);
    ``group='agn'`` is the AGN build group and must not return the radio block."""
    got = tengri.describe("powerlaw", group="agn")
    recs = got if isinstance(got, list) else [got]
    assert recs, "powerlaw should be an AGN block"
    assert {r["kind"] for r in recs} <= {"agn_block", "agn_model"}, [r["kind"] for r in recs]
    radio = tengri.describe("powerlaw", group="radio")
    radio = radio if isinstance(radio, list) else [radio]
    assert {r["kind"] for r in radio} == {"radio_block"}
