# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for docstring reference checks in tools/check_doc_examples.py."""

import importlib.util
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "check_doc_examples.py"
_spec = importlib.util.spec_from_file_location("check_doc_examples", _TOOL)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("text", "enclosing_attrs", "mod_ns", "defined_names", "expected"),
    [
        (
            ":meth:`SEDModel.predict_line_luminosities`",
            None,
            {},
            set(),
            ["cross-reference `SEDModel.predict_line_luminosities` does not resolve"],
        ),
        (
            "See Also\n--------\nMissingThing : a symbol",
            None,
            {},
            set(),
            ["See Also entry `MissingThing` does not resolve"],
        ),
        (
            "See Also\n--------\n:meth:`MissingClass.predict`",
            None,
            {},
            set(),
            [
                "cross-reference `MissingClass.predict` does not resolve",
                "See Also entry `MissingClass.predict` does not resolve",
            ],
        ),
        (
            "See Also\n--------\na, b : text",
            None,
            {"a": object()},
            set(),
            ["See Also entry `b` does not resolve"],
        ),
        (
            ":func:`tengri.no_such_name`",
            None,
            {},
            set(),
            ["cross-reference `tengri.no_such_name` does not resolve"],
        ),
    ],
)
def test_reference_violations_flags_bad_targets(
    text, enclosing_attrs, mod_ns, defined_names, expected
):
    assert mod._reference_violations(text, enclosing_attrs, mod_ns, defined_names) == expected


@pytest.mark.parametrize(
    ("text", "enclosing_attrs", "mod_ns", "defined_names"),
    [
        (":meth:`predict`", {"predict"}, {}, set()),
        (":func:`my_func`", None, {"my_func": object()}, set()),
        (":func:`internal_helper`", None, {}, {"internal_helper"}),
        (":func:`jax.numpy.where`", None, {}, set()),
        (":func:`numpy.asarray`", None, {}, set()),
        (":func:`blackjax.nuts`", None, {}, set()),
        (":func:`json.loads`", None, {}, set()),
        (":class:`ValueError`", None, {}, set()),
        (":meth:`SEDModel.build()`", None, {}, set()),
        (":func:`~SEDModel.build`", None, {}, set()),
        (
            "See Also\n--------\nAlpha : a symbol\n    See the citation.",
            None,
            {"Alpha": object()},
            set(),
        ),
        (
            "See Also\n--------\njax.numpy.where : external helper",
            None,
            {},
            set(),
        ),
    ],
)
def test_reference_violations_accepts_valid_targets(text, enclosing_attrs, mod_ns, defined_names):
    assert mod._reference_violations(text, enclosing_attrs, mod_ns, defined_names) == []


def test_missing_docs_path_is_flagged():
    assert mod._docs_path_violations("see docs/no_such_page.md") == [
        "docs path `docs/no_such_page.md` named in src does not exist on disk"
    ]


def test_existing_docs_path_is_not_flagged():
    assert mod._docs_path_violations("see docs/dev/NAMING_CONTRACT.md") == []


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("Alpha : a symbol\nBeta : another", ["Alpha", "Beta"]),
        ("a, b : text", ["a", "b"]),
        (":meth:`MissingClass.predict`", ["MissingClass.predict"]),
        ("    indented prose is not an entry", []),
        ("#1234 tracked.", []),
    ],
)
def test_see_also_names(body, expected):
    assert mod._see_also_names(body) == expected


def test_docstring_contexts_track_enclosing_class(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text(
        '''"""Module docs."""


class Galaxy:
    """Class docs."""

    redshift = 0.0

    def predict(self):
        """Method docs."""
'''
    )
    assert list(mod._docstring_contexts(path)) == [
        ("Module docs.", None),
        ("Class docs.", {"redshift", "predict"}),
        ("Method docs.", {"redshift", "predict"}),
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("SEDModel.build", "SEDModel.build"),
        ("  SEDModel .\n build ", "SEDModel.build"),
        ("~tengri.forward.SEDModel", "tengri.forward.SEDModel"),
        ("SEDModel.build()", "SEDModel.build"),
        ("~tengri.forward.SEDModel.build()", "tengri.forward.SEDModel.build"),
    ],
)
def test_clean_target(raw, expected):
    assert mod._clean_target(raw) == expected


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("at 3000 nm", [(3000.0, 3000.0, "at 3000 nm")]),
        ("reference 5100 Å", [(510.0, 5100.0, "reference 5100 Å")]),
        ("reference 5100 A", [(510.0, 5100.0, "reference 5100 A")]),
        ("at 12 um", [(12000.0, 12.0, "at 12 um")]),
        ("at 1 micron", [(1000.0, 1.0, "at 1 micron")]),
        # Ranges are not reference points.
        ("Typical 10-30 um", []),
        ("Typical 50-200 nm", []),
        # No keyword means no extraction.
        ("lambda*L_lambda(5100Å)", []),
        ("no wavelength here", []),
        # Multiple reference points.
        (
            "at 5100 Å and at 12 um",
            [(510.0, 5100.0, "at 5100 Å"), (12000.0, 12.0, "at 12 um")],
        ),
    ],
)
def test_extract_reference_points(description, expected):
    assert mod._extract_reference_points(description) == expected


def test_value_in_sources_finds_constant(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text("LAMBDA_5100_NM = 510.0\n")
    assert mod._value_in_sources(510.0, 5100.0, [path]) is True


def test_value_in_sources_finds_bare_literal(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text("x = l5100 / 510.0\n")
    assert mod._value_in_sources(510.0, 5100.0, [path]) is True


def test_value_in_sources_ignores_comments_and_docstrings(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text(
        '"""The 3000 Angstrom bump."""\n# measured over 3000 random draws\nx = 510.0\n'
    )
    # 3000 appears only in comment/docstring, so it must not match.
    assert mod._value_in_sources(3000.0, 3000.0, [path]) is False
    # 510.0 is a real constant, so it matches.
    assert mod._value_in_sources(510.0, 510.0, [path]) is True


def test_value_in_sources_original_unit_matches(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text("lam = 12.0\n")
    # 12 um = 12000 nm; 12.0 (original unit) appears in the file.
    assert mod._value_in_sources(12000.0, 12.0, [path]) is True


def test_value_in_sources_missing_value(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text("x = 510.0\n")
    assert mod._value_in_sources(3000.0, 3000.0, [path]) is False


def test_grahsp_reference_check_passes_on_current_declarations():
    """The check must pass on the agn_grahsp_* declarations as committed."""
    violations = mod._check_grahsp_reference_wavelengths()
    assert violations == [], violations


def test_grahsp_reference_check_catches_planted_wrong_wavelength():
    """Plant a wrong wavelength and prove the check fails, then passes on current declarations."""
    import tengri.components.agn._params as params_mod

    original = params_mod.PARAMS
    declarations = list(original)
    # Find the first agn_grahsp_* declaration to corrupt.
    idx = next(i for i, d in enumerate(declarations) if d.name.startswith("agn_grahsp_"))
    bad = declarations[idx]._replace(description="GRAHSP at 99999 nm (wrong reference).")
    bad_params = tuple([*declarations[:idx], bad, *declarations[idx + 1 :]])

    violations = mod._check_grahsp_reference_wavelengths(bad_params)
    assert any("agn_grahsp" in v and "99999" in v for v in violations), violations

    # Current declarations pass.
    violations = mod._check_grahsp_reference_wavelengths(original)
    assert violations == [], violations
