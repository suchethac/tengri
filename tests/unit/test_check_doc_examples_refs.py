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
