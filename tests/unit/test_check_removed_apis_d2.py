# SPDX-License-Identifier: BSD-3-Clause
"""check_removed_apis flags every spelling of the removed Galaxy and SEDModel.fit (#3547 D2)."""

import importlib.util
import sys
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "check_removed_apis.py"
_spec = importlib.util.spec_from_file_location("check_removed_apis", _TOOL)
checker = importlib.util.module_from_spec(_spec)
sys.modules["check_removed_apis"] = checker
_spec.loader.exec_module(checker)


def _hits(source):
    tree = checker._parse(source)
    return [reason for _line, reason in checker.scan_tree(tree)]


@pytest.mark.parametrize(
    "source",
    [
        "from tengri import Galaxy",
        "g = Galaxy(ssp=s)",
        "g = tengri.Galaxy(ssp=s)",
        "g = Galaxy.from_arrays(x)",
        "g = tengri.Galaxy.from_observation(o)",
        "g = tengri.Galaxy.load_result(p)",
        "m = SEDModel.build(**r)\nm.fit(d, n)",
        "SEDModel.build(**r).fit(d, n)",
        "tengri.SEDModel.build(**r).fit(d, n)",
        "SEDModel(spec, ssp).fit(d, n)",
    ],
)
def test_every_spelling_of_a_removed_entry_point_is_flagged(source):
    assert _hits(source), source


@pytest.mark.parametrize(
    "source",
    [
        "m = SEDModel.build(**r)\nForwardModel.build(sed=m).fit(d, n)",
        "ForwardModel.build(sed=SEDModel.build(**r)).fit(d, n)",
        "fm = ForwardModel.build(sed=m)\nfm.fit(d, n)",
        "model = ForwardModel.build(sed=m)\nmodel.fit(d, n)",
        "cat = Catalog(m, galaxies)\ncat.fit()",
    ],
)
def test_the_forward_model_spelling_is_allowed(source):
    assert not _hits(source), source


@pytest.mark.parametrize(
    "text",
    [
        "Use model.fit(data, noise) to get a Posterior.",
        'raise ValueError("produced by model.fit()")',
        "    >>> post = model.fit(data, noise, method='map')",
        "result = SEDModel.build(**r).fit(d, n)",
        "See Galaxy.from_arrays for the one-liner.",
        ".. autoclass:: tengri.Galaxy",
    ],
)
def test_prose_that_advises_the_removed_spelling_is_flagged(text):
    assert list(checker.advice_lines(text)), text


@pytest.mark.parametrize(
    "text",
    [
        "Use forward.fit(data, noise) to get a Posterior.",
        "model = ForwardModel.build(sed=sed)\nresult = model.fit(data, noise)",
        "fm = tengri.ForwardModel.build(sed=sed)\nfm.fit(data, noise)",
        "SEDModel.fit() was removed (#3547 D2): use ForwardModel.fit",
        "ForwardModel.build(sed=model).fit(d, n)",
        "cat = Catalog(model, rows)\ncat.fit()",
    ],
)
def test_legitimate_forward_model_text_is_not_flagged(text):
    assert not list(checker.advice_lines(text)), text
