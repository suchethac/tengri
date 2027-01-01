# SPDX-License-Identifier: BSD-3-Clause
"""The published parameter table has one correct row per declared parameter."""

import importlib.util
import re
from pathlib import Path

import pytest

from tengri import Fixed, StudentT, Uniform
from tengri.parameters.registry import registry

pytestmark = pytest.mark.contract

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_parameter_tables.py"


@pytest.fixture(scope="module")
def render():
    """``parameter_reference`` from the docs script."""
    spec = importlib.util.spec_from_file_location("generate_parameter_tables", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parameter_reference


@pytest.fixture(scope="module")
def record():
    """A declared parameter to build invented ones from."""
    return registry()["neb_logU"]


def _rows(text):
    return [line for line in text.splitlines() if line.startswith("| `")]


def test_every_declared_parameter_has_exactly_one_row(render):
    names = [re.match(r"\| `([^`]+)`", row)[1] for row in _rows(render(registry()))]
    assert sorted(names) == sorted(registry())


def test_every_declared_parameter_has_a_component(render):
    """A new declaration module needs a heading in ``_SECTIONS``."""
    assert "## Other" not in render(registry())


def test_rows_have_four_cells_and_no_issue_numbers(render):
    for row in _rows(render(registry())):
        assert len(re.findall(r"(?<!\\)\|", row)) == 5, row
        assert not re.search(r"#\d", row), row


@pytest.mark.parametrize(
    ("prior", "free_prior", "cells"),
    [
        (Fixed(1.0), Uniform(0.0, 2.0), "`Fixed(1.0)` | `Uniform(0.0, 2.0)`"),
        (Uniform(0.0, 2.0), None, "`Uniform(0.0, 2.0)` | `Uniform(0.0, 2.0)`"),
        (Fixed(1.0), None, "`Fixed(1.0)` | stays fixed"),
        (Fixed(1.0), Fixed(1.0), "`Fixed(1.0)` | stays fixed"),
        (
            Uniform(0.0, 90.0, default=40.0),
            None,
            "`Uniform(0.0, 90.0)`, default `40` | `Uniform(0.0, 90.0)`, default `40`",
        ),
        (
            Fixed(1.0),
            Uniform(0.0, 2.0, default=1.5),
            "`Fixed(1.0)` | `Uniform(0.0, 2.0)`, default `1.5`",
        ),
        (
            StudentT(0.0, 1.0, 3.0, default=0.5),
            None,
            " | ".join(["`StudentT(mu=0.0, sigma=1.0, df=3.0)`, default `0.5`"] * 2),
        ),
    ],
)
def test_value_and_free_prior(render, record, prior, free_prior, cells):
    row = _rows(render({"p": record._replace(name="p", prior=prior, free_prior=free_prior)}))
    assert row[0].startswith(f"| `p` | {cells} |")


@pytest.mark.parametrize(
    ("description", "units", "cell"),
    [
        ("Width a* of |x| (#12). Second sentence.", "", r"Width a\* of \|x\|"),
        ("Age", "Gyr", r"Age \[Gyr\]"),
        ("Age (Gyr)", "Gyr", "Age (Gyr)"),
        ("(erg/s; >= 0)", "erg/s", "(erg/s; >= 0)"),
        ("See ``a_b*`` e.g. Here", "", "See ``a_b*`` e.g. Here"),
    ],
)
def test_description(render, record, description, units, cell):
    row = _rows(render({"p": record._replace(name="p", description=description, units=units)}))
    assert row[0].endswith(f"| {cell} |")


def test_unknown_component_is_listed_under_other(render, record):
    text = render({"p": record._replace(name="p", owner="tengri.components.unknown")})
    assert text.startswith("## Other")
