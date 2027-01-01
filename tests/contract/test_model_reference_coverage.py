# SPDX-License-Identifier: BSD-3-Clause
"""The model reference coverage check warns on a missing model and fails on its own rot."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import check_model_reference_coverage as guard

pytestmark = pytest.mark.contract


@pytest.fixture
def one_missing(monkeypatch, tmp_path):
    """Two registered models; the pages describe only the first."""
    (tmp_path / "dust.md").write_text("The `alpha` law.\n")
    (tmp_path / "parameters.md").write_text("| `beta` |\n")
    monkeypatch.setattr(guard, "PAGES", tmp_path)
    monkeypatch.setattr(guard, "census", lambda: ["list_dust_laws:alpha", "list_agn:disc/beta"])
    monkeypatch.setattr(guard, "NOT_DESCRIBED", {})


def test_missing_model_warns_and_fails_only_when_strict(one_missing, capsys):
    assert guard.main([]) == 0
    warnings = [x for x in capsys.readouterr().out.splitlines() if x.startswith("::warning")]
    assert len(warnings) == 1 and warnings[0].endswith("list_agn:disc/beta")
    assert guard.main(["--strict"]) == 1


def test_listed_exemption_silences_the_warning(one_missing, monkeypatch, capsys):
    monkeypatch.setattr(guard, "NOT_DESCRIBED", {"list_agn:disc/beta": "reason"})
    assert guard.main(["--strict"]) == 0
    assert "::warning" not in capsys.readouterr().out


@pytest.mark.parametrize("key", ["list_dust_laws:gone", "list_dust_laws:alpha"])
def test_stale_or_needless_exemption_fails(one_missing, monkeypatch, key):
    monkeypatch.setattr(guard, "NOT_DESCRIBED", {key: "reason"})
    assert guard.main([]) == 1


def test_empty_census_fails(one_missing, monkeypatch):
    monkeypatch.setattr(guard, "census", lambda: [])
    assert guard.main([]) == 1


def test_live_census_holds_models_and_not_settings():
    keys = guard.census()
    assert {"list_dust_laws:calzetti", "list_agn_blocks:torus/skirtor"} <= set(keys)
    assert not [k for k in keys if k.startswith(("list_parameters", "list_inference_methods"))]
