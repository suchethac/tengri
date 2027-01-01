# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the #3358 rules in tools/check_removed_apis.py.

The rules: ``from tengri import Model`` (and ParamSpec, HierarchicalFitter,
SpectroscopyConfig), ``.precompute_spectroscopy(`` as a model method (the
module-level function stays valid), a free ``sfh_tsnorm_peak_lbt_gyr=`` prior,
and python fences in docs markdown.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

tools_dir = Path(__file__).parent.parent.parent / "tools"
sys.path.insert(0, str(tools_dir))

import check_removed_apis as guard

pytestmark = pytest.mark.contract


def _reasons(tmp_path: Path, name: str, source: str) -> list[str]:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return [reason for _where, reason in guard.scan_file(path)]


@pytest.mark.parametrize(
    "name", ["Model", "ParamSpec", "HierarchicalFitter", "SpectroscopyConfig"]
)
def test_removed_top_level_import_is_flagged(tmp_path, name):
    found = _reasons(tmp_path, "s.py", f"from tengri import {name}\n")
    assert len(found) == 1
    assert f"`tengri.{name}` was removed" in found[0]


@pytest.mark.parametrize(
    "source",
    [
        "import tengri\ntengri.list_presets()\n",
        "import tengri as tg\ntg.presets.describe_preset('x')\n",
        "from tengri.presets import describe_preset\n",
        "import tengri.presets\n",
    ],
)
def test_every_spelling_of_the_presets_package_is_flagged(tmp_path, source):
    found = _reasons(tmp_path, "s.py", source)
    assert len(found) == 1
    assert "was removed (#3547)" in found[0]


def test_an_attribute_of_another_module_is_not_flagged(tmp_path):
    assert _reasons(tmp_path, "s.py", "import other\nother.presets\nother.Model\n") == []


def test_canonical_top_level_import_is_not_flagged(tmp_path):
    src = "from tengri import SEDModel, Parameters, Spectroscopy, PopulationFitter\n"
    assert _reasons(tmp_path, "s.py", src) == []


@pytest.mark.parametrize(
    "src",
    [
        "from tengri import SEDModel\nm = SEDModel.from_config('ssp.h5')\n",
        "import tengri\nm = tengri.SEDModel.from_config('ssp.h5')\n",
    ],
)
def test_sedmodel_from_config_is_flagged(tmp_path, src):
    found = _reasons(tmp_path, "s.py", src)
    assert len(found) == 1 and "SEDModel.from_config" in found[0]


def test_other_from_config_is_not_flagged(tmp_path):
    assert not _reasons(tmp_path, "s.py", "b = Bibliography.from_config(None)\n")


def test_model_method_precompute_spectroscopy_is_flagged(tmp_path):
    found = _reasons(tmp_path, "s.py", "model.precompute_spectroscopy(wave)\n")
    assert len(found) == 1
    assert "approx=SpectrumPrecomp()" in found[0]


@pytest.mark.parametrize(
    "method",
    ["predict_rest_sed", "predict_obs_sed", "predict_magnitudes", "predict_luminosity"],
)
def test_removed_sed_model_method_is_flagged(tmp_path, method):
    found = _reasons(tmp_path, "s.py", f"model.{method}(params)\n")
    assert len(found) == 1
    assert f"SEDModel.{method}" in found[0]
    assert "#3547" in found[0]


def test_private_sed_model_method_is_not_flagged(tmp_path):
    src = "model._predict_rest_sed(params)\nmodel._predict_obs_sed(params)\n"
    assert _reasons(tmp_path, "s.py", src) == []


def test_module_level_precompute_spectroscopy_is_not_flagged(tmp_path):
    src = (
        "from tengri.components.stellar.sps import precompute\n"
        "precompute.precompute_spectroscopy(ssp, wave)\n"
    )
    assert _reasons(tmp_path, "s.py", src) == []


def test_bare_imported_precompute_spectroscopy_is_not_flagged(tmp_path):
    src = (
        "from tengri.components.stellar.sps.precompute import precompute_spectroscopy\n"
        "precompute_spectroscopy(ssp, wave)\n"
    )
    assert _reasons(tmp_path, "s.py", src) == []


@pytest.mark.parametrize(
    "name,replacement",
    [
        ("predict_hbeta", "model.predict(params).lines.hbeta"),
        ("predict_derived", "model.predict(params).properties"),
        ("predict_emission_lines", "model.predict(params).lines"),
        ("predict_photometry_components", "SEDModel.predict_photometry(params)"),
        (
            "predict_spectrum_components",
            "SEDModel.predict_spectrum(params, wave_obs=...)",
        ),
    ],
)
def test_removed_sed_model_method_call_is_flagged(tmp_path, name, replacement):
    found = _reasons(tmp_path, "s.py", f"model.{name}({{}})\n")
    assert len(found) == 1
    assert replacement in found[0]


def test_private_routes_and_predict_surface_are_not_flagged(tmp_path):
    src = (
        "model._predict_derived(params)\n"
        "model._predict_emission_lines(params)\n"
        "model._photometry_via_state(params)\n"
        "model._spectrum_via_state(params, wave_obs=wave_obs)\n"
        "model.predict_photometry(params)\n"
        "model.predict_spectrum(params, wave_obs=wave_obs)\n"
        "model.predict(params).lines.hbeta\n"
    )
    assert _reasons(tmp_path, "s.py", src) == []


def test_free_gyr_prior_is_flagged(tmp_path):
    src = "build(sfh_tsnorm_peak_lbt_gyr=Uniform(0.5, 12.0))\n"
    found = _reasons(tmp_path, "s.py", src)
    assert len(found) == 1
    assert "Fixed-only alias" in found[0]
    assert "sfh_tsnorm_peak_lbt_frac" in found[0]


def test_free_gyr_sentinel_is_flagged(tmp_path):
    assert _reasons(tmp_path, "s.py", "build(sfh_tsnorm_peak_lbt_gyr=FREE)\n")


@pytest.mark.parametrize(
    "src",
    [
        'SEDModel.build(sfh={"type": "tsnorm", "peak_lbt_gyr": Uniform(0.5, 12.0)})\n',
        'sfh = {"type": "tsnorm", "peak_lbt_gyr": tengri.Uniform(0.5, 12.0)}\n',
        'SEDModel.build(sfh={"type": "tsnorm", "peak_lbt_gyr": FREE})\n',
        "Parameters(sfh_tsnorm_peak_lbt_gyr=Uniform(0.5, 12.0))\n",
        "dict(peak_lbt_gyr=Gaussian(5.0, 1.0))\n",
    ],
    ids=["build-dict", "module-dict", "free-sentinel", "flat-keyword", "dict-call"],
)
def test_free_gyr_dict_form_is_flagged(tmp_path, src):
    found = _reasons(tmp_path, "s.py", src)
    assert found, f"expected a Gyr-prior hit for {src!r}"
    assert any("Fixed-only alias" in r for r in found)


def test_free_gyr_dict_names_its_frac_twin(tmp_path):
    found = _reasons(tmp_path, "s.py", 'sfh = {"peak_lbt_gyr": Uniform(1.0, 2.0)}\n')
    assert len(found) == 1
    assert "`peak_lbt_frac`" in found[0]


@pytest.mark.parametrize(
    "src",
    [
        'sfh = {"type": "tsnorm", "peak_lbt_gyr": 2.0}\n',
        'sfh = {"type": "tsnorm", "peak_lbt_gyr": Fixed(2.0)}\n',
        'sfh = {"type": "tsnorm", "peak_lbt_frac": Uniform(0.1, 0.9)}\n',
        'sfh = {"type": "tsnorm", "width_gyr": Uniform(0.3, 5.0)}\n',
        'sfh = {"type": "tsnorm", "peak_lbt_gyr": float(peak)}\n',
        'sfh = {"type": "tsnorm", "peak_lbt_gyr": jnp.asarray(2.0)}\n',
        'd = {"sfh_tsnorm_peak_lbt_gyr": ParamDef("doc", _lo_positive, "", Fixed(5.0))}\n',
        "build(sfh_tsnorm_peak_lbt_gyr=jnp.asarray(2.0))\n",
    ],
    ids=[
        "bare-number",
        "fixed",
        "frac-prior",
        "other-gyr-key",
        "float-call",
        "asarray",
        "paramdef",
        "keyword-asarray",
    ],
)
def test_pinned_or_frac_dict_form_is_not_flagged(tmp_path, src):
    assert _reasons(tmp_path, "s.py", src) == []


@pytest.mark.parametrize(
    "value", ["Fixed(2.0)", "tengri.Fixed(2.0)", "2.0", "5"], ids=["fixed", "attr", "float", "int"]
)
def test_pinned_gyr_value_is_not_flagged(tmp_path, value):
    assert _reasons(tmp_path, "s.py", f"build(sfh_tsnorm_peak_lbt_gyr={value})\n") == []


def test_frac_prior_is_not_flagged(tmp_path):
    src = "build(sfh_tsnorm_peak_lbt_frac=Uniform(0.07, 0.87))\n"
    assert _reasons(tmp_path, "s.py", src) == []


def test_notebook_code_cell_is_scanned(tmp_path):
    import json

    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["from tengri import Model\n"]},
            {"cell_type": "code", "source": ["from tengri import ParamSpec\n"]},
        ]
    }
    path = tmp_path / "n.ipynb"
    path.write_text(json.dumps(nb))
    found = list(guard.scan_file(path))
    assert [where for where, _ in found] == ["cell 2"]


def test_docs_fence_is_scanned_but_prose_is_not(tmp_path):
    text = (
        "Prose may name `from tengri import Model` freely.\n\n"
        "```python\nfrom tengri import HierarchicalFitter\n```\n"
    )
    path = tmp_path / "page.md"
    path.write_text(text)
    found = list(guard.scan_file(path))
    assert len(found) == 1
    assert found[0][0].startswith("fence at line 3")


def test_markdown_is_scanned_only_under_docs(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "REPO_ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "bench").mkdir()
    (tmp_path / "docs" / "a.md").write_text("x")
    (tmp_path / "bench" / "b.md").write_text("x")
    names = {p.name for p in guard.iter_files(["docs", "bench"])}
    assert names == {"a.md"}


def test_history_snapshot_is_excluded_from_fence_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "REPO_ROOT", tmp_path)
    hist = tmp_path / "docs" / "dev" / "history"
    hist.mkdir(parents=True)
    (hist / "old.md").write_text("x")
    (tmp_path / "docs" / "dev" / "live.md").write_text("x")
    names = {p.name for p in guard.iter_files(["docs"])}
    assert names == {"live.md"}


def test_main_exit_code_follows_hits(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(guard, "REPO_ROOT", tmp_path)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "bad.py").write_text("from tengri import Model\n")
    assert guard.main(["--root", "scripts"]) == 1
    assert "bad.py" in capsys.readouterr().out
    (tmp_path / "scripts" / "bad.py").write_text("from tengri import SEDModel\n")
    assert guard.main(["--root", "scripts"]) == 0


@pytest.mark.parametrize(
    "method, replacement",
    [
        (
            "predict_sfh_quantities",
            'predict_properties(params, names=("stellar_mass", "sfr_100myr"))',
        ),
        (
            "predict_sed_quantities",
            'predict_properties(params, names=("l_bol", "m_uv"))',
        ),
        (
            "predict_sfh_quantities_components",
            'predict_properties(params, names=("stellar_mass", "sfr_100myr"))',
        ),
        (
            "predict_sed_quantities_components",
            'predict_properties(params, names=("l_bol", "m_uv"))',
        ),
        ("predict_radio_quantities", "model.predict(params).radio"),
        ("predict_xray_quantities", "model.predict(params).xray"),
        ("predict_ionizing_quantities", "model.predict(params).ionizing"),
    ],
)
def test_removed_predict_methods_are_flagged(tmp_path, method, replacement):
    """Each of the seven predict_* methods removed in #3547 is flagged with its replacement."""
    src = f"model = SEDModel.build()\nmodel.{method}({{}})\n"
    path = tmp_path / "test.py"
    path.write_text(src)
    reasons = [reason for _where, reason in guard.scan_file(path)]
    assert len(reasons) == 1, f"expected 1 reason, got {reasons}"
    assert replacement in reasons[0], f"unexpected reason: {reasons[0]}"


@pytest.mark.parametrize("method", sorted(guard._APPROX_METHODS))
def test_fast_keyword_is_flagged(tmp_path, method):
    """``fast=`` on a method that takes ``approx=`` is flagged; ``approx=`` is not."""
    path = tmp_path / "test.py"
    path.write_text(f"out = obj.{method}(fast=True)\n")
    reasons = [reason for _where, reason in guard.scan_file(path)]
    assert len(reasons) == 1 and "`approx=`" in reasons[0], reasons
    path.write_text(f"out = obj.{method}(approx=True)\nother = tool.run(fast=True)\n")
    assert not list(guard.scan_file(path))
