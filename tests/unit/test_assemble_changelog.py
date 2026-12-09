# SPDX-License-Identifier: BSD-3-Clause
"""tools/assemble_changelog.py folds fragments into [Unreleased] and deletes them."""

import importlib.util
from pathlib import Path

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "assemble_changelog.py"
_spec = importlib.util.spec_from_file_location("assemble_changelog", _TOOL)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


_LOG = "## [Unreleased]\n\n### Fixed\n- old fix\n\n## [1.0]\n\n### Added\n- old\n"


def _setup(tmp_path):
    log = tmp_path / "CHANGELOG.md"
    log.write_text(_LOG)
    frags = tmp_path / "changelog.d"
    frags.mkdir()
    (frags / "README.md").write_text("readme")
    (frags / "a.md").write_text("Fixed\n- new fix\n")
    (frags / "b.md").write_text("Added\n- new feature\n")
    return log, frags


def test_fragments_fold_into_unreleased(tmp_path):
    log, frags = _setup(tmp_path)
    count, _ = mod.assemble(log, frags, write=True)
    assert count == 2
    assert log.read_text() == (
        "## [Unreleased]\n\n### Fixed\n- new fix\n- old fix\n\n### Added\n- new feature\n"
        "\n## [1.0]\n\n### Added\n- old\n"
    )
    assert [p.name for p in frags.iterdir()] == ["README.md"]


def test_default_run_is_dry(tmp_path):
    log, frags = _setup(tmp_path)
    count, section = mod.assemble(log, frags)
    assert count == 2
    assert "- new fix" in section and "- new feature" in section
    assert log.read_text() == _LOG
    assert sorted(p.name for p in frags.iterdir()) == ["README.md", "a.md", "b.md"]
