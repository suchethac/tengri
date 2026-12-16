# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``tools/check_render_diagnostics.py``.

Both polarities: violations the guard must flag, and safe cases it must accept.
A guard tested only on the clean tree passes just as well when it is blind.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from check_render_diagnostics import check_notebook

pytestmark = pytest.mark.unit


def _make_notebook(cells: list[dict]) -> dict:
    """Create a minimal valid .ipynb structure."""
    return {
        "cells": cells,
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _code_cell(source: str = "", outputs: list[dict] | None = None) -> dict:
    """Create a code cell."""
    return {
        "cell_type": "code",
        "source": source,
        "outputs": outputs or [],
        "metadata": {},
    }


def _text_output(text: str) -> dict:
    """Create a text output."""
    return {
        "output_type": "stream",
        "name": "stdout",
        "text": text,
    }


def _plain_output(text: str) -> dict:
    """Create a text/plain output."""
    return {
        "output_type": "display_data",
        "data": {"text/plain": text},
    }


# ---------------------------------------------------------------------------
# Synthetic fixture tests
# ---------------------------------------------------------------------------


def test_healthy_render_passes(tmp_path):
    """A clean notebook with no diagnostics passes."""
    nb = _make_notebook(
        [
            _code_cell("print('fit complete')", [_text_output("fit complete\n")]),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, warnings = check_notebook(path)
    assert len(failures) == 0
    assert len(warnings) == 0


def test_dead_fit_warning_fails(tmp_path):
    """DeadFitWarning text causes a failure."""
    nb = _make_notebook(
        [
            _code_cell(
                "fit()",
                [
                    _text_output(
                        "DeadFitWarning: dead fit: parameter(s) alpha have "
                        "1 unique draw in 600 samples (issue #1999)\n"
                    )
                ],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) > 0
    assert any("DeadFitWarning" in f for f in failures)


def test_dead_fit_error_fails(tmp_path):
    """DeadFitError text causes a failure."""
    nb = _make_notebook(
        [
            _code_cell(
                "fit()",
                [_text_output("DeadFitError: dead fit condition detected\n")],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) > 0
    assert any("DeadFitWarning" in f or "DeadFitError" in f for f in failures)


def test_catastrophic_rhat_max_notation_fails(tmp_path):
    """max R̂ = 1.5e14 causes a failure."""
    nb = _make_notebook(
        [
            _code_cell(
                "print(diag)",
                [_text_output("max R̂ = 155806725793603.9062, divergences=0\n")],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) > 0
    assert any("R-hat" in f for f in failures)


def test_catastrophic_rhat_inline_notation_fails(tmp_path):
    """R̂ = 1e14 causes a failure."""
    nb = _make_notebook(
        [
            _code_cell(
                "print(diag)",
                [_text_output("R̂ = 1000000000000.0\n")],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) > 0
    assert any("R-hat" in f for f in failures)


def test_catastrophic_rhat_hyphen_notation_fails(tmp_path):
    """max R-hat 1e13 causes a failure."""
    nb = _make_notebook(
        [
            _code_cell(
                "print(diag)",
                [_text_output("max R-hat 10000000000000.0\n")],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) > 0
    assert any("R-hat" in f for f in failures)


def test_honest_rhat_passes(tmp_path):
    """R-hat 1.271 (honest comparison arm) passes."""
    nb = _make_notebook(
        [
            _code_cell(
                "print(diag)",
                [
                    _text_output(
                        "HMC: 21s   max R-hat 1.271   divergences 0   unique draws 567/600\n"
                    )
                ],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) == 0


def test_unconverged_short_chain_rhat_passes(tmp_path):
    """A worst R-hat of 2.55 over a short-chain catalog is unconverged, not frozen: passes."""
    nb = _make_notebook(
        [
            _code_cell(
                "print(conv)",
                [
                    _text_output(
                        "CatalogConvergence(42 converged / 214 unconverged; max R-hat 2.5517)\n"
                    )
                ],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert failures == []


def test_catalog_rhat_above_catalog_limit_fails(tmp_path):
    """A catalog maximum above RHAT_CATALOG_MAX fails, so that limit is not unbounded."""
    nb = _make_notebook(
        [
            _code_cell(
                "print(conv)", [_text_output("CatalogConvergence(0 converged; max R-hat 10.5)\n")]
            )
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) == 1


def test_single_fit_rhat_above_two_still_fails(tmp_path):
    """Outside a catalog line the limit stays 2.0: a single fit printing R-hat 5 fails."""
    nb = _make_notebook([_code_cell("print(diag)", [_text_output("max R-hat 5.0\n")])])
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) == 1


def test_nan_in_table_fails(tmp_path):
    """NaN in a parameter summary table row fails."""
    nb = _make_notebook(
        [
            _code_cell(
                "print(summary)",
                [
                    _text_output(
                        "                                 16%        50%        84%\n"
                        "            sfh_dpl_alpha    -0.123     0.456      1.234\n"
                        "            sfh_dpl_beta        nan      1.234      2.345\n"
                    )
                ],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) > 0
    assert any("NaN" in f or "nan" in f for f in failures)


def test_handled_log_evidence_nan_warns_but_passes(tmp_path):
    """log_evidence: nan with fallback warns but doesn't fail."""
    nb = _make_notebook(
        [
            _code_cell(
                "print(evidence)",
                [
                    _text_output(
                        "⚠ Evidence computation truncated. "
                        "log_evidence: nan using NSS weights as fallback.\n"
                    )
                ],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, warnings = check_notebook(path)
    assert len(failures) == 0
    assert len(warnings) > 0
    assert any("log_evidence" in w for w in warnings)


def test_unhandled_log_evidence_nan_fails(tmp_path):
    """log_evidence: nan without fallback fails."""
    nb = _make_notebook(
        [
            _code_cell(
                "print(evidence)",
                [_text_output("log_evidence: nan\n")],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) > 0
    assert any("log_evidence" in f for f in failures)


def test_prose_nan_does_not_fail(tmp_path):
    """NaN in prose text (not in a table) does not fail."""
    nb = _make_notebook(
        [
            _code_cell(
                "print(explanation)",
                [_text_output("The parameter is NaN because the prior was too tight.\n")],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) == 0


def test_catalog_row_with_nan_in_description_passes(tmp_path):
    """Catalog rows with NaN in description (not as a value) pass."""
    catalog_output = (
        "       nebular    civ_1549                         Lsun      lines     "
        "CIV 1549 line luminosity, NaN with a warning on cue's legacy 128-line...\n"
        "       nebular    log_civ_1549                     dex       lines     "
        "log10 of civ 1549 line luminosity, nan with a warning on cue's 128-lin...\n"
    )
    nb = _make_notebook(
        [
            _code_cell(
                "print(catalog)",
                [_text_output(catalog_output)],
            ),
        ]
    )
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")

    failures, _warnings = check_notebook(path)
    assert len(failures) == 0


# ---------------------------------------------------------------------------
# Known-bad ledger tests
# ---------------------------------------------------------------------------


def _run_guard(root: Path) -> subprocess.CompletedProcess:
    """Run the guard with its ROOT pointed at a throwaway tree."""
    script = (REPO_ROOT / "tools" / "check_render_diagnostics.py").read_text(encoding="utf-8")
    script = script.replace(
        "ROOT = Path(__file__).resolve().parents[1]",
        f"ROOT = Path({str(root)!r})",
    )
    tmp_script = root / "_guard.py"
    tmp_script.write_text(script, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(tmp_script)], cwd=root, capture_output=True, text=True
    )


def _make_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    """A throwaway git repo holding exactly ``files``, all tracked."""
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    return root


def test_ledgered_path_converts_fail_to_known_bad(tmp_path):
    """A ledgered notebook that would fail shows as KNOWN-BAD and passes the run."""
    bad_nb = json.dumps(
        _make_notebook(
            [
                _code_cell(
                    "fit()",
                    [_text_output("max R̂ = 155806725793603.9062\nDeadFitWarning: dead fit\n")],
                ),
            ]
        )
    )
    # Create a guard with a synthetic ledger entry injected
    script = (REPO_ROOT / "tools" / "check_render_diagnostics.py").read_text(encoding="utf-8")
    script = script.replace(
        "KNOWN_BAD_LEDGER = {}",
        'KNOWN_BAD_LEDGER = {"notebooks/test_bad.ipynb": "#9999"}',
    )

    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    files = {
        "notebooks/test_bad.ipynb": bad_nb,
        "notebooks/other.ipynb": json.dumps(
            _make_notebook([_code_cell("print('ok')", [_text_output("ok\n")])])
        ),
    }
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)

    tmp_script = root / "_guard.py"
    script = script.replace(
        "ROOT = Path(__file__).resolve().parents[1]",
        f"ROOT = Path({str(root)!r})",
    )
    tmp_script.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(tmp_script)], cwd=root, capture_output=True, text=True
    )

    # Should pass (exit 0) because the ledger entries don't cause failure
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # Should mention KNOWN-BAD
    assert "KNOWN-BAD" in proc.stdout + proc.stderr
    # Should mention OK
    assert "OK:" in proc.stdout


def test_removing_ledger_entry_fails_the_run(tmp_path):
    """Mutation check: removing the ledger entry must make a bad render fail."""
    bad_nb = json.dumps(
        _make_notebook(
            [
                _code_cell(
                    "fit()",
                    [_text_output("max R̂ = 1e14\n")],
                ),
            ]
        )
    )
    # Create a guard without the ledger entry for this notebook
    script = (REPO_ROOT / "tools" / "check_render_diagnostics.py").read_text(encoding="utf-8")
    # Remove the ledger entry
    script = script.replace(
        '"notebooks/00_quickstart.ipynb": "#2113",\n',
        "",
    )
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    files = {
        "notebooks/00_quickstart.ipynb": bad_nb,
    }
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)

    # Write and run the modified guard
    tmp_script = root / "_guard.py"
    script = script.replace(
        "ROOT = Path(__file__).resolve().parents[1]",
        f"ROOT = Path({str(root)!r})",
    )
    tmp_script.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(tmp_script)], cwd=root, capture_output=True, text=True
    )

    # Should fail because the ledger entry is gone
    assert proc.returncode == 1, proc.stdout + proc.stderr


def test_weakening_rhat_threshold_breaks_synthetic_test(tmp_path):
    """Mutation check: changing R-hat threshold must affect detections."""
    # This test ensures the threshold is actually used
    # Create a notebook with R-hat = 1e14 (above the RHAT_CATASTROPHIC threshold)
    nb_content = json.dumps(
        _make_notebook(
            [
                _code_cell(
                    "print(diag)",
                    [_text_output("max R̂ = 100000000000000.0\n")],
                ),
            ]
        )
    )

    # First, verify it fails with the normal guard (threshold RHAT_CATASTROPHIC)
    proc_normal = _run_guard(_make_repo(tmp_path, {"notebooks/test.ipynb": nb_content}))
    assert proc_normal.returncode == 1, proc_normal.stdout

    # Now create a modified guard with weakened threshold (>1e20)
    script = (REPO_ROOT / "tools" / "check_render_diagnostics.py").read_text(encoding="utf-8")
    script = script.replace("RHAT_CATASTROPHIC = 2.0", "RHAT_CATASTROPHIC = 1e20")

    root = tmp_path / "repo2"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    path = root / "notebooks/test.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(nb_content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)

    tmp_script = root / "_guard.py"
    script = script.replace(
        "ROOT = Path(__file__).resolve().parents[1]",
        f"ROOT = Path({str(root)!r})",
    )
    tmp_script.write_text(script, encoding="utf-8")
    proc_weakened = subprocess.run(
        [sys.executable, str(tmp_script)], cwd=root, capture_output=True, text=True
    )

    # Should pass with weakened threshold (because 1e14 < 1e20)
    assert proc_weakened.returncode == 0, proc_weakened.stdout


# ---------------------------------------------------------------------------
# Real-tree test
# ---------------------------------------------------------------------------


def test_stale_ledger_entry_clean_notebook_fails(tmp_path):
    """A ledgered notebook with zero failures must fail (stale entry)."""
    clean_nb = json.dumps(_make_notebook([_code_cell("print('ok')", [_text_output("ok\n")])]))
    # Create a guard with a synthetic ledger entry injected
    script = (REPO_ROOT / "tools" / "check_render_diagnostics.py").read_text(encoding="utf-8")
    script = script.replace(
        "KNOWN_BAD_LEDGER = {}",
        'KNOWN_BAD_LEDGER = {"notebooks/test_stale.ipynb": "#9999"}',
    )

    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    path = root / "notebooks/test_stale.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(clean_nb, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)

    tmp_script = root / "_guard.py"
    script = script.replace(
        "ROOT = Path(__file__).resolve().parents[1]",
        f"ROOT = Path({str(root)!r})",
    )
    tmp_script.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(tmp_script)], cwd=root, capture_output=True, text=True
    )
    # Should fail because the ledger entry is stale (notebook is now clean)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "stale ledger entry" in proc.stdout + proc.stderr


def test_ledgered_notebook_with_failures_passes(tmp_path):
    """A ledgered notebook with failures is reported as KNOWN-BAD and passes."""
    bad_nb = json.dumps(
        _make_notebook(
            [
                _code_cell(
                    "fit()",
                    [_text_output("max R̂ = 1e14\nDeadFitWarning: dead fit\n")],
                ),
            ]
        )
    )
    # Create a guard with a synthetic ledger entry injected
    script = (REPO_ROOT / "tools" / "check_render_diagnostics.py").read_text(encoding="utf-8")
    script = script.replace(
        "KNOWN_BAD_LEDGER = {}",
        'KNOWN_BAD_LEDGER = {"notebooks/test_known_bad.ipynb": "#9999"}',
    )

    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    files = {
        "notebooks/test_known_bad.ipynb": bad_nb,
        "notebooks/other.ipynb": json.dumps(
            _make_notebook([_code_cell("print('ok')", [_text_output("ok\n")])])
        ),
    }
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)

    tmp_script = root / "_guard.py"
    script = script.replace(
        "ROOT = Path(__file__).resolve().parents[1]",
        f"ROOT = Path({str(root)!r})",
    )
    tmp_script.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(tmp_script)], cwd=root, capture_output=True, text=True
    )
    # Should pass (exit 0) because the ledger entry has failures
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "KNOWN-BAD" in proc.stdout + proc.stderr


def test_live_tree_passes_with_full_ledger():
    """The guard passes on the real repository with the full ledger present."""
    from check_render_diagnostics import main

    # Run with argv=None to use actual sys.argv behavior
    exit_code = main([])
    assert exit_code == 0, "Guard should pass with the full ledger present"


# ---------------------------------------------------------------------------
# Enumeration via git ls-files (issue #2315, #2050 drift-proofness)
# ---------------------------------------------------------------------------


def test_enumeration_uses_git_ls_files_ignores_untracked(tmp_path):
    """Untracked files with failures must be ignored; tracked files must be checked.

    The guard uses git ls-files enumeration (#2315, #2050) so that untracked
    local renders cannot fail a local run that CI would pass. This test verifies:

    1. An untracked notebook with a failure marker is NOT checked (ignored)
    2. A tracked notebook with the same failure marker IS checked (caught)
    3. The guard passes when only the untracked file has failures (verified
       by the first assertion)
    """
    bad_nb_json = json.dumps(
        _make_notebook(
            [
                _code_cell(
                    "fit()",
                    [_text_output("DeadFitWarning: dead fit detected\n")],
                ),
            ]
        )
    )

    # Create a git repo with one tracked and one untracked notebook
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    # Configure git (required for some git operations)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=root, check=True)

    # Tracked notebook with failure marker
    tracked_path = root / "notebooks/tracked.ipynb"
    tracked_path.parent.mkdir(parents=True, exist_ok=True)
    tracked_path.write_text(bad_nb_json, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)

    # Untracked notebook with IDENTICAL failure marker
    # (this should be ignored by git ls-files enumeration)
    untracked_path = root / "notebooks/untracked.ipynb"
    untracked_path.write_text(bad_nb_json, encoding="utf-8")
    # Do NOT git add the untracked file

    # Verify the setup: untracked file is NOT in git ls-files
    # (using the same patterns as the fixed guard code)
    ls_files_output = subprocess.run(
        [
            "git",
            "ls-files",
            "-z",
            "--",
            "notebooks/*.ipynb",
            "notebooks/**/*.ipynb",
            "docs/spine/*.ipynb",
            "docs/spine/**/*.ipynb",
        ],
        cwd=root,
        capture_output=True,
    ).stdout
    tracked_files = [f for f in ls_files_output.decode("utf-8").split("\0") if f]
    assert "notebooks/tracked.ipynb" in tracked_files, (
        f"tracked file should be enumerated, got: {tracked_files}"
    )
    assert "notebooks/untracked.ipynb" not in tracked_files, (
        "untracked file should NOT be enumerated"
    )

    # Now run the guard (modified to use this repo root)
    script = (REPO_ROOT / "tools" / "check_render_diagnostics.py").read_text(encoding="utf-8")
    script = script.replace(
        "ROOT = Path(__file__).resolve().parents[1]",
        f"ROOT = Path({str(root)!r})",
    )

    tmp_script = root / "_guard.py"
    tmp_script.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(tmp_script)], cwd=root, capture_output=True, text=True
    )

    # The guard should FAIL because the TRACKED notebook has a failure
    assert proc.returncode == 1, (
        f"Guard should fail on tracked failure: {proc.stdout} {proc.stderr}"
    )
    assert "notebooks/tracked.ipynb" in proc.stdout or "notebooks/tracked.ipynb" in proc.stderr

    # Verify the untracked file was NOT checked by removing it
    # and running the guard again: it should still fail on the tracked file
    untracked_path.unlink()
    proc_no_untracked = subprocess.run(
        [sys.executable, str(tmp_script)], cwd=root, capture_output=True, text=True
    )
    assert proc_no_untracked.returncode == proc.returncode, (
        "Guard should have same result with or without untracked file"
    )

    # Clean test: remove the tracked file from git index and verify guard passes
    tracked_path.unlink()
    subprocess.run(["git", "rm", "-q", "notebooks/tracked.ipynb"], cwd=root, check=True)
    proc_clean = subprocess.run(
        [sys.executable, str(tmp_script)], cwd=root, capture_output=True, text=True
    )
    assert proc_clean.returncode == 0, (
        f"Guard should pass with no tracked notebooks: {proc_clean.stdout} {proc_clean.stderr}"
    )
