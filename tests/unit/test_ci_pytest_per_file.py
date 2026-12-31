# SPDX-License-Identifier: BSD-3-Clause
"""tools/ci_pytest_per_file.py runs every file — or every test with --each-test —
and no failure mode comes out green."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "tools/ci_pytest_per_file.py"
_WORKFLOW = _ROOT / ".github/workflows/tests.yml"
_PASS = "def test_ok():\n    pass\n"
_FAIL = "def test_bad():\n    assert False\n"
_KILL = "import os, signal\ndef test_die():\n    os.kill(os.getpid(), signal.SIGKILL)\n"
_WARN = "import warnings\nwarnings.warn('x\\n  Test: test_b.py::test_ok')\n" + _PASS
_SLOW = "import pytest\n@pytest.mark.slow\ndef test_slow():\n    pass\n"
# Two cases (one id with a space) plus a failing test, each writing its pid.
_PID = """\
import os
import pytest


@pytest.mark.parametrize("case", ["a b", "c"])
def test_case(case):
    with open("pids.txt", "a") as f:
        f.write(f"{os.getpid()} {case}\\n")


def test_bad():
    with open("pids.txt", "a") as f:
        f.write(f"{os.getpid()} bad\\n")
    assert False
"""
_NODES = {"test_a.py::test_case[a b]", "test_a.py::test_case[c]", "test_a.py::test_bad"}


def _run(tmp_path: Path, files: dict[str, str], *extra: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers = slow\naddopts = -q\n")
    for name, body in files.items():
        (tmp_path / name).write_text(body)
    return subprocess.run(
        [sys.executable, str(_SCRIPT), ".", "-m", "not slow", *extra],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


def test_passing_files_each_run_and_report_memory(tmp_path: Path) -> None:
    done = _run(tmp_path, {"test_a.py": _PASS, "test_b.py": _PASS})
    assert done.returncode == 0, done.stdout + done.stderr
    for i, name in enumerate(("test_a.py", "test_b.py"), start=1):
        (line,) = [x for x in done.stdout.splitlines() if x.startswith(f"[{i}/2] {name}: exit 0")]
        assert float(line.split("peak ")[1].split()[0]) > 0


@pytest.mark.parametrize(("body", "code"), [(_FAIL, 1), (_KILL, -9)], ids=["fails", "killed"])
def test_bad_file_fails_the_run_and_later_files_still_run(
    tmp_path: Path, body: str, code: int
) -> None:
    done = _run(tmp_path, {"test_a.py": body, "test_b.py": _PASS})
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"[1/2] test_a.py: exit {code}," in done.stdout
    assert "[2/2] test_b.py: exit 0," in done.stdout
    assert "1 of 2 files failed\n  test_a.py" in done.stdout


def test_each_test_runs_one_process_per_test_and_reports_every_node(tmp_path: Path) -> None:
    done = _run(tmp_path, {"test_a.py": _PID}, "--each-test")
    assert done.returncode == 1, done.stdout + done.stderr
    pids = (tmp_path / "pids.txt").read_text().splitlines()
    assert len(pids) == 3
    assert len({line.split()[0] for line in pids}) == 3  # a process of its own per test
    assert {line.split(" ", 1)[1] for line in pids} == {"a b", "c", "bad"}
    summary = [x for x in done.stdout.splitlines() if x.startswith("[") and ": exit " in x]
    assert {x.split(": exit")[0].split("] ", 1)[1] for x in summary} == _NODES
    assert "Tests by peak memory:" in done.stdout
    assert "1 of 3 tests failed" in done.stdout


def test_default_mode_still_runs_one_process_per_file(tmp_path: Path) -> None:
    done = _run(tmp_path, {"test_a.py": _PID})
    assert done.returncode == 1, done.stdout + done.stderr
    pids = (tmp_path / "pids.txt").read_text().splitlines()
    assert len(pids) == 3
    assert len({line.split()[0] for line in pids}) == 1  # the whole file in one process
    assert "1 of 1 files failed" in done.stdout


def test_only_h2_mock_recovery_uses_each_test() -> None:
    workflow = yaml.safe_load(_WORKFLOW.read_text())
    job = workflow["jobs"]["slow"]
    entries = job["strategy"]["matrix"]["include"]
    assert [e["suite"] for e in entries if e.get("each_test")] == ["h2-mock-recovery"]
    (entry,) = [e for e in entries if e["suite"] == "h2-mock-recovery"]
    assert entry["each_test"] == "--each-test"
    (step,) = [s for s in job["steps"] if "ci_pytest_per_file" in s.get("run", "")]
    assert "${{ matrix.each_test }}" in step["run"]


def test_deselected_and_ignored_files_are_not_started(tmp_path: Path) -> None:
    files = {"test_a.py": _PASS, "test_b.py": _SLOW, "test_c.py": _FAIL}
    done = _run(tmp_path, files, "--ignore=test_c.py")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "[1/1] test_a.py: exit 0," in done.stdout


def test_a_keyword_selects_tests_and_skips_files_without_one(tmp_path: Path) -> None:
    files = {"test_a.py": _PASS + _FAIL, "test_b.py": _FAIL}
    done = _run(tmp_path, files, "-k", "not bad")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "[1/1] test_a.py: exit 0," in done.stdout


def test_each_test_honors_a_keyword(tmp_path: Path) -> None:
    done = _run(tmp_path, {"test_a.py": _PID}, "--each-test", "-k", "not bad")
    assert done.returncode == 0, done.stdout + done.stderr
    assert len((tmp_path / "pids.txt").read_text().splitlines()) == 2
    assert "0 of 2 tests failed" in done.stdout


def test_a_folder_split_by_keyword_loses_no_test() -> None:
    """The slow entries that share a folder select a keyword and exactly its negation."""
    workflow = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    entries = workflow["jobs"]["slow"]["strategy"]["matrix"]["include"]
    selects: dict[str, list[str]] = {}
    for entry in entries:
        if entry.get("select"):
            selects.setdefault(entry["paths"], []).append(entry["select"])
    assert selects
    for first, second in selects.values():
        keyword = first.removeprefix('-k "').removesuffix('"')
        assert second == f'-k "not ({keyword})"'


def test_a_warning_that_names_a_test_is_not_a_file(tmp_path: Path) -> None:
    done = _run(tmp_path, {"test_a.py": _WARN})
    assert done.returncode == 0, done.stdout + done.stderr
    assert "[1/1] test_a.py: exit 0," in done.stdout


def test_nothing_selected_is_not_green(tmp_path: Path) -> None:
    assert _run(tmp_path, {"test_a.py": _SLOW}).returncode == 5


def test_collection_error_is_not_green(tmp_path: Path) -> None:
    done = _run(tmp_path, {"test_a.py": _PASS, "test_b.py": "import no_such_module\n"})
    assert done.returncode == 2
    assert "no_such_module" in done.stdout
