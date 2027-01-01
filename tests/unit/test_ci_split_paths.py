# SPDX-License-Identifier: BSD-3-Clause
"""Test ci_split_paths script for file partitioning into contiguous slices.

The script partitions a sorted list of paths into N contiguous slices
so that each part is a contiguous block of the list, enabling parallel
CI legs without duplicate or missing files.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import warnings


class TestCiSplitPaths:
    """Test ci_split_paths.py behavior."""

    def test_split_into_three_parts_disjoint_and_exhaustive(self, tmp_path: pathlib.Path) -> None:
        """Seven files partitioned into 3 parts should be disjoint and exhaustive."""
        root = tmp_path / "tests"
        root.mkdir()

        # Create 7 test files
        files = [f"test_{i:02d}.py" for i in range(7)]
        for f in files:
            (root / f).touch()

        # Get each part
        parts = {}
        for part_num in range(1, 4):
            result = subprocess.run(
                [
                    sys.executable,
                    "tools/ci_split_paths.py",
                    "--root",
                    str(root),
                    "--part",
                    str(part_num),
                    "--of",
                    "3",
                ],
                capture_output=True,
                text=True,
                cwd=pathlib.Path(__file__).resolve().parents[2],
            )
            assert result.returncode == 0, f"Part {part_num} failed: {result.stderr}"
            lines = result.stdout.strip().split("\n")
            parts[part_num] = [l for l in lines if l]

        # Check that parts are disjoint
        all_returned = set()
        for part_num in range(1, 4):
            part_set = set(parts[part_num])
            assert len(part_set) == len(parts[part_num]), f"Part {part_num} has duplicates"
            assert not (all_returned & part_set), f"Parts {part_num} overlaps with earlier parts"
            all_returned |= part_set

        # Check that union of all parts equals original files
        expected = {str(root / f) for f in files}
        assert all_returned == expected, "Parts do not cover all files"

    def test_empty_part_exits_with_2(self, tmp_path: pathlib.Path) -> None:
        """Requesting a part beyond the file count should exit 2."""
        root = tmp_path / "tests"
        root.mkdir()

        # Create only 2 files but request part 10
        (root / "test_01.py").touch()
        (root / "test_02.py").touch()

        result = subprocess.run(
            [
                sys.executable,
                "tools/ci_split_paths.py",
                "--root",
                str(root),
                "--part",
                "10",
                "--of",
                "3",
            ],
            capture_output=True,
            text=True,
            cwd=pathlib.Path(__file__).resolve().parents[2],
        )
        assert result.returncode == 2, f"Empty part should exit 2, got {result.returncode}"
        assert "empty part" in result.stderr.lower(), (
            f"Error message should mention empty part: {result.stderr}"
        )

    def test_join_flag_outputs_single_line(self, tmp_path: pathlib.Path) -> None:
        """Using --join should output all files on a single space-joined line."""
        root = tmp_path / "tests"
        root.mkdir()

        # Create 3 test files
        for i in range(3):
            (root / f"test_{i:02d}.py").touch()

        result = subprocess.run(
            [
                sys.executable,
                "tools/ci_split_paths.py",
                "--root",
                str(root),
                "--part",
                "1",
                "--of",
                "3",
                "--join",
            ],
            capture_output=True,
            text=True,
            cwd=pathlib.Path(__file__).resolve().parents[2],
        )
        assert result.returncode == 0, f"Failed: {result.stderr}"
        lines = result.stdout.strip().split("\n")
        assert len(lines) == 1, f"--join should output one line, got {len(lines)}: {lines}"
        # Should be space-joined
        assert " " in lines[0] or len(lines[0].split()) >= 1

    def test_pattern_flag_filters_files(self, tmp_path: pathlib.Path) -> None:
        """Using --pattern should filter files."""
        root = tmp_path / "tests"
        root.mkdir()

        # Create test files and other files
        (root / "test_01.py").touch()
        (root / "test_02.py").touch()
        (root / "setup.py").touch()
        (root / "conftest.py").touch()

        result = subprocess.run(
            [
                sys.executable,
                "tools/ci_split_paths.py",
                "--root",
                str(root),
                "--part",
                "1",
                "--of",
                "2",
                "--pattern",
                "test_*.py",
            ],
            capture_output=True,
            text=True,
            cwd=pathlib.Path(__file__).resolve().parents[2],
        )
        assert result.returncode == 0, f"Failed: {result.stderr}"
        output = result.stdout.strip()
        # Should only contain test_*.py files, not setup.py or conftest.py
        assert "setup.py" not in output, f"Pattern should exclude setup.py: {output}"
        assert "conftest.py" not in output, f"Pattern should exclude conftest.py: {output}"

    def test_identical_results_across_two_calls(self, tmp_path: pathlib.Path) -> None:
        """Running the same split twice should return identical results."""
        root = tmp_path / "tests"
        root.mkdir()

        # Create 5 test files
        for i in range(5):
            (root / f"test_{i:02d}.py").touch()

        # First run
        result1 = subprocess.run(
            [
                sys.executable,
                "tools/ci_split_paths.py",
                "--root",
                str(root),
                "--part",
                "2",
                "--of",
                "3",
            ],
            capture_output=True,
            text=True,
            cwd=pathlib.Path(__file__).resolve().parents[2],
        )

        # Second run
        result2 = subprocess.run(
            [
                sys.executable,
                "tools/ci_split_paths.py",
                "--root",
                str(root),
                "--part",
                "2",
                "--of",
                "3",
            ],
            capture_output=True,
            text=True,
            cwd=pathlib.Path(__file__).resolve().parents[2],
        )

        assert result1.stdout == result2.stdout, "Identical calls should return identical output"


class TestBugTreeWorkflowSplit:
    """The workflow's bug/ shards must agree with the splitter's part count."""

    REPO = pathlib.Path(__file__).resolve().parents[2]
    BUG_PARTS = ("1", "2", "3", "4", "5", "6", "7")

    def _workflow(self) -> dict:
        import yaml

        return yaml.safe_load((self.REPO / ".github/workflows/tests.yml").read_text())

    def _gate_table(self) -> list[dict]:
        """The `test` shard table, which lives in the `gallery-changes` gate script."""
        import json

        steps = self._workflow()["jobs"]["gallery-changes"]["steps"]
        script = next(s for s in steps if s.get("id") == "decide")["run"]
        body = script.split("<<'JSON'\n", 1)[1].split("\nJSON\n", 1)[0]
        return json.loads(body)

    def test_every_matrix_has_seven_bug_shards(self) -> None:
        wf = self._workflow()
        expected = {
            "regression-b1": "1",
            "regression-b2": "2",
            "regression-b3": "3",
            "regression-b4": "4",
            "regression-b5": "5",
            "regression-b6": "6",
            "regression-b7": "7",
        }
        include = wf["jobs"]["coverage"]["strategy"]["matrix"]["include"]
        halves = {e["shard"]: e["bug_half"] for e in include if e.get("bug_half")}
        assert halves == expected, "coverage"
        halves = {e["shard"]: e["bug_half"] for e in self._gate_table() if e.get("bug_half")}
        assert halves == expected, "test (gate table)"

    def test_split_command_uses_seven_parts(self) -> None:
        text = (self.REPO / ".github/workflows/tests.yml").read_text()
        calls = [ln for ln in text.splitlines() if "--root tests/regression/bug" in ln]
        assert len(calls) == 2
        assert all("--of 7" in ln for ln in calls)

    def test_b6_and_b7_are_wired_like_b2(self) -> None:
        text = (self.REPO / ".github/workflows/tests.yml").read_text()
        assert "- shard: regression-b6" in text  # the coverage job's matrix
        assert "- shard: regression-b7" in text  # the coverage job's matrix
        shards = {e["shard"]: e for e in self._gate_table()}
        assert shards["regression-b6"]["timeout"] == shards["regression-b2"]["timeout"]
        assert shards["regression-b6"]["cache_gb"] == "0.48"
        assert shards["regression-b7"]["timeout"] == shards["regression-b2"]["timeout"]
        assert shards["regression-b7"]["cache_gb"] == "0.48"

    def test_seven_parts_partition_the_real_bug_tree(self) -> None:
        parts = []
        for n in self.BUG_PARTS:
            r = subprocess.run(
                [
                    sys.executable,
                    "tools/ci_split_paths.py",
                    "--root",
                    "tests/regression/bug",
                    "--part",
                    n,
                    "--of",
                    "7",
                ],
                capture_output=True,
                text=True,
                cwd=self.REPO,
            )
            assert r.returncode == 0, r.stderr
            parts.append(r.stdout.split())
        flat = [p for part in parts for p in part]
        assert len(flat) == len(set(flat))
        bug_tree = (self.REPO / "tests/regression/bug").glob("test_*.py")
        assert set(flat) == {str(p.relative_to(self.REPO)) for p in bug_tree}


REPO = pathlib.Path(__file__).resolve().parents[2]
LEDGER = REPO / "tools" / "ci_bug_durations.json"
BUG_ROOT = "tests/regression/bug"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "tools/ci_split_paths.py", *args],
        capture_output=True,
        text=True,
        cwd=REPO,
    )


def _parts(root: str, n: int, *extra: str) -> list[list[str]]:
    out = []
    for part in range(1, n + 1):
        res = _run("--root", root, "--part", str(part), "--of", str(n), *extra)
        assert res.returncode == 0, res.stderr
        out.append(res.stdout.split())
    return out


class TestCiSplitByDuration:
    """--durations balances parts by measured seconds (greedy LPT)."""

    def test_real_ledger_parts_disjoint_cover_tree_and_balanced(self) -> None:
        ledger = json.loads(LEDGER.read_text())
        parts = _parts(BUG_ROOT, 3, "--durations", str(LEDGER))
        flat = [p for part in parts for p in part]
        assert len(flat) == len(set(flat)), "parts overlap"
        tree = sorted(
            str(pathlib.Path(BUG_ROOT) / p.name) for p in (REPO / BUG_ROOT).glob("test_*.py")
        )
        assert sorted(flat) == tree
        median = sorted(ledger.values())[len(ledger) // 2]
        sums = [sum(ledger.get(p, median) for p in part) for part in parts]
        print(f"part duration sums (s): {sums}")
        assert max(sums) / min(sums) <= 1.15, sums

    def test_deterministic(self) -> None:
        a = _parts(BUG_ROOT, 3, "--durations", str(LEDGER))
        b = _parts(BUG_ROOT, 3, "--durations", str(LEDGER))
        assert a == b
        assert all(part == sorted(part) for part in a)

    def test_unknown_file_gets_the_conservative_default(self, tmp_path: pathlib.Path) -> None:
        root = tmp_path / "t"
        root.mkdir()
        for name in ("test_a.py", "test_b.py", "test_c.py", "test_new.py"):
            (root / name).touch()
        ledger = tmp_path / "led.json"
        ledger.write_text(
            json.dumps(
                {
                    str(root / "test_a.py"): 30,
                    str(root / "test_b.py"): 10,
                    str(root / "test_c.py"): 10,
                }
            )
        )
        res = _run("--root", str(root), "--part", "1", "--of", "2", "--durations", str(ledger))
        assert res.returncode == 0, res.stderr
        assert "::warning::" in res.stderr and "test_new.py" in res.stderr
        parts = _parts(str(root), 2, "--durations", str(ledger))
        # default = 90th percentile = 30: a(30) and new(30) take one part each, then
        # b(10) -> part 1, c(10) -> part 2. The unknown file still runs.
        assert [sorted(pathlib.Path(x).name for x in p) for p in parts] == [
            ["test_a.py", "test_b.py"],
            ["test_c.py", "test_new.py"],
        ]

    def test_without_durations_contiguous_unchanged(self, tmp_path: pathlib.Path) -> None:
        root = tmp_path / "t"
        root.mkdir()
        for i in range(7):
            (root / f"test_{i}.py").touch()
        names = [[pathlib.Path(x).name for x in p] for p in _parts(str(root), 3)]
        assert names == [
            ["test_0.py", "test_1.py", "test_2.py"],
            ["test_3.py", "test_4.py", "test_5.py"],
            ["test_6.py"],
        ]

    def test_workflow_passes_durations_in_both_jobs(self) -> None:
        text = (REPO / ".github" / "workflows" / "tests.yml").read_text()
        splits = [
            ln
            for ln in text.splitlines()
            if "ci_split_paths.py" in ln and f"--root {BUG_ROOT}" in ln
        ]
        assert len(splits) == 2
        for ln in splits:
            assert "--durations tools/ci_bug_durations.json" in ln


def _tool():
    """tools/ci_split_paths.py as a module (the split's own default and balance)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ci_split_paths_tool", REPO / "tools" / "ci_split_paths.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ledger_report(
    ledger_path: pathlib.Path,
    tree_root: pathlib.Path,
    *,
    base: pathlib.Path = REPO,
    budget_min: float | None = None,
    parts: int,
) -> tuple[list[str], list[str]]:
    """(failures, warnings) of a duration ledger against its test tree.

    A failure is something that rots: a key with no file (stale), a test file in a
    subdirectory (the split globs only the top level, so it would run in no leg), or,
    with a budget, a leg over 75% of it with the default counted. A file with no entry
    is only a warning: the split runs it at the default duration, so a PR that adds a
    test file cannot break main by itself.
    """
    ledger = json.loads(ledger_path.read_text())
    nested_and_top = {str(p.relative_to(base)) for p in tree_root.glob("**/test_*.py")}
    top = {str(p.relative_to(base)) for p in tree_root.glob("test_*.py")}
    failures, warnings_ = [], []
    stale = sorted(set(ledger) - nested_and_top)
    if stale:
        failures.append(f"{len(stale)} ledger keys have no file: {stale[:5]}")
    nested = sorted(nested_and_top - top)
    if nested:
        failures.append(f"test files the split would drop (subdirectory): {nested[:5]}")
    missing = sorted(top - set(ledger))
    if missing:
        warnings_.append(
            f"{len(missing)} files not in the ledger, run at the default: {missing[:5]}"
        )
    if budget_min is not None:
        tool = _tool()
        default = tool.default_duration(ledger)
        legs = tool.balance_by_duration([pathlib.Path(f) for f in sorted(top)], ledger, parts)
        sums = [sum(ledger.get(str(f), default) for f in leg) for leg in legs]
        if max(sums) > 0.75 * budget_min * 60:
            failures.append(
                f"leg over 75% of {budget_min} min: {[round(x / 60, 1) for x in sums]}"
            )
    return failures, warnings_


class TestBugLedgerCoversTree:
    """A missing ledger entry warns and runs at the default; only rot fails (#4265)."""

    def test_the_real_ledger_has_no_failure(self) -> None:
        failures, warnings_ = _ledger_report(LEDGER, REPO / BUG_ROOT, budget_min=90, parts=7)
        for w in warnings_:
            warnings.warn(w, stacklevel=1)
        assert not failures, failures

    def test_default_is_the_90th_percentile(self) -> None:
        tool = _tool()
        assert tool.default_duration({"a": 1.0, "b": 2.0, "c": 3.0, "d": 100.0}) == 100.0
        assert tool.default_duration({f"k{i}": float(i) for i in range(1, 11)}) == 9.0
        assert tool.default_duration({}) == 1.0

    def test_a_removed_key_warns_and_the_file_still_runs(self, tmp_path: pathlib.Path) -> None:
        ledger = json.loads(LEDGER.read_text())
        dropped = sorted(ledger)[0]
        del ledger[dropped]
        cut = tmp_path / "led.json"
        cut.write_text(json.dumps(ledger))
        failures, warnings_ = _ledger_report(cut, REPO / BUG_ROOT, budget_min=90, parts=7)
        assert failures == []
        assert len(warnings_) == 1 and pathlib.Path(dropped).name in warnings_[0]
        ran = []
        for part in range(1, 8):
            res = _run(
                "--root", BUG_ROOT, "--part", str(part), "--of", "7", "--join",
                "--durations", str(cut),
            )  # fmt: skip
            assert res.returncode == 0, res.stderr
            assert "::warning::" in res.stderr and pathlib.Path(dropped).name in res.stderr
            ran += res.stdout.split()
        assert ran.count(dropped) == 1, "the unmeasured file must run in exactly one leg"

    def test_an_invented_key_fails(self, tmp_path: pathlib.Path) -> None:
        ledger = json.loads(LEDGER.read_text())
        ledger[f"{BUG_ROOT}/test_not_a_file.py"] = 1.0
        bad = tmp_path / "led.json"
        bad.write_text(json.dumps(ledger))
        failures, _ = _ledger_report(bad, REPO / BUG_ROOT, budget_min=90, parts=7)
        assert len(failures) == 1 and "no file" in failures[0]

    def test_a_test_in_a_subdirectory_fails(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "sub").mkdir()
        (tmp_path / "test_a.py").touch()
        (tmp_path / "sub" / "test_b.py").touch()
        led = tmp_path / "led.json"
        led.write_text(json.dumps({"test_a.py": 1.0, "sub/test_b.py": 1.0}))
        failures, _ = _ledger_report(led, tmp_path, base=tmp_path, parts=3)
        assert len(failures) == 1 and "subdirectory" in failures[0]

    def test_a_leg_over_three_quarters_of_the_budget_fails(self, tmp_path: pathlib.Path) -> None:
        ledger = json.loads(LEDGER.read_text())
        ledger[sorted(ledger)[0]] = 90 * 60.0
        heavy = tmp_path / "led.json"
        heavy.write_text(json.dumps(ledger))
        failures, _ = _ledger_report(heavy, REPO / BUG_ROOT, budget_min=90, parts=7)
        assert any("over 75%" in f for f in failures)


INFERENCE_ROOT = "tests/inference"
INFERENCE_LEDGER = REPO / "tools" / "ci_inference_durations.json"


class TestCiSplitInference:
    """The slow-tier inference legs are split by the measured per-file ledger."""

    def test_the_ledger_has_no_stale_key_and_no_hidden_test(self) -> None:
        # No budget check: these are relative weights from a loaded Mac, not runner
        # seconds (see tools/ci_split_paths.py). A missing key is a warning only.
        ledger = json.loads(INFERENCE_LEDGER.read_text())
        assert all(isinstance(v, (int, float)) and v >= 0 for v in ledger.values())
        failures, warnings_ = _ledger_report(INFERENCE_LEDGER, REPO / INFERENCE_ROOT, parts=3)
        for w in warnings_:
            warnings.warn(w, stacklevel=1)
        assert not failures, failures

    def test_a_removed_inference_key_warns_and_the_file_still_runs(
        self, tmp_path: pathlib.Path
    ) -> None:
        ledger = json.loads(INFERENCE_LEDGER.read_text())
        dropped = sorted(ledger)[0]
        del ledger[dropped]
        cut = tmp_path / "led.json"
        cut.write_text(json.dumps(ledger))
        failures, warnings_ = _ledger_report(cut, REPO / INFERENCE_ROOT, parts=3)
        assert failures == []
        assert len(warnings_) == 1 and pathlib.Path(dropped).name in warnings_[0]
        ran = []
        for part in range(1, 4):
            res = _run(
                "--root", INFERENCE_ROOT, "--part", str(part), "--of", "3", "--join",
                "--durations", str(cut),
            )  # fmt: skip
            assert res.returncode == 0, res.stderr
            assert "::warning::" in res.stderr and pathlib.Path(dropped).name in res.stderr
            ran += res.stdout.split()
        assert ran.count(dropped) == 1

    def test_an_invented_inference_key_fails(self, tmp_path: pathlib.Path) -> None:
        ledger = json.loads(INFERENCE_LEDGER.read_text())
        ledger[f"{INFERENCE_ROOT}/test_not_a_file.py"] = 1.0
        bad = tmp_path / "led.json"
        bad.write_text(json.dumps(ledger))
        failures, _ = _ledger_report(bad, REPO / INFERENCE_ROOT, parts=3)
        assert len(failures) == 1 and "no file" in failures[0]

    def test_legs_are_disjoint_cover_the_tree_and_none_is_empty(self) -> None:
        parts = _parts(INFERENCE_ROOT, 3, "--durations", str(INFERENCE_LEDGER))
        flat = [p for part in parts for p in part]
        assert len(flat) == len(set(flat)), "legs overlap"
        tree = sorted(
            str(pathlib.Path(INFERENCE_ROOT) / p.name)
            for p in (REPO / INFERENCE_ROOT).glob("test_*.py")
        )
        assert sorted(flat) == tree
        assert all(parts)

    def test_the_two_heaviest_files_do_not_share_a_leg(self) -> None:
        ledger = json.loads(INFERENCE_LEDGER.read_text())
        heaviest = sorted(ledger, key=lambda k: -ledger[k])[:2]
        parts = _parts(INFERENCE_ROOT, 3, "--durations", str(INFERENCE_LEDGER))
        homes = [next(i for i, part in enumerate(parts) if f in part) for f in heaviest]
        assert homes[0] != homes[1], heaviest

    def test_the_lighter_legs_are_balanced(self) -> None:
        ledger = json.loads(INFERENCE_LEDGER.read_text())
        parts = _parts(INFERENCE_ROOT, 3, "--durations", str(INFERENCE_LEDGER))
        sums = sorted(sum(ledger[p] for p in part) for part in parts)
        # The heaviest file fills one leg; the other two split the rest evenly.
        assert sums[1] / sums[0] <= 1.05, sums

    def test_workflow_passes_the_inference_ledger_and_the_hang_flags(self) -> None:
        text = (REPO / ".github" / "workflows" / "tests.yml").read_text()
        lines = [
            ln
            for ln in text.splitlines()
            if "ci_split_paths.py" in ln and f"--root {INFERENCE_ROOT}" in ln
        ]
        assert len(lines) == 1
        line = lines[0]
        assert "--durations tools/ci_inference_durations.json" in line
        for flag in ("-v", "--timeout=600", "--timeout-method=signal", "--durations=30"):
            assert flag in line.split(), flag


class TestContractWorkflowSplit:
    """The five contract pieces split the tree with the 14 own-shard files left out."""

    REPO = pathlib.Path(__file__).resolve().parents[2]
    PARTS = ("1", "2", "3", "4", "5")

    def _table(self) -> list[dict]:
        import yaml

        steps = yaml.safe_load((self.REPO / ".github/workflows/tests.yml").read_text())
        steps = steps["jobs"]["gallery-changes"]["steps"]
        script = next(s for s in steps if s.get("id") == "decide")["run"]
        body = script.split("<<'JSON'\n", 1)[1].split("\nJSON\n", 1)[0]
        return json.loads(body)

    def _split_line(self) -> str:
        text = (self.REPO / ".github" / "workflows" / "tests.yml").read_text()
        lines = [ln for ln in text.splitlines() if "--root tests/contract " in ln]
        assert len(lines) == 1
        return lines[0]

    def test_five_pieces_are_the_contract_rows(self) -> None:
        rows = [e for e in self._table() if e.get("contract_part")]
        assert sorted(e["contract_part"] for e in rows) == list(self.PARTS)
        assert all(e["paths"] == "" for e in rows)

    def test_split_command_uses_five_parts_and_the_ledger(self) -> None:
        line = self._split_line()
        assert "--of 5" in line
        assert "--durations tools/ci_contract_durations.json" in line

    def test_exclude_list_is_the_heavy_and_redshift_shards(self) -> None:
        excluded = set(self._split_line().split("--exclude ", 1)[1].split()[0].split(","))
        own = set()
        for e in self._table():
            if e["shard"] in ("contract-heavy", "contract-redshift"):
                own.update(pathlib.PurePosixPath(p).name for p in e["paths"].split())
        assert excluded == own


class TestCiSplitExclude:
    """--exclude leaves named basenames out of every part."""

    def _tree(self, tmp_path: pathlib.Path) -> tuple[pathlib.Path, list[str]]:
        root = tmp_path / "tests"
        (root / "sub").mkdir(parents=True)
        names = [f"test_{i:02d}.py" for i in range(9)]
        for name in names:
            (root / name).touch()
        (root / "sub" / "test_nested.py").touch()
        return root, [*names, "sub/test_nested.py"]

    def test_excluded_names_appear_in_no_part_and_the_rest_is_covered(
        self, tmp_path: pathlib.Path
    ) -> None:
        root, all_paths = self._tree(tmp_path)
        excluded = ["test_01.py", "test_07.py", "test_nested.py"]
        parts = []
        for part in range(1, 4):
            res = _run(
                "--root",
                str(root),
                "--pattern",
                "**/test_*.py",
                "--part",
                str(part),
                "--of",
                "3",
                "--join",
                "--exclude",
                ",".join(excluded),
            )
            assert res.returncode == 0, res.stderr
            parts.append(res.stdout.split())
        union = [p for part in parts for p in part]
        assert len(union) == len(set(union)), "a file landed in two parts"
        names = {pathlib.PurePosixPath(p).name for p in union}
        assert names == {pathlib.PurePosixPath(p).name for p in all_paths} - set(excluded)
        assert not names & set(excluded)

    def test_a_name_that_matches_no_file_is_ignored(self, tmp_path: pathlib.Path) -> None:
        root, all_paths = self._tree(tmp_path)
        res = _run(
            "--root",
            str(root),
            "--pattern",
            "**/test_*.py",
            "--part",
            "1",
            "--of",
            "1",
            "--join",
            "--exclude",
            "test_does_not_exist.py",
        )
        assert res.returncode == 0, res.stderr
        assert len(res.stdout.split()) == len(all_paths)
