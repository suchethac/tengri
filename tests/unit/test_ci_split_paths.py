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
    BUG_PARTS = ("1", "2", "3")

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

    def test_every_matrix_has_three_bug_shards(self) -> None:
        wf = self._workflow()
        expected = {"regression-b1": "1", "regression-b2": "2", "regression-b3": "3"}
        include = wf["jobs"]["coverage"]["strategy"]["matrix"]["include"]
        halves = {e["shard"]: e["bug_half"] for e in include if e.get("bug_half")}
        assert halves == expected, "coverage"
        halves = {e["shard"]: e["bug_half"] for e in self._gate_table() if e.get("bug_half")}
        assert halves == expected, "test (gate table)"

    def test_split_command_uses_three_parts(self) -> None:
        text = (self.REPO / ".github/workflows/tests.yml").read_text()
        calls = [ln for ln in text.splitlines() if "--root tests/regression/bug" in ln]
        assert len(calls) == 2
        assert all("--of 3" in ln for ln in calls)

    def test_b3_is_wired_like_b2(self) -> None:
        text = (self.REPO / ".github/workflows/tests.yml").read_text()
        assert "- shard: regression-b3" in text  # the coverage job's matrix
        shards = {e["shard"]: e for e in self._gate_table()}
        assert shards["regression-b3"]["timeout"] == shards["regression-b2"]["timeout"]
        assert shards["regression-b3"]["cache_gb"] == "1.1"

    def test_three_parts_partition_the_real_bug_tree(self) -> None:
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
                    "3",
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

    def test_unknown_file_gets_median(self, tmp_path: pathlib.Path) -> None:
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
        parts = _parts(str(root), 2, "--durations", str(ledger))
        # median is 10: a(30) -> part 1; new(10), b(10), c(10) -> part 2 (30 vs 30)
        assert [sorted(pathlib.Path(x).name for x in p) for p in parts] == [
            ["test_a.py"],
            ["test_b.py", "test_c.py", "test_new.py"],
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


def _ledger_gaps(ledger_path: pathlib.Path) -> tuple[list[str], list[str]]:
    """(bug test files missing from the ledger, ledger keys that are not files)."""
    ledger = json.loads(ledger_path.read_text())
    tree = {str(p.relative_to(REPO)) for p in (REPO / BUG_ROOT).glob("**/test_*.py")}
    return sorted(tree - set(ledger)), sorted(set(ledger) - tree)


class TestBugLedgerCoversTree:
    """The split must not run on guessed durations or silently drop a file (#4265)."""

    def test_every_bug_file_has_a_measured_duration(self) -> None:
        missing, stale = _ledger_gaps(LEDGER)
        assert not missing, (
            f"{len(missing)} bug test files are not in {LEDGER.name} and would be split on "
            f"the median duration; regenerate it per the tools/ci_split_paths.py docstring: "
            f"{missing[:5]}"
        )
        assert not stale, f"ledger keys that are not files: {stale[:5]}"

    def test_no_bug_test_hides_in_a_subdirectory(self) -> None:
        # The split globs only the top level of the root, so a nested file would run
        # in no leg at all.
        nested = sorted(
            str(p.relative_to(REPO))
            for p in (REPO / BUG_ROOT).glob("**/test_*.py")
            if p.parent != REPO / BUG_ROOT
        )
        assert not nested, f"test files the bug split would silently drop: {nested}"

    def test_predicted_leg_minutes_leave_a_quarter_of_the_budget(self) -> None:
        budget_s = 150 * 60
        ledger = json.loads(LEDGER.read_text())
        for part in _parts(BUG_ROOT, 3, "--durations", str(LEDGER)):
            assert sum(ledger[p] for p in part) <= 0.75 * budget_s

    def test_gap_helper_sees_a_removed_and_an_invented_key(self, tmp_path: pathlib.Path) -> None:
        ledger = json.loads(LEDGER.read_text())
        dropped = sorted(ledger)[0]
        del ledger[dropped]
        ledger[f"{BUG_ROOT}/test_not_a_file.py"] = 1.0
        bad = tmp_path / "led.json"
        bad.write_text(json.dumps(ledger))
        missing, stale = _ledger_gaps(bad)
        assert missing == [dropped]
        assert stale == [f"{BUG_ROOT}/test_not_a_file.py"]


INFERENCE_ROOT = "tests/inference"
INFERENCE_LEDGER = REPO / "tools" / "ci_inference_durations.json"


class TestCiSplitInference:
    """The slow-tier inference legs are split by the measured per-file ledger."""

    def test_ledger_names_exactly_the_inference_test_files(self) -> None:
        ledger = json.loads(INFERENCE_LEDGER.read_text())
        tree = {
            str(pathlib.Path(INFERENCE_ROOT) / p.name)
            for p in (REPO / INFERENCE_ROOT).glob("test_*.py")
        }
        assert set(ledger) == tree
        assert all(isinstance(v, (int, float)) and v >= 0 for v in ledger.values())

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
