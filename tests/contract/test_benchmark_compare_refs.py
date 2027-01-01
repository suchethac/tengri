# SPDX-License-Identifier: BSD-3-Clause
"""Contract tests for ``bench/scripts/benchmark_compare_refs.py``.

The script compares ``predict_photometry`` forward/gradient cost between two
git refs or two result JSONL files (base-vs-head for PRs, issue #2164). Most
tests cover the pure comparison/reporting logic on synthetic records; the
trials-x-repeats timing structure and the A/A calibration are exercised
against the real tiny benchmark where the structure itself is under test.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract

SCRIPT = Path(__file__).resolve().parents[2] / "bench" / "scripts" / "benchmark_compare_refs.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("benchmark_compare_refs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(ref, variant, approx, run_us, run_us_std=1.0, engaged=True, compile_ms=100.0):
    return {
        "ref": ref,
        "benchmark": "predict_photometry",
        "variant": variant,
        "approx": approx,
        "compile_ms": compile_ms,
        "run_us_mean": run_us,
        "run_us_std": run_us_std,
        "n_repeats": 5,
        "n_free_params": 2,
        "engaged": engaged,
        "engagement_detail": (
            "energy_balance_lut=engaged" if engaged else "energy_balance_lut=declined"
        ),
        "is_precomp": approx == "precomp",
    }


def _write_results(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")


def test_module_has_expected_entry_points():
    mod = _load_module()
    assert callable(mod.main)
    assert callable(mod.compare_results)
    assert callable(mod._compare_arms)
    assert callable(mod._stats)
    assert callable(mod._time_steady)
    assert callable(mod._summarize_trials)
    assert callable(mod._run_trials)
    assert callable(mod._run_bench_in_worktree)
    assert callable(mod._noise_band_from_aa)
    assert not hasattr(mod, "_run_aa_pair")  # A/A comes from result files, not an in-process rerun


def test_stats_mean_and_std():
    mod = _load_module()
    mean, std = mod._stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert mean == pytest.approx(3.0)
    assert std == pytest.approx((2.5) ** 0.5)


def test_compare_arms_pairs_by_variant_and_approx():
    mod = _load_module()
    base = [
        _record("base", "forward", "exact", 100.0),
        _record("base", "forward", "precomp", 60.0),
    ]
    head = [
        _record("head", "forward", "exact", 110.0),
        _record("head", "forward", "precomp", 54.0),
    ]
    rows = mod._compare_arms(base, head)
    keys = {(r["variant"], r["approx"]) for r in rows}
    assert keys == {("forward", "exact"), ("forward", "precomp")}
    exact = next(r for r in rows if r["approx"] == "exact")
    assert exact["head"]["run_us_mean"] / exact["base"]["run_us_mean"] == pytest.approx(1.1)


def test_time_steady_runs_trials_x_repeats():
    mod = _load_module()
    calls = []

    def fn():
        calls.append(1)
        return 0.0  # plain float: block_until_ready passes it through

    compile_ms, trial_means = mod._time_steady(fn, n_warmup=2, n_repeats=3, n_trials=4)
    # 1 compile call + (n_warmup - 1) warmup calls + n_trials * n_repeats timed calls
    assert len(calls) == 1 + 1 + 4 * 3
    assert len(trial_means) == 4
    assert all(m > 0.0 for m in trial_means)
    assert compile_ms > 0.0


def test_summarize_trials_median_and_spread():
    mod = _load_module()
    median, spread = mod._summarize_trials([30.0, 10.0, 20.0])
    assert median == pytest.approx(20.0)
    # the spread is the trial-to-trial spread: std of the trial means
    assert spread == pytest.approx(mod._stats([10.0, 20.0, 30.0])[1])
    # even count: median averages the two middle trial means
    median, _ = mod._summarize_trials([10.0, 30.0])
    assert median == pytest.approx(20.0)
    # a single trial has no trial-to-trial spread
    median, spread = mod._summarize_trials([42.0])
    assert median == pytest.approx(42.0)
    assert spread == 0.0


def test_run_trials_reports_per_variant_trial_structure():
    mod = _load_module()
    records = mod._run_trials("test", None, n_warmup=1, n_repeats=2)
    by_variant = {r["variant"]: r for r in records}
    assert set(by_variant) == {"forward", "gradient"}
    for rec in records:
        assert rec["n_trials"] == mod.N_TRIALS
        assert rec["n_repeats"] == 2
        assert rec["run_us_mean"] > 0.0
        assert rec["run_us_std"] >= 0.0
    # each variant summarizes its own trials; a pooled forward+gradient mean
    # (the same run_us_mean reported for both variants) is the defect this pins
    assert by_variant["forward"]["run_us_mean"] != by_variant["gradient"]["run_us_mean"]


def test_noise_band_from_aa_computed_from_pair():
    mod = _load_module()
    # two independent runs that differ by 6 % (forward) and 8 % (gradient)
    run_1 = [
        _record("aa_run_1", "forward", "exact", 100.0),
        _record("aa_run_1", "gradient", "exact", 200.0),
    ]
    run_2 = [
        _record("aa_run_2", "forward", "exact", 106.0),
        _record("aa_run_2", "gradient", "exact", 216.0),
    ]
    band = mod._noise_band_from_aa(mod._compare_arms(run_1, run_2))
    devs = [0.06, 0.08]
    expected = sum(devs) / 2 + mod._stats(devs)[1]
    assert band == pytest.approx(expected)
    assert band > mod.AA_NOISE_FLOOR  # measured, not identically the floor

    # identical runs carry no noise information: the band collapses to the floor
    identical_1 = [_record("aa_run_1", "forward", "exact", 100.0)]
    identical_2 = [_record("aa_run_2", "forward", "exact", 100.0)]
    band = mod._noise_band_from_aa(mod._compare_arms(identical_1, identical_2))
    assert band == mod.AA_NOISE_FLOOR


def test_aa_results_band_computed_from_two_base_files(tmp_path, capsys):
    mod = _load_module()
    base_1 = [
        _record("base", "forward", "exact", 100.0, engaged=False),
        _record("base", "gradient", "exact", 200.0, engaged=False),
    ]
    # second base run: both variants 8 % slower than base_1
    base_2 = [
        _record("base", "forward", "exact", 108.0, engaged=False),
        _record("base", "gradient", "exact", 216.0, engaged=False),
    ]
    head = [
        _record("head", "forward", "exact", 104.0, engaged=False),
        _record("head", "gradient", "exact", 208.0, engaged=False),
    ]
    base_file = tmp_path / "base.jsonl"
    aa_file = tmp_path / "base-aa.jsonl"
    head_file = tmp_path / "head.jsonl"
    _write_results(base_file, base_1)
    _write_results(aa_file, base_2)
    _write_results(head_file, head)

    # The two base runs differ by 8 % on both variants: the band is mean + sd
    # of {0.08, 0.08} = 0.08, above the 2 % floor, so it demonstrably comes
    # from the two files rather than being a default.
    code = mod.compare_results(base_file, head_file, mod.DEFAULT_NOISE_BAND, aa_results=aa_file)
    out = capsys.readouterr().out
    assert "measured A/A noise band" in out  # the pair is actually measured
    assert "measured A/A noise band: ±8.0%" in out
    assert "noise band: ±8% (A/A measured)" in out  # the table judges with the measured band
    assert mod.AA_NOISE_FLOOR < 0.08  # measured band is not the 2 % floor
    assert mod.DEFAULT_NOISE_BAND != 0.08  # ... and not the 10 % default either
    # head is 4 % slower, inside the measured 8 % band -> no flag, exit 0
    assert code == 0
    # The A/A table is now plain (no flags, no noise band line).
    aa_section = out.split("=== A/A arm (base vs base) ===")[1].split("\n\n")[0]
    assert "OUTSIDE NOISE BAND" not in aa_section
    assert "±0%" not in aa_section
    assert "RESULT: all arms within the noise band" in out


def test_aa_results_cli_band_from_two_base_files(tmp_path):
    mod = _load_module()
    base_1 = [_record("base", "forward", "exact", 100.0, engaged=False)]
    base_2 = [_record("base", "forward", "exact", 108.0, engaged=False)]
    head = [_record("head", "forward", "exact", 140.0, engaged=False)]
    base_file = tmp_path / "base.jsonl"
    aa_file = tmp_path / "base-aa.jsonl"
    head_file = tmp_path / "head.jsonl"
    _write_results(base_file, base_1)
    _write_results(aa_file, base_2)
    _write_results(head_file, head)

    # The A/A band must be measured from the two base files (8 % here), not
    # the 2 % floor or the 10 % default; head is 40 % slower -> flagged.
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--results",
            str(base_file),
            str(head_file),
            "--aa-results",
            str(aa_file),
        ],
        capture_output=True,
        text=True,
    )
    out = proc.stdout
    assert "measured A/A noise band" in out, proc.stderr
    assert "(A/A measured)" in out
    assert "noise band: ±8% (A/A measured)" in out
    assert "OUTSIDE NOISE BAND" in out
    assert proc.returncode == 0


def test_aa_flag_with_results_without_aa_results_file_errors(tmp_path):
    mod = _load_module()
    base = [_record("base", "forward", "exact", 100.0, engaged=False)]
    head = [_record("head", "forward", "exact", 100.0, engaged=False)]
    base_file = tmp_path / "base.jsonl"
    head_file = tmp_path / "head.jsonl"
    _write_results(base_file, base)
    _write_results(head_file, head)

    # In results mode an A/A band needs the second base file; --aa alone is a
    # loud usage error, never a silent fallback to the default band.
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--results", str(base_file), str(head_file), "--aa"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "--aa-results" in proc.stderr


def test_results_cli_prints_table(tmp_path):
    mod = _load_module()
    base = [
        _record("base", "forward", "exact", 100.0, engaged=False),
        _record("base", "forward", "precomp", 60.0, engaged=True),
        _record("base", "gradient", "exact", 200.0, engaged=False),
        _record("base", "gradient", "precomp", 100.0, engaged=True),
    ]
    head = [
        _record("head", "forward", "exact", 100.0, engaged=False),
        _record("head", "forward", "precomp", 60.0, engaged=True),
        _record("head", "gradient", "exact", 200.0, engaged=False),
        _record("head", "gradient", "precomp", 100.0, engaged=True),
    ]
    base_file = tmp_path / "base.jsonl"
    head_file = tmp_path / "head.jsonl"
    _write_results(base_file, base)
    _write_results(head_file, head)

    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--results", str(base_file), str(head_file)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "base-vs-head benchmark comparison" in out
    assert "ratio" in out
    assert "RESULT:" in out
    # identical arms -> ratio 1.0, within the default noise band, no flag.
    assert "OUTSIDE NOISE BAND" not in out


def test_aa_results_missing_file_errors(tmp_path):
    mod = _load_module()
    base = [_record("base", "forward", "exact", 100.0, engaged=False)]
    head = [_record("head", "forward", "exact", 100.0, engaged=False)]
    base_file = tmp_path / "base.jsonl"
    head_file = tmp_path / "head.jsonl"
    _write_results(base_file, base)
    _write_results(head_file, head)

    # --aa-results without --results is a loud usage error.
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--aa-results", str(tmp_path / "base-aa.jsonl")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "--results" in proc.stderr


def test_outside_noise_band_is_flagged(tmp_path):
    mod = _load_module()
    base = [_record("base", "forward", "exact", 100.0)]
    head = [_record("head", "forward", "exact", 200.0)]  # 2x slower
    base_file = tmp_path / "base.jsonl"
    head_file = tmp_path / "head.jsonl"
    _write_results(base_file, base)
    _write_results(head_file, head)

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--results",
            str(base_file),
            str(head_file),
            "--noise-band",
            "0.05",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0  # flagged -> still 0 per docstring
    assert "OUTSIDE NOISE BAND" in proc.stdout


def test_run_here_and_aa_results_are_exclusive():
    mod = _load_module()
    # --run-here and --aa-results are mutually exclusive
    with pytest.raises(SystemExit) as excinfo:
        mod.main(["--run-here", "test", "--aa-results", "aa.jsonl"])
    assert excinfo.value.code != 0


def test_docstring_example_is_valid():
    mod = _load_module()
    doc = mod.__doc__
    import re

    # Match lines that look like python calls to the script
    examples = re.findall(r"python bench/scripts/benchmark_compare_refs\.py\s+([^\n]+)", doc)
    parser = mod.get_parser()
    for ex in examples:
        # Handle line continuations (backslashes)
        args_str = ex.replace("\\\n", " ").replace("\\", " ")
        args = args_str.split()
        # Check if the parser can parse these arguments without exiting
        try:
            parser.parse_args(args)
        except SystemExit:
            pytest.fail(f"Docstring example args are invalid: {args}")
