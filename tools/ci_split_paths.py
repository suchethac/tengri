# SPDX-License-Identifier: BSD-3-Clause
"""Partition a sorted list of file paths into N contiguous slices.

This script enables parallel CI legs by splitting test files into disjoint,
contiguous portions of a sorted path list. Each part is a contiguous block,
ensuring no gaps or overlaps, and enabling deterministic file distribution
across parallel job legs.

With --durations <json> the split is instead balanced by measured duration:
files are assigned by greedy longest-processing-time (duration descending,
ties by path; each goes to the currently lightest part, ties by lowest part
index). A file missing from the ledger runs at the 90th-percentile default
duration (see :func:`default_duration`; 1.0 s for an empty ledger) and a
`::warning` naming each such file is printed to stderr, so a missing entry
never silently makes a leg look lighter than it is.
Within a part the paths are sorted. The ledger for tests/contract is
tools/ci_contract_durations.json; it is read with --pattern '**/test_*.py' (the
builders/ subtree) and --exclude for the 14 files that have their own shards. Its
entries are not all measurements: the 154 files that finished in a `test (contract)`
log of main 09a4dda2c (run 48517313719) or of PR run 48486695535 (both cut off by a
runner shutdown) carry their wall time on the worker, averaged over the logs where
they finished; every other file is its collected test count times 1.8 s, the mean
per test of those 154. The ledger is a balance input, not a runner time; re-measure
from a completed run before trusting it.

The ledger for tests/regression/bug is
tools/ci_bug_durations.json ({path: seconds}); regenerate it by running, from
the repo root, with PYTHONPATH=$PWD/src JAX_PLATFORMS=cpu TENGRI_DATA_DIR=<data>
TENGRI_DISABLE_JAX_CACHE=1:

    python -m pytest tests/regression/bug -q -p no:cacheprovider -n 4 \\
        --dist=loadfile -o addopts="--tb=short --strict-markers \\
        -m 'not crossval and not slow and not benchmark and not population_fit and not vi'" \\
        --durations=0 --durations-min=0 --ignore=tests/crossval \\
        --ignore=tests/regression/paper/test_draine2021_pah_loader.py \\
        --ignore=tests/regression/synthesizer_parity/test_nebular_continuum.py \\
        --ignore=tests/regression/synthesizer_parity/test_nebular_fesc.py > durations.txt

then sum the setup+call+teardown lines per file and write them rounded to 0.1 s
with sorted keys (a per-file sum of the three phases).
The current ledger (2027-01-01) is the per-file wall time read from the timestamps
of the verbose `[gw0] PASSED` lines of the six bug legs in 15 CI runs of
2026-12-31 and 2027-01-01: each job's times are divided by that job's speed
relative to the median runner, then the median over jobs is taken per file.
test_bug_3618_vi_no_retrace.py and test_issue_3526_per_age_default_is_sfh_aware.py
ran in none of them and carry 1.0 s.

The ledger for tests/inference is tools/ci_inference_durations.json, the
wall-clock seconds of each file run alone under the slow-tier selection
(-m 'not crossval and not population_fit and not vi' -n 0, one process per file, JAX_PLATFORMS=cpu)
on a Mac under heavy load (load average 400 to 600), so the values are
relative weights, not runner times. Two entries are not plain wall times:
test_profile_mass.py is the 489 s its 27 other tests take (its joint NUTS test runs in
the weekly workflow, 3,652 s on a runner), and
test_profile_mass_posterior_identity.py is 739 s (656 s for its three
tests plus 83 s for the seed-3 warmup test, at the same load).
Regenerate by timing each file alone and writing {path: seconds}, sorted.

Output format: one path per line by default, or space-joined on one line
with --join. Exits with code 2 if the requested part is empty (no files
would be assigned to that leg).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Partition sorted file paths into contiguous slices for parallel CI legs."
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=False,
        help="Root directory to search for files (required unless --paths is used).",
    )
    parser.add_argument(
        "--part",
        type=int,
        required=False,
        help="Which part to return (1-indexed).",
    )
    parser.add_argument(
        "--of",
        type=int,
        required=False,
        help="Total number of parts.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="test_*.py",
        help="Glob pattern for files to match (default: test_*.py).",
    )
    parser.add_argument(
        "--join",
        action="store_true",
        help="Output files on a single space-joined line instead of one per line.",
    )
    parser.add_argument(
        "--durations",
        type=Path,
        default=None,
        help="JSON ledger {path: seconds}; balance parts by duration (greedy LPT) "
        "instead of contiguous equal-count slices.",
    )
    parser.add_argument(
        "--exclude",
        type=str,
        default="",
        help="Comma-separated file basenames to leave out of every part (they run in "
        "another shard).",
    )
    return parser.parse_args(argv)


def default_duration(ledger: dict[str, float]) -> float:
    """Conservative default for a file the ledger has not measured yet: the
    90th percentile, so a new file never makes a leg look lighter than it is."""
    values = sorted(ledger.values())
    n = len(values)
    if n == 0:
        return 1.0
    return values[max(0, math.ceil(0.9 * n) - 1)]


def balance_by_duration(
    files: list[Path], ledger: dict[str, float], parts: int
) -> list[list[Path]]:
    """Greedy longest-processing-time assignment; deterministic.

    Files absent from the ledger take ``default_duration(ledger)`` (the 90th
    percentile, 1.0 s for an empty ledger); ``main()`` prints a `::warning`
    listing each such file to stderr.
    """
    fallback = default_duration(ledger)
    weight = {f: float(ledger.get(str(f), fallback)) for f in files}
    ordered = sorted(files, key=lambda f: (-weight[f], str(f)))
    loads = [0.0] * parts
    buckets: list[list[Path]] = [[] for _ in range(parts)]
    for f in ordered:
        idx = min(range(parts), key=lambda i: (loads[i], i))
        loads[idx] += weight[f]
        buckets[idx].append(f)
    return [sorted(b) for b in buckets]


def _emit(part_files: list[Path], join: bool) -> None:
    """Print the part, space-joined or one path per line."""
    if join:
        print(" ".join(str(f) for f in part_files))
    else:
        for f in part_files:
            print(str(f))


def main(argv: list[str] | None = None) -> int:
    """Partition and output files for a given part."""
    args = parse_args(argv)

    # Find all matching files and sort them
    root = args.root
    if not root.is_dir():
        print(f"::error::root directory not found: {root}", file=sys.stderr)
        return 1

    # Use rglob with maxdepth simulation via glob
    excluded = {name.strip() for name in args.exclude.split(",") if name.strip()}
    all_files = sorted(f for f in root.glob(args.pattern) if f.name not in excluded)

    if not all_files:
        print(f"::error::no files matching {args.pattern} in {root}", file=sys.stderr)
        return 1

    if args.durations is not None:
        try:
            ledger = json.loads(args.durations.read_text())
        except (OSError, ValueError) as exc:
            print(
                f"::error::cannot read durations ledger {args.durations}: {exc}", file=sys.stderr
            )
            return 1
        missing = [str(f) for f in all_files if str(f) not in ledger]
        if missing:
            d = default_duration(ledger)
            names = ", ".join(missing[:8])
            tail = " ..." if len(missing) > 8 else ""
            print(
                f"::warning::{len(missing)} test file(s) under {root} are not in "
                f"{args.durations.name} and run at the default {d:.0f} s "
                f"(90th percentile): {names}{tail}; refresh the ledger from a measured run",
                file=sys.stderr,
            )
        part_files = balance_by_duration(all_files, ledger, args.of)[args.part - 1]
        if not part_files:
            print(f"::error::empty part: part {args.part} of {args.of} is empty", file=sys.stderr)
            return 2
        _emit(part_files, args.join)
        return 0

    # Calculate the size of each part
    total_files = len(all_files)
    part_size = (total_files + args.of - 1) // args.of  # Ceiling division

    # Calculate start and end indices for this part (1-indexed)
    part_idx = args.part - 1  # Convert to 0-indexed
    start_idx = part_idx * part_size
    end_idx = min(start_idx + part_size, total_files)

    # Check if this part would be empty
    if start_idx >= total_files:
        print(f"::error::empty part: part {args.part} of {args.of} is empty", file=sys.stderr)
        return 2

    # Get the files for this part (contiguous slice)
    part_files = all_files[start_idx:end_idx]

    _emit(part_files, args.join)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
