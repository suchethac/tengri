# SPDX-License-Identifier: BSD-3-Clause
"""Run each test file in its own pytest process; print its time and peak memory.

A slow suite in one process keeps the memory of every file it has run, and when the
runner kills it the log does not say where. Here the files are collected once, then run
one after another in separate processes. A failing or killed file does not stop the rest.

    python tools/ci_pytest_per_file.py PATH... -m MARKEXPR [-k EXPR] [--ignore=PATH ...]

Exits 1 if any file failed, was killed, or ran no test, and with pytest's own code when
collection fails or selects nothing (5), so an empty job is never green.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

# ru_maxrss is in bytes on macOS and in kB on Linux.
_RSS_PER_GB = 1024**3 if sys.platform == "darwin" else 1024**2


def collect_files(paths: list[str], select: list[str], ignore: list[str]) -> list[str]:
    """Return the files holding a selected test, in collection order; exit if there are none."""
    cmd = [sys.executable, "-m", "pytest", *paths, "--collect-only", *select, "-n", "0"]
    # Verbosity -1 prints one node id per line, whatever addopts holds.
    cmd += ["--verbosity=-1", *(f"--ignore={path}" for path in ignore)]
    done = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=False)
    # A node id starts its line; the warnings summary can name one after "  Test: ".
    ids = [line for line in done.stdout.splitlines() if re.match(r"\S+\.py::", line)]
    files = dict.fromkeys(line.split("::")[0] for line in ids)
    if done.returncode or not files:
        print(done.stdout, flush=True)
        sys.exit(done.returncode or 1)
    return list(files)


def run_file(path: str, select: list[str]) -> tuple[int, float, float]:
    """Run one file; return its exit code (negative signal if killed), seconds and peak GB."""
    cmd = [sys.executable, "-X", "faulthandler", "-m", "pytest", path, *select, "-n", "0"]
    start = time.monotonic()
    child = subprocess.Popen([*cmd, "--verbosity=1", "--durations=5"])
    _, status, usage = os.wait4(child.pid, 0)
    child.returncode = os.waitstatus_to_exitcode(status)
    return child.returncode, time.monotonic() - start, usage.ru_maxrss / _RSS_PER_GB


def main() -> int:
    """Run every collected file and print a summary sorted by peak memory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("-m", dest="markexpr", required=True)
    parser.add_argument("-k", dest="keyword", default="")
    parser.add_argument("--ignore", action="append", default=[])
    args = parser.parse_args()

    # The same selection collects and runs, so no started file can select nothing.
    select = ["-m", args.markexpr, "-k", args.keyword]
    files = collect_files(args.paths, select, args.ignore)
    results = []
    for i, path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {path}", flush=True)
        code, seconds, peak = run_file(path, select)
        line = f"{path}: exit {code}, {seconds:.0f} s, peak {peak:.2f} GB"
        print(f"[{i}/{len(files)}] {line}", flush=True)
        results.append((peak, code, line))

    print("\nFiles by peak memory:")
    for _, _, line in sorted(results, reverse=True):
        print(f"  {line}")
    failed = [line for _, code, line in results if code]
    print(f"\n{len(failed)} of {len(files)} files failed" + "".join(f"\n  {f}" for f in failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
