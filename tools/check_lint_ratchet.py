#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""CI guard: a ratchet, not a wall, on the lint rules that have not reached zero.

Three ruff rules are kept out of the repository's ``select`` because the
codebase still breaks them: BLE001 (a blind ``except``), ERA001 (commented-out
code, which ``docs/dev/style-and-voice.md`` section 3 bans) and T201 (a stray
``print``). Turning them on would fail every run, and suppressing each site
with ``# noqa`` would write hundreds of markers into ``src/``. So the existing
violations are recorded in :data:`BASELINE_PATH` as one count per rule and
file, and this guard holds the count there.

The baseline may only shrink. A file whose count rises, or a file that is not
in the baseline at all, fails the run. A count that falls below its recorded
figure also fails, as stale, so the list records the code as it is and never
as it was. Each baseline line is a standing bug report: when a site is fixed,
delete its line in the same change. A rule graduates into ``select`` only when
its count reaches zero.

Review rule: a ``# noqa`` for BLE001, ERA001 or T201 is a baseline entry by
another name. It hides the site from this guard and from ruff alike, so it
belongs in the baseline, where the count stays visible, rather than in the
source. The per-file ignores in ``pyproject.toml`` for the T201 interface
modules (the CLI, the display and the benchmarks) are the one place a print is
not a defect, and they are excluded by ruff itself, so they never reach here.

Pyright is ratcheted per file rather than per rule. The ``pyright`` subcommand
counts the error-severity diagnostics that ``pyright --outputjson`` reports for
each file under the ``include`` list of ``[tool.pyright]`` (observation/ and
inference/ only, basic mode) and holds them in :data:`PYRIGHT_BASELINE_PATH`
under the same shrink-only rule. The executable is the one named by the
``PYRIGHT`` environment variable, else ``pyright`` on PATH, else the one beside
the running interpreter; the OK line names its version. The measurement always
passes ``--pythonpath`` set to the running interpreter, because pyright otherwise
reads the ``python`` on PATH for its installed packages and so analyzes an
environment other than the one that built the baseline.

The ``quickstart`` subcommand holds the cost of the README quickstart under the same rule, in
:data:`QUICKSTART_BASELINE_PATH`. It runs the README's own listing up to its ``Fitter``
(through ``tools/check_build_listings.py``, so there is one copy of the quickstart) and records
four numbers that do not depend on machine load: the FLOPs of the fit model's
``predict_photometry``, the FLOPs of the value and gradient of the fit objective, both read off
the compiled program, the gradients a default ``mcmc_hmc`` run takes, ``(n_warmup + n_samples)
* n_leapfrog_steps * n_chains`` from the signature of ``run_hmc``, and the XLA programs
compiled while the ``Fitter`` is constructed on cold caches (``tests/_compile_count.py``, the
counter of the compile-budget tests). The nebular table stopped serving the quickstart in #3483
and the gradient went from 32 M to 222 M FLOPs with every test green; a rise here fails. XLA
counts both branches of a ``lax.cond``, so each FLOP figure is an upper bound on the work a
call executes and not a measure of its wall time. The FLOP counts are XLA's for one platform
and jax version, so the baseline is the Linux CI count and is updated from the numbers a CI run
prints, never from a macOS run. It needs the package and the default SSP grid, so it runs in
the ``smoke`` job.

Usage
-----
    python tools/check_lint_ratchet.py ruff
    python tools/check_lint_ratchet.py ruff --list            # print current counts
    python tools/check_lint_ratchet.py ruff --write-baseline  # rewrite the baseline
    python tools/check_lint_ratchet.py pyright
    python tools/check_lint_ratchet.py pyright --list
    python tools/check_lint_ratchet.py pyright --write-baseline
    python tools/check_lint_ratchet.py quickstart
    python tools/check_lint_ratchet.py quickstart --list

Exit code 0 when every count matches its baseline line; 1 when a count is above
or below its baseline or a file is missing from it; 2 on a usage or ruff error.
Standard library only, so it runs in the ``lint`` job beside ruff.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Recorded counts, one ``RULE<TAB>path<TAB>count`` line per (rule, file).
BASELINE_PATH = ROOT / "tools" / "lint_ratchet_baseline.txt"

#: Recorded pyright error counts, one ``pyright<TAB>path<TAB>count`` line per file.
PYRIGHT_BASELINE_PATH = ROOT / "tools" / "pyright_ratchet_baseline.txt"

#: Recorded cost of the README quickstart, one ``quickstart<TAB>quantity<TAB>count`` line each.
QUICKSTART_BASELINE_PATH = ROOT / "tools" / "quickstart_cost_baseline.txt"

#: The default SSP grid ``download_ssp()`` stands for in the README listing.
QUICKSTART_SSP = "ssp_mist_c3k_hr_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"

#: The tree the rules are measured on.
SCAN_PATH = "src/tengri"

#: The rules under the ratchet, in the order the output reports them.
RULES = ("BLE001", "ERA001", "T201")

Key = tuple[str, str]


def _ruff_executable() -> str:
    """The ruff beside the running interpreter, or whichever ``ruff`` is on PATH."""
    sibling = Path(sys.executable).with_name("ruff")
    return str(sibling) if sibling.exists() else "ruff"


def _ruff_version(ruff: str) -> str:
    """The version string ruff reports, so a drift between CI and a local run is visible."""
    proc = subprocess.run([ruff, "--version"], capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _measure(ruff: str) -> Counter[Key]:
    """Count the violations of each ratcheted rule per repository-relative file."""
    proc = subprocess.run(
        [
            ruff,
            "check",
            SCAN_PATH,
            "--select",
            ",".join(RULES),
            "--output-format",
            "json",
            "--exit-zero",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ruff exited {proc.returncode}: {proc.stderr.strip()}")
    counts: Counter[Key] = Counter()
    for item in json.loads(proc.stdout or "[]"):
        rel = Path(item["filename"]).resolve().relative_to(ROOT).as_posix()
        counts[(item["code"], rel)] += 1
    return counts


def _read_baseline(path: Path = BASELINE_PATH) -> dict[Key, int]:
    """The recorded counts, comments and blank lines skipped."""
    recorded: dict[Key, int] = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        rule, rel, count = line.split("\t")
        recorded[(rule, rel)] = int(count)
    return recorded


def _format_baseline(counts: Mapping[Key, int]) -> str:
    """The baseline file text: a header, then one line per (rule, file), sorted."""
    header = (
        "# Lint ratchet baseline (tools/check_lint_ratchet.py): BLE001, ERA001 and T201\n"
        "# counts per file, one RULE<TAB>path<TAB>count line each. This list may only\n"
        "# shrink: fix a site, then rerun with --write-baseline and commit the smaller file.\n"
    )
    body = "".join(f"{rule}\t{rel}\t{count}\n" for (rule, rel), count in sorted(counts.items()))
    return header + body


def _compare(counts: Mapping[Key, int], recorded: Mapping[Key, int]) -> list[str]:
    """Describe every mismatch between the measured counts and the baseline."""
    problems = []
    for key in sorted(set(counts) | set(recorded)):
        now = counts.get(key, 0)
        base = recorded.get(key, 0)
        rule, rel = key
        if now > base:
            problems.append(f"  {rule}  {rel}  {now}/{base}")
        elif now < base:
            problems.append(f"  stale: {rule}  {rel}  {now}/{base}")
    return problems


def _totals(counts: Mapping[Key, int]) -> str:
    """One ``RULE=count`` item per ratcheted rule, in :data:`RULES` order."""
    totals: Counter[str] = Counter()
    for (rule, _rel), count in counts.items():
        totals[rule] += count
    return "  ".join(f"{rule}={totals.get(rule, 0)}" for rule in RULES)


def _run_ruff(args: argparse.Namespace) -> int:
    """Measure, then compare, write or list, for the ruff subcommand."""
    ruff = _ruff_executable()
    try:
        version = _ruff_version(ruff)
        counts = _measure(ruff)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"check_lint_ratchet ruff: could not measure: {exc}", file=sys.stderr)
        return 2

    if args.write_baseline:
        BASELINE_PATH.write_text(_format_baseline(counts))
        print(
            f"check_lint_ratchet: wrote {len(counts)} entries to {BASELINE_PATH.name} ({version})"
        )
        return 0

    if args.list:
        print(f"{version}  {_totals(counts)}")
        for (rule, rel), count in sorted(counts.items()):
            print(f"  {rule}\t{rel}\t{count}")
        return 0

    recorded = _read_baseline()
    problems = _compare(counts, recorded)
    if not problems:
        print(
            f"check_lint_ratchet: OK -- {version}; {_totals(counts)}; "
            f"baseline matches ({len(recorded)} entries)."
        )
        return 0

    print(
        f"check_lint_ratchet: {len(problems)} mismatch(es) (rule path now/baseline)\n",
        file=sys.stderr,
    )
    for line in problems:
        print(line, file=sys.stderr)
    print(
        "\nA count above its baseline is a new violation: fix it, or argue it into the baseline.\n"
        "A stale line means the site is fixed or moved: shrink the baseline with\n"
        "    python tools/check_lint_ratchet.py ruff --write-baseline\n"
        "and commit the smaller file.",
        file=sys.stderr,
    )
    return 1


def _pyright_executable() -> str:
    """The pyright named by ``PYRIGHT``, else the one on PATH, else the one beside Python."""
    override = os.environ.get("PYRIGHT")
    if override:
        return override
    found = shutil.which("pyright")
    if found:
        return found
    sibling = Path(sys.executable).with_name("pyright")
    return str(sibling) if sibling.exists() else "pyright"


def _pyright_version(pyright: str) -> str:
    """The version string pyright reports, so a drift between CI and a local run is visible."""
    proc = subprocess.run([pyright, "--version"], capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _measure_pyright(pyright: str) -> Counter[Key]:
    """Count the error diagnostics per repository-relative file in pyright's JSON report."""
    command = [pyright, "--pythonpath", sys.executable, "--outputjson"]
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"pyright exited {proc.returncode} without a JSON report: {proc.stderr.strip()}"
        ) from exc
    counts: Counter[Key] = Counter()
    for item in report.get("generalDiagnostics", []):
        if item.get("severity") == "error":
            rel = Path(item["file"]).resolve().relative_to(ROOT).as_posix()
            counts[("pyright", rel)] += 1
    return counts


def _format_pyright_baseline(counts: Mapping[Key, int]) -> str:
    """The pyright baseline text: a header, then one ``pyright<TAB>path<TAB>count`` line each."""
    header = (
        "# Pyright ratchet baseline (tools/check_lint_ratchet.py pyright): error counts\n"
        "# per file under [tool.pyright] include, one pyright<TAB>path<TAB>count line each.\n"
        "# This list may only shrink: fix a file's errors, then rerun with --write-baseline.\n"
    )
    body = "".join(f"{rule}\t{rel}\t{count}\n" for (rule, rel), count in sorted(counts.items()))
    return header + body


def _write_pyright_baseline(counts: Mapping[Key, int], path: Path = PYRIGHT_BASELINE_PATH) -> int:
    """Write the pyright baseline, refusing on macOS to drop a line or lower a count."""
    recorded = _read_baseline(path) if path.exists() else {}
    if sys.platform == "darwin" and any(counts.get(k, 0) < n for k, n in recorded.items()):
        print(
            "check_lint_ratchet pyright: refusing to lower the baseline on macOS. The pyright "
            "baseline is the Linux CI count and macOS undercounts; lower it from a Linux run "
            "or CI.",
            file=sys.stderr,
        )
        return 2
    path.write_text(_format_pyright_baseline(counts))
    return 0


def _run_pyright(args: argparse.Namespace) -> int:
    """Measure, then compare, write or list, for the pyright subcommand."""
    pyright = _pyright_executable()
    try:
        version = _pyright_version(pyright)
        counts = _measure_pyright(pyright)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"check_lint_ratchet pyright: could not measure: {exc}", file=sys.stderr)
        return 2
    total = sum(counts.values())

    if args.write_baseline:
        if status := _write_pyright_baseline(counts):
            return status
        print(
            f"check_lint_ratchet: wrote {len(counts)} entries to "
            f"{PYRIGHT_BASELINE_PATH.name} ({version})"
        )
        return 0

    if args.list:
        print(f"{version}  {total} errors in {len(counts)} files")
        for (rule, rel), count in sorted(counts.items()):
            print(f"  {rule}\t{rel}\t{count}")
        return 0

    recorded = _read_baseline(PYRIGHT_BASELINE_PATH)
    problems = _compare(counts, recorded)
    if not problems:
        print(
            f"check_lint_ratchet: OK -- {version}; {total} errors in {len(counts)} files; "
            f"baseline matches ({len(recorded)} entries)."
        )
        return 0

    print(
        f"check_lint_ratchet: {len(problems)} mismatch(es) (pyright path now/baseline)\n",
        file=sys.stderr,
    )
    for line in problems:
        print(line, file=sys.stderr)
    print(
        "\nA count above its baseline is a new type error: fix it before merging.\n"
        "A stale line means the file has fewer errors: shrink the baseline with\n"
        "    python tools/check_lint_ratchet.py pyright --write-baseline\n"
        "and commit the smaller file.",
        file=sys.stderr,
    )
    return 1


def _compiled_flops(fn: Callable, *args: object) -> int:
    """FLOPs XLA reports for the compiled ``fn(*args)``."""
    import jax

    cost = jax.jit(fn).lower(*args).compile().cost_analysis()
    cost = cost[0] if isinstance(cost, (list, tuple)) else cost
    return round(cost["flops"])


def _measure_quickstart() -> tuple[str, dict[Key, int]]:
    """Run the README quickstart up to its ``Fitter`` and return ``(jax version, counts)``."""
    import ast
    import inspect
    import tempfile
    import warnings

    import check_build_listings as listings  # beside this file, on sys.path for a script
    import jax

    sys.path.insert(0, str(ROOT))
    from tests._compile_count import count_fitter_compiles

    from tengri._data_setup import find_data
    from tengri.components.nebular import ionizing_spectrum
    from tengri.inference.backends.mcmc.hmc import run_hmc
    from tengri.inference.context import InferenceContext

    codes = [
        listing.code
        for listing in listings.listings_in_text((ROOT / "README.md").read_text(), ".md")
        if "star_forming_photometry" in listing.code and "Fitter(" in listing.code
    ]
    if len(codes) != 1:
        raise RuntimeError(f"expected one quickstart listing in README.md, found {len(codes)}")
    ssp_path = find_data(QUICKSTART_SSP)
    if ssp_path is None:
        raise RuntimeError(f"the default SSP grid {QUICKSTART_SSP} is not in the data directory")

    namespace: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # An absolute path survives the helper's join with its own data directory.
        prefix = listings.build_prefix(codes[0], str(ssp_path))
        *build, construct = prefix.body
        if "Fitter(" not in ast.unparse(construct):
            raise RuntimeError("the README quickstart no longer ends its build in a Fitter")
        # Cue's ionizing table is also cached on disk; a fresh directory keeps the count cold.
        with tempfile.TemporaryDirectory() as cold:
            ionizing_spectrum._ionspec_disk_cache_dir = lambda: Path(cold)
            exec(compile(ast.Module(build, []), "README.md", "exec"), namespace)
            fitter_code = compile(ast.Module([construct], []), "README.md", "exec")
            compiles, _ = count_fitter_compiles(lambda: exec(fitter_code, namespace))
        fitter, sed, key = namespace["fitter"], namespace["sed"], namespace["key"]
        context = InferenceContext.from_target(fitter)
        objective = jax.value_and_grad(context.neg_log_posterior_fn)
        gradient = _compiled_flops(objective, context.initial_params(key), context.data_args)
        forward = _compiled_flops(fitter.model.predict_photometry, sed.spec.sample(key))
    hmc = {name: p.default for name, p in inspect.signature(run_hmc).parameters.items()}
    per_run = (hmc["n_warmup"] + hmc["n_samples"]) * hmc["n_leapfrog_steps"] * hmc["n_chains"]
    counts = {
        ("quickstart", "fitter_compiles"): compiles,
        ("quickstart", "forward_flops"): forward,
        ("quickstart", "gradient_flops"): gradient,
        ("quickstart", "hmc_default_gradients"): per_run,
    }
    return f"jax {jax.__version__} on {sys.platform}", counts


def _run_quickstart(args: argparse.Namespace) -> int:
    """Measure, then compare or list, for the quickstart subcommand."""
    if args.write_baseline:
        print(
            "check_lint_ratchet quickstart: the baseline is the Linux CI count; copy the "
            f"numbers a CI run prints into {QUICKSTART_BASELINE_PATH.name}.",
            file=sys.stderr,
        )
        return 2
    try:
        version, counts = _measure_quickstart()
    except (ImportError, KeyError, RuntimeError) as exc:
        print(f"check_lint_ratchet quickstart: could not measure: {exc}", file=sys.stderr)
        return 2
    lines = [f"  {rule}\t{name}\t{count}" for (rule, name), count in sorted(counts.items())]
    if args.list:
        print(version, *lines, sep="\n")
        return 0
    problems = _compare(counts, _read_baseline(QUICKSTART_BASELINE_PATH))
    if not problems:
        print(f"check_lint_ratchet: OK -- {version}; quickstart cost matches its baseline.")
        print(*lines, sep="\n")
        return 0
    print(
        f"check_lint_ratchet: {len(problems)} mismatch(es) (quickstart quantity now/baseline)\n",
        file=sys.stderr,
    )
    print(*problems, sep="\n", file=sys.stderr)
    print(
        f"\nMeasured with {version}:",
        *lines,
        "\nA count above its baseline is a slower quickstart: find the cause before merging.\n"
        "A stale line means it got cheaper: on a Linux CI run, copy the numbers above into\n"
        f"tools/{QUICKSTART_BASELINE_PATH.name} and commit it.",
        sep="\n",
        file=sys.stderr,
    )
    return 1


SUBCOMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "ruff": _run_ruff,
    "pyright": _run_pyright,
    "quickstart": _run_quickstart,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the subcommand and its mode flag, then run the subcommand."""
    parser = argparse.ArgumentParser(prog="check_lint_ratchet.py")
    parser.add_argument("subcommand", choices=sorted(SUBCOMMANDS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="print current counts")
    mode.add_argument(
        "--write-baseline", action="store_true", help="rewrite the baseline from current counts"
    )
    args = parser.parse_args(argv)
    return SUBCOMMANDS[args.subcommand](args)


if __name__ == "__main__":
    raise SystemExit(main())
