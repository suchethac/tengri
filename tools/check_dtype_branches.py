#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""CI guard: a shrink-only ratchet on precision branches in ``src/tengri`` -- code that
takes a different path in float32 than in float64.

An AST scan (never regex on text, so docstrings and comments cannot match) of
``src/tengri/**/*.py`` counts three kinds of site, keyed by ``(relative path,
enclosing function qualname)`` and counted, not numbered:

1. a use of ``is_float32_arithmetic`` other than its definition and import: a call,
   a call through an import or assignment alias, ``module.is_float32_arithmetic(x)``,
   and a bare reference that is bound or passed on;
2. an ``==``/``!=``/``in``/``is`` comparison naming float32 or float64 on any side
   (an attribute, name, string, ``result_type``/``dtype(...)`` call, or a
   tuple/list/set of those), or any comparison of an ``.itemsize``, counted wherever
   it occurs;
3. a READ of the x64 flag (``jax.config.jax_enable_x64`` or
   ``jax.config.read("jax_enable_x64")``, also through an alias); ``config.update``
   is setup and is not a read.

``EXCLUDED`` holds x64-flag reads that do not select maths. They are left out of the
counts and the baseline; an entry that matches no site fails as stale.

Rules against ``tools/dtype_branches_baseline.txt``: a count above its baseline fails at
each of its sites ("write one path that works in both precisions"). A count below it, or
a listed key with no sites left, fails as stale and names the ``--write-baseline``
rewrite, which refuses to grow.

Usage
-----
    python tools/check_dtype_branches.py
    python tools/check_dtype_branches.py --list
    python tools/check_dtype_branches.py --write-baseline

CI: wired in the ``lint`` job beside ``check_src_silent_fallback.py``. Stdlib only.
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: Recorded counts, one ``path<TAB>qualname<TAB>count`` line per key.
BASELINE_RELPATH = Path("tools") / "dtype_branches_baseline.txt"

_HEADER = (
    "# Dtype-branch ratchet (tools/check_dtype_branches.py): precision branches, one",
    "# path<TAB>qualname<TAB>count line each. This list may only shrink: unify a path,",
    "# rerun with --write-baseline, commit. Ledger lines below the header survive.",
)

#: x64-flag reads that do not select maths; each opened and confirmed. Key (file, fn).
_SUBBAND = "src/tengri/components/igm/_subband_cache.py"
_KEY = "cache key: x64=bool(jax.config.jax_enable_x64) hashes the session precision"
EXCLUDED: dict[tuple[str, str], str] = {
    ("src/tengri/__init__.py", "_reassert_x64_preference"): (
        "import setup: restores the user's JAX_ENABLE_X64=0 a transitive DSPS import clobbered"
    ),
    ("src/tengri/_x64_hold.py", "hold_x64_preference"): (
        "import setup: snapshots and restores the flag around lazy DSPS imports"
    ),
    (_SUBBAND, "cache_key"): _KEY,
    (_SUBBAND, "band_factor_key"): _KEY,
    (_SUBBAND, "exact_fold_key"): _KEY,
    ("src/tengri/components/stellar/sps/precompute.py", "_ztable_cache_key"): _KEY,
    ("src/tengri/forward/sed_model.py", "SEDModel.compile_signature"): (
        "cache key: the flag feeds the jit compilation-signature tail, not maths"
    ),
    ("src/tengri/bench/__init__.py", "_backend_section"): (
        "printout: reports the flag in the environment dump"
    ),
    ("src/tengri/facade.py", "doctor"): ("printout: tengri doctor only reports the flag"),
}

_CMP = (ast.Eq, ast.NotEq, ast.In, ast.NotIn, ast.Is, ast.IsNot)
_PRECISION = ("float32", "float64")
_DTYPE_CALLS = ("result_type", "dtype")
_X64 = "jax_enable_x64"
_IF32 = "is_float32_arithmetic"

Key = tuple[str, str]
Sites = dict[Key, list[int]]


def _dotted(node: ast.AST) -> str | None:
    """``a.b.c`` for a chain of attribute access on a name, else ``None``."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _call_name(node: ast.Call) -> str:
    fn = node.func
    return fn.id if isinstance(fn, ast.Name) else (_dotted(fn) or "")


def _is_precision_leaf(node: ast.AST) -> bool:
    """One leaf naming a precision: attribute, bare name, string, or dtype/result_type call."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value in _PRECISION
    if isinstance(node, ast.Name):
        return node.id in _PRECISION
    dotted = _dotted(node)
    if dotted is not None:
        return dotted.rsplit(".", 1)[-1] in _PRECISION
    return isinstance(node, ast.Call) and _call_name(node).rsplit(".", 1)[-1] in _DTYPE_CALLS


def _is_precision_side(node: ast.AST) -> bool:
    """A precision, or a tuple/list/set all of whose elements are precisions."""
    return _is_precision_leaf(node) or (
        isinstance(node, (ast.Tuple, ast.List, ast.Set))
        and bool(node.elts)
        and all(_is_precision_leaf(el) for el in node.elts)
    )


def _is_x64_read(node: ast.AST) -> bool:
    """A READ of the x64 flag; ``config.update(...)`` is setup and is not a read."""
    if isinstance(node, ast.Attribute) and node.attr == _X64:
        dotted = _dotted(node)
        return bool(dotted) and (".config." + _X64) in ("." + dotted)
    return (
        isinstance(node, ast.Call)
        and _call_name(node).endswith("config.read")
        and any(isinstance(a, ast.Constant) and a.value == _X64 for a in node.args)
    )


def _if32_aliases(tree: ast.Module) -> set[str]:
    """Names bound to the predicate: ``import ... as f32`` and ``f32 = is_float32_arithmetic``.

    ``x = f32(wave)`` binds a bool, not the function, so only a value that is exactly
    the predicate's name counts.
    """
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            aliases.update(a.asname for a in node.names if a.name == _IF32 and a.asname)
        elif (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Name)
            and node.value.id == _IF32
        ):
            aliases.update(t.id for t in node.targets if isinstance(t, ast.Name) and t.id != _IF32)
    return aliases


def _sites_in(tree: ast.AST) -> list[tuple[str, int]]:
    """Return ``(qualname, lineno)`` for every site in *tree*. The definition, the
    import bindings and the alias-binding assignments of the predicate are skipped;
    every other reference to it is a site."""
    aliases = _if32_aliases(tree)
    found: list[tuple[str, int]] = []

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if child.name != _IF32:  # the definition and its body are excluded
                    visit(child, (*scope, child.name))
                continue
            if isinstance(child, ast.ImportFrom):
                continue  # the import binding itself is not a use
            sides = (child.left, *child.comparators) if isinstance(child, ast.Compare) else ()
            precision_cmp = any(
                (isinstance(s, ast.Attribute) and s.attr == "itemsize")
                or (isinstance(child.ops[0], _CMP) and _is_precision_side(s))
                for s in sides
            )
            predicate_use = (
                isinstance(child, ast.Name)
                and isinstance(child.ctx, ast.Load)
                and (child.id == _IF32 or child.id in aliases)
            ) or (isinstance(child, ast.Attribute) and child.attr == _IF32)
            if precision_cmp or _is_x64_read(child) or predicate_use:
                found.append((".".join(scope) or "<module>", child.lineno))
            elif isinstance(child, ast.Assign) and (
                (isinstance(child.value, ast.Name) and child.value.id == _IF32)
                or any(isinstance(t, ast.Name) and t.id == _IF32 for t in child.targets)
            ):
                visit(child.value, scope)  # a binding; recurse for calls inside it
                continue
            visit(child, scope)

    visit(tree, ())
    return found


def _measure(repo: Path) -> Sites:
    """Map each ``(relative path, qualname)`` to the sorted lines of its sites."""
    package = repo / "src" / "tengri"
    paths = sorted(package.rglob("*.py"))
    if not paths:
        raise SystemExit(f"check_dtype_branches: scanned no files under {package}")
    sites: Sites = {}
    for path in paths:
        rel = path.relative_to(repo).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for qualname, lineno in _sites_in(tree):
            sites.setdefault((rel, qualname), []).append(lineno)
    for lines in sites.values():
        lines.sort()
    return sites


def _read_baseline(path: Path) -> dict[Key, int]:
    """The recorded counts, comment and blank lines skipped."""
    recorded: dict[Key, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            rel, qualname, count = line.split("\t")
            recorded[(rel, qualname)] = int(count)
    return recorded


def _ledger(path: Path) -> list[str]:
    """The comment lines of an existing baseline, in file order, header excluded."""
    if not path.exists():
        return []
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("#") and line not in _HEADER
    ]


def _format_baseline(counts: Mapping[Key, int], ledger: Sequence[str]) -> str:
    """The header, the ledger, then one sorted line per key."""
    body = "".join(f"{k[0]}\t{k[1]}\t{c}\n" for k, c in sorted(counts.items()))
    return "\n".join([*_HEADER, *ledger]) + "\n" + body


def _problems(sites: Sites, recorded: Mapping[Key, int]) -> list[str]:
    """Every site above its baseline and every baseline line the code no longer meets."""
    problems: list[str] = []
    for key in sorted(set(sites) | set(recorded)):
        rel, qualname = key
        lines = sites.get(key, [])
        now, base = len(lines), recorded.get(key, 0)
        if now > base:
            problems.extend(
                f"{rel}:{lineno}: precision branch in {qualname} "
                f"({now} here, baseline {base}); write one path that works in both precisions"
                for lineno in lines
            )
        elif now < base:
            problems.append(
                f"stale: {rel} {qualname} has {now} site(s), baseline says {base}; "
                "rerun with --write-baseline and commit the smaller file"
            )
    return problems


def _stale_exclusions(measured: Sites) -> list[str]:
    """Every ``EXCLUDED`` entry that matches no site."""
    return [
        f"stale exclusion: {rel} {qualname} matches no site; remove the entry from EXCLUDED"
        for rel, qualname in sorted(EXCLUDED)
        if (rel, qualname) not in measured
    ]


def _grown(sites: Sites, recorded: Mapping[Key, int]) -> list[Key]:
    """The keys whose count is above the recorded one, which a rewrite must not record."""
    return [key for key, lines in sorted(sites.items()) if len(lines) > recorded.get(key, 0)]


def main(argv: Sequence[str] | None = None, repo: Path = REPO) -> int:
    """Check, list or rewrite the baseline for the tree under *repo*; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="print the current population")
    mode.add_argument(
        "--write-baseline",
        action="store_true",
        help="rewrite the baseline to the current population (refuses to grow)",
    )
    args = parser.parse_args(argv)

    baseline = repo / BASELINE_RELPATH
    measured = _measure(repo)
    sites = {key: lines for key, lines in measured.items() if key not in EXCLUDED}
    counts = {key: len(lines) for key, lines in sites.items()}
    total = sum(counts.values())
    files = {rel for rel, _ in sites}

    if args.list:
        for (rel, qualname), count in sorted(counts.items()):
            print(f"{rel}\t{qualname}\t{count}")
        print(f"total: {total} site(s) in {len(files)} file(s)")
        return 0

    if args.write_baseline:
        grown = _grown(sites, _read_baseline(baseline)) if baseline.exists() else []
        if grown:
            for rel, qualname in grown:
                print(f"refusing to grow: {rel} {qualname}", file=sys.stderr)
            print(
                "the baseline may only shrink; add a line by hand and argue it in review",
                file=sys.stderr,
            )
            return 1
        baseline.parent.mkdir(parents=True, exist_ok=True)
        baseline.write_text(_format_baseline(counts, _ledger(baseline)), encoding="utf-8")
        print(f"check_dtype_branches: wrote {len(counts)} entries ({total} sites)")
        return 0

    if not baseline.exists():
        print(
            f"check_dtype_branches: no baseline at {BASELINE_RELPATH}; run --write-baseline",
            file=sys.stderr,
        )
        return 2

    problems = _problems(sites, _read_baseline(baseline))
    if repo == REPO:  # EXCLUDED names files of the live tree only
        problems += _stale_exclusions(measured)
    if not problems:
        print(
            f"check_dtype_branches: OK -- {total} site(s) in {len(files)} file(s); "
            "baseline matches."
        )
        return 0

    print(f"check_dtype_branches: {len(problems)} problem(s)", file=sys.stderr)
    for line in problems:
        print(f"  {line}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
