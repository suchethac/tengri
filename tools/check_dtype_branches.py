#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Fail on a new float32/float64 branch in ``src/`` (owner ruling 2026-12-22: unify the paths).

The float32 and float64 paths are being consolidated into one formula that works in both. This
guard stops new dtype branches from appearing while that happens:

* a match of the branch pattern in a function that is not in ``ALLOWLIST`` fails
  ("new dtype branch"): unify the paths, or add a CONFIG entry with a one-line reason;
* more matches in a function than its entry allows fails ("branch added");
* an entry with fewer matches than allowed fails ("stale entry"): the allowance only shrinks;
* a MATH entry is the baseline of branches still to be unified. It is shrink-only and a new MATH
  branch is never allowed (the owner's rule), so a MATH entry is never added.

CONFIG is legitimate dtype configuration: the static SED unit
(``SED_UNIT_LOG10_F32 if is_float32_arithmetic(grid) else 0.0``), tolerances and floors taken from
``finfo``, a cast at an API boundary, x64 configuration, the bit width of an integer view of a
float. Every CONFIG entry carries a reason.

Known limits (this is a pattern check, not a dataflow analysis): a dtype test written without any
of the spellings in ``PATTERN``, an unlisted wrapper (a helper ``def _low_precision(x): ...`` is
caught where it reads the dtype, not at its call sites), and a branch hidden behind
``getattr(x, "dtype")`` are not seen. ``PATTERN`` covers ``is_float32_arithmetic``,
``jnp.finfo``, ``.dtype ==`` / ``is``, ``== jnp.float32``, ``jax_enable_x64`` / ``enable_x64``,
``result_type(float)``, ``issubdtype``, ``.dtype.name``, ``str(x.dtype) ==``, ``in (jnp.float32,)``
and the usual flag names (``f32``, ``float32``, ``x64``).

Run ``python3 tools/check_dtype_branches.py`` (``--list`` prints the allowlist,
``--root DIR`` checks another checkout, ``--write-baseline`` prints the matches by function).
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from collections import Counter
from pathlib import Path

PATTERN = re.compile(
    r"is_float32_arithmetic|sed_unit_log10\(|enable_x64|result_type\(float\)|finfo"
    r"|issubdtype\([^)]*(floating|inexact|float)"
    r"|dtype *(==|!=|is)(?!\s*(?:jnp\.|np\.)?(?:bool_?|object|int\d*|uint\d*|str)\b)"
    r"|(==|!=) *(jnp|np)\.float(32|64)|if .*float32|if .*\b(f32|_f32|is_f32)\b|if .*x64"
    r"|\.itemsize|\.dtype\.(name|kind|str)\b|str\([^)]*dtype[^)]*\) *(==|!=|in)"
    r"|\b(in|not in) *\(?(jnp|np)\.float(32|64)"
)
ROOT = Path(__file__).resolve().parents[1]
HOW_TO_ALLOW = (
    "Unify the two paths into one formula that works in both dtypes (preferred). If this is "
    "dtype CONFIGURATION (a finfo tolerance, a cast, the static SED unit), add\n"
    '    "<file>::<function>": ("CONFIG", <count>, "<one-line reason>"),\n'
    "to tools/dtype_branch_allowlist.py. A different formula per dtype (MATH) is never added."
)


def _docstring_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            first = body[0] if body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return lines


def _code_lines(source: str) -> dict[int, str]:
    """Line number -> the line with its comment removed (blank for pure-comment lines)."""
    out = {i + 1: line for i, line in enumerate(source.splitlines())}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                out[row] = out[row][:col]
    except (tokenize.TokenError, IndentationError):
        pass
    return out


def _functions(tree: ast.AST) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                if not isinstance(child, ast.ClassDef):
                    spans.append((child.lineno, child.end_lineno or child.lineno, name))
                visit(child, f"{name}.")
            else:
                visit(child, prefix)

    visit(tree, "")
    return spans


def iter_matches(source: str):
    """Yield ``(line number, enclosing function or "<module>", stripped line)`` per match."""
    tree = ast.parse(source)
    skip = _docstring_lines(tree)
    code = _code_lines(source)
    spans = _functions(tree)
    for lineno, line in code.items():
        if lineno in skip or not PATTERN.search(line):
            continue
        stripped = line.strip()
        if stripped.startswith(("import ", "from ")) or re.fullmatch(r"\w+,", stripped):
            continue  # an import, or a name inside a parenthesized import
        inner = [s for s in spans if s[0] <= lineno <= s[1]]
        yield lineno, (min(inner, key=lambda s: s[1] - s[0])[2] if inner else "<module>"), stripped


def matches_in_source(source: str) -> Counter[str]:
    """Count the pattern matches of ``source`` per enclosing function (``<module>`` outside)."""
    return Counter(func for _, func, _ in iter_matches(source))


def scan(root: Path) -> Counter[str]:
    found: Counter[str] = Counter()
    for path in sorted((root / "src").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        try:
            counts = matches_in_source(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for func, n in counts.items():
            found[f"{rel}::{func}"] += n
    return found


def check(found: Counter[str], allowlist: dict) -> tuple[list[str], int]:
    problems: list[str] = []
    for key, n in sorted(found.items()):
        if key not in allowlist:
            problems.append(f"new dtype branch: {key} ({n} match(es))")
        elif n > allowlist[key][1]:
            problems.append(f"branch added: {key} has {n} matches, {allowlist[key][1]} allowed")
    for key, entry in sorted(allowlist.items()):
        if found.get(key, 0) < entry[1]:
            problems.append(
                f"stale entry: {key} allows {entry[1]} but has {found.get(key, 0)}; "
                "lower or delete the entry (the baseline only shrinks)"
            )
    remaining = sum(e[1] for e in allowlist.values() if e[0] == "MATH")
    return problems, remaining


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--write-baseline", action="store_true")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dtype_branch_allowlist import ALLOWLIST

    found = scan(args.root)
    if args.write_baseline:
        for key, n in sorted(found.items()):
            print(f"{key} {n}")
        return 0
    if args.list:
        for key, (cls, n, why) in sorted(ALLOWLIST.items()):
            print(f"{cls:6s} {n:3d} {key}  # {why}")
        return 0
    problems, remaining = check(found, ALLOWLIST)
    for p in problems:
        print("check_dtype_branches:", p)
    if problems:
        print("\n" + HOW_TO_ALLOW)
        return 1
    print(f"check_dtype_branches: OK ({len(found)} sites; MATH baseline remaining: {remaining})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
