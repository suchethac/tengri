#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Fail when a reproduction page's prose quotes a number its outputs never printed.

The published reproduction pages mix computed numbers into hand-written markdown.
When a render moves an output, the prose keeps the old number and the page
contradicts itself without any test going red. This guard reads the *rendered*
``.ipynb`` (not the ``.py`` source), collects the numbers in code-cell outputs,
and checks two kinds of quote against them:

* a decimal number immediately followed by ``×`` or a glued ``x`` in any
  markdown cell (a trailing range such as ``0.969–1.099×`` quotes both ends);
* every decimal number in a markdown table row of a ``## Summary`` cell.

CI: not wired — reports a backlog of hand-written prose quotes for triage;
it is not part of the fast CI tier.

Usage::

    python tools/check_repro_prose_numbers.py
    python tools/check_repro_prose_numbers.py --list
    python tools/check_repro_prose_numbers.py --paths path/to/page.ipynb
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Settings and literature values are not outputs. Each entry needs a reason.
ALLOWLIST: dict[str, set[str]] = {}

# "1.0517×", "0.969–1.099×": the digits, then the decimal point and decimals.
# The sign is glued to a multiplication sign with no intervening space, so
# citation keys such as ``yang2020xcigale`` cannot match (no decimal point).
_DECIMAL = r"\d+\.\d+"
_QUOTE_RE = re.compile(rf"(?P<number>{_DECIMAL})(?:\s*[–—-]\s*(?P<tail>{_DECIMAL}))?(?=[×x])")
_TABLE_NUMBER_RE = re.compile(_DECIMAL)
_OUTPUT_NUMBER_RE = re.compile(r"\d+\.\d+")


def _repro_slugs(root: Path) -> list[str]:
    """Comparison slugs under ``<root>/reproduction/`` with both a ``.py`` and ``.ipynb``."""
    repro_dir = root / "reproduction"
    if not repro_dir.is_dir():
        return []
    return sorted(
        p.name
        for p in repro_dir.iterdir()
        if p.is_dir()
        and not p.name.startswith("_")
        and (p / f"01_{p.name}.py").is_file()
        and (p / f"01_{p.name}.ipynb").is_file()
    )


def _cell_text(cell: dict, key: str) -> str:
    """Join a cell source or output field that may be a string or a list of lines."""
    value = cell.get(key, "")
    if isinstance(value, list):
        return "".join(str(part) for part in value)
    return str(value)


def _output_text(cell: dict) -> str:
    """All textual payloads of one code cell's outputs."""
    parts: list[str] = []
    for output in cell.get("outputs", []):
        if output.get("output_type") == "stream":
            parts.append(_cell_text(output, "text"))
        else:
            data = output.get("data", {})
            for mime in ("text/plain", "text/markdown", "text/html"):
                if mime in data:
                    parts.append(_cell_text(data, mime))
    return "\n".join(parts)


def _summary_cell(line: str) -> bool:
    """True for a markdown heading line that names a Summary section."""
    return bool(re.match(r"^\s*#{1,6}\s+.*\bSummary\b", line, re.IGNORECASE))


def collect_quotes(cells: list[dict]) -> list[dict]:
    """Collect ``(number, cell_index, context)`` quotes from a notebook's markdown."""
    quotes: list[dict] = []
    for index, cell in enumerate(cells):
        if cell.get("cell_type") != "markdown":
            continue
        source = _cell_text(cell, "source")
        lines = source.splitlines()
        summary = any(_summary_cell(line) for line in lines)
        for match in _QUOTE_RE.finditer(source):
            numbers = [match.group("number")]
            # A range ending in "0.969–1.099×" quotes both endpoints.
            if match.group("tail"):
                numbers.append(match.group("tail"))
            for number in numbers:
                quotes.append(
                    {
                        "number": number,
                        "cell": index,
                        "context": source[max(0, match.start() - 30) : match.end() + 30],
                    }
                )
        if summary:
            for line in lines:
                if not line.lstrip().startswith("|"):
                    continue
                for match in _TABLE_NUMBER_RE.finditer(line):
                    quotes.append(
                        {
                            "number": match.group(0),
                            "cell": index,
                            "context": line[max(0, match.start() - 30) : match.end() + 30],
                        }
                    )
    # A ratio quoted inside a Summary table is collected twice (once as a
    # ratio, once as a table number); the two are the same claim, not two claims.
    seen: set[tuple[int, str]] = set()
    unique: list[dict] = []
    for quote in quotes:
        key = (quote["cell"], quote["number"])
        if key not in seen:
            seen.add(key)
            unique.append(quote)
    return unique


def _round_matches(quote: str, outputs: set[str]) -> bool:
    """True if some output number rounds to the quote at the quote's precision."""
    decimals = len(quote.split(".", 1)[1])
    return any(f"{float(value):.{decimals}f}" == quote for value in outputs)


def check_notebook(path: Path, slug: str) -> list[dict]:
    """Return the unmatched quotes in one rendered notebook."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    outputs = {
        match.group(0)
        for cell in cells
        for match in _OUTPUT_NUMBER_RE.finditer(_output_text(cell))
    }
    allowed = ALLOWLIST.get(slug, set())
    violations: list[dict] = []
    for quote in collect_quotes(cells):
        if quote["number"] in allowed:
            continue
        if quote["number"] in outputs or _round_matches(quote["number"], outputs):
            continue
        violations.append(quote)
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="print every quote with its verdict")
    parser.add_argument("--paths", nargs="+", type=Path, help="check these notebooks directly")
    args = parser.parse_args(argv)

    if args.paths:
        pages = [(path.parent.name, path) for path in args.paths]
    else:
        pages = [
            (slug, ROOT / "reproduction" / slug / f"01_{slug}.ipynb")
            for slug in _repro_slugs(ROOT)
        ]
    if not pages:
        print(f"FAIL: no reproduction comparisons found under {ROOT / 'reproduction'}")
        return 1

    problems = 0
    for slug, path in pages:
        cells = json.loads(path.read_text(encoding="utf-8")).get("cells", [])
        violations = check_notebook(path, slug)
        if args.list:
            violated = {(v["cell"], v["number"]) for v in violations}
            for quote in collect_quotes(cells):
                verdict = "BAD" if (quote["cell"], quote["number"]) in violated else "ok"
                print(f"  {slug}: {verdict:3s} cell {quote['cell']}: {quote['number']}")
        for violation in violations:
            problems += 1
            print(
                f"{slug}: cell {violation['cell']}: quote {violation['number']!r} has no output "
                f"match; context: ...{violation['context']}..."
            )
    if problems:
        print(f"FAIL: {problems} unmatched prose quote(s).")
        return 1
    print(f"OK: every prose number in {len(pages)} reproduction page(s) matches an output.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
