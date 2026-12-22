# SPDX-License-Identifier: BSD-3-Clause
"""Fold ``changelog.d/*.md`` fragments into CHANGELOG.md's [Unreleased] section.

A fragment's first line is the section (Added, Breaking, Changed, Fixed, Performance, Removed); the
rest is the bullet text. Run by hand at release time: a bare run only prints the
[Unreleased] section; ``--write`` rewrites CHANGELOG.md and deletes the fragments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SECTIONS = ("Added", "Breaking", "Changed", "Fixed", "Performance", "Removed")


def check_fragment(path: Path) -> tuple[str, list[str]]:
    """Validate a changelog fragment and return its section and body lines."""
    lines = path.read_text().strip().splitlines()
    section = lines[0].strip() if lines else ""
    body = lines[1:]
    expected = (
        f"{path}: expected two-line form (section line, then a '- ' bullet); "
        "see changelog.d/README.md"
    )
    if section not in SECTIONS or not any(line.strip() for line in body):
        raise ValueError(expected)
    first_body = next(line for line in body if line.strip())
    if not first_body.startswith("- "):
        raise ValueError(expected)
    return section, body


def assemble(changelog: Path, fragment_dir: Path, write: bool = False) -> tuple[int, str]:
    """Fold fragments into [Unreleased]; return (count, section text). Writes only if ``write``."""
    fragments = sorted(p for p in fragment_dir.glob("*.md") if p.name != "README.md")
    checked = [check_fragment(frag) for frag in fragments]
    lines = changelog.read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("## [Unreleased]"))
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## [")), len(lines)
    )
    for section, body in checked:
        heading = f"### {section}"
        at = next((i for i in range(start + 1, end) if lines[i] == heading), None)
        if at is None:  # new section goes at the end of [Unreleased]
            lines[end:end] = [heading, ""]
            at, end = end, end + 2
        lines[at + 1 : at + 1] = body
        end += len(body)
    section = "\n".join(lines[start:end])
    if write:
        changelog.write_text("\n".join(lines) + "\n")
        for frag in fragments:
            frag.unlink()
    return len(fragments), section


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write",
        action="store_true",
        help="rewrite CHANGELOG.md and delete the fragments (default: print the section only)",
    )
    args = parser.parse_args()
    n, section = assemble(REPO_ROOT / "CHANGELOG.md", REPO_ROOT / "changelog.d", args.write)
    if args.write:
        print(f"folded {n} fragment(s) into CHANGELOG.md")
    else:
        print(section)
    sys.exit(0)
