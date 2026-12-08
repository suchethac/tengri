# SPDX-License-Identifier: BSD-3-Clause
"""Fold ``changelog.d/*.md`` fragments into CHANGELOG.md's [Unreleased] section.

A fragment's first line is the section (Added, Breaking, Changed, Fixed, Removed); the
rest is the bullet text. Run by hand at release time: a bare run only prints the
[Unreleased] section; ``--write`` rewrites CHANGELOG.md and deletes the fragments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def assemble(changelog: Path, fragment_dir: Path, write: bool = False) -> tuple[int, str]:
    """Fold fragments into [Unreleased]; return (count, section text). Writes only if ``write``."""
    fragments = sorted(p for p in fragment_dir.glob("*.md") if p.name != "README.md")
    lines = changelog.read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("## [Unreleased]"))
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## [")), len(lines)
    )
    for frag in fragments:
        section, *body = frag.read_text().strip().splitlines()
        heading = f"### {section.strip()}"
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
