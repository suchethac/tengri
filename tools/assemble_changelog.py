# SPDX-License-Identifier: BSD-3-Clause
"""Fold ``changelog.d/*.md`` fragments into CHANGELOG.md's [Unreleased] section.

A fragment's first line is the section (Added, Changed, Fixed, Removed); the rest
is the bullet text. Run by hand at release time; the fragments are deleted.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def assemble(changelog: Path, fragment_dir: Path) -> int:
    """Insert every fragment under its heading of [Unreleased]; return the count."""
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
    changelog.write_text("\n".join(lines) + "\n")
    for frag in fragments:
        frag.unlink()
    return len(fragments)


if __name__ == "__main__":
    n = assemble(REPO_ROOT / "CHANGELOG.md", REPO_ROOT / "changelog.d")
    print(f"folded {n} fragment(s) into CHANGELOG.md")
    sys.exit(0)
