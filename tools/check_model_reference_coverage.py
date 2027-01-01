#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Report registered models that ``docs/model_reference/`` does not mention.

A model counts as described when its registered name stands in backticks on any
page of ``docs/model_reference/`` other than ``parameters.md``, which lists
parameters. The check sees that a name occurs, not that the text is right.

Names that several families share (``qsogen``, ``grahsp``, ``skirtor``, ``cue``,
``synthesizer``, ``powerlaw``) are counted together: the text on the ``qsogen`` torus also
counts for the ``qsogen`` disc.

The census is the one the model catalog wheel uses (``model_wheel_data.py``),
without the entries the wheel excludes, the inference methods, and the models
that cannot be built (status ``unvalidated`` or ``deprecated``).

A missing description is a warning, so a pull request that adds a model is not
blocked by this check. It fails only when its own inputs are wrong: an empty
census, or a ``NOT_DESCRIBED`` entry that is not in the census or is described.

Usage
-----

::

    python tools/check_model_reference_coverage.py
    python tools/check_model_reference_coverage.py --strict   # missing text fails too
    python tools/check_model_reference_coverage.py --list
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

from model_wheel_data import load_wheel, registry_rows

PAGES = ROOT / "docs" / "model_reference"
#: Census key -> why the model reference leaves it out.
NOT_DESCRIBED: dict[str, str] = {}


def census() -> list[str]:
    """Registry keys (``lister:name`` or ``lister:category/name``) that need a description."""
    skip = [*load_wheel()["excluded"]["entries"], "list_inference_methods:*"]
    return sorted(
        key
        for key, row in registry_rows().items()
        if row.get("status") not in ("unvalidated", "deprecated")
        and not any(fnmatch.fnmatch(key, pattern) for pattern in skip)
    )


def described(pages: Path) -> dict[str, str]:
    """Each backticked word of the model reference -> the first page that has it."""
    found: dict[str, str] = {}
    for page in sorted(pages.glob("*.md")):
        if page.name != "parameters.md":
            for name in re.findall(r"`([^`\s]+)`", page.read_text(encoding="utf-8")):
                found.setdefault(name, page.name)
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--strict", action="store_true", help="also fail on a missing description")
    ap.add_argument("--list", action="store_true", help="print every model with its page")
    args = ap.parse_args(argv)

    models, words = census(), described(PAGES)
    page = {key: words.get(re.split("[:/]", key)[-1]) for key in models}
    if args.list:
        for key in models:
            print(f"{key}: {page[key] or NOT_DESCRIBED.get(key, 'missing')}")

    errors = [] if models else ["the census of registered models is empty"]
    for key in NOT_DESCRIBED:
        if key not in page:
            errors.append(f"NOT_DESCRIBED entry {key} is not a registered model")
        elif page[key]:
            errors.append(f"NOT_DESCRIBED entry {key} is described in {page[key]}")
    missing = [key for key in models if not page[key] and key not in NOT_DESCRIBED]
    for key in missing:
        print(f"::warning file=docs/model_reference/index.md::no description of {key}")
    for error in errors:
        print("FAIL", error)
    print(f"{len(models)} models, {len(missing)} without a description")
    return 1 if errors or (args.strict and missing) else 0


if __name__ == "__main__":
    sys.exit(main())
