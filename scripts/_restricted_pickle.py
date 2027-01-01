# SPDX-License-Identifier: BSD-3-Clause
"""Load a downloaded pickle through an allow-list of classes.

Each ``build_*_grid.py`` script passes its own list, holding only what its pickle needs.
"""

from __future__ import annotations

import importlib
import io
import pickle
import pickletools
from pathlib import Path

ClassKey = tuple[str, str]

# Python 2 pickles name the builtins module differently.
_PY2_MODULE_ALIASES: dict[str, str] = {"__builtin__": "builtins"}


def _new_block_compat(values, placement, *args, **kwargs):
    """Call ``pandas`` ``new_block`` with the placement type current versions require.

    Older pickles store the placement as a plain ``slice``.
    """
    from pandas._libs.internals import BlockPlacement
    from pandas.core.internals.blocks import new_block

    if isinstance(placement, slice):
        placement = BlockPlacement(placement)
    return new_block(values, placement, *args, **kwargs)


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that resolves only the classes in ``safe_classes``."""

    def __init__(self, fh, safe_classes: frozenset[ClassKey]):
        super().__init__(fh, encoding="latin1")
        self._safe_classes = safe_classes

    def find_class(self, module: str, name: str):
        module = _PY2_MODULE_ALIASES.get(module, module)
        if (module, name) not in self._safe_classes:
            raise pickle.UnpicklingError(
                f"Refusing to import {module}.{name}: not in the safe allow-list. If it is a "
                "plain array or table container, add it to _SAFE_CLASSES in the build script."
            )
        if (module, name) == ("pandas.core.internals.blocks", "new_block"):
            return _new_block_compat
        return getattr(importlib.import_module(module), name)


def _preflight_opcode_scan(pickle_path: Path, safe_classes: frozenset[ClassKey]) -> None:
    """Name every ``GLOBAL`` reference outside ``safe_classes`` before anything is unpickled.

    This reads the ``GLOBAL`` opcode (pickle protocols 0 to 2) only. ``STACK_GLOBAL``
    (protocol 4 and later) takes its names from the stack, and the scan does not see it.
    The protection for every protocol is :meth:`_RestrictedUnpickler.find_class`; the scan
    gives one complete report for the protocol-2 files these scripts read.
    """
    out = io.StringIO()
    with pickle_path.open("rb") as fh:
        pickletools.dis(fh, annotate=0, out=out)
    seen: set[ClassKey] = set()
    for line in out.getvalue().splitlines():
        if "GLOBAL" not in line:
            continue
        try:
            qual = line.split("'", 1)[1].rsplit("'", 1)[0]
        except IndexError:
            continue
        parts = qual.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        module, name = parts
        seen.add((_PY2_MODULE_ALIASES.get(module, module), name))
    unexpected = seen - safe_classes
    if unexpected:
        raise RuntimeError(
            f"Unexpected GLOBAL references in {pickle_path}: {sorted(unexpected)}. Refusing to "
            "proceed. Vet each entry before adding it to _SAFE_CLASSES in the build script."
        )


def safe_load(pickle_path: Path, safe_classes: frozenset[ClassKey]):
    """Scan ``pickle_path``, then unpickle it with only ``safe_classes`` importable.

    Parameters
    ----------
    pickle_path : Path
        The downloaded pickle.
    safe_classes : frozenset of (module, name)
        Every class or function the pickle may reference.

    Returns
    -------
    object
        The root object of the pickle.
    """
    _preflight_opcode_scan(pickle_path, safe_classes)
    with pickle_path.open("rb") as fh:
        return _RestrictedUnpickler(fh, safe_classes).load()
