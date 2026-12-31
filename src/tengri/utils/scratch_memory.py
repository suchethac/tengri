# SPDX-License-Identifier: BSD-3-Clause
"""Hand the scratch arrays of compiled CPU loops back to the system while a fit runs."""

from __future__ import annotations

import ctypes
import functools
import os
import sys
import threading
from collections.abc import Callable
from contextlib import contextmanager

# Parameter numbers of glibc's mallopt(3).
_M_TRIM_THRESHOLD = -1
_M_MMAP_THRESHOLD = -3
_M_MMAP_MAX = -4

#: While a fit runs, a request of at least 64 KiB that the heap has no free space for gets its
#: own memory mapping, which the system takes back when it is freed. The number of mappings is
#: capped well below the kernel's limit of 65,530 per process; past the cap glibc uses its heap
#: as usual.
_FIT_SETTINGS = ((_M_MMAP_THRESHOLD, 64 * 1024), (_M_MMAP_MAX, 16_384))

#: Afterwards: the largest values glibc's own adaptive rule reaches on 64-bit systems (it raises
#: the threshold to the size of any mapped block that is freed, up to 32 MiB). glibc cannot
#: return to the adaptive rule once a value is set, and a low fixed one makes NumPy work on
#: arrays of 0.1 to 4 MB 10 to 17 times slower.
_IDLE_SETTINGS = (
    (_M_MMAP_THRESHOLD, 32 * 1024**2),
    (_M_TRIM_THRESHOLD, 64 * 1024**2),
    (_M_MMAP_MAX, 65_536),
)

_lock = threading.Lock()
_active = 0


@functools.cache
def _glibc_mallopt() -> Callable[[int, int], int] | None:
    """glibc's ``mallopt``, or None where it is absent or the user chose a threshold."""
    if sys.platform != "linux" or "MALLOC_MMAP_THRESHOLD_" in os.environ:
        return None
    if "glibc.malloc.mmap_threshold" in os.environ.get("GLIBC_TUNABLES", ""):
        return None
    libc = ctypes.CDLL(None)
    if not (hasattr(libc, "gnu_get_libc_version") and hasattr(libc, "mallopt")):
        return None
    return libc.mallopt


def _apply(settings: tuple[tuple[int, int], ...]) -> None:
    mallopt = _glibc_mallopt()
    if mallopt is not None:
        for parameter, value in settings:
            mallopt(parameter, value)


@contextmanager
def bounded_scratch_memory():
    """Context manager that keeps memory constant inside long compiled CPU loops.

    XLA's CPU backend requests some scratch arrays from the system allocator on every
    evaluation. Inside one compiled sampling block glibc does not reuse the freed blocks, so
    the heap grows until the block ends: 7.0 GB against 2.6 GB for 1,200 gradients of a
    SKIRTOR AGN fit (#4579). Here the heap stops growing: a block it has no free space for
    gets a mapping of its own and is returned to the system when it is freed.

    Nested and concurrent uses share one setting, restored when the last one leaves. It does
    nothing off Linux, without glibc, or when ``MALLOC_MMAP_THRESHOLD_`` or the matching
    ``GLIBC_TUNABLES`` entry is set.
    """
    global _active
    with _lock:
        _active += 1
        if _active == 1:
            _apply(_FIT_SETTINGS)
    try:
        yield
    finally:
        with _lock:
            _active -= 1
            if _active == 0:
                _apply(_IDLE_SETTINGS)
