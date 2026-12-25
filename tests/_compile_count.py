# SPDX-License-Identifier: BSD-3-Clause
"""Count the XLA programs a callable compiles, for the compile budgets and the cost ratchet."""

from __future__ import annotations

import collections
from unittest import mock

import jax


def count_fitter_compiles(build, *, cold=True):
    """Run ``build()`` and return ``(n_compiles, Counter of module names)``.

    ``cold=False`` keeps the programs compiled so far, to count what a repeat adds.
    """
    from jax._src import compiler
    from jax._src.lib.mlir import ir

    names: collections.Counter = collections.Counter()
    real = compiler.compile_or_get_cached

    def counting(backend, computation, *args, **kwargs):
        names[ir.StringAttr(computation.operation.attributes["sym_name"]).value] += 1
        return real(backend, computation, *args, **kwargs)

    if cold:
        jax.clear_caches()
    with mock.patch.object(compiler, "compile_or_get_cached", counting):
        build()
    return sum(names.values()), names
