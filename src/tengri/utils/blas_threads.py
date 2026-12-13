# SPDX-License-Identifier: BSD-3-Clause
"""Single-threaded BLAS for build-time NumPy linear algebra on small matrices."""

from __future__ import annotations

from threadpoolctl import threadpool_limits


def single_thread_blas():
    """Context manager pinning BLAS / OpenMP to one thread.

    Build-time host loops (the Cue ionizing fits, the per-age nebular table) call
    NumPy linear algebra on small matrices thousands of times. Multi-threaded
    OpenBLAS then spends its time on thread wake-ups: a 93 x 1306 thin SVD took
    1.85 s with 24 threads on a loaded machine and 9.5 ms with one (#3888). One
    thread also fixes the reduction order, so the results are bit-identical across
    processes, which matters where they bake into a JAX trace as constants.
    """
    return threadpool_limits(limits=1)
