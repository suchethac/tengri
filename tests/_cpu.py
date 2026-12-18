# SPDX-License-Identifier: BSD-3-Clause
"""The CPU model a bit-exact reference was captured on.

XLA and OpenBLAS pick instructions and kernels by CPU, so last bits differ between two
``linux-x86_64`` machines (#3632). A test compares bytes only on the CPU that captured its
reference, and within its cross-platform tolerance on any other.
"""

import platform
from pathlib import Path

#: CPU that captured the Cue references, which do not record one themselves.
CUE_REFERENCE_CPU = "AMD Ryzen 9 5900X 12-Core Processor"


def cpu_model() -> str:
    """The CPU model name from ``/proc/cpuinfo``, or the platform's own name elsewhere."""
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()
