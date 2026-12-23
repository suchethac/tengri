# SPDX-License-Identifier: BSD-3-Clause
"""Guard for scripts that call Synthesizer's ``UnifiedAGN``."""

import sys


def require_fixed_hash_seed() -> None:
    """Raise unless Python started with ``PYTHONHASHSEED=0``.

    ``UnifiedAGN.get_spectra`` builds its emission-model tree in dict/set
    order, so the AGN spectrum depends on Python's hash seed.
    """
    if sys.flags.hash_randomization:
        raise RuntimeError(
            "Synthesizer's UnifiedAGN.get_spectra builds its emission-model tree in "
            "dict/set order, so the AGN spectrum depends on the hash seed. Start Python "
            "with PYTHONHASHSEED=0 in the environment (e.g. PYTHONHASHSEED=0 python ...)."
        )
