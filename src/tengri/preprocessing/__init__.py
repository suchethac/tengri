# SPDX-License-Identifier: BSD-3-Clause
"""Pre-fit data-hygiene utilities: zero-point corrections, upper limits.

This module is a namespace seed. Future additions: Milky Way extinction,
photometry/spectroscopy cross-calibration, LSF attachment. Everything here
is pure numpy: safe to import before JAX initialization.
"""

from tengri.preprocessing.upper_limits import (
    detect_upper_limits,
    sigma_upper_limit_from_flux,
)
from tengri.preprocessing.zeropoints import (
    ZeropointEntry,
    apply_zeropoints,
)

__all__ = [
    "ZeropointEntry",
    "apply_zeropoints",
    "detect_upper_limits",
    "sigma_upper_limit_from_flux",
]


def __getattr__(name: str):
    if name in ("lookup_zeropoints", "ZEROPOINT_REGISTRY"):
        raise AttributeError(
            f"{name!r} was removed: tengri ships no survey zero-point table. Build "
            "your own ZeropointEntry list, one entry per filter, and pass it to "
            "apply_zeropoints."
        )
    if name == "add_systematic_floor":
        raise AttributeError(
            f"{name!r} was removed. The observed-flux calibration floor is one "
            "declaration on the model's Observation: NoiseModel(noise_frac_cal=f, "
            "scale='observed') passed as Observation(noise=NoiseModel(noise_frac_cal=f, "
            "scale='observed')) when the model is built."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
