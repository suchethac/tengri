# SPDX-License-Identifier: BSD-3-Clause
"""Grammar values for an attenuation law's parameters that have no default (``tea``)."""

from tengri import Fixed
from tengri.forward.sed_model import _law_probe_kwargs


def required_law_params(law: str) -> dict:
    """``{short_name: Fixed(value)}`` per default-less parameter, at its declared start value.

    Empty for every law with a default curve, so a census over all laws can splat it.
    """
    return {kw.removeprefix("dust_"): Fixed(v) for kw, v in _law_probe_kwargs(law).items()}


def unit_at_v_kwargs(law: str) -> dict:
    """Probe values for ``law`` at which its curve is normalized to k(5500 A) = 1.

    TEA's A_V scales its power-law term only (Faucher & Blanton 2024, Eq. 3), so its
    curve is unit at V with the bump off; the bump adds attenuation at V by design.
    """
    probe = _law_probe_kwargs(law)
    if "dust_tea_bump" in probe:
        probe["dust_tea_bump"] = 0.0
    return probe
