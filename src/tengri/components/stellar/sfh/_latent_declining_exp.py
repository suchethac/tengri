# SPDX-License-Identifier: BSD-3-Clause
"""The ``declining_exp`` age and tau latent map: bounds and names (#3871, #4299).

The math is the generic age/tau Rosenblatt map of
``sfh/_age_tau_rosenblatt.py``; this module holds the
``declining_exp`` bounds, read from the registry priors so the map can never drift from the
prior the fitters use. The group transform itself is declared in the registry
(``_DECLINING_EXP_AGE_TAU_TRANSFORM``) and reached through
``parameters/group_transforms.py``.
"""

from __future__ import annotations

from tengri.components.stellar.sfh._age_tau_rosenblatt import (
    age_frac_tau_from_latents as declining_exp_from_latents,
    age_tau_from_latents,
    area_of_w,
    check_regime_ordering,
    latents_from_age_tau,
    ratio_cdf_regimes,
    w_from_u,
)
from tengri.components.stellar.sfh.registry import _AGE_FRAC_PRIORS, _DECLINING_EXP_TAU_PRIOR

__all__ = [
    "LATENT_DECLINING_EXP_FRAC_BOUNDS",
    "LATENT_DECLINING_EXP_TAU_BOUNDS",
    "age_tau_from_latents",
    "area_of_w",
    "check_regime_ordering",
    "declining_exp_from_latents",
    "latents_from_age_tau",
    "ratio_cdf_regimes",
    "w_from_u",
]

#: Declared Uniform bounds ``(f0, f1)`` of ``sfh_declining_exp_age_frac``.
LATENT_DECLINING_EXP_FRAC_BOUNDS = (
    float(_AGE_FRAC_PRIORS["sfh_declining_exp_age_frac"].lo),
    float(_AGE_FRAC_PRIORS["sfh_declining_exp_age_frac"].hi),
)

#: Declared Uniform bounds ``(t0, t1)`` of ``sfh_declining_exp_tau_gyr`` [Gyr].
LATENT_DECLINING_EXP_TAU_BOUNDS = (
    float(_DECLINING_EXP_TAU_PRIOR.lo),
    float(_DECLINING_EXP_TAU_PRIOR.hi),
)
